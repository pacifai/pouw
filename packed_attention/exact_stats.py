"""Verifier row statistics for 1024-wide packed QK on Hopper.

Only private scale-chain inputs are replaced after hashing, before noising.
The two 512-element partials carry a sum of squares whose RMS is the grid value.
"""

import hashlib
from functools import lru_cache

_CPP = """
#include <torch/extension.h>
void exact_stats_cuda(torch::Tensor, torch::Tensor, torch::Tensor);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

using u64 = unsigned long long;

__device__ __forceinline__ unsigned rms_grid(u64 s, int emax) {
    // Canonical v = s * 2^(emax - 268 - 17 - 10).
    constexpr unsigned floor_code = (127 - 32) << 7;
    if (!s) return floor_code;
    int h = 63 - __clzll(s);
    int p = (h + emax - 295) >> 1;
    if (p < -32) return floor_code;
    // Normalize v to [128^2, 256^2). A live term in s has its
    // full 17-bit shift, hence d >= 2 even for subnormal scales.
    int d = 2 * p - emax + 281;
    unsigned q = unsigned(s >> d);
    unsigned m = __float2uint_rz(__fsqrt_rn(float(q)));
    // Compare with (m + 1/2)^2 in the original integer frame.
    u64 mid = u64((2*m+1)*(2*m+1)) << (d-2);
    m += s > mid || (s == mid && (m & 1));
    unsigned bf = ((p+126) << 7) + m;
    return (bf + 2u) & ~3u;
}

__global__ void exact_rows(const int2 *codes, const unsigned short *scales, float4 *stats, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    u64 terms[4];
    int exps[4];
    int highest = 0;
    unsigned peak = 0;
    #pragma unroll
    for(int i=0;i<4;++i) {
        int j = row*128 + i*32 + lane;
        int2 x = codes[j];
        unsigned code = scales[j] & 0x7fff;
        int exp = code >> 7;
        unsigned m = (code & 127) + (exp ? 128 : 0);
        unsigned sq = __dp4a(x.x, x.x, __dp4a(x.y, x.y, 0));
        terms[i] = (u64(m * m) * sq) << 17;
        exps[i] = 2 * max(1,exp);
        if (terms[i]) highest = max(highest, exps[i]);
        unsigned u = __vmaxu4(__vabs4(x.x), __vabs4(x.y));
        u = __vmaxu4(u, u>>16);
        unsigned amax = max(u & 255u, (u>>8) & 255u);
        unsigned bits = __float_as_uint(__uint_as_float(code<<16) * float(amax));
        peak = max(peak,bits);
    }
    highest = __reduce_max_sync(0xffffffff,highest);
    peak = __reduce_max_sync(0xffffffff,peak);
    u64 s = 0;
    #pragma unroll
    for(int i=0;i<4;++i) {
        int shift = min(63,max(0,highest-exps[i]));
        s += terms[i] >> shift;
    }
    #pragma unroll
    for(int d=16;d>0;d>>=1) s += __shfl_down_sync(0xffffffff,s,d);
    if (!lane) {
        unsigned grid = rms_grid(s,highest);
        // This adapter is for balanced packed attention only. Reject nonfinite
        // scales and RMS outside the representable sum-of-squares range.
        // CUDA_KERNEL_ASSERT remains enabled in release builds and identifies
        // the offending condition on the device instead of a generic trap.
        CUDA_KERNEL_ASSERT(peak < 0x7f800000u);
        CUDA_KERNEL_ASSERT(grid < ((127+59)<<7));
        float r = __uint_as_float(grid<<16);
        stats[row] = make_float4((r*r)*1024.0f, __uint_as_float(peak), 0.0f, 0.0f);
    }
}

void exact_stats_cuda(torch::Tensor codes, torch::Tensor scales, torch::Tensor stats) {
    TORCH_CHECK(codes.is_cuda() && codes.device()==scales.device() && codes.device()==stats.device());
    TORCH_CHECK(codes.is_contiguous() && scales.is_contiguous() && stats.is_contiguous());
    TORCH_CHECK(codes.scalar_type()==at::kChar && scales.scalar_type()==at::kBFloat16
                && stats.scalar_type()==at::kFloat);
    TORCH_CHECK(codes.dim()==2 && codes.size(1)==1024 && codes.size(0)>0 && codes.size(0)<=(1<<20));
    int n = int(codes.size(0));
    TORCH_CHECK(scales.dim()==2 && scales.size(0)==n && scales.size(1)==128 && stats.numel()==4*n);
    TORCH_CHECK(!(reinterpret_cast<uintptr_t>(codes.data_ptr()) & 7) &&
                !(reinterpret_cast<uintptr_t>(stats.data_ptr()) & 15));
    c10::cuda::CUDAGuard guard(codes.device());
    exact_rows<<<(n+3)/4,128,0,at::cuda::getCurrentCUDAStream(codes.get_device())>>>(
        reinterpret_cast<const int2*>(codes.data_ptr()), reinterpret_cast<const unsigned short*>(scales.data_ptr()),
        reinterpret_cast<float4*>(stats.data_ptr()),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=1)
def _extension():
    import os
    import sys

    from torch.utils.cpp_extension import load_inline

    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    digest = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    return load_inline(
        name=f"packed_attention_exact_stats_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["exact_stats_cuda"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90", "--ftz=false"],
        with_cuda=True,
        verbose=False,
    )


def exact_stats(codes, scales, stats):
    """Fill the private per-row stats buffer on the current stream."""
    _extension().exact_stats_cuda(codes, scales, stats)
