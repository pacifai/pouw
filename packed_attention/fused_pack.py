"""One SM90 launch for GQA packing, head balancing and Pearl prequantization.

Inputs are already in the proof basis, with K centered and rounded to BF16.
Each warp owns one 128-wide head. All output addresses are sequence-local.
Preserve the intermediate packed BF16 tensors as well as the committed planes
so the caller can independently re-encode what it actually sent to the prover.
Warm up before graph capture. This implementation has no eager fallback.
"""

import hashlib
from functools import lru_cache

import torch

_CPP = """
#include <torch/extension.h>
std::vector<torch::Tensor> fused_pack_cuda(torch::Tensor, torch::Tensor);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
struct Input {
    const unsigned short *base;
    int64_t batch, token, head;
};
struct Output {
    uint2 *packed;
    float *balance;
    unsigned *codes;
    unsigned short *scales;
};

__device__ __forceinline__ unsigned bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float real32(unsigned x) {
    return __uint_as_float(x << 16);
}

__global__ void pack_both(Input q, Input k, Output a, Output b) {
    constexpr unsigned mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    bool query = tile < 4096;
    Input x = query ? q : k;
    Output y = query ? a : b;
    int seq = blockIdx.y;
    int index = query ? tile : tile - 4096;
    // Q row 4*t+g concatenates Q[t,4*h+g] across h=0..7.
    // K row t concatenates K[t,h] in that same order.
    int token = query ? (index >> 5) : (index >> 3);
    int head = query ? ((index & 7) * 4 + ((index >> 3) & 3)) : (index & 7);
    int dst = seq * (query ? 4096 : 1024) + index;
    const auto *start = x.base + seq*x.batch + token*x.token + head*x.head;
    uint2 in = reinterpret_cast<const uint2 *>(start)[lane];
    float v[4] = {real32(in.x), real32(in.x >> 16), real32(in.y), real32(in.y >> 16)};

    // Keep square and sum separate. Match the contiguous FP32 mean's
    // reduction order for 128 elements: four adjacent values per lane,
    // followed by the decreasing-offset warp tree.
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sum = __fadd_rn(sum, __fmul_rn(v[j], v[j]));
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, d));
    }
    CUDA_KERNEL_ASSERT(!isnan(sum));
    float mean = fmaxf(sum * 0x1p-7f, 0x1p-60f);
    int e = __float2int_rn(0.5f * log2f(fminf(mean, 0x1p60f)));
    if (lane == 0) y.balance[dst] = __uint_as_float((127 + e) << 23);
    float inv = __uint_as_float((127 - e) << 23);
    unsigned bits[4];
    float peak = 0x1p-100f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        bits[j] = bf16(__fmul_rn(v[j], inv));
        v[j] = real32(bits[j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    y.packed[dst*32 + lane] = make_uint2(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16));

    // One shared BF16 maximum-derived scale per pair of adjacent lanes.
    // Pearl's code rounding uses reciprocal-then-multiply, not x / scale.
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1));
    CUDA_KERNEL_ASSERT(isfinite(peak));
    unsigned scale = bf16(__fdiv_rn(peak, 127.0f));
    if (!(lane & 1)) y.scales[dst*16 + (lane >> 1)] = scale;
    float r = __frcp_rn(real32(scale));
    unsigned packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int code = __float2int_rn(__fmul_rn(v[j], r));
        packed |= (unsigned(max(-127, min(127, code))) & 255u) << (8*j);
    }
    y.codes[dst*32 + lane] = packed;
}

Input source(torch::Tensor x) {
    return {reinterpret_cast<const unsigned short *>(x.data_ptr()), x.stride(0), x.stride(1), x.stride(2)};
}
Output target(torch::Tensor x, torch::Tensor balance, torch::Tensor codes, torch::Tensor scales) {
    return {reinterpret_cast<uint2 *>(x.data_ptr()), balance.data_ptr<float>(),
            reinterpret_cast<unsigned *>(codes.data_ptr()),
            reinterpret_cast<unsigned short *>(scales.data_ptr())};
}
}

std::vector<torch::Tensor> fused_pack_cuda(torch::Tensor q, torch::Tensor k) {
    TORCH_CHECK(q.is_cuda() && q.device() == k.device());
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && q.size(0) > 0 && q.size(0) <= 64);
    TORCH_CHECK(k.size(0) == q.size(0) && q.size(2) == 32 && k.size(2) == 8);
    for (const auto& x : {q, k}) {
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.size(1) == 128 && x.size(3) == 128);
        TORCH_CHECK(x.stride(3) == 1 && !(reinterpret_cast<uintptr_t>(x.data_ptr()) & 7));
        for (int d = 0; d < 3; ++d) TORCH_CHECK(x.stride(d) % 4 == 0);
    }
    c10::cuda::CUDAGuard guard(q.device());
    auto opts = q.options();
    int n = int(q.size(0));
    auto a = torch::empty({n,512,1024}, opts);
    auto b = torch::empty({n,128,1024}, opts);
    auto sa = torch::empty({n,512,8}, opts.dtype(at::kFloat));
    auto sb = torch::empty({n,128,8}, opts.dtype(at::kFloat));
    auto ac = torch::empty({n,512,1024}, opts.dtype(at::kChar));
    auto bc = torch::empty({n,128,1024}, opts.dtype(at::kChar));
    auto asc = torch::empty({n,512,128}, opts);
    auto bs = torch::empty({n,128,128}, opts);
    constexpr int threads = 128;
    dim3 grid(128*40/(threads/32), n);
    pack_both<<<grid, threads, 0, at::cuda::getCurrentCUDAStream(q.get_device())>>>(
        source(q), source(k), target(a,sa,ac,asc), target(b,sb,bc,bs));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {a,b,sa.transpose(1,2),sb.transpose(1,2),ac,asc,bc,bs};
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
        name=f"packed_attention_pack_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["fused_pack_cuda"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90", "--ftz=false"],
        with_cuda=True,
        verbose=False,
    )


def prepare(q, k):
    """Pack BF16 Q and pre-centered BF16 K. Return a,b,sa,sb,ac,asc,bc,bs."""
    if q.ndim != 4 or q.shape[1:] != (128, 32, 128) or not 1 <= q.shape[0] <= 64:
        raise ValueError("expected 128-token prefill Q with 32 heads and batch in 1..64")
    if k.shape != (q.shape[0], 128, 8, 128) or q.device != k.device:
        raise ValueError("expected pre-centered K with 8 heads and the same tokens and device")
    for x in (q, k):
        if x.dtype != torch.bfloat16 or x.stride(-1) != 1 or (x.data_ptr() % 8):
            raise ValueError("expected aligned BF16 channel vectors")
        if any(s % 4 for s in x.stride()[:3]):
            raise ValueError("head bases must be aligned to at least 8 bytes")
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError("Hopper required for fused pack")
    return tuple(_extension().fused_pack_cuda(q, k))
