"""Failed arithmetic control. Do not use this module for proofs.

``launch(a, b, key)`` accepts contiguous E4M3FN or uint8 bit-pattern tensors:
``a[m,1024], b[n,1024], key[32]`` or their batched forms
``a[B,m,1024], b[B,n,1024], key[B,32]``. The key is the already-derived
Pearl jackpot/pow key, NOT noise_seed_A. Outputs are windows[8,m,n],
total[m,n], hashes[m//4,n//64,32], with a leading B for batched inputs.

One CTA computes 16 physical rows by 64 columns using eight warps. Missing
rows in the final CTA load zero; they receive neither outputs nor tickets.
M must be a positive multiple of 4 and N a positive multiple of 64.

The mma.sync.m16n8k32 result on H100 differed from Pearl's required
WGMMA rounding. The compatible implementation is in wgmma.py.
Inputs must contain finite FP8 values. No noising, peeling, policy admission,
target comparison, RPC, proof creation, or work credit is performed here.
Compilation is excluded from kernel timing; call once before benchmarking.
"""

import hashlib
from functools import lru_cache

_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> packed_launch(torch::Tensor a, torch::Tensor b,
                                       torch::Tensor key);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

// Single-block BLAKE3, counter=0, length=64, keyed root flags=1|2|8|16.
__device__ __forceinline__ uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}
__device__ __forceinline__ uint32_t rotl32(uint32_t x, unsigned n) {
    return (x << n) | (x >> (32 - n));
}
__device__ __forceinline__ void bg(uint32_t* s, int a, int b, int c, int d,
                                  uint32_t x, uint32_t y) {
    s[a] = s[a] + s[b] + x; s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + y; s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 7);
}
__device__ __forceinline__ uint32_t load32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 |
           uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
__device__ __forceinline__ void blake3_64(const uint32_t* msg,
                                        const uint8_t* key, uint8_t* out) {
    uint32_t s[16], words[16], next[16];
    const int permutation[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
    #pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = load32(key + 4*j);
    s[8]=0x6A09E667u; s[9]=0xBB67AE85u;
    s[10]=0x3C6EF372u; s[11]=0xA54FF53Au;
    s[12]=0; s[13]=0; s[14]=64; s[15]=27;
    #pragma unroll
    for (int j = 0; j < 16; ++j) words[j] = msg[j];
    #pragma unroll
    for (int round = 0; round < 7; ++round) {
        bg(s,0,4,8,12,words[0],words[1]);
        bg(s,1,5,9,13,words[2],words[3]);
        bg(s,2,6,10,14,words[4],words[5]);
        bg(s,3,7,11,15,words[6],words[7]);
        bg(s,0,5,10,15,words[8],words[9]);
        bg(s,1,6,11,12,words[10],words[11]);
        bg(s,2,7,8,13,words[12],words[13]);
        bg(s,3,4,9,14,words[14],words[15]);
        #pragma unroll
        for (int j = 0; j < 16; ++j) next[j] = words[permutation[j]];
        #pragma unroll
        for (int j = 0; j < 16; ++j) words[j] = next[j];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t x = s[j] ^ s[j+8];
        #pragma unroll
        for (int byte = 0; byte < 4; ++byte) out[4*j+byte] = uint8_t(x >> (8*byte));
    }
}

__device__ __forceinline__ void fp8_mma(float* d, const uint32_t* a,
                                      const uint32_t* b) {
    // PTX m16n8k32 FP8 fragment layout. All 32 warp lanes participate.
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void packed_kernel(const uint8_t* a, const uint8_t* b,
                              const uint8_t* keys, float* windows,
                              float* totals, uint8_t* hashes, int m, int n) {
    __shared__ float tile_total[16 * 64];
    __shared__ uint32_t tile_messages[4 * 16];
    const int batch = blockIdx.z;
    const int row0 = int(blockIdx.y) * 16;
    const int col0 = int(blockIdx.x) * 64;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, thread = lane % 4;
    a += int64_t(batch) * m * 1024;
    b += int64_t(batch) * n * 1024;
    float total[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int head = 0; head < 8; ++head) {
        float local[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
            const int k0 = head * 128 + atom * 32;
            uint32_t ar[4], br[2];
            #pragma unroll
            for (int reg = 0; reg < 4; ++reg) {
                const int row = row0 + group + (reg % 2) * 8;
                const int k = k0 + thread * 4 + (reg / 2) * 16;
                ar[reg] = row < m ? load32(a + int64_t(row) * 1024 + k) : 0u;
            }
            #pragma unroll
            for (int reg = 0; reg < 2; ++reg) {
                const int col = col0 + warp * 8 + group;
                const int k = k0 + thread * 4 + reg * 16;
                br[reg] = load32(b + int64_t(col) * 1024 + k);
            }
            fp8_mma(local, ar, br);
        }
        #pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int row = row0 + group + (item / 2) * 8;
            const int col = col0 + warp * 8 + thread * 2 + item % 2;
            // The replay canonicalizes zero; preserve all other FP32 bits.
            if (local[item] == 0.f) local[item] = 0.f;
            total[item] = __fadd_rn(total[item], local[item]);
            if (total[item] == 0.f) total[item] = 0.f;
            if (row < m)
                windows[((int64_t(batch)*8 + head)*m + row)*n + col] = local[item];
        }
    }
    #pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int row = group + (item / 2) * 8;
        const int col = warp * 8 + thread * 2 + item % 2;
        tile_total[row*64 + col] = total[item];
        if (row0 + row < m)
            totals[(int64_t(batch)*m + row0 + row)*n + col0 + col] = total[item];
    }
    __syncthreads();
    // Sixteen lanes independently fold the sixteen chunks of each 4x64 tile.
    if (threadIdx.x < 64) {
        const int tile = threadIdx.x / 16;
        const int word = threadIdx.x % 16;
        uint32_t state = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            state = rotl32(state * 0x9E3779B1u +
                           __float_as_uint(tile_total[tile*256 + word*16 + j]), 13);
        tile_messages[tile*16 + word] = state;
    }
    __syncthreads();
    // Four keyed hashes per CTA; incomplete physical tail tiles receive no hash.
    if (threadIdx.x < 4 && row0 + int(threadIdx.x)*4 < m) {
        const int tile = threadIdx.x;
        const int64_t offset = ((int64_t(batch)*(m/4) + row0/4 + tile)*(n/64) + blockIdx.x)*32;
        blake3_64(tile_messages + tile*16, keys + int64_t(batch)*32, hashes + offset);
    }
}

std::vector<torch::Tensor> packed_launch(torch::Tensor a, torch::Tensor b,
                                       torch::Tensor key) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && key.is_cuda(), "all inputs must be CUDA");
    TORCH_CHECK(a.device() == b.device() && a.device() == key.device(), "devices differ");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && key.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a.scalar_type() == at::kByte && b.scalar_type() == at::kByte && key.scalar_type() == at::kByte,
                "extension inputs must be uint8 views");
    TORCH_CHECK(a.dim()==3 && b.dim()==3 && key.dim()==2, "extension expects batched tensors");
    const int64_t batch=a.size(0), m=a.size(1), n=b.size(1);
    TORCH_CHECK(batch > 0 && batch <= 65535 && b.size(0)==batch && key.size(0)==batch, "invalid batch");
    TORCH_CHECK(a.size(2)==1024 && b.size(2)==1024 && key.size(1)==32, "K must be 1024 and key width 32");
    TORCH_CHECK(m > 0 && m%4==0 && (m+15)/16<=65535, "M must be a positive multiple of 4, <=1048560");
    TORCH_CHECK(n > 0 && n%64==0 && n<=INT_MAX, "N must be a positive multiple of 64, <=INT_MAX");
    const c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(a.get_device())->major == 9, "Hopper SM90 required");
    auto windows=torch::empty({batch,8,m,n}, a.options().dtype(at::kFloat));
    auto totals=torch::empty({batch,m,n}, a.options().dtype(at::kFloat));
    auto hashes=torch::empty({batch,m/4,n/64,32}, a.options());
    dim3 grid(unsigned(n/64), unsigned((m+15)/16), unsigned(batch));
    packed_kernel<<<grid,256,0,at::cuda::getCurrentCUDAStream(a.get_device())>>>(
        a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), key.data_ptr<uint8_t>(),
        windows.data_ptr<float>(), totals.data_ptr<float>(), hashes.data_ptr<uint8_t>(), int(m), int(n));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {windows, totals, hashes};
}
"""


@lru_cache(maxsize=1)
def _extension():
    import os
    import sys

    from torch.utils.cpp_extension import load_inline

    # A direct venv/bin/python launch does not activate its companion ninja.
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    digest = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    return load_inline(
        name=f"packed_attention_sm90_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["packed_launch"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90,code=sm_90",
            "--fmad=false",
            "--ftz=false",
            "-lineinfo",
        ],
        with_cuda=True,
        verbose=False,
    )


def launch(a, b, key):
    """Return raw head windows, ordered total, and keyed 4x64 lottery hashes.

    Enqueues a single CUDA kernel on PyTorch's current stream; no synchronize.
    Batch size is at most 65,535; M at most 1,048,560; N fits a signed 32-bit index.
    CUDA toolkit, NVCC, a host C++ compiler, and Ninja are needed on first use.
    No upstream Pearl Python packages are needed.
    """
    import torch

    for name, tensor in (("a", a), ("b", b), ("key", key)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous CUDA tensor")
    if a.device != b.device or a.device != key.device:
        raise ValueError("inputs must be on the same CUDA device")
    if a.dtype not in (torch.float8_e4m3fn, torch.uint8) or b.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError("a and b must be E4M3FN tensors or uint8 bit-pattern views")
    if key.dtype != torch.uint8:
        raise TypeError("key must be uint8")
    unbatched = a.ndim == 2
    if unbatched:
        if b.ndim != 2 or tuple(key.shape) != (32,):
            raise ValueError("unbatched inputs require a[m,1024], b[n,1024], key[32]")
        a, b, key = a.unsqueeze(0), b.unsqueeze(0), key.unsqueeze(0)
    elif a.ndim != 3 or b.ndim != 3 or key.ndim != 2:
        raise ValueError("batched inputs require a[B,m,1024], b[B,n,1024], key[B,32]")
    batch, m, k = a.shape
    if b.shape[0] != batch or tuple(key.shape) != (batch, 32) or k != 1024 or b.shape[2] != 1024:
        raise ValueError("batch dimensions must match, K must be 1024, and each key 32 bytes")
    n = b.shape[1]
    if not 0 < batch <= 65535 or not 0 < m <= 1048560 or m % 4 or not 0 < n <= 2147483647 or n % 64:
        raise ValueError("invalid launch shape: B in 1..65535, positive M%4=0, positive N%64=0 within index limits")
    if torch.cuda.get_device_capability(a.device)[0] != 9:
        raise ValueError("Hopper SM90 is required")
    outputs = _extension().packed_launch(a.view(torch.uint8), b.view(torch.uint8), key)
    return tuple(t[0] for t in outputs) if unbatched else tuple(outputs)
