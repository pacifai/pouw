"""On-device Pearl v4 B-side transcript derivation.

``derive_b(key_b_dev, root_codes, root_scales, p_b_dev, seed_b_dev,
noise_key_b_dev)`` writes both outputs in place on PyTorch's current CUDA
stream. Roots and outputs are contiguous uint8 [32] or [B,32]; key_b_dev[32]
and p_b_dev[P] are shared across the batch. P may be 0..960, so each hash
message fits one BLAKE3 chunk. The current protocol encodes P=19.

Call ``warmup()`` before CUDA graph capture. After compilation the operation
allocates no device tensors, copies no data to the host and does not wait for
the kernel. It hashes the supplied pB bytes verbatim; the caller validates
their protocol meaning. Output storage must not overlap any other argument.
"""

import hashlib
from functools import lru_cache

MAX_P_B_BYTES = 960

_CPP = r"""
#include <torch/extension.h>
void derive_b_cuda(torch::Tensor key, torch::Tensor codes, torch::Tensor scales,
                   torch::Tensor params, torch::Tensor seed, torch::Tensor noise);
"""

# Kept separately so the exact device arithmetic can be compiled as ordinary
# C++ for offline parity tests. Only the launch wrapper depends on CUDA/Torch.
_DEVICE = r"""
__device__ __forceinline__ uint32_t seed_load32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 |
           uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
__device__ __forceinline__ uint32_t seed_rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32-n));
}
__device__ __forceinline__ void seed_g(uint32_t* s, int a, int b, int c, int d,
                                     uint32_t x, uint32_t y) {
    s[a] += s[b] + x; s[d] = seed_rotr(s[d] ^ s[a], 16);
    s[c] += s[d];     s[b] = seed_rotr(s[b] ^ s[c], 12);
    s[a] += s[b] + y; s[d] = seed_rotr(s[d] ^ s[a], 8);
    s[c] += s[d];     s[b] = seed_rotr(s[b] ^ s[c], 7);
}
__device__ __forceinline__ void seed_compress(const uint32_t* cv,
    const uint32_t* block, uint32_t length, uint32_t flags, uint32_t* out) {
    uint32_t s[16], words[16], next[16];
    const int permutation[16] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
    for(int i=0; i<8; ++i) s[i]=cv[i];
    for(int i=0; i<16; ++i) words[i]=block[i];
    s[8]=0x6A09E667u; s[9]=0xBB67AE85u;
    s[10]=0x3C6EF372u; s[11]=0xA54FF53Au;
    s[12]=0; s[13]=0; s[14]=length; s[15]=flags;
    for(int round=0; round<7; ++round) {
        seed_g(s,0,4,8,12,words[0],words[1]);
        seed_g(s,1,5,9,13,words[2],words[3]);
        seed_g(s,2,6,10,14,words[4],words[5]);
        seed_g(s,3,7,11,15,words[6],words[7]);
        seed_g(s,0,5,10,15,words[8],words[9]);
        seed_g(s,1,6,11,12,words[10],words[11]);
        seed_g(s,2,7,8,13,words[12],words[13]);
        seed_g(s,3,4,9,14,words[14],words[15]);
        for(int i=0; i<16; ++i) next[i]=words[permutation[i]];
        for(int i=0; i<16; ++i) words[i]=next[i];
    }
    for(int i=0; i<8; ++i) out[i]=s[i]^s[i+8];
}

// BLAKE3's first 32 output bytes, for one chunk (0..1024 bytes).
// Nonfinal blocks retain only CHUNK_START/KEYED_HASH. CHUNK_END|ROOT are
// applied exclusively to the last block, including a full 64-byte last block.
__device__ __forceinline__ void seed_hash_chunk(const uint8_t* data, int size,
                                               const uint8_t* key, uint8_t* out) {
    const uint32_t iv[8] = {0x6A09E667u,0xBB67AE85u,0x3C6EF372u,0xA54FF53Au,
                            0x510E527Fu,0x9B05688Cu,0x1F83D9ABu,0x5BE0CD19u};
    uint32_t cv[8], result[8];
    for(int i=0; i<8; ++i) cv[i]=key ? seed_load32(key+4*i) : iv[i];
    const int blocks=size ? (size+63)/64 : 1;
    for(int b=0; b<blocks; ++b) {
        uint32_t words[16]={};
        const int offset=b*64;
        const int length=(size-offset<64) ? size-offset : 64;
        for(int i=0; i<length; ++i)
            words[i/4] |= uint32_t(data[offset+i]) << (8*(i%4));
        uint32_t flags=(key ? 16u : 0u) | (b==0 ? 1u : 0u);
        if(b==blocks-1) flags |= 2u|8u;
        seed_compress(cv,words,uint32_t(length),flags,result);
        for(int i=0; i<8; ++i) cv[i]=result[i];
    }
    for(int i=0; i<32; ++i) out[i]=uint8_t(cv[i/4] >> (8*(i%4)));
}

__device__ __forceinline__ void seed_derive_one(const uint8_t* key,
    const uint8_t* codes, const uint8_t* scales, const uint8_t* params,
    int params_size, uint8_t* seed, uint8_t* noise) {
    const uint8_t seed_label[]="pearl/v4/FP8/seed-B";
    const uint8_t noise_label[]="pearl/v4/FP8/noise-line";
    uint8_t roots[64], operand[32], label_key[32], message[1024], local_seed[32];
    for(int i=0; i<32; ++i) { roots[i]=codes[i]; roots[i+32]=scales[i]; }
    seed_hash_chunk(roots,64,key,operand);
    seed_hash_chunk(seed_label,sizeof(seed_label)-1,nullptr,label_key);
    for(int i=0; i<32; ++i) { message[i]=operand[i]; message[i+32]=key[i]; }
    for(int i=0; i<params_size; ++i) message[64+i]=params[i];
    seed_hash_chunk(message,64+params_size,label_key,local_seed);
    seed_hash_chunk(noise_label,sizeof(noise_label)-1,local_seed,noise);
    for(int i=0; i<32; ++i) seed[i]=local_seed[i];
}
"""

_CUDA = (
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
"""
    + _DEVICE
    + r"""

__global__ void derive_b_kernel(const uint8_t* key, const uint8_t* codes,
    const uint8_t* scales, const uint8_t* params, int params_size,
    uint8_t* seed, uint8_t* noise, int64_t batch) {
    const int64_t row=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(row<batch)
        seed_derive_one(key,codes+row*32,scales+row*32,params,params_size,
                        seed+row*32,noise+row*32);
}

static bool seed_overlaps(const torch::Tensor& a, const torch::Tensor& b) {
    if(a.numel()==0 || b.numel()==0) return false;
    const uintptr_t ap=reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t bp=reinterpret_cast<uintptr_t>(b.data_ptr());
    return ap<bp+uintptr_t(b.numel()) && bp<ap+uintptr_t(a.numel());
}

void derive_b_cuda(torch::Tensor key, torch::Tensor codes, torch::Tensor scales,
                   torch::Tensor params, torch::Tensor seed, torch::Tensor noise) {
    for(const auto& t : {key,codes,scales,params,seed,noise}) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type()==at::kByte && t.is_contiguous(),
                    "all arguments must be contiguous CUDA uint8 tensors");
        TORCH_CHECK(t.device()==codes.device(), "all devices must match");
    }
    TORCH_CHECK(key.dim()==1 && key.numel()==32, "key must have shape [32]");
    TORCH_CHECK(params.dim()==1 && params.numel()<=960, "pB must have shape [P], 0<=P<=960");
    TORCH_CHECK((codes.dim()==1 && codes.size(0)==32) ||
                (codes.dim()==2 && codes.size(1)==32), "roots must have shape [32] or [B,32]");
    TORCH_CHECK(scales.sizes()==codes.sizes() && seed.sizes()==codes.sizes() &&
                noise.sizes()==codes.sizes(), "roots and outputs must have identical shapes");
    const int64_t batch=codes.numel()/32;
    TORCH_CHECK(batch>0 && batch<=INT_MAX, "batch must be in 1..INT_MAX");
    for(const auto& out : {seed,noise})
        for(const auto& input : {key,codes,scales,params})
            TORCH_CHECK(!seed_overlaps(out,input), "output overlaps an input");
    TORCH_CHECK(!seed_overlaps(seed,noise), "outputs overlap");
    const c10::cuda::CUDAGuard guard(codes.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(codes.get_device())->major==9,
                "Hopper SM90 is required");
    derive_b_kernel<<<unsigned((batch+31)/32),32,0,
        at::cuda::getCurrentCUDAStream(codes.get_device())>>>(
        key.data_ptr<uint8_t>(),codes.data_ptr<uint8_t>(),scales.data_ptr<uint8_t>(),
        params.data_ptr<uint8_t>(),int(params.numel()),seed.data_ptr<uint8_t>(),
        noise.data_ptr<uint8_t>(),batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
)


@lru_cache(maxsize=1)
def _extension():
    import os
    import sys

    from torch.utils.cpp_extension import load_inline

    os.environ["PATH"] = os.pathsep.join(
        (os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ.get("PATH", ""))
    )
    digest = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    return load_inline(
        name=f"packed_attention_gpu_seed_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["derive_b_cuda"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90"],
        with_cuda=True,
        verbose=False,
    )


def warmup():
    """Compile/load the extension before graph capture; does not launch work."""
    _extension()


def derive_b(key_b_dev, root_codes, root_scales, p_b_dev, seed_b_dev, noise_key_b_dev):
    """Enqueue derivation, modifying the two supplied outputs; return ``None``.

    All tensor checks inspect metadata only. Shared key/parameter tensors can
    be updated in place before graph replay, on the same stream. A graph records
    their addresses, not their values. Caller-owned storage must stay alive.
    """
    import torch

    tensors = (key_b_dev, root_codes, root_scales, p_b_dev, seed_b_dev, noise_key_b_dev)
    names = ("key_b_dev", "root_codes", "root_scales", "p_b_dev", "seed_b_dev", "noise_key_b_dev")
    for name, tensor in zip(names, tensors, strict=True):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != torch.uint8:
            raise TypeError(f"{name} must be uint8")
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous and on CUDA")
    if any(tensor.device != root_codes.device for tensor in tensors):
        raise ValueError("all arguments must be on the same CUDA device")
    if tuple(key_b_dev.shape) != (32,):
        raise ValueError("key_b_dev must have shape [32]")
    if p_b_dev.ndim != 1 or p_b_dev.numel() > MAX_P_B_BYTES:
        raise ValueError("p_b_dev must have shape [P] with P in 0..960")
    if root_codes.ndim not in (1, 2) or root_codes.shape[-1] != 32 or root_codes.numel() == 0:
        raise ValueError("roots must have shape [32] or nonempty [B,32]")
    if any(t.shape != root_codes.shape for t in (root_scales, seed_b_dev, noise_key_b_dev)):
        raise ValueError("roots and outputs must have identical shapes")
    if not _extension.cache_info().currsize and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("call gpu_seed.warmup() before CUDA graph capture")
    _extension().derive_b_cuda(*tensors)
