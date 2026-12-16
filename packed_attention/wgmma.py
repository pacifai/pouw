"""Standalone SM90a WGMMA packed-head diagnostic. Same launch API as sm90.py.

A[m,1024], B[n,1024], key[32], or batched inputs with a leading B.
Outputs: windows[8,m,n], total[m,n], hashes[m//4,n//64,32], plus batch.
Inputs are contiguous CUDA finite E4M3FN or uint8 codes; key is uint8.
Each warpgroup computes 64 columns. Decode uses 8 physical rows, prefill uses 64.
M is any positive multiple of 4; tail rows load zero and receive no credit.
Four K32 WGMMA atoms form each raw 128 window, followed by one FP32 RN add.
No target comparison, no policy admission, no proof/RPC or work credit.
Shared-memory descriptors use the PTX no-swizzle K-major canonical layout.
GPU bit-equivalence and launch validation remain mandatory before measurement.
"""

import hashlib
from functools import lru_cache

_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> packed_launch(torch::Tensor a, torch::Tensor b,
                                       torch::Tensor key, bool causal_only);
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


// K-major, no-swizzle canonical layout:
// ((8,8),(16,8)):((16,1024),(1,128)); all strides are bytes.
__device__ __forceinline__ int smem_index(int row, int k) {
    return (row/8)*1024 + (k/16)*128 + (row%8)*16 + k%16;
}
__device__ __forceinline__ uint64_t descriptor(const uint8_t* ptr) {
    uint64_t start = uint64_t(__cvta_generic_to_shared(ptr));
    return ((start >> 4) & 0x3fffull) | (uint64_t(128/16) << 16) |
           (uint64_t(1024/16) << 32);
}
__device__ __forceinline__ void wgmma(float* d, uint64_t a, uint64_t b, int accumulate) {
    asm volatile(
        "{ .reg .pred use_d; setp.ne.b32 use_d, %34, 0; "
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, use_d, 1, 1; }\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(a), "l"(b), "r"(accumulate));
}
__device__ __forceinline__ void stage16(uint8_t *dest, const uint8_t *src,
                                       int offset, int row, int k, bool valid) {
    uint4 data = make_uint4(0,0,0,0);
    if(valid) data = *reinterpret_cast<const uint4*>(src + int64_t(row)*1024 + offset + k);
    *reinterpret_cast<uint4*>(dest + smem_index(row,k)) = data;
}

// Compute K Q^T for a single query token. Only the orientation inside
// WGMMA changes. All proof inputs and hash words stay in Q K^T order.
__global__ void decode_kernel(const uint8_t* a, const uint8_t* b,
                              const uint8_t* keys, float* windows,
                              float* totals, uint8_t* hashes, int n) {
    __shared__ __align__(128) uint8_t sk[64*128], sq[8*128];
    __shared__ float tile[4*64];
    __shared__ uint32_t message[16];
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    int batch=blockIdx.z, col0=blockIdx.x*64;
    a += int64_t(batch)*4*1024;
    b += (int64_t(batch)*n+col0)*1024;
    float total[4] = {};
    #pragma unroll
    for(int h=0;h<8;++h) {
        #pragma unroll
        for(int j=tid;j<64*8;j+=128) stage16(sk,b,h*128,j/8,(j%8)*16,true);
        if(tid<64) stage16(sq,a,h*128,tid/8,(tid%8)*16,tid<32);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        float z[4] = {};
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int atom=0;atom<4;++atom) {
            uint64_t dk=descriptor(sk+atom*256), dq=descriptor(sq+atom*256);
            asm volatile(
                "{ .reg .pred p; setp.ne.b32 p, %6, 0; "
                "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3}, %4, %5, p, 1, 1; }\n"
                : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                : "l"(dk),"l"(dq),"r"(atom));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        #pragma unroll
        for(int i=0;i<4;++i) {
            int row=2*(lane%4)+i%2, col=warp*16+lane/4+8*(i/2);
            if(z[i]==0.f) z[i]=0.f;
            total[i]=__fadd_rn(total[i],z[i]);
            if(total[i]==0.f) total[i]=0.f;
            if(row<4) windows[((int64_t(batch)*8+h)*4+row)*n+col0+col]=z[i];
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
        int row=2*(lane%4)+i%2, col=warp*16+lane/4+8*(i/2);
        if(row<4) {
            tile[row*64+col]=total[i];
            totals[(int64_t(batch)*4+row)*n+col0+col]=total[i];
        }
    }
    __syncthreads();
    if(tid<16) {
        uint32_t state=0;
        #pragma unroll
        for(int j=0;j<16;++j)
            state=rotl32(state*0x9E3779B1u+__float_as_uint(tile[tid*16+j]),13);
        message[tid]=state;
    }
    __syncthreads();
    if(tid==0) blake3_64(message,keys+int64_t(batch)*32,hashes+(int64_t(batch)*(n/64)+blockIdx.x)*32);
}

template<bool causal_only>
__global__ void packed_kernel(const uint8_t* a, const uint8_t* b,
                              const uint8_t* keys, float* windows,
                              float* totals, uint8_t* hashes, int m, int n) {
    __shared__ __align__(128) uint8_t sa[64*128];
    __shared__ __align__(128) uint8_t sb[64*128];
    __shared__ float tile_total[64*64];
    __shared__ uint32_t tile_messages[16*16];
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int batch=blockIdx.z, row0=int(blockIdx.y)*64, col0=int(blockIdx.x)*64;
    // Four packed rows share one token. Only queries 0..63 against keys 64..127
    // have no causal output at all in their 64x64 block. Clear their slots on
    // every replay without reading operands, issuing WGMMA or hashing.
    if (causal_only && col0 == 64 && row0 < 256) {
        const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
        const int col = col0 + (tid % 16)*4;
        #pragma unroll 1
        for (int h=0; h<8; ++h) {
            #pragma unroll
            for (int r=tid/16; r<64; r+=8)
                *reinterpret_cast<float4*>(windows + ((int64_t(batch)*8+h)*512+row0+r)*128 + col) = zero;
        }
        #pragma unroll
        for (int r=tid/16; r<64; r+=8)
            *reinterpret_cast<float4*>(totals + (int64_t(batch)*512+row0+r)*128 + col) = zero;
        if (tid<32) {
            int offset = ((batch*128+row0/4+tid/2)*2+1)*32 + (tid%2)*16;
            *reinterpret_cast<uint4*>(hashes + offset) = make_uint4(0,0,0,0);
        }
        return;
    }
    a += int64_t(batch)*m*1024;
    b += int64_t(batch)*n*1024;
    float total[32];
    #pragma unroll
    for(int i=0;i<32;++i) total[i]=0.f;
    #pragma unroll
    for(int head=0;head<8;++head) {
        // Every operand byte is written once; missing M rows are physical zeros.
        #pragma unroll
        for(int j=tid;j<64*8;j+=128) {
            int row=j/8, k=(j%8)*16;
            stage16(sa,a+int64_t(row0)*1024,head*128,row,k,row0+row<m);
            stage16(sb,b+int64_t(col0)*1024,head*128,row,k,true);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        float local[32];
        #pragma unroll
        for(int i=0;i<32;++i) local[i]=0.f;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int atom=0;atom<4;++atom) {
            uint64_t da=descriptor(sa+atom*256);
            uint64_t db=descriptor(sb+atom*256);
            wgmma(local,da,db,atom!=0);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        #pragma unroll
        for(int i=0;i<32;++i) {
            // WGMMA accumulator (c,h,nb) layout, c fastest, from PTX/CUTLASS.
            int row=warp*16+lane/4+8*((i/2)%2);
            int col=8*(i/4)+2*(lane%4)+(i%2);
            if(local[i]==0.f) local[i]=0.f;
            total[i]=__fadd_rn(total[i],local[i]);
            if(total[i]==0.f) total[i]=0.f;
            if(row0+row<m)
                windows[((int64_t(batch)*8+head)*m+row0+row)*n+col0+col]=local[i];
        }
        // All WGMMA readers are drained before any thread overwrites shared inputs.
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<32;++i) {
        int row=warp*16+lane/4+8*((i/2)%2);
        int col=8*(i/4)+2*(lane%4)+(i%2);
        tile_total[row*64+col]=total[i];
        if(row0+row<m) totals[(int64_t(batch)*m+row0+row)*n+col0+col]=total[i];
    }
    __syncthreads();
    // Two rounds of 128 lanes cover 16 independent chunks for each of 16 tiles.
    for(int index=tid;index<256;index+=128) {
        int tile=index/16,word=index%16;
        uint32_t state=0;
        #pragma unroll
        for(int j=0;j<16;++j)
            state=rotl32(state*0x9E3779B1u+__float_as_uint(tile_total[tile*256+word*16+j]),13);
        tile_messages[index]=state;
    }
    __syncthreads();
    if(tid<16 && row0+tid*4<m) {
        int64_t offset=((int64_t(batch)*(m/4)+row0/4+tid)*(n/64)+blockIdx.x)*32;
        blake3_64(tile_messages+tid*16,keys+int64_t(batch)*32,hashes+offset);
    }
}
std::vector<torch::Tensor> packed_launch(torch::Tensor a, torch::Tensor b,
                                       torch::Tensor key, bool causal_only) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && key.is_cuda(), "all inputs must be CUDA");
    TORCH_CHECK(a.device() == b.device() && a.device() == key.device(), "devices differ");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && key.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a.scalar_type() == at::kByte && b.scalar_type() == at::kByte && key.scalar_type() == at::kByte,
                "extension inputs must be uint8 views");
    TORCH_CHECK(a.dim()==3 && b.dim()==3 && key.dim()==2, "extension expects batched tensors");
    const int64_t batch=a.size(0), m=a.size(1), n=b.size(1);
    TORCH_CHECK(!causal_only || (m==512 && n==128), "causal prefill requires M=512, N=128");
    TORCH_CHECK(batch > 0 && batch <= 65535 && b.size(0)==batch && key.size(0)==batch, "invalid batch");
    TORCH_CHECK(a.size(2)==1024 && b.size(2)==1024 && key.size(1)==32, "K must be 1024 and key width 32");
    TORCH_CHECK(m > 0 && m%4==0 && (m+63)/64<=65535, "M must be a positive multiple of 4, <=1048560");
    TORCH_CHECK(n > 0 && n%64==0 && n<=INT_MAX, "N must be a positive multiple of 64, <=INT_MAX");
    const c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(a.get_device())->major == 9, "Hopper SM90 required");
    auto windows=torch::empty({batch,8,m,n}, a.options().dtype(at::kFloat));
    auto totals=torch::empty({batch,m,n}, a.options().dtype(at::kFloat));
    auto hashes=torch::empty({batch,m/4,n/64,32}, a.options());
    dim3 grid(unsigned(n/64), unsigned((m+63)/64), unsigned(batch));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0, "unaligned operand");
    if (m==4) {
        decode_kernel<<<grid,128,0,at::cuda::getCurrentCUDAStream(a.get_device())>>>(
            a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), key.data_ptr<uint8_t>(),
            windows.data_ptr<float>(), totals.data_ptr<float>(), hashes.data_ptr<uint8_t>(), int(n));
    } else if (causal_only) {
      packed_kernel<true><<<grid,128,0,at::cuda::getCurrentCUDAStream(a.get_device())>>>(
        a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), key.data_ptr<uint8_t>(),
        windows.data_ptr<float>(), totals.data_ptr<float>(), hashes.data_ptr<uint8_t>(), int(m), int(n));
    } else {
      packed_kernel<false><<<grid,128,0,at::cuda::getCurrentCUDAStream(a.get_device())>>>(
        a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), key.data_ptr<uint8_t>(),
        windows.data_ptr<float>(), totals.data_ptr<float>(), hashes.data_ptr<uint8_t>(), int(m), int(n));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {windows, totals, hashes};
}
"""  # noqa: E501


@lru_cache(maxsize=1)
def _extension():
    import os
    import sys

    from torch.utils.cpp_extension import load_inline

    # A direct venv/bin/python launch does not activate its companion ninja.
    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    digest = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    return load_inline(
        name=f"packed_attention_wgmma_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["packed_launch"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--fmad=false",
            "--ftz=false",
            "-lineinfo",
        ],
        with_cuda=True,
        verbose=False,
    )


def launch(a, b, key, *, causal_only=False):
    """Return raw head windows, ordered total, and keyed 4x64 lottery hashes.

    Enqueues a single CUDA kernel on PyTorch's current stream; no synchronize.
    Batch size is at most 65,535; M at most 1,048,560; N fits a signed 32-bit index.
    CUDA toolkit, NVCC, a host C++ compiler, and Ninja are needed on first use.
    No upstream Pearl Python packages are needed.

    causal_only requires aligned 128-token prefill and four consecutive query
    rows per token. It omits 64 of 256 proof tiles. Their zero output slots
    are placeholders and must never be submitted or counted as proofs.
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
    if not isinstance(causal_only, bool) or (causal_only and (m, n) != (512, 128)):
        raise ValueError("causal_only must be bool and requires aligned 128-token prefill when enabled")
    if not 0 < batch <= 65535 or not 0 < m <= 1048560 or m % 4 or not 0 < n <= 2147483647 or n % 64:
        raise ValueError("invalid launch shape: B in 1..65535, positive M%4=0, positive N%64=0 within index limits")
    if torch.cuda.get_device_capability(a.device)[0] != 9:
        raise ValueError("Hopper SM90 is required")
    outputs = _extension().packed_launch(a.view(torch.uint8), b.view(torch.uint8), key, causal_only)
    return tuple(t[0] for t in outputs) if unbatched else tuple(outputs)


def check_causal(ref_total, ref_hashes, total, hashes):
    """Check all 192 retained tiles and every byte of the 64 omitted slots."""
    import torch

    batch = ref_total.shape[:-2]
    if len(batch) > 1 or (batch and not batch[0]):
        raise ValueError("unexpected batch shape")
    for name, ref, actual, shape, dtype in (
        ("totals", ref_total, total, (*batch, 512, 128), torch.float32),
        ("hashes", ref_hashes, hashes, (*batch, 128, 2, 32), torch.uint8),
    ):
        if ref.device != actual.device or any(t.shape != shape or t.dtype != dtype for t in (ref, actual)):
            raise ValueError(f"unexpected {name} layout")
        expected = ref.contiguous().clone()
        if name == "totals":
            expected[..., :256, 64:] = 0
        else:
            expected[..., :64, 1, :] = 0
        if not torch.equal(expected.view(torch.uint8), actual.contiguous().view(torch.uint8)):
            raise RuntimeError(f"causal {name} differ from masked reference")
