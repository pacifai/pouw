"""Experimental fused Hopper prefill: authenticated FP8 WGMMA + correction/PV.

Fixed geometry: B batches, 128 query/key tokens, 32 Q / 8 KV heads, d=128.
The proof path preserves the existing m64n64k32 FP8 atoms and ordered FP32
promotion. Raw windows never leave shared memory. BF16 warp MMA handles
correction and PV; attention output needs tolerance validation, while totals
and hashes must pass a bitwise comparison with wgmma.launch before timing.

Inputs: a[B,512,1024], b[B,128,1024], key[B,32], left[B,8,512,64],
right[B,8,128,64], inv_a[B,1|8,512], inv_b[B,1|8,128], v[B,128,8,128].
a/b are contiguous E4M3FN or uint8; key uint8, left/right/v BF16, scales FP32.
left/right are contiguous; v and scales may be strided. Unbatched a/b/key
are accepted for B=1, but all outputs retain the batch dimension.
Returns output BF16[B,32,128,128], total FP32[B,512,128], hashes uint8[B,128,2,32].
Warm one launch before graph capture. No proof admission or RPC is performed.
"""

import hashlib
from functools import lru_cache

from . import wgmma as _original

_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> fused_launch(torch::Tensor a, torch::Tensor b, torch::Tensor key,
    torch::Tensor left, torch::Tensor right, torch::Tensor inv_a, torch::Tensor inv_b, torch::Tensor v);
"""

# Reuse the original FP8 instruction, descriptor, vector staging, and hash
# functions verbatim. No decode kernel or original launch wrapper is included.
_CUDA = (
    _original._CUDA.split("// Compute K Q^T", 1)[0]
    + r"""
#include <cuda_bf16.h>
#include <math_constants.h>

__device__ __forceinline__ uint32_t pair_bf(const uint16_t* p, int64_t x, int64_t y) {
    return uint32_t(p[x]) | (uint32_t(p[y])<<16);
}
__device__ __forceinline__ uint16_t bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float bf_value(uint16_t x) {
    return __bfloat162float(__ushort_as_bfloat16(x));
}
__device__ __forceinline__ void bf_mma(float* d, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void fused_kernel(const uint8_t* a, const uint8_t* b, const uint8_t* keys,
    const uint16_t* left, const uint16_t* right, const float* inv_a, const float* inv_b,
    const uint16_t* value, uint16_t* output, float* totals, uint8_t* hashes,
    int64_t a0, int64_t a1, int64_t a2, int64_t b0, int64_t b1, int64_t b2,
    int64_t v0, int64_t v1, int64_t v2, int64_t v3) {
    extern __shared__ __align__(128) uint8_t storage[];
    uint8_t* sa=storage;
    uint8_t* sb=storage+8192;
    float* scores=reinterpret_cast<float*>(storage+16384);
    uint16_t* probability=reinterpret_cast<uint16_t*>(storage+49152);
    uint32_t* messages=reinterpret_cast<uint32_t*>(storage+65536);
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int batch=blockIdx.z, row0=blockIdx.y*64;
    a+=int64_t(batch)*512*1024;
    b+=int64_t(batch)*128*1024;
    float total[64]={};
    // One CTA owns all 128 key positions, so its softmax needs no global merge.
    for(int head=0;head<8;++head) {
        #pragma unroll
        for(int half=0;half<2;++half) {
            for(int j=tid;j<64*8;j+=128) {
                const int row=j/8, k=(j%8)*16;
                stage16(sa,a+int64_t(row0)*1024,head*128,row,k,true);
                stage16(sb,b+int64_t(half*64)*1024,head*128,row,k,true);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            float local[32]={};
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for(int atom=0;atom<4;++atom)
                wgmma(local,descriptor(sa+atom*256),descriptor(sb+atom*256),atom!=0);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            #pragma unroll
            for(int i=0;i<32;++i) {
                const int row=warp*16+lane/4+8*((i/2)%2);
                const int col=half*64+8*(i/4)+2*(lane%4)+i%2;
                if(local[i]==0.f) local[i]=0.f;
                total[half*32+i]=__fadd_rn(total[half*32+i],local[i]);
                if(total[half*32+i]==0.f) total[half*32+i]=0.f;
                scores[row*128+col]=local[i];
            }
            __syncthreads();
        }
        const uint16_t* l=left+(int64_t(batch)*8+head)*512*64+row0*64;
        const uint16_t* r=right+(int64_t(batch)*8+head)*128*64;
        // Each warp owns 16 rows. The BF16 m16n8k16 fragment mapping is
        // independent of the lottery-critical FP8 WGMMA fragment mapping.
        for(int nc=0;nc<128;nc+=8) {
            float correction[4]={};
            #pragma unroll
            for(int kk=0;kk<64;kk+=16) {
                const int rr=warp*16+lane/4, k=kk+2*(lane%4), col=nc+lane/4;
                bf_mma(correction,
                    pair_bf(l,rr*64+k,rr*64+k+1), pair_bf(l,(rr+8)*64+k,(rr+8)*64+k+1),
                    pair_bf(l,rr*64+k+8,rr*64+k+9), pair_bf(l,(rr+8)*64+k+8,(rr+8)*64+k+9),
                    pair_bf(r,col*64+k,col*64+k+1), pair_bf(r,col*64+k+8,col*64+k+9));
            }
            #pragma unroll
            for(int i=0;i<4;++i) {
                const int row=warp*16+lane/4+8*(i/2), col=nc+2*(lane%4)+i%2;
                const int global_row=row0+row;
                float x=__fadd_rn(scores[row*128+col],correction[i]);
                x=__fmul_rn(x,inv_a[int64_t(batch)*a0+head*a1+global_row*a2]);
                x=__fmul_rn(x,inv_b[int64_t(batch)*b0+head*b1+col*b2]);
                x=__fmul_rn(bf_value(bf_bits(x)),0.08838834764831845f);
                scores[row*128+col]=(col<=global_row/4) ? x : -CUDART_INF_F;
            }
        }
        __syncthreads();
        for(int row=warp;row<64;row+=4) {
            float x[4], maximum=-CUDART_INF_F;
            #pragma unroll
            for(int j=0;j<4;++j) { x[j]=scores[row*128+lane+32*j]; maximum=fmaxf(maximum,x[j]); }
            #pragma unroll
            for(int delta=16;delta>0;delta/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,delta));
            float sum=0.f;
            #pragma unroll
            for(int j=0;j<4;++j) { x[j]=__expf(x[j]-maximum); sum=__fadd_rn(sum,x[j]); }
            #pragma unroll
            for(int delta=16;delta>0;delta/=2) sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,delta));
            #pragma unroll
            for(int j=0;j<4;++j) probability[row*128+lane+32*j]=bf_bits(__fdividef(x[j],sum));
        }
        __syncthreads();
        for(int nc=0;nc<128;nc+=8) {
            float result[4]={};
            #pragma unroll
            for(int kk=0;kk<128;kk+=16) {
                const int rr=warp*16+lane/4, k=kk+2*(lane%4), col=nc+lane/4;
                const int64_t vb=int64_t(batch)*v0+head*v2+col*v3;
                bf_mma(result,
                    pair_bf(probability,rr*128+k,rr*128+k+1), pair_bf(probability,(rr+8)*128+k,(rr+8)*128+k+1),
                    pair_bf(probability,rr*128+k+8,rr*128+k+9), pair_bf(probability,(rr+8)*128+k+8,(rr+8)*128+k+9),
                    pair_bf(value,vb+k*v1,vb+(k+1)*v1), pair_bf(value,vb+(k+8)*v1,vb+(k+9)*v1));
            }
            #pragma unroll
            for(int i=0;i<4;++i) {
                const int row=row0+warp*16+lane/4+8*(i/2), col=nc+2*(lane%4)+i%2;
                const int64_t index=((int64_t(batch)*32+head*4+row%4)*128+row/4)*128+col;
                output[index]=bf_bits(result[i]);
            }
        }
        __syncthreads();
    }
    // Reuse score scratch only after all attention work has consumed it.
    #pragma unroll
    for(int half=0;half<2;++half) {
        #pragma unroll
        for(int i=0;i<32;++i) {
            const int row=warp*16+lane/4+8*((i/2)%2);
            const int col=half*64+8*(i/4)+2*(lane%4)+i%2;
            scores[row*128+col]=total[half*32+i];
            totals[(int64_t(batch)*512+row0+row)*128+col]=total[half*32+i];
        }
    }
    __syncthreads();
    for(int index=tid;index<512;index+=128) {
        const int tile=index/16, word=index%16, half=tile/16, tr=tile%16;
        uint32_t state=0;
        #pragma unroll
        for(int j=0;j<16;++j) {
            const int flat=word*16+j;
            state=rotl32(state*0x9E3779B1u+__float_as_uint(scores[(tr*4+flat/64)*128+half*64+flat%64]),13);
        }
        messages[index]=state;
    }
    __syncthreads();
    if(tid<32) {
        const int half=tid/16, tr=tid%16;
        const int64_t offset=((int64_t(batch)*128+row0/4+tr)*2+half)*32;
        blake3_64(messages+tid*16,keys+int64_t(batch)*32,hashes+offset);
    }
}

std::vector<torch::Tensor> fused_launch(torch::Tensor a, torch::Tensor b, torch::Tensor key,
    torch::Tensor left, torch::Tensor right, torch::Tensor ia, torch::Tensor ib, torch::Tensor v) {
    const c10::cuda::CUDAGuard guard(a.device());
    const int64_t batch=a.size(0);
    auto output=torch::empty({batch,32,128,128},left.options());
    auto total=torch::empty({batch,512,128},ia.options());
    auto hashes=torch::empty({batch,128,2,32},key.options());
    constexpr int smem=67584;
    static thread_local int configured_device=-1;
    if(configured_device!=a.get_device()) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(fused_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
        configured_device=a.get_device();
    }
    fused_kernel<<<dim3(1,8,unsigned(batch)),128,smem,at::cuda::getCurrentCUDAStream(a.get_device())>>>(
        a.data_ptr<uint8_t>(),b.data_ptr<uint8_t>(),key.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(left.data_ptr()),reinterpret_cast<const uint16_t*>(right.data_ptr()),
        ia.data_ptr<float>(),ib.data_ptr<float>(),reinterpret_cast<const uint16_t*>(v.data_ptr()),
        reinterpret_cast<uint16_t*>(output.data_ptr()),total.data_ptr<float>(),hashes.data_ptr<uint8_t>(),
        ia.stride(0),ia.size(1)==1 ? 0 : ia.stride(1),ia.stride(2),
        ib.stride(0),ib.size(1)==1 ? 0 : ib.stride(1),ib.stride(2),
        v.stride(0),v.stride(1),v.stride(2),v.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output,total,hashes};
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
    name = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    return load_inline(
        name=f"packed_fused_wgmma_{name}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["fused_launch"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--fmad=false",
            "--ftz=false",
        ],
        with_cuda=True,
        verbose=False,
    )


def launch(a, b, key, left, right, inv_a, inv_b, v):
    """Return (BF16 attention output, FP32 proof total, uint8 keyed hashes)."""
    return _launch(_extension, a, b, key, left, right, inv_a, inv_b, v)


def _launch(extension, a, b, key, left, right, inv_a, inv_b, v):
    import torch

    from .fused_readout import _check_shapes

    tensors = (a, b, key, left, right, inv_a, inv_b, v)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("all arguments must be tensors")
    if any(not t.is_cuda or t.device != a.device for t in tensors):
        raise ValueError("all inputs must be on the same CUDA device")
    if any(t.requires_grad for t in tensors):
        raise ValueError("inference-only kernel")
    if a.dtype not in (torch.uint8, torch.float8_e4m3fn) or b.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError("A/B must be E4M3FN or uint8")
    if key.dtype != torch.uint8 or any(t.dtype != torch.bfloat16 for t in (left, right, v)):
        raise TypeError("key must be uint8 and left/right/V BF16")
    if inv_a.dtype != torch.float32 or inv_b.dtype != torch.float32:
        raise TypeError("inverse scales must be FP32")
    if any(not t.is_contiguous() for t in (a, b, key, left, right)):
        raise ValueError("A/B/key/left/right must be contiguous")
    if a.ndim == 2:
        if b.ndim != 2 or tuple(key.shape) != (32,):
            raise ValueError("unbatched A/B require key[32]")
        a, b, key = a.unsqueeze(0), b.unsqueeze(0), key.unsqueeze(0)
    if a.ndim != 3 or tuple(a.shape[1:]) != (512, 1024):
        raise ValueError("A must be [B,512,1024]")
    batch = a.shape[0]
    if tuple(b.shape) != (batch, 128, 1024) or tuple(key.shape) != (batch, 32):
        raise ValueError("B/key must be [B,128,1024] and [B,32]")
    _check_shapes(((batch, 8, 512, 128), left.shape, right.shape, inv_a.shape, inv_b.shape, v.shape))
    if torch.cuda.get_device_capability(a.device) != (9, 0):
        raise ValueError("Hopper SM90 is required")
    if a.data_ptr() % 16 or b.data_ptr() % 16:
        raise ValueError("A/B storage must be 16-byte aligned")
    return tuple(extension().fused_launch(a.view(torch.uint8), b.view(torch.uint8), key, left, right, inv_a, inv_b, v))
