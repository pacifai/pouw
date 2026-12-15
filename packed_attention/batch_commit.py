"""Independent keyed BLAKE3 commitments for folded Hopper prefill.

Each sequence owns 25 independent 32-leaf subtrees. The four keyed planes
contain 512, 128, 128 and 32 chunks of 1024 bytes respectively. The GPU
never concatenates sequences into a single tree. A and B use the existing
integer-frame row statistics, with no statistics across row boundaries.
"""

import hashlib
from collections import namedtuple
from functools import lru_cache

from . import gpu_seed

Commitment = namedtuple(
    "Commitment",
    "a_codes_root a_scales_root b_codes_root b_scales_root seed_b noise_b a_keys a_stats b_stats",
)


# Extend the existing single-chunk compression primitive with a 32-bit
# counter. Plane sizes bound all counters by 511. Use the same arithmetic
# for internal nodes, root blocks and transcript derivation.
def _compression():
    src = gpu_seed._DEVICE
    for old, new in (
        ("uint32_t flags, uint32_t* out)", "uint32_t flags, uint32_t* out, uint32_t counter=0)"),
        ("s[12]=0;", "s[12]=counter;"),
        ("    for(int round=0;", "    #pragma unroll\n    for(int round=0;"),
    ):
        if src.count(old) != 1:
            raise RuntimeError("unexpected gpu_seed compression primitive")
        src = src.replace(old, new)
    return src


_DEVICE = (
    _compression()
    + r"""
struct CV { uint32_t w[8]; };

__device__ __forceinline__ CV key_cv(const uint8_t *key) {
    CV out;
    #pragma unroll
    for (int i=0; i<8; ++i) out.w[i]=seed_load32(key+4*i);
    return out;
}

__device__ __forceinline__ CV leaf_cv(const uint32_t *data, CV cv, unsigned counter) {
    #pragma unroll 1
    for (unsigned b=0; b<16; ++b) {
        uint32_t block[16];
        #ifdef __CUDA_ARCH__
        #pragma unroll
        for (int i=0;i<4;++i) {
            uint4 v = reinterpret_cast<const uint4*>(data)[b*4+i];
            block[i*4]=v.x; block[i*4+1]=v.y; block[i*4+2]=v.z; block[i*4+3]=v.w;
        }
        #else
        for (int i=0;i<16;++i) block[i]=data[b*16+i];
        #endif
        unsigned flags = 16u | (b==0 ? 1u : 0u) | (b==15 ? 2u : 0u);
        seed_compress(cv.w,block,64,flags,cv.w,counter);
    }
    return cv;
}

__device__ __forceinline__ CV parent_cv(const CV& left, const CV& right, const CV& key, bool root) {
    uint32_t block[16];
    #pragma unroll
    for (int i=0;i<8;++i) { block[i]=left.w[i]; block[i+8]=right.w[i]; }
    CV out;
    seed_compress(key.w,block,64,16u|4u|(root ? 8u : 0u),out.w);
    return out;
}

// Emit the complete dense v4 transcript for a single sequence.
__device__ __forceinline__ void finalize_one(const uint8_t *ka,const uint8_t *kb,
    const uint8_t *pa,const uint8_t *pb,const uint8_t *ac,const uint8_t *asc,
    const uint8_t *bc,const uint8_t *bs,uint8_t *seed_b,uint8_t *noise_b,uint8_t *ak) {
    seed_derive_one(kb,bc,bs,pb,19,seed_b,noise_b);
    const uint8_t seed_label[]="pearl/v4/FP8/seed-A";
    const uint8_t noise_label[]="pearl/v4/FP8/noise-line";
    const uint8_t jackpot_label[]="pearl/v4/FP8/jackpot";
    uint8_t roots[64], message[105], label_key[32], seed[32];
    #pragma unroll
    for(int i=0;i<32;++i) {
        roots[i]=ac[i]; roots[32+i]=asc[i];
        message[32+i]=seed_b[i]; message[64+i]=ka[i];
    }
    #pragma unroll
    for(int i=0;i<9;++i) message[96+i]=pa[i];
    seed_hash_chunk(roots,64,ka,message);
    seed_hash_chunk(seed_label,sizeof(seed_label)-1,nullptr,label_key);
    seed_hash_chunk(message,105,label_key,seed);
    seed_hash_chunk(noise_label,sizeof(noise_label)-1,seed,ak+32);
    seed_hash_chunk(jackpot_label,sizeof(jackpot_label)-1,seed,ak+64);
    #pragma unroll
    for(int i=0;i<32;++i) ak[i]=seed[i];
}

__device__ __forceinline__ unsigned plane_id(unsigned group) {
    return group<16 ? 0 : group<20 ? 1 : group<24 ? 2 : 3;
}
__device__ __forceinline__ unsigned first_group(unsigned plane) {
    return plane==0 ? 0 : plane==1 ? 16 : plane==2 ? 20 : 24;
}
__device__ __forceinline__ unsigned group_count(unsigned plane) {
    return plane==0 ? 16 : plane==3 ? 1 : 4;
}
"""
)

_CPP = """
#include <torch/extension.h>
std::vector<torch::Tensor> commitment_cuda(torch::Tensor,torch::Tensor,
    torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);
"""

_CUDA = (
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
"""
    + _DEVICE
    + r"""

// All lanes participate in every shuffle. At step s, neighboring groups
// of size s hold identical CVs. XOR pairs one lane from each sibling.
__device__ __forceinline__ CV reduce_warp(CV v, const CV& key, unsigned n, bool root) {
    #pragma unroll 1
    for(unsigned s=1;s<n;s<<=1) {
        CV other;
        #pragma unroll
        for (int i=0;i<8;++i) other.w[i]=__shfl_xor_sync(0xffffffffu,v.w[i],s);
        bool high=(threadIdx.x & s)!=0;
        v=parent_cv(high ? other : v, high ? v : other, key, root && (2*s==n));
    }
    return v;
}

__global__ void subtree_kernel(const uint32_t *ac,const uint32_t *asc,
    const uint32_t *bc,const uint32_t *bs,const uint8_t *ka,const uint8_t *kb,
    CV *scratch,unsigned batch) {
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    unsigned seq=warp/25, group=warp%25;
    if(seq>=batch) return;
    unsigned p=plane_id(group),lane=threadIdx.x&31;
    unsigned c=(group-first_group(p))*32+lane;
    const uint32_t *base = p==0 ? ac : p==1 ? asc : p==2 ? bc : bs;
    const uint32_t *data = base+256*(seq*group_count(p)*32+c);
    CV key=key_cv(p<2 ? ka : kb);
    CV v=leaf_cv(data,key,c);
    // Only B's scales finish their entire tree in the first reduction.
    v=reduce_warp(v,key,32,p==3);
    if(!lane) scratch[warp]=v;
}

__global__ void root_kernel(const CV *scratch,const uint8_t *ka,const uint8_t *kb,
    CV *ac,CV *asc,CV *bc,CV *bs) {
    unsigned seq=blockIdx.x,p=threadIdx.x>>5,lane=threadIdx.x&31;
    unsigned n=group_count(p);
    CV v={};
    if(lane<n) v=scratch[seq*25+first_group(p)+lane];
    v=reduce_warp(v,key_cv(p<2 ? ka : kb),n,true);
    CV *out=p==0 ? ac : p==1 ? asc : p==2 ? bc : bs;
    if(!lane) out[seq]=v;
}

__global__ void finalize_kernel(const uint8_t *ka,const uint8_t *kb,
    const uint8_t *pa,const uint8_t *pb,const uint8_t *ac,const uint8_t *asc,
    const uint8_t *bc,const uint8_t *bs,uint8_t *sb,uint8_t *nb,uint8_t *ak,
    unsigned batch) {
    unsigned seq=blockIdx.x*blockDim.x+threadIdx.x;
    if(seq>=batch) return;
    // Dense pA and pB must identify this exact geometry and hash mode.
    CUDA_KERNEL_ASSERT(seed_load32(pa)==512 && pa[4]==3 && seed_load32(pa+5)==4);
    CUDA_KERNEL_ASSERT(seed_load32(pb)==1024 && seed_load32(pb+4)==32 &&
        seed_load32(pb+8)==128 && pb[12]==3 && seed_load32(pb+13)==64 &&
        pb[17]==0 && pb[18]==0);
    unsigned offset=32*seq;
    finalize_one(ka,kb,pa,pb,ac+offset,asc+offset,bc+offset,bs+offset,
                 sb+offset,nb+offset,ak+96*seq);
}

std::vector<torch::Tensor> commitment_cuda(torch::Tensor a,torch::Tensor ascale,
    torch::Tensor b,torch::Tensor bscale,torch::Tensor ka,torch::Tensor kb,
    torch::Tensor pa,torch::Tensor pb) {
    for(const auto& t:{a,ascale,b,bscale,ka,kb,pa,pb}) {
        TORCH_CHECK(t.is_cuda() && t.device()==a.device() && t.is_contiguous(),
                    "same-device contiguous CUDA inputs required");
    }
    TORCH_CHECK(a.dim()==3 && a.size(0)>0 && a.size(0)<=64,"batch must be in 1..64");
    const int64_t batch=a.size(0);
    auto plane=[&](const torch::Tensor& t,int n,bool codes) {
        TORCH_CHECK(t.dim()==3 && t.size(0)==batch && t.size(1)==n &&
            t.size(2)==(codes ? 1024 : 128) &&
            t.scalar_type()==(codes ? at::kChar : at::kBFloat16),
            "unexpected plane shape or dtype");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr())&15)==0,"unaligned plane");
        return reinterpret_cast<const uint32_t*>(t.data_ptr());
    };
    auto bytes=[&](const torch::Tensor& t,int n) {
        TORCH_CHECK(t.dim()==1 && t.numel()==n && t.scalar_type()==at::kByte,
            "unexpected commitment key or parameter vector");
        return t.data_ptr<uint8_t>();
    };
    const uint32_t *ac=plane(a,512,true),*asc=plane(ascale,512,false);
    const uint32_t *bc=plane(b,128,true),*bs=plane(bscale,128,false);
    const uint8_t *key_a=bytes(ka,32),*key_b=bytes(kb,32),*p_a=bytes(pa,9),*p_b=bytes(pb,19);
    const c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(a.get_device())->major==9,"Hopper SM90 required");
    auto stream=at::cuda::getCurrentCUDAStream(a.get_device());
    auto options=ka.options();
    auto scratch=torch::empty({batch,25,32},options);
    auto tmp=reinterpret_cast<CV*>(scratch.data_ptr<uint8_t>());
    auto roots=torch::empty({4,batch,32},options);
    auto r=roots.data_ptr<uint8_t>();
    auto stride=batch*32;
    auto outputs=torch::empty({2,batch,32},options);
    auto keys=torch::empty({batch,96},options);
    auto root_ptr=[&](int i) {return reinterpret_cast<CV*>(r+stride*i);};
    subtree_kernel<<<(batch*25+3)/4,128,0,stream>>>(ac,asc,bc,bs,key_a,key_b,tmp,batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    root_kernel<<<batch,128,0,stream>>>(tmp,key_a,key_b,root_ptr(0),root_ptr(1),
                                        root_ptr(2),root_ptr(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finalize_kernel<<<(batch+31)/32,32,0,stream>>>(key_a,key_b,p_a,p_b,
        r,r+stride,r+2*stride,r+3*stride,outputs.data_ptr<uint8_t>(),
        outputs.data_ptr<uint8_t>()+stride,keys.data_ptr<uint8_t>(),batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {roots,outputs,keys};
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
        name=f"packed_batch_commit_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["commitment_cuda"],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90,code=sm_90"],
        with_cuda=True,
        verbose=False,
    )


def commit(ac, asc, bc, bs, key_a_dev, key_b_dev, p_a_dev, p_b_dev):
    """Commit contiguous packed tensors and derive one dense transcript per sequence.

    Warm up before CUDA graph capture. Plane and output rows preserve batch order.
    Stats are FP32 [batch, 4*rows], as in the existing per-sequence exact path.
    """
    import torch

    from .exact_stats import exact_stats

    if not _extension.cache_info().currsize and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up batch_commit before graph capture")
    roots, seeds, keys = _extension().commitment_cuda(ac, asc, bc, bs, key_a_dev, key_b_dev, p_a_dev, p_b_dev)
    stats_a = torch.empty((ac.shape[0], 2048), device=ac.device, dtype=torch.float32)
    stats_b = torch.empty((ac.shape[0], 512), device=ac.device, dtype=torch.float32)
    exact_stats(ac.flatten(0, 1), asc.flatten(0, 1), stats_a)
    exact_stats(bc.flatten(0, 1), bs.flatten(0, 1), stats_b)
    return Commitment(*roots.unbind(0), *seeds.unbind(0), keys, stats_a, stats_b)
