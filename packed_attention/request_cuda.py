"""One keyed statement per request. Stack full requests inside the existing Hopper kernels."""

import hashlib
import os
import sys
from functools import lru_cache

from .isolated_cuda import _CPP
from .isolated_cuda import _CUDA as _SOURCE
from .request_pipeline import pipeline


def replace_once(src, find, replacement):
    if src.count(find) != 1:
        raise RuntimeError("incompatible isolated CUDA source: " + find)
    return src.replace(find, replacement)


_EXTRA = r"""
__global__ void big_leaves(const uint32_t* data,const Byte* keys,CV* nodes,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){
        int b=blockIdx.y,idx=b*count+i;
        nodes[idx]=leaf_cv(data+256*idx,key_cv(keys+b*32),i,false);
    }
}
__global__ void big_join(CV* nodes,const Byte* keys,CV* roots,int count){
    int b=blockIdx.x;
    nodes+=b*count;
    CV key=key_cv(keys+b*32);
    for(int s=1;s<count;s*=2) {
        for(int p=2*s*threadIdx.x;p+s<count;p+=2*s*blockDim.x)
            nodes[p]=parent_cv(nodes[p],nodes[p+s],key,2*s>=count);
        __syncthreads();
    }
    if(!threadIdx.x) roots[b]=nodes[0];
}
"""
_BRANCH = r"""
    if(n>128) {
        TORCH_CHECK(key.numel()==32*b && (b==16 || b==64 || b==65));
        T nodes=torch::empty({b,n,32},key.options());
        auto stream=at::cuda::getCurrentCUDAStream();
        big_leaves<<<dim3((n+127)/128,b),128,0,stream>>>((uint32_t*)ptr(x),ptr(key),(CV*)ptr(nodes),n);
        big_join<<<b,256,0,stream>>>((CV*)ptr(nodes),ptr(key),(CV*)ptr(y),n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y;
    }
"""
_CUDA = _SOURCE
for old, new in (
    ("T roots(T x,T key) {", _EXTRA + "T roots(T x,T key) {"),
    ("n>=1 && n<=128 && (key.numel()", "n>=1 && n<=1792 && (key.numel()"),
    ("    tree<<<b,128", _BRANCH + "    tree<<<b,128"),
    ("(m==4||m==128)", "(m==4||m==128||m==512||(n==1&&side==1&&m<=28672&&m%128==0))"),
    ("r%128==0", "(r%128==0 || r==64)"),
    ("lines<<<r/128,128,0,stream>>>", "lines<<<(r+127)/128,(r==64?64:128),0,stream>>>"),
    ("keys+int64_t(row0/4+tid)*32", "keys+int64_t(m==64 ? tid : row0/128)*32"),
    ("m==8192 && n>0", "(m==64||m==2048) && n>0"),
    ("key.nbytes()==m*8", "key.nbytes()==16*32"),
):
    _CUDA = replace_once(_CUDA, old, new)


_CUDA += pipeline(_CUDA)
_CPP += "\nstd::vector<T> pipeline(T,T,T);\nT join_rows(T,T,T,bool);\n"
_CUDA += r"""
__global__ void join_direct(const uint16_t* a, const uint16_t* b, const int64_t* map,
                            uint16_t* y, int split, int n, bool qkv) {
    int row=blockIdx.x;
    int src=map[row], j=threadIdx.x;
    const uint16_t* x=src<split ? a+src*n : b+(src-split)*n;
    y+=row*n;
    if(qkv && src<split) {
        __shared__ __align__(16) uint16_t tmp[6144];
        #pragma unroll
        for(int t=0;t<24;t++){
            int c=256*t+j;
            tmp[(97*c)%6144]=x[c];
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<3;t++)
            ((int4*)y)[256*t+j]=((int4*)tmp)[256*t+j];
    } else {
        for(int c=j;c<n/8;c+=256) ((int4*)y)[c]=((const int4*)x)[c];
    }
}
T join_rows(T a,T b,T map,bool qkv) {
    require(a,a);require(b,a);require(map,a);
    c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(a.dim()==2 && b.dim()==2 && a.size(1)==b.size(1) && map.dim()==1);
    TORCH_CHECK(map.scalar_type()==at::kLong && a.scalar_type()==at::kBFloat16 && b.scalar_type()==at::kBFloat16);
    auto n=a.size(1),m=map.numel();
    TORCH_CHECK(qkv ? n==6144 : (n==4096 || n==28672));
    TORCH_CHECK(a.size(0)==2048 || a.size(0)==8192 || a.size(0)==8320);
    bool prompt_only = ptr(a)==ptr(b);
    TORCH_CHECK(prompt_only ? a.size(0)==b.size(0) : (b.size(0)==16 || b.size(0)==32));
    TORCH_CHECK(m>0 && m<=8192 && m<=a.size(0)+(prompt_only ? 0 : b.size(0)));
    T y=torch::empty({m,n},a.options());
    join_direct<<<m,256,0,at::cuda::getCurrentCUDAStream()>>>(
        (uint16_t*)ptr(a),(uint16_t*)ptr(b),(int64_t*)ptr(map),(uint16_t*)ptr(y),a.size(0),n,qkv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load_inline

    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    return load_inline(
        name="req_" + hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12],
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["roots", "keys", "factors", "noise", "dense", "pipeline", "join_rows"],
        with_cuda=True,
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--fmad=false", "--ftz=false"],
    )
