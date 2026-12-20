"""Independent Pearl transcripts for four-row GEMMs stacked on Hopper."""

import hashlib
import os
import sys
from functools import lru_cache

from . import batch_commit, batch_noise, wgmma

_CPP = r"""
#include <torch/extension.h>
using T = torch::Tensor;
T roots(T,T);
T keys(T,T,T,T);
T factors(T,int);
std::vector<T> noise(T,T,T,T,int);
std::vector<T> dense(T,T,T);
"""


def section(src, start, stop):
    i = src.index(start)
    return src[i : src.index(stop, i)]


# Reuse the existing tested compression, row scale, E4M3 and WGMMA routines.
_core = batch_noise._CUDA.split("__global__ void draw")[0]
_tree = batch_commit._DEVICE.split("// Emit the complete")[0]
_tree = _tree.replace("CV cv, unsigned counter)", "CV cv, unsigned counter, bool single)").replace(
    "(b==15 ? 2u : 0u)", "(b==15 ? (single ? 10u : 2u) : 0u)"
)
_aseed = section(
    batch_commit._DEVICE.split("void finalize_one")[1],
    "    const uint8_t seed_label",
    "__device__ __forceinline__ unsigned plane_id",
)
_line = section(batch_noise._CUDA, "    uint32_t msg[16]", "    int row=b*640")
_code = section(batch_noise._CUDA, "__device__ __forceinline__ uint32_t quant_word", "__global__ void mix")
_mma = section(batch_noise._CUDA, '    asm volatile("fence.proxy.async.shared::cta;', "    const char4* codes")
_dense = section(wgmma._CUDA, "    float total[32];", "std::vector<torch::Tensor> packed_launch")
_dense = _dense.replace(
    "#pragma unroll\n    for(int head=0;head<8;++head)", "#pragma unroll 1\n    for(int head=0;head<K/128;++head)"
)
_dense = _dense.replace(
    "stage16(sa,a+int64_t(row0)*1024,head*128,row,k,row0+row<m);", "load(sa,a,row0+row,row,K,k,head);"
)
_dense = _dense.replace("stage16(sb,b+int64_t(col0)*1024,head*128,row,k,true);", "load(sb,b,col0+row,row,K,k,head);")
_dense = _dense.replace(section(_dense, "            if(row0+row<m)\n", "        // All WGMMA"), "        }\n")
_dense = _dense.replace("keys+int64_t(batch)*32", "keys+int64_t(row0/4+tid)*32")
if "stage16" in _dense or "windows[" in _dense or "head<K/128" not in _dense:
    raise RuntimeError("unsupported WGMMA source revision")

_CUDA = (
    _core
    + _tree
    + r"""
using T = torch::Tensor;
using U = unsigned long long;
using Byte = uint8_t;
static Byte* ptr(T x) { return reinterpret_cast<Byte*>(x.data_ptr()); }
static void require(T x, T ref) {
    TORCH_CHECK(x.is_cuda() && x.device()==ref.device() && x.is_contiguous());
}

// Adjacent subtrees combine at power-of-two boundaries, including the
// incomplete right branch of 14- and 56-chunk planes.
__global__ void tree(const uint32_t* data,const Byte* keys,CV* roots,int count,bool shared) {
    __shared__ CV nodes[128];
    int i=threadIdx.x,b=blockIdx.x;
    CV key=key_cv(keys+(shared?0:b*32));
    if(i<count) nodes[i]=leaf_cv(data+256*(b*count+i),key,i,count==1);
    __syncthreads();
    for(int s=1;s<count;s*=2) {
        int p=2*s*i;
        if(p+s<count) nodes[p]=parent_cv(nodes[p],nodes[p+s],key,2*s>=count);
        __syncthreads();
    }
    if(!i) roots[b]=nodes[0];
}
T roots(T x,T key) {
    require(x,key);require(key,x);
    c10::cuda::CUDAGuard guard(x.device());
    int b=x.size(0);
    TORCH_CHECK(b>0 && b<=2048 && x.nbytes()% (1024*b)==0 && key.scalar_type()==at::kByte);
    int n=x.nbytes()/(1024*b);
    TORCH_CHECK(n>=1 && n<=128 && (key.numel()==32 || key.numel()==32*b));
    T y=torch::empty({b,32}, key.options());
    tree<<<b,128,0,at::cuda::getCurrentCUDAStream()>>>(
        (uint32_t*)ptr(x),ptr(key),(CV*)ptr(y),n,key.numel()==32);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

__global__ void derive(const Byte* headers,const Byte* pa,const Byte* planes,const Byte* seeds,
                        Byte* out,int n,bool one) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const Byte *ka=headers+32*i,*ac=planes+i*64,*asc=ac+32,*seed_b=seeds+(one?0:i*32);
    Byte *ak=out+i*96;
"""
    + _aseed
    + r"""
T keys(T ka,T pa,T roots,T sb) {
    require(ka,ka);require(pa,ka);require(roots,ka);require(sb,ka);
    c10::cuda::CUDAGuard guard(ka.device());
    int n=ka.size(0);
    TORCH_CHECK(n>0 && n<=2048 && ka.nbytes()==32*n && pa.nbytes()==9 && roots.nbytes()==64*n &&
                (sb.nbytes()==32 || sb.nbytes()==32*n));
    T out=torch::empty({n,96}, ka.options().dtype(at::kByte));
    derive<<<(n+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
        ptr(ka),ptr(pa),ptr(roots),ptr(sb),ptr(out),n,sb.nbytes()==32);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Canonical integer statistics for k in {1024,4096,14336}.
// The odd part of k is either 1 or 7. Keep it in the midpoint comparison.
__global__ void scale_rows(const int2 *codes, const uint16_t *scales, Row* coeff, int k,int count) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(row>=count) return;
    int emax=0, wl=27-(32-__clz(k-1)), twos=__ffs(k)-1,odd=k>>twos;
    unsigned peak=0;
    for(int j=lane;j<k/8;j+=32) {
        int off=row*(k/8)+j;
        int2 x=codes[off];
        unsigned c=scales[off]&32767;
        unsigned u=__vmaxu4(__vabs4(x.x),__vabs4(x.y));
        u=__vmaxu4(u,u>>16);
        unsigned mx=max(u&255,(u>>8)&255);
        if(mx && c) emax=max(emax,2*max(1,int(c>>7)));
        peak=max(peak,__float_as_uint(__uint_as_float(c<<16)*float(mx)));
    }
    emax=__reduce_max_sync(0xffffffff,emax);
    peak=__reduce_max_sync(0xffffffff,peak);
    U sum=0;
    for(int j=lane;j<k/8;j+=32) {
        int off=row*(k/8)+j;
        int2 x=codes[off];
        int c=scales[off]&32767, exp=c>>7;
        unsigned m=(c&127)+(exp?128:0), sq=__dp4a(x.x,x.x,__dp4a(x.y,x.y,0));
        int shift=min(63,max(0,emax-2*max(1,exp)));
        sum+=((U(m*m)*sq)<<wl)>>shift;
    }
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane) {
        unsigned grid=(127-32)<<7;
        if(sum) {
            int p=(63-__clzll(sum/odd)+emax-268-wl-twos)>>1;
            if(p>=-32) {
                int d=2*p-emax+254+wl+twos;
                CUDA_KERNEL_ASSERT(d>=2 && d<=46);
                unsigned m=__float2uint_rz(__fsqrt_rn(float((sum>>d)/odd)));
                U mid=(U((2*m+1)*(2*m+1))*odd)<<(d-2);
                m+=sum>mid || (sum==mid && (m&1));
                grid=(((p+126)<<7)+m+2)&~3u;
            }
        }
        CUDA_KERNEL_ASSERT(grid<((127+59)<<7) && peak<0x7f800000u);
        float r=__uint_as_float(grid<<16);
        coeff[row]=row_coefficients(make_float4((r*r)*1024.f,__uint_as_float(peak),0,0));
    }
}

__global__ void lines(const Byte* keys,Byte* data,int rows,int side_b,int factor,
                      const Row* coeff,uint16_t* peel,uint16_t* alpha) {
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    int batch=line/rows,idx=line%rows;
    const Byte* key=keys+batch*32;
"""
    + _line
    + r"""
    #pragma unroll
    for(int i=0;i<16;++i) {
        reinterpret_cast<uint16_t*>(data)[line*16+i]=codes[i];
        if(!factor) {
            peel[line*32+2*i]=to_bf(coeff[line].beta*line_value(codes[i]));
            peel[line*32+2*i+1]=to_bf(coeff[line].beta*line_value(codes[i]>>8));
        }
    }
    if(!factor) alpha[line]=to_bf(coeff[line].alpha);
}
T factors(T key,int side) {
    require(key,key);
    c10::cuda::CUDAGuard guard(key.device());
    int n=key.size(0);
    TORCH_CHECK(n>0 && n<=2048 && key.nbytes()==n*32 && (side==0||side==1));
    T f=torch::empty({n,1024,32},key.options().dtype(at::kByte));
    lines<<<n*8,128,0,at::cuda::getCurrentCUDAStream()>>>(ptr(key),ptr(f),1024,side,1,nullptr,nullptr,nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return f;
}
"""
    + _code
    + r"""
__global__ void mix_rows(const char4* codes,const uint16_t* scales,const Row* coeff,
                  const Byte* e,const Byte* f,uint32_t* out,int rows,int k) {
    __shared__ __align__(128) Byte sf[64*128],se[64*128];
    __shared__ __align__(16) float noise[64][68];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    int line=tid/2,offset=smem_index(line,(tid&1)*16);
    int row0=64*blockIdx.y,col0=64*blockIdx.x;
    int row=blockIdx.z*rows+row0;
    const Byte *basis=f+(blockIdx.z*k+col0)*32;
    *reinterpret_cast<uint4*>(sf+offset)=reinterpret_cast<const uint4*>(basis)[tid];
    uint4 ev=make_uint4(0,0,0,0);
    if(row0+line<rows) ev=reinterpret_cast<const uint4*>(e+row*32)[tid];
    *reinterpret_cast<uint4*>(se+offset)=ev;
"""
    + _mma
    + r"""
    for(int i=0;i<8;++i) {
        int r=tid/16+i*8,g=tid%16;
        if(row0+r<rows) {
            int w=(row+r)*(k/4)+col0/4+g;
            float4 z4=reinterpret_cast<const float4*>(noise[r])[g];
            out[w]=quant_word(codes[w],z4,from_bf(scales[w/2]),coeff[row+r]);
        }
    }
}
std::vector<T> noise(T c,T s,T key,T f,int side) {
    require(c,c);require(s,c);require(key,c);require(f,c);
    c10::cuda::CUDAGuard guard(c.device());
    int n=c.size(0),m=c.size(1),k=c.size(2),b=f.size(0),r=n*m;
    TORCH_CHECK(n>0 && n<=2048 && (m==4||m==128) && (k==1024||k==4096||k==14336));
    TORCH_CHECK(c.nbytes()==r*k && s.nbytes()==r*k/4 && key.nbytes()==n*32 &&
                (b==n||b==1) && f.nbytes()==b*k*32 && r%128==0);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto bf=c.options().dtype(at::kBFloat16);
    T e=torch::empty({r,32}, c.options().dtype(at::kByte));
    T coeff=torch::empty({r,4}, c.options().dtype(at::kFloat));
    T q=torch::empty_like(c), u=torch::empty({n,m,32},bf), a=torch::empty({n,m},bf);
    scale_rows<<<r/4,128,0,stream>>>((int2*)ptr(c),(uint16_t*)ptr(s),(Row*)ptr(coeff),k,r);
    lines<<<r/128,128,0,stream>>>(ptr(key),ptr(e),m,side,0,(Row*)ptr(coeff),(uint16_t*)ptr(u),(uint16_t*)ptr(a));
    int rows=r/b;
    mix_rows<<<dim3(k/64,(rows+63)/64,b),128,0,stream>>>((char4*)ptr(c),(uint16_t*)ptr(s),(Row*)ptr(coeff),
        ptr(e),ptr(f),(uint32_t*)ptr(q),rows,k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q,u,a};
}

__device__ __forceinline__ void load(Byte* dest,const Byte* src,int base,int row,int K,int k,int head) {
    *reinterpret_cast<uint4*>(dest+smem_index(row,k))=
        *reinterpret_cast<const uint4*>(src+int64_t(base)*K+128*head+k);
}
__global__ void dense_kernel(const Byte* a,const Byte* b,const Byte* keys,float* totals,Byte* hashes,
                             int m,int n,int K) {
    __shared__ __align__(128) Byte sa[64*128],sb[64*128];
    __shared__ float tile_total[64*64];
    __shared__ uint32_t tile_messages[16*16];
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    int row0=64*blockIdx.y,col0=64*blockIdx.x,batch=0;
"""
    + _dense
    + r"""
std::vector<T> dense(T a,T b,T key) {
    require(a,a);require(b,a);require(key,a);
    c10::cuda::CUDAGuard guard(a.device());
    int m=a.size(0),n=b.size(0),k=a.size(1);
    TORCH_CHECK(m==8192 && n>0 && n<=28672 && n%64==0 && (k==4096 || k==14336));
    TORCH_CHECK(a.nbytes()==m*k && b.nbytes()==n*k && key.nbytes()==m*8);
    T total=torch::empty({m,n},a.options().dtype(at::kFloat));
    T hashes=torch::empty({m/4,n/64,32},key.options().dtype(at::kByte));
    dense_kernel<<<dim3(n/64,m/64),128,0,at::cuda::getCurrentCUDAStream()>>>(
        ptr(a),ptr(b),ptr(key),(float*)ptr(total),ptr(hashes),m,n,k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {total,hashes};
}
"""
)  # noqa: E501


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load_inline

    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    digest = hashlib.sha256((_CUDA + _CPP).encode()).hexdigest()[:12]
    return load_inline(
        name="isolated_" + digest,
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["roots", "keys", "factors", "noise", "dense"],
        with_cuda=True,
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--fmad=false", "--ftz=false"],
    )
