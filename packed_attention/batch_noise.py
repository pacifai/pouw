"""SM90a FP8 noising of all packed 128-token attention products in two launches.

Per sequence the challenge selects four independent line address spaces: A's
key for E1, B's for E2, F1 and F2. The packed path only uses the beta E halves
of the old peel tensors. The per-head projections are recomputed downstream,
so no whole-width Gram or redundant projection is evaluated here.

This specialisation assumes the corrected private row statistics, the public
Hopper constants in Pearl 9785d90, rank 32, and 512-by-128 packed prefill.
"""

import hashlib
from functools import lru_cache

from . import wgmma

_CPP = r"""
#include <torch/extension.h>
void batch_noise_cuda(std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> outputs);
"""

# Share the tested single-block keyed BLAKE3, no-swizzle SM90 descriptors and
# FP8 atom with the packed product. This prefix ends just before the loader.
_PREFIX = wgmma._CUDA[: wgmma._CUDA.index("__device__ __forceinline__ void stage16")]
_CUDA = (
    _PREFIX
    + r"""

__device__ __forceinline__ uint16_t to_bf(float x) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}
__device__ __forceinline__ float from_bf(uint16_t x) {
    return __uint_as_float(uint32_t(x)<<16);
}
__device__ __forceinline__ float rndb(float x) {
    return from_bf(to_bf(x));
}
__device__ __forceinline__ uint16_t to_pair(float lo, float hi) {
    uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(hi), "f"(lo));
    return bits;
}
__device__ __forceinline__ float line_value(uint32_t x) {
    // A line entry has absolute value at least 256/(128*sqrt(32))
    // before rounding. All line codes are finite normal e4m3.
    return __uint_as_float(((x & 128u)<<24) | ((((x>>3)&15u)+120u)<<23) | ((x&7u)<<20));
}

struct __align__(16) Row {
    float alpha;
    float beta;
    uint32_t bound;
    uint32_t replacement;
};

__device__ __forceinline__ Row row_coefficients(float4 stats) {
    // exact_rows has already performed the canonical fixed-point RMS grid
    // rounding. The second pair of partials is exactly zero.
    float l2 = __fsqrt_rn(stats.x * (1.f/1024.f));
    float linf = fmaxf(rndb(stats.y), 0x1p-32f);
    constexpr float delta_r = 5.65625f; // bf16(sqrt(32)), delta=1
    float denom = rndb(__fmaf_rn(delta_r, l2, linf));
    float alpha = rndb(__fdiv_rn(448.f, denom));
    float signal = __fmul_rn(alpha,l2);
    float beta = rndb(rndb(signal) * (delta_r/65536.f));
    float threshold = __fmul_rn(signal,0.105f);
    uint32_t bound = to_pair(threshold,threshold) & 127u;
    uint32_t exp = (__float_as_uint(signal)>>23) & 255u;
    uint32_t code = (((exp-129u)&15u)<<3) | 1u;
    return {alpha,beta,bound*0x01010101u,code*0x01010101u};
}

__global__ void draw(const uint8_t* __restrict__ ak, const uint8_t* __restrict__ bk,
    const float4* __restrict__ ast, const float4* __restrict__ bst,
    uint8_t* __restrict__ e, uint8_t* __restrict__ f,
    uint8_t* __restrict__ f1, uint8_t* __restrict__ f2,
    uint16_t* __restrict__ u, uint16_t* __restrict__ v,
    uint16_t* __restrict__ alpha, uint16_t* __restrict__ gamma,
    Row* __restrict__ coeff) {
    int b = blockIdx.y, line = blockIdx.x*128 + threadIdx.x;
    // F1[1024], F2[1024], E1[512], E2[128]. The label and local
    // index are both reset at each address-space boundary.
    bool factor = line < 2048;
    bool side_b = factor ? line >= 1024 : line >= 2560;
    int idx = factor ? (line & 1023) : line - (side_b ? 2560 : 2048);
    const uint8_t* key = (factor || side_b) ? bk + b*32 : ak + b*96+32;
    uint32_t msg[16] = {};
    msg[0] = uint32_t(side_b) | (uint32_t(factor)<<8) | (uint32_t(idx)<<16);
    uint8_t digest[32];
    blake3_64(msg,key,digest);

    int sq = 0;
    int values[32];
    #pragma unroll
    for(int j=0;j<32;j++) {
        int mag=(digest[j]&127)+1;
        values[j] = (digest[j]&128) ? -mag : mag;
        sq+=mag*mag;
    }
    // Recover floor(sqrt(v)) exactly even at rounded integer crossings.
    int value=sq*1024;
    int root=__float2int_rz(__fsqrt_rn(float(value)));
    root += (root+1)*(root+1)<=value;
    root -= root*root>value;
    float scale=rndb(__fdiv_rn(8192.f,rndb(float(root))));
    uint16_t codes[16];
    #pragma unroll
    for(int j=0;j<16;j++) {
        codes[j]=to_pair(rndb(float(values[j*2])*scale),rndb(float(values[j*2+1])*scale));
    }
    int row=b*640+line-2048;
    uint8_t* dst=factor ? f+(b*2048+line)*32 : e+row*32;
    #pragma unroll
    for(int h=0; h<2; ++h) {
        int i=8*h;
        reinterpret_cast<uint4*>(dst)[h]=make_uint4(
            codes[i]|(uint32_t(codes[i+1])<<16), codes[i+2]|(uint32_t(codes[i+3])<<16),
            codes[i+4]|(uint32_t(codes[i+5])<<16), codes[i+6]|(uint32_t(codes[i+7])<<16));
    }
    if(factor) {
        uint8_t* raw=(side_b ? f2 : f1) + b*32768+idx;
        #pragma unroll
        for(int j=0;j<16;j++) {
            raw[(2*j)*1024]=uint8_t(codes[j]);
            raw[(2*j+1)*1024]=uint8_t(codes[j]>>8);
        }
    } else {
        int outrow=b*(side_b ? 128 : 512)+idx;
        Row info = row_coefficients((side_b ? bst : ast)[outrow]);
        coeff[row] = info;
        (side_b ? gamma : alpha)[outrow]=to_bf(info.alpha);
        // B's old fixup stored -beta E2 only to negate it again.
        uint16_t* peel=(side_b ? v : u)+outrow*32;
        #pragma unroll
        for(int j=0;j<16;j++) {
            peel[2*j]=to_bf(info.beta*line_value(codes[j]));
            peel[2*j+1]=to_bf(info.beta*line_value(codes[j]>>8));
        }
    }
}

__device__ __forceinline__ uint32_t quant_word(char4 codes, float4 z, float scale, Row p) {
    float k=__fmul_rn(scale,p.alpha);
    float w0=__fmaf_rn(p.beta,z.x,__fmul_rn(k,float(codes.x)));
    float w1=__fmaf_rn(p.beta,z.y,__fmul_rn(k,float(codes.y)));
    float w2=__fmaf_rn(p.beta,z.z,__fmul_rn(k,float(codes.z)));
    float w3=__fmaf_rn(p.beta,z.w,__fmul_rn(k,float(codes.w)));
    uint32_t w=uint32_t(to_pair(w0,w1)) | (uint32_t(to_pair(w2,w3))<<16);
    // One shared strip coin for four contiguous columns. Force the top bit
    // before subtracting so adjacent byte lanes never exchange a borrow.
    uint32_t cutoff=(__float_as_uint(w0)&0x7000u)==0x7000u ? 0u : p.bound;
    uint32_t signs = (w|0x80808080u)-cutoff;
    uint32_t keep;
    asm("prmt.b32 %0, %1, %1, 0xBA98;" : "=r"(keep) : "r"(signs));
    return (w&keep) | (((w&0x87878787u)|p.replacement)&~keep);
}

__global__ void mix(const int8_t* ac, const uint16_t* asc,
                    const int8_t* bc, const uint16_t* bs,
                    const uint8_t* e, const uint8_t* f, const Row* coeff,
                    uint8_t* aout, uint8_t* bout) {
    __shared__ __align__(128) uint8_t sf[64*128], se[64*128];
    __shared__ __align__(16) float noise[64][68];
    int tid=threadIdx.x, lane=tid&31, warp=tid>>5, b=blockIdx.z;
    int row0=blockIdx.y*64, col0=blockIdx.x*64;
    bool side_b=row0>=512;
    int combined=b*640+row0;
    int row=(side_b ? b*128-512 : b*512)+row0;
    int line=tid/2, off=(tid&1)*16;
    int shared=smem_index(line,off);
    const uint8_t* fe=f+((b*2+int(side_b))*1024+col0)*32;
    *reinterpret_cast<uint4*>(sf+shared)=reinterpret_cast<const uint4*>(fe)[tid];
    *reinterpret_cast<uint4*>(se+shared)=reinterpret_cast<const uint4*>(e+combined*32)[tid];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    float z[32]={};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    wgmma(z,descriptor(sf),descriptor(se),0);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int i=0;i<32;i++) {
        int fc=warp*16+lane/4+8*((i/2)%2);
        int er=8*(i/4)+2*(lane%4)+(i%2);
        noise[er][fc]=z[i];
    }
    __syncthreads();
    const char4* codes=reinterpret_cast<const char4*>(side_b?bc:ac);
    uint32_t* out=reinterpret_cast<uint32_t*>(side_b?bout:aout);
    const uint16_t* scales=side_b?bs:asc;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int r=tid/16+i*8, group=tid%16;
        int word=(row+r)*256+col0/4+group;
        float4 products=reinterpret_cast<const float4*>(noise[r])[group];
        out[word]=quant_word(codes[word],products,from_bf(scales[word/2]),coeff[combined+r]);
    }
}

void batch_noise_cuda(std::vector<torch::Tensor> in, std::vector<torch::Tensor> out) {
    TORCH_CHECK(in.size()==8 && out.size()==11, "unexpected noising buffers");
    const c10::cuda::CUDAGuard guard(in[0].device());
    auto stream=at::cuda::getCurrentCUDAStream(in[0].get_device());
    const int b=int(in[0].size(0));
    // Inputs and allocation shapes are validated by the public Python wrapper.
    auto ua=[](torch::Tensor t){return reinterpret_cast<uint8_t*>(t.data_ptr());};
    auto us=[](torch::Tensor t){return reinterpret_cast<uint16_t*>(t.data_ptr());};
    draw<<<dim3(21,b),128,0,stream>>>(
        ua(in[6]),ua(in[7]),reinterpret_cast<float4*>(ua(in[4])),reinterpret_cast<float4*>(ua(in[5])),
        ua(out[8]),ua(out[9]),ua(out[6]),ua(out[7]),us(out[2]),us(out[3]),us(out[4]),us(out[5]),
        reinterpret_cast<Row*>(ua(out[10])));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mix<<<dim3(16,10,b),128,0,stream>>>(
        in[0].data_ptr<int8_t>(),us(in[1]),in[2].data_ptr<int8_t>(),us(in[3]),
        ua(out[8]),ua(out[9]),reinterpret_cast<Row*>(ua(out[10])),ua(out[0]),ua(out[1]));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
)


@lru_cache(maxsize=1)
def _extension():
    import os
    import sys

    from torch.utils.cpp_extension import load_inline

    os.environ["PATH"] = os.pathsep.join((os.path.dirname(sys.executable), "/usr/local/cuda/bin", os.environ["PATH"]))
    digest = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    return load_inline(
        name=f"packed_attention_noise_{digest}",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["batch_noise_cuda"],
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


def _validate(inputs):
    import torch

    ac = inputs[0]
    if not isinstance(ac, torch.Tensor) or ac.ndim != 3 or not 1 <= ac.size(0) <= 64:
        raise ValueError("expected 1..64 prefill requests")
    specs = (
        (torch.int8, (512, 1024)),
        (torch.bfloat16, (512, 128)),
        (torch.int8, (128, 1024)),
        (torch.bfloat16, (128, 128)),
        (torch.float32, (2048,)),
        (torch.float32, (512,)),
        (torch.uint8, (96,)),
        (torch.uint8, (32,)),
    )
    for i, (t, (dtype, tail)) in enumerate(zip(inputs, specs, strict=True)):
        if not isinstance(t, torch.Tensor) or t.dtype != dtype or t.shape != (ac.size(0), *tail):
            raise ValueError(f"bad noising input {i}, expected {dtype} [B,{tail}]")
        if t.device != ac.device or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("all inputs must be contiguous, 16-byte aligned and on one device")


def noise(ac, asc, bc, bs, a_stats, b_stats, a_keys, b_keys):
    """Build the packed product's Ready from exact row stats and fresh request keys."""
    import torch

    from .hopper import Ready

    inputs = (ac, asc, bc, bs, a_stats, b_stats, a_keys, b_keys)
    _validate(inputs)
    if not ac.is_cuda or torch.cuda.get_device_capability(ac.device) != (9, 0):
        raise ValueError("batched noising requires Hopper SM90")

    def alloc(*tail, dtype=torch.float8_e4m3fn):
        return torch.empty((ac.size(0), *tail), device=ac.device, dtype=dtype)

    bf = torch.bfloat16
    outputs = (
        alloc(512, 1024),
        alloc(128, 1024),
        alloc(512, 32, dtype=bf),
        alloc(128, 32, dtype=bf),
        alloc(512, dtype=bf),
        alloc(128, dtype=bf),
        alloc(32, 1024),
        alloc(32, 1024),
        alloc(640, 32),
        alloc(2048, 32),
        alloc(640, 4, dtype=torch.float32),
    )
    _extension().batch_noise_cuda(inputs, outputs)
    return Ready(*outputs[:8], a_keys[:, 64:96].clone(memory_format=torch.contiguous_format))
