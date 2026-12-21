// Hopper BF16 diagnostic. The native accumulator is only read at checkpoint boundaries.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

// Same single-block primitive as packed_attention/wgmma.py in the full-coverage study.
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

using bf16 = __nv_bfloat16;

// One warp group computes W X^T, with 64 output features and Rows tokens.
// Both inputs have K-major, unswizzled 16-byte vectors in shared memory.
__device__ __forceinline__ int index_k64(int row, int k) {
    return (row/8)*512 + (k/8)*64 + (row%8)*8 + k%8;
}

__device__ __forceinline__ uint64_t descriptor(const bf16* tile) {
    uint64_t start = __cvta_generic_to_shared(tile);
    return ((start >> 4) & 0x3fffull) | (uint64_t(128/16) << 16) | (uint64_t(1024/16) << 32);
}

template<int Rows>
__device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b, int accumulate) {
    if constexpr (Rows == 8) {
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %6, 0; "
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "l"(a), "l"(b), "r"(accumulate) : "memory");
    }
    else if constexpr (Rows == 16) {
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %10, 0; "
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
              "+f"(d[6]), "+f"(d[7])
            : "l"(a), "l"(b), "r"(accumulate) : "memory");
    }
    else if constexpr (Rows == 64) {
        asm volatile(
            "{ .reg .pred p; setp.ne.b32 p, %34, 0; "
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
              "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
              "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
              "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
              "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
              "+f"(d[30]), "+f"(d[31])
            : "l"(a), "l"(b), "r"(accumulate) : "memory");
    }
}

template<int Count>
__device__ __forceinline__ void fence_regs(float (&acc)[Count]) {
    #pragma unroll
    for (int i=0; i<Count; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
}

template<int Rows>
__device__ __forceinline__ void stage(bf16* dst, const bf16* src, int live, int k) {
    #pragma unroll
    for (int j=threadIdx.x; j<Rows*8; j+=128) {
        int row=j/8, col=(j%8)*8;
        uint4 data = make_uint4(0,0,0,0);
        if (row<live) data = *reinterpret_cast<const uint4*>(src + int64_t(row)*k + col);
        *reinterpret_cast<uint4*>(dst+index_k64(row,col)) = data;
    }
}

__device__ __forceinline__ uint32_t fold(uint32_t state, uint32_t bits) {
    return rotl32(state*0x9E3779B1u + bits, 13);
}

template<int Rows, int Period, typename Output>
__global__ void product(const bf16* x, const bf16* w, Output* y, uint32_t* messages, int m, int n, int k) {
    __shared__ __align__(128) bf16 left[64*64], right[Rows*64];
    __shared__ uint32_t words[Rows*64];
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int base=blockIdx.y*Rows, feature=blockIdx.x*64;
    const int live=min(Rows,m-base);
    x+=int64_t(base)*k;
    w+=int64_t(feature)*k;
    constexpr int count=Rows/2;
    float acc[count]={};
    uint32_t history[count]={};
    for (int start=0; start<k; start+=64) {
        stage<64>(left,w+start,64,k);
        stage<Rows>(right,x+start,live,k);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int offset=0; offset<64; offset+=16) {
            if (offset==0 || Period==16 || (Period==32 && offset==32)) {
                fence_regs(acc);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            }
            mma<Rows>(acc,descriptor(left+offset*8),descriptor(right+offset*8),start+offset);
            const int end=start+offset+16;
            if (offset==48 || Period==16 || (Period==32 && offset==16)) {
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                fence_regs(acc);
                if constexpr (Period!=0) {
                    if (end%Period==0 || end==k) {
                        #pragma unroll
                        for (int i=0; i<count; ++i)
                            history[i]=fold(history[i],__float_as_uint(acc[i]));
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<count; ++i) {
        const int row=(i/4)*8+(lane%4)*2+i%2;
        const int col=warp*16+lane/4+8*((i/2)%2);
        if (row<live) {
            const int64_t index=int64_t(base+row)*n+feature+col;
            if constexpr (std::is_same_v<Output,float>) y[index]=acc[i];
            else y[index]=__float2bfloat16_rn(acc[i]);
        }
        if constexpr (Period!=0) words[row*64+col]=row<live?history[i]:0;
    }
    if constexpr (Period!=0) {
        __syncthreads();
        for (int j=tid; j<((live+3)/4)*16; j+=128) {
            uint32_t state=0;
            #pragma unroll
            for (int i=0; i<16; ++i) state=fold(state,words[j*16+i]);
            int64_t tile=int64_t(base/4+j/16)*(n/64)+blockIdx.x;
            messages[tile*16+j%16]=state;
        }
    }
}

__global__ void finish(const uint32_t* messages, const uint8_t* key, uint8_t* digest, int tiles) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<tiles) blake3_64(messages+int64_t(i)*16,key,digest+int64_t(i)*32);
}

template<int Rows>
static int dispatch(const bf16* x, const bf16* w, bf16* y, uint32_t* messages,
                    int m, int n, int k, int period, cudaStream_t stream) {
    dim3 grid(n/64,(m+Rows-1)/Rows);
    #define PERIOD(P) case P: product<Rows,P,bf16><<<grid,128,0,stream>>>(x,w,y,messages,m,n,k); break
    switch (period) {
        PERIOD(0); PERIOD(16); PERIOD(32); PERIOD(64); PERIOD(128); PERIOD(256); PERIOD(512);
        default: return cudaErrorInvalidValue;
    }
    #undef PERIOD
    return cudaGetLastError();
}

extern "C" int launch(const bf16* x, const bf16* w, bf16* y, uint32_t* messages,
                      const uint8_t* key, uint8_t* digest, int m, int n, int k, int period, cudaStream_t stream) {
    if (m<=0 || n<=0 || k<=0 || n%64 || k%64) return cudaErrorInvalidValue;
    const auto run = m<=8 ? dispatch<8> : (m<=16 ? dispatch<16> : dispatch<64>);
    int status=run(x,w,y,messages,m,n,k,period,stream);
    if (status || !period) return status;
    int tiles=((m+3)/4)*(n/64);
    finish<<<(tiles+127)/128,128,0,stream>>>(messages,key,digest,tiles);
    return cudaGetLastError();
}

template<int Rows>
static int dispatch_fp32(const bf16* x, const bf16* w, float* y, int m, int n, int k, cudaStream_t stream) {
    dim3 grid(n/64,(m+Rows-1)/Rows);
    product<Rows,0,float><<<grid,128,0,stream>>>(x,w,y,nullptr,m,n,k);
    return cudaGetLastError();
}

extern "C" int launch_fp32(const bf16* x, const bf16* w, float* y, int m, int n, int k, cudaStream_t stream) {
    if (m<=0 || n<=0 || k<=0 || n%64 || k%64) return cudaErrorInvalidValue;
    const auto run = m<=8 ? dispatch_fp32<8> : (m<=16 ? dispatch_fp32<16> : dispatch_fp32<64>);
    return run(x,w,y,m,n,k,stream);
}
