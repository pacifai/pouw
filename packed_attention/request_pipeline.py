"""Double-buffer loads for per-request dense products. Keep the exact reduction and hashes."""

_LOAD = r"""
__device__ __forceinline__ void fetch_pair(Byte *bank, const Byte *a, const Byte *b,
        int row0, int col0, int K, int head, int tid) {
    #pragma unroll
    for (int j=tid; j<512; j+=128) {
        int row=j/8, k=(j%8)*16;
        unsigned dst=__cvta_generic_to_shared(bank+smem_index(row,k));
        const Byte *x=a+int64_t(row0+row)*K+head*128+k;
        const Byte *y=b+int64_t(col0+row)*K+head*128+k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst),"l"(x) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst+8192),"l"(y) : "memory");
    }
}
"""

_BODY = r"""
    fetch_pair(storage,a,b,row0,col0,K,0,tid);
    asm volatile("cp.async.commit_group;" ::: "memory");
    #pragma unroll 1
    for(int head=0;head<K/128;++head) {
        Byte *sa=storage+16384*(head&1), *sb=sa+8192;
        if (head+1<K/128)
            fetch_pair(storage+16384*((head+1)&1),a,b,row0,col0,K,head+1,tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
"""


def pipeline(src):
    start = src.index("__global__ void dense_kernel(")
    kernel = src[start:].replace("dense_kernel", "pipeline_kernel").replace("T> dense(", "T> pipeline(")
    left = kernel.index("    __shared__ __align__(128)")
    right = kernel.index("    __shared__ uint32_t tile_messages")
    kernel = (
        kernel[:left]
        + """
    __shared__ __align__(128) Byte storage[32768];
    float *tile_total = reinterpret_cast<float*>(storage);
"""
        + kernel[right:]
    )
    left = kernel.index("    #pragma unroll 1\n    for(int head=0;head<K/128;++head)")
    right = kernel.index('        asm volatile("fence.proxy.async.shared::cta;', left)
    kernel = kernel[:left] + _BODY + kernel[right:]
    if kernel.count("T> pipeline(") != 1 or "load(sa" in kernel or "load(sb" in kernel:
        raise RuntimeError("incompatible source for pipelined loads")
    return _LOAD + kernel
