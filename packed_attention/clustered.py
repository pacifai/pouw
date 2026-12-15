"""OPTIONAL eight-CTA Hopper cluster variant of fused_wgmma.launch.

Same API/shapes and numerical caveats as fused_wgmma. Each cluster owns one
64-row prefill group; CTA rank h computes head h's WGMMA, correction, softmax
and PV. Rank zero reads all eight raw windows from distributed shared memory
in ascending head order, performs the original FP32 RN promotions, and hashes
the resulting proof tiles. A final cluster barrier keeps every peer's shared
storage alive until those reads finish. No global raw-window buffer exists.

This is an unvalidated experimental alternative, not a default. Requires SM90a
and support for portable 8-CTA clusters. Uses 67,584 bytes of shared memory per
CTA (540,672 bytes per cluster), so increased parallelism can cost occupancy.
Warm one actual launch before graph capture. Gate proof totals/hashes bitwise
against wgmma.launch, then attention numerically, before any timing claim.
"""

import hashlib
from functools import lru_cache

from . import fused_wgmma as _base


def _once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("fused_wgmma source changed; clustered transformation needs review")
    return source.replace(old, new, 1)


_CPP = _base._CPP
_CUDA = "#include <cooperative_groups.h>\n" + _base._CUDA
_CUDA = _once(_CUDA, "__global__ void fused_kernel(", "__global__ void __cluster_dims__(8,1,1) fused_kernel(")
_CUDA = _once(
    _CUDA,
    "const int batch=blockIdx.z, row0=blockIdx.y*64;",
    "const int batch=blockIdx.z, row0=blockIdx.y*64;\n"
    "    auto cluster=cooperative_groups::this_cluster();\n"
    "    const int head=int(cluster.block_rank());",
)
_CUDA = _once(_CUDA, "for(int head=0;head<8;++head) {", "{")
_CUDA = _once(_CUDA, "dim3(1,8,unsigned(batch))", "dim3(8,8,unsigned(batch))")

_START = "    // Reuse score scratch only after all attention work has consumed it."
_END = "\nstd::vector<torch::Tensor> fused_launch("
if _CUDA.count(_START) != 1 or _CUDA.count(_END) != 1:
    raise RuntimeError("fused_wgmma proof epilogue changed; review clustered variant")
_begin, _end = _CUDA.index(_START), _CUDA.index(_END)
_CUDA = (
    _CUDA[:_begin]
    + r"""
    // Publish this head's raw, canonicalized FP8 window only after its
    // attention readout is finished. Peer lifetime is protected by both
    // cluster barriers, not merely a rank-zero CTA barrier.
    #pragma unroll
    for(int half=0;half<2;++half) {
        #pragma unroll
        for(int i=0;i<32;++i) {
            const int row=warp*16+lane/4+8*((i/2)%2);
            const int col=half*64+8*(i/4)+2*(lane%4)+i%2;
            scores[row*128+col]=total[half*32+i];
        }
    }
    cluster.sync();
    if(head==0) {
        // Each thread owns disjoint output cells. It may overwrite its own
        // rank-zero cells after reading them; no other thread reads them.
        #pragma unroll
        for(int half=0;half<2;++half) {
            #pragma unroll
            for(int i=0;i<32;++i) {
                const int row=warp*16+lane/4+8*((i/2)%2);
                const int col=half*64+8*(i/4)+2*(lane%4)+i%2;
                float sum=0.f;
                #pragma unroll
                for(int source_head=0;source_head<8;++source_head) {
                    const float* peer=cluster.map_shared_rank(scores,source_head);
                    sum=__fadd_rn(sum,peer[row*128+col]);
                    if(sum==0.f) sum=0.f;
                }
                scores[row*128+col]=sum;
                totals[(int64_t(batch)*512+row0+row)*128+col]=sum;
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
    // No rank may exit while rank zero still reads its DSM allocation.
    cluster.sync();
}
"""
    + _CUDA[_end:]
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
        name=f"packed_clustered_wgmma_{digest}",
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
    return _base._launch(_extension, a, b, key, left, right, inv_a, inv_b, v)
