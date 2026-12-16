"""Fused correction, causal softmax and PV for 128-token Hopper prefills.

This consumes the authenticated kernel's raw per-head windows; it neither
changes nor reconstructs proof totals or hashes. Its two BF16 rounding points
match hopper.recover and benchmark.readout. Reduction order and exponential
implementation can differ from PyTorch, so numerical validation is required;
bitwise output/logit equivalence is not promised.

Inputs (all on one SM90 CUDA device):
    local: FP32 [B,8,512,128]
    left:  BF16 [B,8,512,64]
    right: BF16 [B,8,128,64]
    inv_a: FP32 [B,8,512] or [B,1,512]
    inv_b: FP32 [B,8,128] or [B,1,128]
    v:     BF16 [B,128,8,128]
Output: BF16 [B,32,128,128], in benchmark.readout's head-major order.

The input strides may be noncontiguous, including broadcast strides. Inputs
must be finite, with finite recovered scores; this precondition is checked by
the caller's untimed accuracy gate, without a synchronization in this launch.
Warm up one invocation before CUDA graph capture. Forward inference only.
"""

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _readout_kernel(
        LOCAL,
        LEFT,
        RIGHT,
        INV_A,
        INV_B,
        VALUE,
        OUT,
        X0: tl.constexpr,
        X1: tl.constexpr,
        X2: tl.constexpr,
        X3: tl.constexpr,
        L0: tl.constexpr,
        L1: tl.constexpr,
        L2: tl.constexpr,
        L3: tl.constexpr,
        R0: tl.constexpr,
        R1: tl.constexpr,
        R2: tl.constexpr,
        R3: tl.constexpr,
        A0: tl.constexpr,
        A1: tl.constexpr,
        A2: tl.constexpr,
        B0: tl.constexpr,
        B1: tl.constexpr,
        B2: tl.constexpr,
        V0: tl.constexpr,
        V1: tl.constexpr,
        V2: tl.constexpr,
        V3: tl.constexpr,
        BM: tl.constexpr,
        TOKEN_MAJOR: tl.constexpr,
    ):
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        key = tl.arange(0, 128)
        rank = tl.arange(0, 64)
        dim = tl.arange(0, 128)

        left = tl.load(LEFT + batch * L0 + head * L1 + row[:, None] * L2 + rank[None, :] * L3)
        right_t = tl.load(RIGHT + batch * R0 + head * R1 + rank[:, None] * R3 + key[None, :] * R2)
        correction = tl.dot(left, right_t, out_dtype=tl.float32, input_precision="ieee")
        local = tl.load(LOCAL + batch * X0 + head * X1 + row[:, None] * X2 + key[None, :] * X3)
        inv_a = tl.load(INV_A + batch * A0 + head * A1 + row * A2)
        inv_b = tl.load(INV_B + batch * B0 + head * B1 + key * B2)
        # Match the separate FP32 add/multiply steps and the BF16 score output.
        raw = local + correction
        scaled = (raw * inv_a[:, None]) * inv_b[None, :]
        score = scaled.to(tl.bfloat16).to(tl.float32) * 0.08838834764831845

        # Packed row = 4 * token + query-head-within-KV-group.
        token = row // 4
        score = tl.where(key[None, :] <= token[:, None], score, -float("inf"))
        largest = tl.max(score, axis=1)
        exponential = tl.exp(score - largest[:, None])
        probability = exponential / tl.sum(exponential, axis=1)[:, None]
        # benchmark.readout casts the FP32 softmax probabilities to V's BF16.
        probability_bf16 = probability.to(tl.bfloat16)
        value = tl.load(VALUE + batch * V0 + key[:, None] * V1 + head * V2 + dim[None, :] * V3)
        output = tl.dot(probability_bf16, value, out_dtype=tl.float32, input_precision="ieee")
        output_head = 4 * head + row % 4
        if TOKEN_MAJOR:
            offset = ((batch * 128 + token[:, None]) * 32 + output_head[:, None]) * 128 + dim[None, :]
        else:
            offset = ((batch * 32 + output_head[:, None]) * 128 + token[:, None]) * 128 + dim[None, :]
        tl.store(OUT + offset, output.to(tl.bfloat16))


def _check_shapes(shapes):
    """Metadata-only shape contract, also testable without Torch or CUDA."""
    local, left, right, inv_a, inv_b, value = (tuple(s) for s in shapes)
    if len(local) != 4 or local[1:] != (8, 512, 128) or not 1 <= local[0] <= 1024:
        raise ValueError("local must have shape [B,8,512,128], B in 1..1024")
    batch = local[0]
    expected = ((batch, 8, 512, 64), (batch, 8, 128, 64), (batch, 128, 8, 128))
    if (left, right, value) != expected:
        raise ValueError("left/right/v must be [B,8,512,64], [B,8,128,64], [B,128,8,128]")
    if inv_a not in ((batch, 1, 512), (batch, 8, 512)):
        raise ValueError("inv_a must have shape [B,1 or 8,512]")
    if inv_b not in ((batch, 1, 128), (batch, 8, 128)):
        raise ValueError("inv_b must have shape [B,1 or 8,128]")
    return batch


def fused_readout(local, left, right, inv_a, inv_b, v, *, token_major=False):
    """Launch one fused kernel and return BF16 [B,32,128,128].

    Use inv_a = reciprocal(alpha)[:,None,:] and inv_b =
    reciprocal(gamma)[:,None,:], multiplied by sa and sb when balancing is
    enabled, exactly as in hopper.recover. No inference fallback is performed.
    This is only full causal t=n=128 prefill; decode/prefix masks are rejected
    by the fixed shape contract. Values are supplied after their usual model
    projection, without KV-head repetition. token_major writes directly into
    the next layer's layout, returning a head-major view with identical shape.
    """
    import torch

    tensors = (local, left, right, inv_a, inv_b, v)
    names = ("local", "left", "right", "inv_a", "inv_b", "v")
    dtypes = (torch.float32, torch.bfloat16, torch.bfloat16, torch.float32, torch.float32, torch.bfloat16)
    for name, tensor, dtype in zip(names, tensors, dtypes, strict=True):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be on CUDA")
        if tensor.requires_grad:
            raise ValueError("fused_readout is inference-only")
    batch = _check_shapes(t.shape for t in tensors)
    if any(t.device != local.device for t in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if torch.cuda.get_device_capability(local.device) != (9, 0):
        raise ValueError("Hopper SM90 is required")
    if triton is None:
        raise RuntimeError("Triton is required for fused_readout")
    # The broadcast-head stride is zero even when the caller supplies a
    # singleton dimension with an arbitrary nonzero metadata stride.
    a_stride = (inv_a.stride(0), inv_a.stride(1) if inv_a.shape[1] == 8 else 0, inv_a.stride(2))
    b_stride = (inv_b.stride(0), inv_b.stride(1) if inv_b.shape[1] == 8 else 0, inv_b.stride(2))
    with torch.cuda.device(local.device):
        shape = (batch, 128, 32, 128) if token_major else (batch, 32, 128, 128)
        output = torch.empty(shape, device=local.device, dtype=torch.bfloat16)
        _readout_kernel[(32, 8, batch)](
            local,
            left,
            right,
            inv_a,
            inv_b,
            v,
            output,
            *local.stride(),
            *left.stride(),
            *right.stride(),
            *a_stride,
            *b_stride,
            *v.stride(),
            BM=16,
            TOKEN_MAJOR=token_major,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return output.transpose(1, 2) if token_major else output
