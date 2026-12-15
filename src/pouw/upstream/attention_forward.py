"""Opt-in eager attention forward using actual dynamic Pearl QK/PV outputs.

This is an unregistered prototype for the vLLM 0.28 FlashAttention interface.
It supports decoder GQA, BF16 KV cache, and no context parallelism, window,
softcap, sinks, cascade attention, or output quantization. Unsupported modes
raise. Numerical equivalence and GPU execution have not yet been validated.
"""

import torch

from .attention_reference import plan_attention


def _pad(x, rows, columns):
    result = torch.zeros((rows, columns), dtype=x.dtype, device=x.device)
    result[: x.shape[0], : x.shape[1]] = x
    return result


def _checked_output(result, product, query):
    if not isinstance(result, torch.Tensor) or result.shape != (product.m, product.n):
        raise ValueError(f"{product.kind.upper()} callback output shape mismatch")
    if result.dtype != query.dtype or result.device != query.device:
        raise ValueError(f"{product.kind.upper()} callback output dtype/device mismatch")
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"nonfinite {product.kind.upper()} callback output")
    return result


def grouped_attention(query, key, value, matmul, scale, max_rows=8192):
    """Tensor implementation also exercised on CPU with a native test callback."""
    q, heads, dim = query.shape
    length, kv_heads, key_dim = key.shape
    if (
        value.shape != key.shape
        or key_dim != dim
        or any(x.dtype != query.dtype or x.device != query.device for x in (key, value))
    ):
        raise ValueError("incompatible Q/K/V")
    products = plan_attention(q, length, heads, kv_heads, dim, max_rows)
    group = heads // kv_heads
    out = torch.empty_like(query)
    for kv_head in range(kv_heads):
        packed = query[:, kv_head * group : (kv_head + 1) * group].transpose(0, 1).reshape(q * group, dim)
        result = torch.empty_like(packed)
        for qk, pv in zip(products[::2], products[1::2], strict=True):
            if qk.kv_head != kv_head:
                continue
            first, rows = qk.first_row, qk.rows
            scores = matmul(qk, _pad(packed[first : first + rows], qk.m, qk.k), _pad(key[:, kv_head], qk.n, qk.k))
            scores = _checked_output(scores, qk, query)
            scores = scores[:rows, :length].float() * scale
            positions = torch.arange(first, first + rows, device=query.device) % q + length - q
            scores.masked_fill_(torch.arange(length, device=query.device)[None, :] > positions[:, None], -torch.inf)
            probabilities = scores.softmax(dim=-1).to(query.dtype)
            values = matmul(pv, _pad(probabilities, pv.m, pv.k), _pad(value[:, kv_head].T, pv.n, pv.k))
            values = _checked_output(values, pv, query)
            result[first : first + rows] = values[:rows, :dim]
        out[:, kv_head * group : (kv_head + 1) * group] = result.reshape(group, q, dim).transpose(0, 1)
    return out


class HopperAttentionForward:
    def __init__(
        self,
        matmul,
        *,
        num_heads,
        num_kv_heads,
        head_size,
        scale,
        cache_updater,
        profile_allowed=lambda: False,
        attn_type="decoder",
        alibi_slopes=None,
        sliding_window=None,
        logits_soft_cap=None,
        sinks=None,
        kv_sharing_target_layer_name=None,
        kv_cache_dtype="auto",
        dcp_world_size=1,
        pcp_world_size=1,
    ):
        if attn_type != "decoder":
            raise ValueError("only decoder attention is supported")
        for name, value in (
            ("alibi_slopes", alibi_slopes),
            ("sliding_window", sliding_window),
            ("logits_soft_cap", logits_soft_cap),
            ("sinks", sinks),
            ("kv_sharing_target_layer_name", kv_sharing_target_layer_name),
        ):
            if value is not None:
                raise ValueError(f"{name} is unsupported")
        if kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("only BF16 KV cache is supported")
        if any(type(size) is not int or size != 1 for size in (dcp_world_size, pcp_world_size)):
            raise ValueError("context parallelism is unsupported")
        self.matmul = matmul
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.scale = scale
        self.cache_updater = cache_updater
        self.profile_allowed = profile_allowed

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        return self.cache_updater(layer, key, value, kv_cache, slot_mapping)

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None
    ):
        if output_scale is not None or output_block_scale is not None:
            raise ValueError("output quantization is unsupported")
        if attn_metadata is None:
            if self.profile_allowed():
                return output.zero_()
            raise ValueError("missing attention metadata outside explicit profiling")
        if getattr(attn_metadata, "causal", None) is not True:
            raise ValueError("only scalar causal=True attention is supported")
        if getattr(attn_metadata, "use_cascade", False) is not False:
            raise ValueError("cascade attention is unsupported")
        for name in (
            "max_dcp_context_kv_len",
            "dcp_context_kv_lens",
            "mm_prefix_query_range_tensor",
            "rswa_prefix_lens",
            "rswa_window",
            "rswa_window_tensor",
        ):
            if getattr(attn_metadata, name, None) is not None:
                raise ValueError(f"{name} is unsupported")
        if (
            query.dtype != torch.bfloat16
            or kv_cache.dtype != torch.bfloat16
            or query.device != kv_cache.device
            or not query.is_cuda
        ):
            raise ValueError("requires same-device CUDA BF16 query and KV cache")
        if torch.cuda.get_device_capability(query.device)[0] != 9:
            raise ValueError("requires Hopper")
        if (
            query.shape[1:] != (self.num_heads, self.head_size)
            or kv_cache.ndim != 4
            or kv_cache.shape[1] != self.num_kv_heads
            or kv_cache.shape[-1] != 2 * self.head_size
        ):
            raise ValueError("unexpected vLLM query/cache layout")
        if output.dtype != query.dtype or output.device != query.device or not output.is_contiguous():
            raise ValueError("incompatible attention output buffer")
        starts = attn_metadata.query_start_loc.cpu().tolist()
        lengths = attn_metadata.seq_lens.cpu().tolist()
        tables = attn_metadata.block_table.cpu().tolist()
        actual = attn_metadata.num_actual_tokens
        if (
            len(starts) != len(lengths) + 1
            or len(tables) != len(lengths)
            or starts[0] != 0
            or starts[-1] != actual
            or actual > len(query)
        ):
            raise ValueError("invalid vLLM attention metadata")
        output_view = output.view(-1, self.num_heads, self.head_size)
        if len(output_view) < actual:
            raise ValueError("attention output buffer is too small")
        for request, length in enumerate(lengths):
            first, end = starts[request : request + 2]
            if not 0 <= first < end <= actual or end - first > length:
                raise ValueError("invalid causal request bounds")
            count = (length + kv_cache.shape[2] - 1) // kv_cache.shape[2]
            blocks = tables[request][:count]
            if len(blocks) != count or len(set(blocks)) != count or any(not 0 <= b < len(kv_cache) for b in blocks):
                raise ValueError("invalid paged-cache mapping")
            indices = torch.tensor(blocks, dtype=torch.long, device=query.device)
            cached = (
                kv_cache.index_select(0, indices)
                .permute(0, 2, 1, 3)
                .reshape(-1, self.num_kv_heads, 2 * self.head_size)[:length]
            )
            cached_key, cached_value = cached.split(self.head_size, dim=-1)
            output_view[first:end] = grouped_attention(
                query[first:end], cached_key, cached_value, self.matmul, self.scale
            )
        return output
