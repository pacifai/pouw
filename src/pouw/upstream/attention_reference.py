"""CPU layout prototype, not a proof system or an authenticated attention backend.

The callback computes the actual QK/PV products consumed by the forward pass.
Float64 tests establish layout and masking only; they do not establish FP8
equivalence, Pearl admissibility, or provenance of dynamic operands.
"""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class Product:
    kind: str
    kv_head: int
    first_row: int
    rows: int
    m: int
    n: int
    k: int
    useful_macs: int

    @property
    def launched_macs(self) -> int:
        return self.m * self.n * self.k


def _round_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def plan_attention(
    query_tokens: int,
    kv_tokens: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    max_rows: int = 8192,
) -> tuple[Product, ...]:
    for n in (query_tokens, kv_tokens, query_heads, kv_heads, head_dim, max_rows):
        if type(n) is not int or n <= 0:
            raise ValueError("dimensions must be positive integers")
    if query_tokens > kv_tokens or query_heads % kv_heads or max_rows % 64:
        raise ValueError("invalid causal GQA shape or row bucket")
    qk_k = max(1024, _round_up(head_dim, 512))
    pv_k = max(1024, _round_up(kv_tokens, 512))
    if max(qk_k, pv_k) > 42496:
        raise ValueError("outside the existing Hopper 4x64 witness bound")
    qk_n, pv_n = _round_up(kv_tokens, 64), _round_up(head_dim, 64)
    if max(qk_n, pv_n) >= 1 << 24:
        raise ValueError("outside the existing proof dimension bound")
    rows = query_tokens * (query_heads // kv_heads)
    products = []
    for kv_head in range(kv_heads):
        for first in range(0, rows, max_rows):
            count = min(max_rows, rows - first)
            m = _round_up(count, 64)
            valid_pairs = sum(kv_tokens - query_tokens + row % query_tokens + 1 for row in range(first, first + count))
            useful = valid_pairs * head_dim
            products.extend(
                (
                    Product("qk", kv_head, first, count, m, qk_n, qk_k, useful),
                    Product("pv", kv_head, first, count, m, pv_n, pv_k, useful),
                )
            )
    return tuple(products)


def _pad(x: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    padded = torch.zeros((rows, columns), dtype=x.dtype, device=x.device)
    padded[: x.shape[0], : x.shape[1]] = x
    return padded


def native_matmul(product: Product, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """B uses Pearl's n-by-k storage convention."""
    return a @ b.T


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    matmul: Callable[[Product, torch.Tensor, torch.Tensor], torch.Tensor] = native_matmul,
    *,
    max_rows: int = 8192,
) -> torch.Tensor:
    if any(t.device.type != "cpu" or t.dtype != torch.float64 or t.ndim != 3 for t in (query, key, value)):
        raise ValueError("this reference accepts CPU float64 rank-three tensors only")
    q, heads, dim = query.shape
    length, kv_heads, key_dim = key.shape
    if value.shape != key.shape or key_dim != dim:
        raise ValueError("Q/K/V shapes disagree")
    if not all(torch.isfinite(t).all() for t in (query, key, value)):
        raise ValueError("nonfinite attention operand")
    products = plan_attention(q, length, heads, kv_heads, dim, max_rows)
    group = heads // kv_heads
    result = torch.empty_like(query)
    grouped_results = [torch.empty((group * q, dim), dtype=query.dtype) for _ in range(kv_heads)]

    def call(product: Product, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        answer = matmul(product, _pad(a, product.m, product.k), _pad(b, product.n, product.k))
        if answer.shape != (product.m, product.n) or answer.dtype != query.dtype:
            raise ValueError("matmul callback returned an incompatible result")
        if not torch.isfinite(answer).all():
            raise ValueError("nonfinite matmul result")
        return answer[: product.rows]

    for qk, pv in zip(products[::2], products[1::2], strict=True):
        h, first, rows = qk.kv_head, qk.first_row, qk.rows
        packed_q = query[:, h * group : (h + 1) * group].transpose(0, 1).reshape(group * q, dim)
        scores = call(qk, packed_q[first : first + rows], key[:, h])[:, :length] / dim**0.5
        positions = torch.arange(first, first + rows) % q + length - q
        scores.masked_fill_(torch.arange(length)[None, :] > positions[:, None], -torch.inf)
        probabilities = torch.softmax(scores, dim=-1)
        out = call(pv, probabilities, value[:, h].T)[:, :dim]
        grouped_results[h][first : first + rows] = out
    for h, out in enumerate(grouped_results):
        result[:, h * group : (h + 1) * group] = out.reshape(group, q, dim).transpose(0, 1)
    return result


def update_cache(cache, key, value, slots):
    if cache.ndim != 4 or key.ndim != 3 or value.shape != key.shape:
        raise ValueError("invalid cache or update shape")
    blocks, heads, block_size, two_dim = cache.shape
    if two_dim != 2 * key.shape[2] or heads != key.shape[1] or len(slots) > key.shape[0]:
        raise ValueError("cache and update dimensions disagree")
    live = [slot for slot in slots if slot != -1]
    if len(live) != len(set(live)) or any(type(s) is not int or not 0 <= s < blocks * block_size for s in live):
        raise ValueError("invalid or duplicate live cache slot")
    for row, slot in enumerate(slots):
        if slot == -1:
            continue
        block, offset = divmod(slot, block_size)
        cache[block, :, offset, : two_dim // 2] = key[row]
        cache[block, :, offset, two_dim // 2 :] = value[row]


def dispatch(query, cache, query_start_loc, seq_lens, block_table, matmul=native_matmul):
    if query.ndim != 3 or cache.ndim != 4:
        raise ValueError("invalid query/cache rank")
    blocks, heads, block_size, two_dim = cache.shape
    if two_dim != 2 * query.shape[-1] or query.shape[1] % heads:
        raise ValueError("query and cache dimensions disagree")
    if len(query_start_loc) != len(seq_lens) + 1 or len(block_table) != len(seq_lens):
        raise ValueError("metadata dimensions disagree")
    if not query_start_loc or query_start_loc[0] != 0 or query_start_loc[-1] > len(query):
        raise ValueError("invalid query boundaries")
    out = torch.zeros_like(query)
    for request, length in enumerate(seq_lens):
        start, end = query_start_loc[request : request + 2]
        if (
            any(type(x) is not int for x in (start, end, length))
            or not 0 <= start < end <= len(query)
            or end - start > length
        ):
            raise ValueError("invalid request boundaries")
        count = (length + block_size - 1) // block_size
        physical = block_table[request][:count]
        if len(physical) != count or any(type(b) is not int or not 0 <= b < blocks for b in physical):
            raise ValueError("invalid physical block mapping")
        if len(set(physical)) != len(physical):
            raise ValueError("one request cannot repeat a physical block")
        kv = cache[physical].permute(0, 2, 1, 3).reshape(count * block_size, heads, two_dim)[:length]
        key, value = kv.split(two_dim // 2, dim=-1)
        out[start:end] = attention(query[start:end], key, value, matmul=matmul)
    return out
