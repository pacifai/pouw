import unittest

import torch

from pouw.upstream.attention_reference import attention, dispatch, native_matmul, plan_attention, update_cache


def direct_attention(q, k, v):
    tokens, heads, dim = q.shape
    length, kv_heads, _ = k.shape
    out = torch.empty_like(q)
    for head in range(heads):
        kv_head = head // (heads // kv_heads)
        for row in range(tokens):
            end = length - tokens + row + 1
            scores = q[row, head] @ k[:end, kv_head].T / dim**0.5
            out[row, head] = scores.softmax(-1) @ v[:end, kv_head]
    return out


class AttentionReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def tensors(self, q, length, heads=8, kv_heads=2, dim=128):
        return (
            torch.randn(q, heads, dim, dtype=torch.float64),
            torch.randn(length, kv_heads, dim, dtype=torch.float64),
            torch.randn(length, kv_heads, dim, dtype=torch.float64),
        )

    def test_prefill_decode_cached_prefix_and_gqa(self):
        for q, length, heads, kv_heads in [(7, 7, 4, 4), (1, 17, 8, 2), (5, 19, 8, 2)]:
            with self.subTest(q=q, length=length, heads=heads, kv_heads=kv_heads):
                tensors = self.tensors(q, length, heads, kv_heads)
                torch.testing.assert_close(attention(*tensors), direct_attention(*tensors), rtol=1e-12, atol=1e-12)

    def test_chunking_does_not_cross_causal_positions(self):
        tensors = self.tensors(33, 39)
        torch.testing.assert_close(attention(*tensors, max_rows=64), direct_attention(*tensors), rtol=1e-12, atol=1e-12)

    def test_callback_outputs_are_the_forward_outputs(self):
        tensors = self.tensors(2, 5)
        called = []

        def altered(product, a, b):
            called.append(product.kind)
            out = native_matmul(product, a, b)
            return out + 2 if product.kind == "pv" else out

        torch.testing.assert_close(attention(*tensors, matmul=altered), attention(*tensors) + 2)
        self.assertEqual(called, ["qk", "pv", "qk", "pv"])

    def test_padding_is_zero_and_not_credited(self):
        tensors = self.tensors(1, 17)

        def inspect(product, a, b):
            self.assertEqual(a.shape, (product.m, product.k))
            self.assertEqual(b.shape, (product.n, product.k))
            self.assertTrue(torch.count_nonzero(a[product.rows :]) == 0)
            self.assertLess(product.useful_macs, product.launched_macs)
            if product.kind == "qk":
                self.assertTrue(torch.count_nonzero(a[:, 128:]) == 0)
                self.assertTrue(torch.count_nonzero(b[:, 128:]) == 0)
            else:
                self.assertTrue(torch.count_nonzero(a[:, 17:]) == 0)
                self.assertTrue(torch.count_nonzero(b[:, 17:]) == 0)
            return native_matmul(product, a, b)

        attention(*tensors, matmul=inspect)

    def test_real_causal_work_is_counted_once(self):
        for q, length in [(2048, 2048), (1, 2048), (64, 2112)]:
            plan = plan_attention(q, length, 32, 8, 128)
            expected = 2 * 32 * 128 * (q * (length - q) + q * (q + 1) // 2)
            self.assertEqual(sum(p.useful_macs for p in plan), expected)
            self.assertTrue(all(p.m % 64 == p.n % 64 == p.k % 512 == 0 for p in plan))

    def test_nonfinite_and_incompatible_callback_fail_closed(self):
        tensors = self.tensors(1, 2)
        with self.assertRaises(ValueError):
            attention(*tensors, matmul=lambda p, a, b: torch.zeros(1, dtype=torch.float64))
        tensors[0][0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            attention(*tensors)

    def test_invalid_shapes_rejected(self):
        for shape in [(3, 2, 4, 2, 128), (1, 2, 3, 2, 128), (1, 1, 1, 1, 43000), (0, 1, 1, 1, 128)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                plan_attention(*shape)


class PagedAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2)

    def test_shuffled_blocks_and_cached_prefix(self):
        cache = torch.zeros(8, 2, 4, 256, dtype=torch.float64)
        q1, q2 = torch.randn(2, 8, 128, dtype=torch.float64), torch.randn(1, 8, 128, dtype=torch.float64)
        k1, v1 = torch.randn(7, 2, 128, dtype=torch.float64), torch.randn(7, 2, 128, dtype=torch.float64)
        k2, v2 = torch.randn(5, 2, 128, dtype=torch.float64), torch.randn(5, 2, 128, dtype=torch.float64)
        slots1, slots2 = [20, 21, 22, 23, 8, 9, 10], [12, 13, 14, 15, 0]
        update_cache(cache, k1[:-2], v1[:-2], slots1[:-2])
        update_cache(cache, k2[:-1], v2[:-1], slots2[:-1])
        update_cache(cache, torch.cat((k1[-2:], k2[-1:])), torch.cat((v1[-2:], v2[-1:])), slots1[-2:] + slots2[-1:])
        query = torch.cat((q1, q2, torch.zeros(1, 8, 128, dtype=torch.float64)))
        actual = dispatch(query, cache, [0, 2, 3], [7, 5], [[5, 2], [3, 0]])
        expected = torch.cat((attention(q1, k1, v1), attention(q2, k2, v2), torch.zeros_like(query[-1:])))
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_bad_metadata_fails_instead_of_falling_back(self):
        query = torch.randn(1, 4, 128, dtype=torch.float64)
        cache = torch.zeros(2, 1, 4, 256, dtype=torch.float64)
        for starts, lengths, table in [
            ([1, 2], [5], [[0, 1]]),
            ([0, 1], [5], [[0, 0]]),
            ([0, 1], [5], [[0, 3]]),
            ([0, 2], [1], [[0]]),
        ]:
            with self.subTest(starts=starts, lengths=lengths, table=table), self.assertRaises(ValueError):
                dispatch(query, cache, starts, lengths, table)

    def test_padding_updates_are_ignored_but_duplicate_live_slots_fail(self):
        cache = torch.zeros(2, 1, 4, 256, dtype=torch.float64)
        key, value = torch.ones(2, 1, 128, dtype=torch.float64), torch.full((2, 1, 128), 2.0, dtype=torch.float64)
        update_cache(cache, key, value, [3, -1])
        self.assertEqual(torch.count_nonzero(cache).item(), 256)
        with self.assertRaises(ValueError):
            update_cache(cache, key, value, [3, 3])


if __name__ == "__main__":
    unittest.main()
