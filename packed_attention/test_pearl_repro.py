import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .pearl_repro import include, local_job, monitor, useful
from .request_ops import counts


class Reproduction(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(useful("llama", 16, 128, 9), sum(sum(counts(t).values()) for t in range(9)))
        self.assertEqual(
            useful("qwen", 1, 1, 1),
            48 * (5120 * 2048 + 2048 * 4096 + 2048 * 128 + 8 * 3 * 2048 * 768 + 8192) + 2048 * 151936,
        )
        self.assertTrue(include("model.layers.21.mlp.down_proj", "block2"))
        self.assertFalse(include("model.layers.21.mlp.down_proj", "skip2"))
        self.assertFalse(include("model.layers.21.mlp.down_proj", "attention"))
        self.assertTrue(include("model.layers.21.mlp.down_proj", "mlp"))

    def test_monitor(self):
        settings = SimpleNamespace(no_mining=False, min_mining_tokens=1024, m_buckets=(2048, 8192))
        pipeline = SimpleNamespace(_launch_stages=lambda *a, **kw: 1)
        state = SimpleNamespace(layer_name="model.layers.17.mlp.down_proj", n=4096, k=14336, layer_id=9)
        x = SimpleNamespace(shape=(2048, 14336))

        def attempt(state, x, bias):
            if settings.no_mining or x.shape[0] < 1024:
                return None
            return pipeline._launch_stages(None, None, x, layer_id=9, record_hits=True)

        linear = SimpleNamespace(_try_mine=attempt)
        mods = {
            "vllm_miner": SimpleNamespace(pipeline=pipeline, linear_op=linear),
            "vllm_miner.settings": SimpleNamespace(miner_settings=lambda: settings, runtime_settings=lambda: settings),
            "vllm_miner.job_prep": SimpleNamespace(current_job=local_job),
        }
        with patch.dict(sys.modules, mods):
            for mode in ("on", "off", "mlp", "attention"):
                with monitor(mode, "llama", 16, 128, 9) as m:
                    linear._try_mine(state, x, None)
                    linear._try_mine(state, SimpleNamespace(shape=(16, 14336)), None)
                self.assertEqual(m["counts"]["below_threshold"], 1)
                self.assertEqual(sum(m["macs"].values()), 2048 * 4096 * 14336 if mode in ("on", "mlp") else 0)
