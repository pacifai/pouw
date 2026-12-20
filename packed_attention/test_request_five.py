import json
import socket
import tempfile
import unittest
from pathlib import Path

from .request_five import ARMS, CONTROLS, REPEATS, gateway, local_job, plugin_env, summary
from .request_ops import STEPS, B, counts, plan
from .request_routes import coverage, layout, plugin_steps


def sample_calls(arm):
    result = []
    for t in range(STEPS):
        for row in layout(t, arm == "strict"):
            enabled = arm == "strict" or (arm == "stock" and not t)
            result.append((*row, enabled, max(64, row[1]) if enabled else 0, enabled))
    return result


class Five(unittest.TestCase):
    def test_live_macs(self):
        self.assertEqual(len(plan(0, True)), 136)
        self.assertEqual(plan(0, True), plan(8, True))
        self.assertEqual(len(layout(0, False)), 128)
        self.assertEqual(len(layout(1, True)), 129)
        self.assertEqual(layout(1, True)[-1], ("lm_head", B, 128256, 4096))
        for arm in ("stock", "off", "strict"):
            calls = sample_calls(arm)
            stats = coverage(plugin_steps(calls, arm, 1024))
            self.assertEqual(stats["total"]["useful_macs"], 15_301_726_961_664)
            live = sum(counts(t)["projections"] + counts(t)["head"] for t in range(STEPS))
            if arm == "strict":
                self.assertEqual(stats["total"]["routed_macs"], live)
                self.assertEqual(stats["decode"]["launches"], 129 * 8)
            else:
                self.assertEqual(stats["prefill"]["routed_macs"], counts(0)["projections"] if arm == "stock" else 0)
                self.assertEqual(stats["decode"]["routed_macs"], 0)

    def test_unmeasured_or_reordered_calls(self):
        calls = sample_calls("stock")
        first, *_ = calls
        calls[0] = (*first[:4], True, 2048, False)
        calls[1] = (*calls[1][:4], False, 0, False)
        step = plugin_steps(calls, "stock", 1024)[0]
        self.assertEqual(step["launches"], 126)
        self.assertEqual(step["uncovered"], {"declined": 1, "hits_disabled": 1})
        self.assertEqual(step["routed"]["projections"], counts(0)["projections"] - 2048 * 4096 * (6144 + 4096))
        for invalid in (calls[1:], calls + [first], calls[::-1], [(*first[:4], True, 0, False), *calls[1:]]):
            self.assertRaises(RuntimeError, plugin_steps, invalid, "stock", 1024)
        strict = sample_calls("strict")
        strict[-1] = (*strict[-1][:4], False, 0, False)
        self.assertRaises(RuntimeError, plugin_steps, strict, "strict", 4)
        self.assertRaises(RuntimeError, coverage, [])

    def test_offline_job(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sock = root / "local.sock"
            with gateway(sock) as stats, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(sock))
                client.sendall(b'{"id":1,"method":"getMiningInfo","params":{}}\n')
                reply = json.loads(client.makefile("r").readline())
                self.assertEqual(reply["result"], local_job().to_dict())
                self.assertEqual(stats, {"polls": 1})
            self.assertNotIn("PEARL_MIN_MINING_TOKENS", plugin_env("stock", root, sock))
            self.assertEqual(plugin_env("strict", root, sock)["PEARL_PROVE_LM_HEAD"], "true")

    def test_phase_ratios(self):
        rows = []
        for arm in (*ARMS, *CONTROLS):
            for phase in ("prefill", "decode", "all"):
                rows.append(dict(event="accuracy", arm=arm, phase=phase, metrics={}))
            for i in range(REPEATS):
                timing = dict(prefill_ms=10, decode_ms=2 if arm == "native" else 20, generate_ms=200)
                rows.append(
                    dict(
                        event="timed",
                        arm=arm,
                        rep=i,
                        timing=timing,
                        coverage={p: {"fraction": i / 10} for p in ("prefill", "decode", "total")},
                    )
                )
        report = summary(rows)
        self.assertEqual(report["stock"]["decode"]["ratio"], 10)
        self.assertAlmostEqual(report["stock"]["prefill"]["fraction"], 0.35)
        self.assertRaises(RuntimeError, summary, rows[:-1])
