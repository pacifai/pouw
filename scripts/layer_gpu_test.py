"""Do the tile hashes that the patched kernels write match the verifier's? Outside vLLM, on one GPU, in minutes.

  python layer_gpu_test.py

It needs no model: it multiplies random activations by random matrices of the
sizes of Llama 3.1 8B's, the output layer included, at every batch size that
the plugin runs noisy. As in vLLM, each multiplication is recorded in a CUDA
graph, and replayed with other activations. Then new keys replace the old
ones, and the same graphs run again.

After each replay it takes some tiles, the ones at the edges among them, and
recomputes their hashes with the verifier's library. The last line says PASSED
or FAILED. A few wrong hashes, up to 5% of a matrix's, don't fail it: they can't
come from a kernel that computes something else. They are counted, and --out
keeps the first of them whole.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product as pairs
from pathlib import Path

import gpu_test

SHAPES = {
    "model.layers.0.self_attn.qkv_proj": (6144, 4096),
    "model.layers.0.self_attn.o_proj": (4096, 4096),
    "model.layers.0.mlp.gate_up_proj": (28672, 4096),
    "model.layers.0.mlp.down_proj": (4096, 14336),
    "lm_head": (128256, 4096),
}
MOST_ROWS = 4096
# Rows of zeros at the end of each batch, as the plugin fills it up to its size.
PADDING = 5
W_INTERVAL_S = 300
# The plain product in 8 bits is off by 3 to 4%, and the noise adds a little.
MOST_ERROR = 0.1
# The largest shares of wrong hashes that pass, of a matrix's tiles and of one multiplication's.
MOST_WRONG, MOST_WRONG_AT_ONE_SIZE = 0.05, 0.25
KEPT_TILES = 20
SAME, SECOND, FILTERED, WRONG = "same", "other rounding", "filtered", "WRONG"


def set_environment():
    os.environ |= {
        "MINER_NO_GATEWAY": "true",
        "MINER_WRITE_TILE_HASHES": "1",
        "MINER_DENSE_MIN_ROWS": "1",
        "MINER_DENSE_MAX_ROWS": str(MOST_ROWS),
        "PEARL_NOISY_OUTPUT_LAYER": "1",
    }


def tiles_to_check(rows, columns, count):
    """(tile row, tile column) pairs: the corners, the first and last tile rows at random, and any others."""
    corners = set(pairs((0, rows - 1), (0, columns - 1)))
    return sorted(corners | {(random.randrange(rows), random.randrange(columns)) for _ in range(count)})


def outcome(own, recomputed):
    """What the GPU's hash is, given each one that the verifier accepts, None for a tile that the filter ignores."""
    if own in recomputed:
        return SAME if own == recomputed[0] else SECOND
    return FILTERED if None in recomputed else WRONG


def activations(rows, k, device):
    """Random ones, where one row has a very large value, as a prompt's first token does, and the last are zeros."""
    import torch

    x = torch.randn(rows, k, device=device)
    x[1, 7] = 0.8 * k**0.5
    x[-PADDING:] = 0
    return x.to(torch.bfloat16)


class Layer:
    """One matrix as the plugin holds it, and as the verifier declares it."""

    def __init__(self, name, n, k, device):
        import torch
        from vllm_miner.layer_state import create_layer_state, register_state
        from vllm_miner.mining import graphs
        from vllm_miner.mining.kept_launch import allocate

        from pouw.upstream import QuantizedMatrix

        weights = (torch.randn(n, k, device=device) * 0.02).to(torch.bfloat16)
        self.name, self.weights, self.device = name, weights, device
        self.state = create_layer_state(name, weights, serve_from_published_weights=True)
        register_state(self.state)
        allocate(self.state)
        self.declared = QuantizedMatrix.quantize(weights.cpu())
        self.sizes = graphs.layer_buckets(self.state)
        self.graphs = {}

    def use(self, keys):
        """Has the plugin put the noise of these keys on the matrix."""
        from pearl_gateway.comm.dataclasses import MiningJob
        from vllm_miner.b_side.prepare import prepare_layer

        if prepare_layer(self.state, MiningJob.from_dict(keys.message())) is None:
            raise RuntimeError(f"{self.name}: the plugin couldn't prepare the noisy weights")

    def multiply(self, rows):
        """Replays the graph of this batch size, recorded at the first call, on new activations."""
        import torch

        if rows not in self.graphs:
            x = activations(rows, self.state.k, self.device)
            self._launch(x)  # Compiles the kernels, which a graph can't record.
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._launch(x)
            self.graphs[rows] = graph, x, out
        graph, x, out = self.graphs[rows]
        x.copy_(activations(rows, self.state.k, self.device))
        graph.replay()
        torch.cuda.synchronize()
        exact = x.float() @ self.weights.float().T
        return ((out.float() - exact).norm() / exact.norm()).item()

    def _launch(self, x):
        from vllm_miner.mining import pipeline
        from vllm_miner.mining.kept_launch import kept_launch

        state, rows = self.state, len(x)
        return pipeline._launch_stages(
            state.buffers,
            state.job_ctx.config,
            x,
            pipeline.hit_signal_for(self.device),
            layer_id=state.layer_id,
            record_hits=True,
            a_leaf=self._leaf(rows),
            keep=kept_launch(state, rows),
        )[3]

    def _leaf(self, rows):
        from vllm_miner.mining.lottery import activation_commit_leaf

        return activation_commit_leaf(rows, self.state.k, self.device)

    def check(self, rows, keys, gpu_type, count, pool):
        """What some tiles' hashes turn out to be, the wrong ones whole, and whether the Merkle roots are right."""
        import numpy as np
        import torch
        from vllm_miner.mining.kept_launch import kept_launch

        from pouw.upstream import GPU_TILE, HASH_BYTES, NoisyProduct, QuantizedMatrix, gpu_format

        kept = kept_launch(self.state, rows)
        scales = kept.scales.cpu().view(torch.int16).numpy().view(np.uint16)
        product = NoisyProduct(
            keys,
            QuantizedMatrix(kept.codes.cpu().numpy(), scales),
            self.declared,
            gpu_format(gpu_type, self._leaf(rows)),
        )
        same_roots = (bytes(kept.root_codes.cpu().numpy()), bytes(kept.root_scales.cpu().numpy())) == product.a_roots
        columns, digests = self.state.n // GPU_TILE.cols, kept.digests.cpu().numpy().tobytes()

        def one(tile):
            row, column = tile
            at = (row * columns + column) * HASH_BYTES
            opened = product.open(row * GPU_TILE.rows, column * GPU_TILE.cols)
            own, recomputed = digests[at : at + HASH_BYTES], opened.recompute_hashes(keys.activations_key)
            if (kind := outcome(own, recomputed)) != WRONG:
                return kind, None
            whole = {"matrix": self.name, "rows": rows, "tile": tile, "gpu": own.hex()}
            whole |= {"verifier": [h.hex() for h in recomputed], "key": keys.activations_key.raw.hex()}
            # Whether the kernel wrote the right hash in another tile's place.
            whole |= {"found_at": [digests.find(h) / HASH_BYTES for h in recomputed]}
            return kind, whole | {"opened_tile": opened.plain.to_base64()}

        tiles = tiles_to_check(rows // GPU_TILE.rows, columns, count)
        found = list(pool.map(one, tiles))
        return Counter(kind for kind, _ in found), [whole for _, whole in found if whole], same_roots


def too_many_wrong(found, most):
    """What to say of so many wrong hashes, or None."""
    tiles = sum(found.values())
    return f"{found[WRONG]} of {tiles} hashes are wrong" if found[WRONG] > most * tiles else None


def main(args):
    set_environment()
    import torch
    from vllm_miner.mining import graphs

    from pouw.beacon.issuer import KeyIssuer

    # What vLLM's settings tell the plugin: that it records graphs, and how many requests a step can sample for.
    graphs._captures_graphs, graphs._max_requests = True, graphs.OUTPUT_LAYER_MAX_ROWS
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    gpu_type, device = gpu_test.this_gpu_type(), torch.device("cuda", 0)
    print(f"{torch.cuda.get_device_name()}, which the verifier's settings call {gpu_type}", flush=True)
    issuer, now = KeyIssuer(a_interval_s=1, w_interval_s=W_INTERVAL_S, keep_s=10**9), time.time()
    by_matrix, problems, kept_whole = {name: Counter() for name in SHAPES}, [], []
    with torch.inference_mode(), ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        layers = [Layer(name, n, k, device) for name, (n, k) in SHAPES.items()]
        for keys_are, later_s in (("the first keys", 0), ("new keys", 5 * W_INTERVAL_S)):
            now += later_s
            keys = issuer.issue(now)
            print(f"Under {keys_are}", flush=True)
            for layer in layers:
                layer.use(keys)
                for rows in layer.sizes:
                    where = f"{layer.name}, {rows} rows"
                    try:
                        error = layer.multiply(rows)
                        found, wrong, same_roots = layer.check(rows, keys, gpu_type, args.tiles, pool)
                    except Exception as e:  # One size that fails says nothing about the others.
                        problems.append(f"{keys_are}: {where}: {type(e).__name__}: {str(e)[:300]}")
                        print(f"   {where}: stopped", flush=True)
                        continue
                    by_matrix[layer.name] += found
                    kept_whole += wrong
                    said = [too_many_wrong(found, MOST_WRONG_AT_ONE_SIZE)]
                    said += [None if same_roots else "the Merkle roots of the activations differ"]
                    said += [None if error <= MOST_ERROR else f"the product is off by {error:.0%}"]
                    problems += [f"{keys_are}: {where}: {problem}" for problem in said if problem]
                    counts = ", ".join(f"{count} {kind}" for kind, count in sorted(found.items()))
                    print(f"   {where}: {counts}; the product is off by {error:.1%}", flush=True)
    for name, found in by_matrix.items():
        if problem := too_many_wrong(found, MOST_WRONG):
            problems.append(f"{name}: {problem}")
    total = sum(by_matrix.values(), Counter())
    print(f"{sum(total.values())} tiles: " + ", ".join(f"{count} {kind}" for kind, count in sorted(total.items())))
    misplaced = sum(max(whole["found_at"]) >= 0 for whole in kept_whole)
    print(f"{misplaced} of {len(kept_whole)} wrong hashes are another tile's right one")
    if args.out and kept_whole:
        args.out.write_text(json.dumps(kept_whole[:KEPT_TILES], indent=1))
    print("PASSED" if total and not problems else "\n".join([*problems, "FAILED"]))
    return bool(problems) or not total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles", type=int, default=24, help="tiles of each multiplication, beside those at the corners")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help=f"a JSON file for the first {KEPT_TILES} wrong tiles")
    sys.exit(main(p.parse_args()))
