"""How often does an honest tile's hash differ from the verifier's, and does the either-rounding rule explain it?

  python rounding_test.py --model <a Llama 3.1 8B checkpoint> --out <folder> --minutes 60

One H100, with noise on every layer and the output layer. Every pass's tiles
are picked so that each row of activations that holds a token, and each row
of weights, is in at least one of them. A row's rounding is wrong in every
tile that holds it, so this finds every row that rounds otherwise in what it
looks at. It goes through all layers, a few at a time, until the minutes are
over. summary.txt has the counts, and unexplained.json the first tiles that
neither rounding explains, whole, so they can be recomputed later.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import gpu_test

# Requests, tokens in each prompt, tokens each generates: mostly passes with thousands of rows, which hold more of them.
ROUNDS = [(6, 600, 1), (200, 12, 3), (3, 600, 1), (6, 600, 1), (40, 12, 3), (1, 300, 1)]
LAYERS, LAYERS_AT_ONCE = 32, 2
KEPT_TILES = 20

# What a tile can turn out to be.
SAME = "the same hash as the verifier's own"
SECOND = "the same hash only with the other rounding"
NEITHER = "a hash that neither rounding gives"
REFUSED = "the verifier's library refuses to recompute it"
FILTERED = "ignored by the filter, on the GPU and in the verifier"
FILTERED_THERE = "ignored by the filter in the verifier alone, so it lowers the credit"
OUTCOMES = (SAME, SECOND, NEITHER, REFUSED, FILTERED, FILTERED_THERE)


def outcome(own, recomputed):
    """What the GPU's hash is, given each hash that the verifier accepts, None for an ignored tile."""
    from pouw.prover import FILTERED_HASH

    as_hashes = [FILTERED_HASH if digest is None else digest for digest in recomputed]
    if own not in as_hashes:
        return FILTERED_THERE if None in recomputed else NEITHER
    if own == FILTERED_HASH and as_hashes[0] == own:
        return FILTERED
    return SAME if as_hashes[0] == own else SECOND


def tiles_that_hold_every_row(rows, columns):
    """(tile row, tile column) pairs, in random order, with each of both at least once."""
    row_order, column_order = random.sample(range(rows), rows), random.sample(range(columns), columns)
    return [(row_order[i % rows], column_order[i % columns]) for i in range(max(rows, columns))]


class RoundingCheck:
    def __init__(self, model, issuer, deadline):
        self.model, self.issuer, self.deadline = model, issuer, deadline
        self.counts, self.can_round, self.problems, self.unexplained = {}, Counter(), [], []
        self.rows_of_activations, self.rows_of_weights = Counter(), {}
        self.matrices, self.pool = {}, ThreadPoolExecutor(len(os.sched_getaffinity(0)))

    def declare(self, layers):
        """The weights of these layers and of the output layer, which stays."""
        from safetensors import safe_open

        from pouw.setup.declared_weights import DeclaredWeights

        wanted, tensors = tuple(f"model.layers.{layer}." for layer in layers), {}
        kept = {name: m for name, m in self.matrices.items() if name == gpu_test.OUTPUT_LAYER}
        for path in sorted(Path(self.model).glob("*.safetensors")):
            with safe_open(str(path), framework="pt") as f:
                for name in f.keys():
                    named = name.startswith(wanted) or (name == gpu_test.OUTPUT_LAYER and not kept)
                    if named and DeclaredWeights.declares(name, f.get_slice(name)):
                        tensors[name] = f.get_tensor(name)
        self.matrices = kept | DeclaredWeights.quantize(tensors).matrices

    def run(self, last_step):
        """Checks what the declared layers kept of the last pass."""
        import torch
        from vllm_miner.layer_state import all_states

        torch.cuda.synchronize()
        for state in all_states():
            name = f"{state.layer_name}.weight"
            if name in self.matrices and time.time() < self.deadline:
                self._check(name, state, last_step)

    def _check(self, name, state, last_step):
        import numpy as np
        import torch
        from vllm_miner.mining.kept_launch import kept_launch
        from vllm_miner.mining.lottery import activation_commit_leaf

        from pouw.upstream import GPU_FORMAT, GPU_TILE, ActivationsKey, NoisyProduct, QuantizedMatrix

        launches = [launch for launch in last_step["noisy"] if (launch["n"], launch["k"]) == (state.n, state.k)]
        if not launches:
            return self.problems.append(f"{name} ran without noise")
        rows = launches[0]["rows"]
        kept = kept_launch(state, rows)
        keys = self.issuer.lookup(ActivationsKey(bytes(gpu_test.keys_of_launch(state).job.incomplete_header_bytes)))
        weights_keys = [key.raw for key in keys.weights_keys]
        scales = kept.scales.cpu().view(torch.int16).numpy().view(np.uint16)
        product = NoisyProduct(
            keys,
            QuantizedMatrix(kept.codes.cpu().numpy(), scales),
            self.matrices[name],
            replace(GPU_FORMAT, activations_leaf=activation_commit_leaf(rows, state.k, state.weight.device)),
            weights_keys.index(bytes(gpu_test.keys_of_launch(state).b_proof.ancestor_header)),
        )
        if (bytes(kept.root_codes.cpu().numpy()), bytes(kept.root_scales.cpu().numpy())) != product.a_roots:
            self.problems.append(f"{name}: the GPU's Merkle roots of the activations differ ({rows} rows)")
        digests = kept.digests.cpu().numpy().tobytes()
        columns = state.n // GPU_TILE.cols
        # Rows after the last token's are padding.
        real = min(last_step["reqs" if name == gpu_test.OUTPUT_LAYER else "tokens"], rows)
        tile_rows = -(-real // GPU_TILE.rows)

        def check(tile):
            if time.time() > self.deadline:
                return None
            row, column = tile
            at = (row * columns + column) * 32
            opened = product.open(row * GPU_TILE.rows, column * GPU_TILE.cols)
            try:
                recomputed = opened.recompute_hashes(keys.activations_key)
            except ValueError as e:
                return tile, REFUSED, 1, {"error": str(e)[:300]}
            found = outcome(digests[at : at + 32], recomputed)
            detail = None
            if found == NEITHER:
                detail = {
                    "gpu": digests[at : at + 32].hex(),
                    "verifier": [digest and digest.hex() for digest in recomputed],
                    "opened_tile": opened.plain.to_base64(),
                }
            return tile, found, len(recomputed), detail

        kind = name.removesuffix(".weight").rsplit(".", 1)[-1]
        counts, seen_columns = self.counts.setdefault(kind, Counter()), self.rows_of_weights.setdefault(name, set())
        seen_rows = set()
        for result in self.pool.map(check, tiles_that_hold_every_row(tile_rows, columns)):
            if result is None:
                continue
            (row, column), found, hashes, detail = result
            counts[found] += 1
            self.can_round[kind] += hashes > 1
            seen_rows.add(row)
            seen_columns.add(column)
            if detail and len(self.unexplained) < KEPT_TILES:
                place = {"matrix": name, "row": row * GPU_TILE.rows, "column": column * GPU_TILE.cols, "rows": rows}
                key = {"activations_key": keys.activations_key.raw.hex(), "outcome": found}
                self.unexplained.append({**place, **key, **detail})
        self.rows_of_activations[kind] += min(len(seen_rows) * GPU_TILE.rows, real)

    def report(self):
        total = sum(self.counts.values(), Counter())
        tiles = sum(total.values())
        lines = [f"{tiles:,} tiles checked, of an honest prover on one H100"]
        lines += [f"   {total[kind]:>9,}  {kind}" for kind in OUTCOMES]
        lines.append(f"   {sum(self.can_round.values()):,} hold a row that could round either way")
        lines.append("By multiplication: tiles, other rounding, neither, refused")
        for kind, counts in sorted(self.counts.items()):
            parts = [sum(counts.values()), counts[SECOND], counts[NEITHER], counts[REFUSED]]
            lines.append(f"   {kind}: " + ", ".join(f"{part:,}" for part in parts))
        activations = sum(self.rows_of_activations.values())
        weights = 64 * sum(map(len, self.rows_of_weights.values()))
        lines.append(f"They hold {activations:,} rows of activations, and {weights:,} different rows of weights")
        lines += [f"PROBLEM: {problem}" for problem in sorted(set(self.problems))[:20]]
        wrong = total[NEITHER] + total[REFUSED]
        if not tiles:
            lines.append("NOTHING CHECKED")
        elif wrong:
            lines.append(f"UNEXPLAINED: {wrong:,} of {tiles:,} honest tiles, {wrong / tiles:.4%}")
        else:
            # With none seen in n, a rate above 3/n would have shown at least one with a probability of 95%.
            lines.append(f"EXPLAINED: none is wrong. At 95% confidence, fewer than 1 in {tiles // 3:,} is")
        return lines


def write(out, check):
    lines = check.report()
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    (out / "unexplained.json").write_text(json.dumps(check.unexplained, indent=1))
    return lines


def main(args):
    gpu_test.set_environment("noisy-head", args.out)
    from vllm import LLM, SamplingParams
    from vllm_miner.step_log import LOG

    (args.out / "noisy-head.steps.jsonl").unlink(missing_ok=True)
    llm = LLM(
        model=str(args.model),
        quantization="pearl",
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=256,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        compilation_config={
            "cudagraph_capture_sizes": gpu_test.SIZES,
            "max_cudagraph_capture_size": gpu_test.SIZES[-1],
        },
    )
    text = gpu_test.english(llm.get_tokenizer(), 32 * 1024)
    beacon = gpu_test.Beacon()
    check = RoundingCheck(args.model, beacon.issuer, time.time() + 60 * args.minutes)
    turn = 0
    while time.time() < check.deadline:
        first = turn * LAYERS_AT_ONCE % LAYERS
        check.declare(range(first, first + LAYERS_AT_ONCE))
        for i, (requests, prompt, tokens) in enumerate(ROUNDS):
            if time.time() > check.deadline:
                break
            # Every turn starts with new weights keys, and every pass runs under a new activations key.
            beacon.issue(5 * gpu_test.W_INTERVAL_S if i == 0 else gpu_test.A_STEP_S)
            starts = [random.randrange(len(text) - prompt) for _ in range(requests)]
            prompts = [{"prompt_token_ids": text[start : start + prompt]} for start in starts]
            llm.generate(prompts, SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True), use_tqdm=False)
            check.run(gpu_test.read_steps(LOG)[-1])
        turn += 1
        lines = write(args.out, check)
        print(f"turn {turn}, layers {first} to {first + LAYERS_AT_ONCE - 1}: {lines[0]}; {lines[-1]}", flush=True)
    print("\n".join(write(args.out, check)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=60)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.exit(main(args))
