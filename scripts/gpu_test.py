"""A short test of the patched plugin on one H100, B200 or B300: what no test on a CPU can show.

One process for each configuration, then a summary:

  bf16         vLLM alone
  fp8          the plugin's 8-bit weights, no noise, and the output layer in bf16
  noisy        noise on the transformer layers, and the output layer in bf16
  noisy-head   noise on the output layer too

  python gpu_test.py --config noisy-head --model <a Llama 3.1 8B checkpoint> --out <folder>
  python gpu_test.py --summary <folder>

noisy-head also checks the tiles, and so does noisy with --tiles. pouw's own
beacon code issues the keys, a commitment is built from the hashes that the
GPU wrote, and pouw's verifier checks it against the checkpoint's weights. Each
pass is checked under the key that the plugin named when it handed the pass
over, as a committer gets it (patches/0013), whatever keys came since. The
speeds are rough, of one run in one process.
"""

import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

CONFIGS = ("bf16", "fp8", "noisy", "noisy-head")
# The sizes of vLLM's CUDA graphs, in rows.
SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 2048, 3072, 4096]
# The layers whose tiles are recomputed, beside the one with the most uneven activations.
LAYERS = (0, 31)
OUTPUT_LAYER = "lm_head.weight"
# Picks of a commitment, and tiles opened of each matrix beside them.
PICKS, TILES_EACH = 60, 6
# Requests at once, the tokens in each prompt, and the tokens each generates. The last pass is checked: one that
# generates, or after a single token, one that reads prompts.
ROUNDS = [(1, 12, 3), (3, 12, 3), (40, 12, 3), (200, 12, 3), (1, 300, 1), (3, 600, 1), (6, 600, 1)]
CHANGING_ROUNDS = 10
STEADY, CHANGING = "steady keys", "keys that change during the passes"
A_STEP_S, W_INTERVAL_S = 5, 300
# The verifier allows for the one known way in which a GPU rounds otherwise than upstream's library (record 0015), so
# no honest hash should differ. The test fails above this share of the hashes that it recomputed.
UNEXPLAINED = 0.001
# English prompts to compare the next tokens on, and their length.
PROMPTS, LENGTH = 48, 1024
# What the plugin handed over after the last pass that ran noisy: a FedLaunch of patches/0013 for each layer.
LAST_PASS = []


def set_environment(config, out, tiles=False):
    env = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "HF_HUB_OFFLINE": "1", "MINER_NO_GATEWAY": "true"}
    if config == "bf16":
        env["VLLM_PLUGINS"] = "none"
    if config == "fp8":
        env["MINER_NO_MINING"] = "true"
    if config.startswith("noisy"):
        env |= {"MINER_DENSE_MIN_ROWS": "1", "MINER_DENSE_MAX_ROWS": "4096", "MINER_WRITE_TILE_HASHES": "1"}
        env["MINER_LOG_STEPS"] = str(out / f"{config}.steps.jsonl")
    if config == "noisy-head":
        env["PEARL_NOISY_OUTPUT_LAYER"] = "1"
    if tiles:
        env["MINER_FEED_LAUNCHES"] = "__main__:keep_last_pass"
    os.environ.update(env)


def keep_last_pass():
    """The consumer that MINER_FEED_LAUNCHES names."""
    return lambda launches: LAST_PASS.__setitem__(slice(None), launches)


def english(tokenizer, tokens):
    """The first tokens of the documentation that ships with Python."""
    from pydoc_data.topics import topics

    return tokenizer.encode("\n\n".join(topics[name] for name in sorted(topics)))[:tokens]


def this_gpu_type():
    """The type that the verifier's settings know this GPU as."""
    import torch

    return {9: "H100", 10: "B200"}[torch.cuda.get_device_capability()[0]]


class Beacon:
    """Issues pouw's keys straight into the plugin, on a clock that the test moves."""

    def __init__(self):
        from vllm_miner.plugin.runtime import try_get_async_manager

        from pouw.beacon.issuer import KeyIssuer

        self.issuer, self.now = KeyIssuer(a_interval_s=1, w_interval_s=W_INTERVAL_S, keep_s=10**9), time.time()
        self.manager = try_get_async_manager()

    def issue(self, later_s):
        """New keys, once the plugin has them. A jump past every listed weights key replaces them all."""
        from pearl_gateway.comm.dataclasses import MiningJob

        self.now += later_s
        job = MiningJob.from_dict(self.issuer.issue(self.now).message())
        self.manager._client.get_mining_info = lambda: job
        while self.manager.get_mining_job() != job:
            time.sleep(0.05)

    @contextmanager
    def changing(self):
        """New activations keys five times a second, and a new weights key with every tenth."""
        done = threading.Event()

        def change():
            count = 0
            while not done.wait(0.2):
                count += 1
                self.issue(W_INTERVAL_S if count % 10 == 0 else A_STEP_S)

        thread = threading.Thread(target=change)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()


def uneven_rows(kept, rows):
    """For each of the first rows, the share of its sum of squares that its largest value holds."""
    values = kept.codes[:rows].float() * kept.scales[:rows].float().repeat_interleave(8, dim=1)
    squares = values.square_()
    return squares.amax(dim=1) / squares.sum(dim=1).clamp_min(1e-30)


def layer_with_the_most_uneven_row(tokens):
    """The transformer layer that holds it, in the last pass, of that many tokens."""
    shares = {
        launch.layer_name: uneven_rows(launch.kept, min(tokens, launch.m)).max().item()
        for launch in LAST_PASS
        if launch.layer_name.startswith("model.layers.")
    }
    name = max(shares, key=shares.get)
    return int(name.split(".")[2]), name, shares[name]


class TileCheck:
    def __init__(self, model, issuer, layers, output_layer=True, gpu_type="H100"):
        from safetensors import safe_open

        from pouw.setup.declared_weights import DeclaredWeights
        from pouw.verifier.check import Verifier
        from pouw.verifier.key_source import IssuedKeys

        wanted, tensors = tuple(f"model.layers.{i}." for i in layers), {}
        for path in sorted(Path(model).glob("*.safetensors")):
            with safe_open(str(path), framework="pt") as f:
                for name in f.keys():
                    named = name.startswith(wanted) or (output_layer and name == OUTPUT_LAYER)
                    if named and DeclaredWeights.declares(name, f.get_slice(name)):
                        tensors[name] = f.get_tensor(name)
        self.issuer = issuer
        self.weights = DeclaredWeights.quantize(tensors)
        self.gpu_type = gpu_type
        self.verifier = Verifier(IssuedKeys(issuer), self.weights, PICKS, max_key_age_s=60, gpu_type=gpu_type)

    def run(self, last_step):
        """Checks what each layer kept of the last pass."""
        import torch
        from vllm_miner.layer_state import all_states

        from pouw.upstream import ActivationsKey

        torch.cuda.synchronize()
        self.found = {"problems": [], "tiles": 0, "filtered": 0, "uneven_tiles": 0, "uneven_filtered": 0}
        self.found |= {
            "leaves": [],
            "padding_rows": 0,
            "padding_rows_not_zero": 0,
            "checked": {},
            "gpu_rounding": 0,
            "differ": {},
            "refused": {},
        }
        self.products, self.names, self.hashes = {}, {}, []
        launches = {f"{launch.layer_name}.weight": launch for launch in LAST_PASS}
        launches = {name: launch for name, launch in launches.items() if name in self.weights.matrices}
        self._problem(f"{name} ran without noise" for name in self.weights.matrices if name not in launches)
        headers = {launch.incomplete_header for launch in launches.values()}
        if len(headers) != 1:
            self._problem([f"the layers of one pass ran under {len(headers)} activations keys"])
            return self.found
        # The plugin can take a newer key before this check, with a pass that computes nothing.
        now = {bytes(state.job_ctx.job.incomplete_header_bytes) for state in all_states() if state.job_ctx}
        self.found["key"], self.found["newer_key_since"] = next(iter(headers)).hex()[:16], now != headers
        keys = self.issuer.lookup(ActivationsKey(*headers))
        for name, launch in launches.items():
            self._check_layer(name, launch, keys, last_step)
        if not self.found["problems"]:
            self._check_commitment(keys)
        return self.found

    def _problem(self, texts):
        self.found["problems"] += texts

    def _compare(self, name, column, opened, keys, own):
        """Recomputes a tile and compares it with the GPU's hash. Returns whether it is right and whether filtered."""
        self.found["checked"][name] = self.found["checked"].get(name, 0) + 1
        try:
            recomputed = opened.recompute_hashes(keys.activations_key)
        except ValueError as e:  # Upstream's library refuses to recompute some very uneven rows.
            self.found["refused"].setdefault(name, []).append(str(e)[:200])
            return False, False
        if own not in recomputed and None not in recomputed:
            self.found["differ"].setdefault(name, []).append(column)
            return False, False
        self.found["gpu_rounding"] += own in recomputed[1:] and own != recomputed[0]
        return True, own not in recomputed

    def _check_layer(self, name, launch, keys, last_step):
        import numpy as np
        import torch

        from pouw.commitment import Claim
        from pouw.upstream import GPU_TILE, NoisyProduct, QuantizedMatrix, gpu_format

        shape = launch.n, launch.k, launch.m
        if shape not in {(logged["n"], logged["k"], logged["rows"]) for logged in last_step["noisy"]}:
            return self._problem([f"{name} was handed over with {launch.m} rows, and the log says otherwise"])
        rows, kept = launch.m, launch.kept
        real = last_step["reqs" if name == OUTPUT_LAYER else "tokens"]
        padding = kept.codes[real:].any(dim=1)
        self.found["padding_rows"] += len(padding)
        self.found["padding_rows_not_zero"] += int(padding.sum())
        self.found["leaves"] = sorted({*self.found["leaves"], launch.commit_leaf})

        weights_keys = [key.raw for key in keys.weights_keys]
        scales = kept.scales.cpu().view(torch.int16).numpy().view(np.uint16)
        product = NoisyProduct(
            keys,
            QuantizedMatrix(kept.codes.cpu().numpy(), scales),
            self.weights.matrices[name],
            gpu_format(self.gpu_type, launch.commit_leaf),
            weights_keys.index(launch.ancestor_header),
        )
        roots = bytes(kept.root_codes.cpu().numpy()), bytes(kept.root_scales.cpu().numpy())
        if roots != product.a_roots:
            self._problem([f"{name}: the GPU's Merkle roots of the activations differ ({rows} rows)"])
        claim = Claim(*product.shape, product.a_roots, product.b_roots, product.weights_key)
        digests = kept.digests.cpu().numpy().tobytes()
        own = [digests[i : i + 32] for i in range(0, len(digests), 32)]

        columns = claim.n // GPU_TILE.cols

        def recompute(tile):
            return self._compare(name, tile % columns, product.open(*claim.corner(tile)), keys, own[tile])[1]

        # The first tiles hold a real request whatever the padding, and the others are anywhere.
        tiles = {0, columns - 1, *(random.randrange(claim.tiles) for _ in range(TILES_EACH - 2))}
        self.found["filtered"] += sum(map(recompute, tiles))
        self.found["tiles"] += len(tiles)
        # Language models give a few tokens, such as a prompt's first, one very large value. Too little noise is left
        # for the rest of such a row, so the filter may ignore its tiles.
        most = uneven_rows(kept, min(real, rows)).argmax().item()
        tiles = {most // GPU_TILE.rows * columns + random.randrange(columns) for _ in range(2)}
        self.found["uneven_filtered"] += sum(map(recompute, tiles))
        self.found["uneven_tiles"] += len(tiles)
        self.products[claim], self.names[claim] = product, name
        self.hashes += own

    def _check_commitment(self, keys):
        """The same through the protocol: one commitment to every tile, and the tiles that its hash picks."""
        from pouw.commitment import Commitment
        from pouw.tile_hashes import TileHashes
        from pouw.upstream import GPU_TILE

        hashes = TileHashes(self.hashes)
        commitment = Commitment(keys.activations_key, hashes.root, tuple(self.products))
        committed = self.verifier.commit({"keys": keys.message(), **commitment.to_dict()}, now=keys.issued_at + 1)
        if not committed.accepted:
            return self._problem([f"the verifier refused the commitment: {committed.reason}"])
        for tile in commitment.picks(PICKS):
            claim, *corner = commitment.tile(tile)
            opened = self.products[claim].open(*corner)
            right, _ = self._compare(self.names[claim], corner[1] // GPU_TILE.cols, opened, keys, self.hashes[tile])
            verdict = self.verifier.open(
                {
                    "commitment": commitment.digest.hex(),
                    "tile": tile,
                    "opened_tile": opened.encode(),
                    **hashes.open(tile),
                }
            )
            self.found["tiles"] += 1
            self.found["filtered"] += bool(verdict.filtered)
            if verdict.accepted != right:
                self._problem([f"tile {tile} of {verdict.matrix}: accepted {verdict.accepted}, {verdict.reason}"])


def read_steps(log):
    log.close()
    return [json.loads(line) for line in Path(log.path).read_text().splitlines()]


def check_tiles(args, generate):
    """Every round under a first weights key and under another, and then rounds whose keys change on the way."""
    from vllm_miner.mining import launch_feed
    from vllm_miner.step_log import LOG

    beacon, rounds = Beacon(), []
    beacon.issue(0)
    requests, prompt, tokens = ROUNDS[-1]
    generate(requests, prompt, tokens)
    layer, name, share = layer_with_the_most_uneven_row(read_steps(LOG)[-1]["tokens"])
    print(f"the most uneven row is in {name}: one value holds {share:.0%} of its sum of squares", flush=True)
    layers, with_head = {*LAYERS, layer}, args.config == "noisy-head"
    check = TileCheck(args.model, beacon.issuer, layers, with_head, this_gpu_type())

    def after(keys, requests, note=""):
        step = read_steps(LOG)[-1]
        round_ = {"keys": keys, "note": note, "requests": requests, "tokens": step["tokens"]}
        rounds.append({**round_, **check.run(step)})
        print(rounds[-1], flush=True)
        LAST_PASS.clear()

    for note, later_s in (("first weights key", A_STEP_S), ("second weights key", 5 * W_INTERVAL_S)):
        for requests, prompt, tokens in ROUNDS:
            beacon.issue(later_s)
            later_s = A_STEP_S
            generate(requests, prompt, tokens)
            after(STEADY, requests, note)
    for _ in range(CHANGING_ROUNDS):
        with beacon.changing():
            generate(40, 12, 200)
        after(CHANGING, 40)
    # The rest of the run is timed, as a server without a committer.
    launch_feed._consumer = None
    return {"rounds": rounds, "uneven": [name, share]}


def main(args):
    tiles = args.config == "noisy-head" or args.tiles
    set_environment(args.config, args.out, tiles)
    from vllm import LLM, SamplingParams

    (args.out / f"{args.config}.steps.jsonl").unlink(missing_ok=True)
    started = time.time()
    llm = LLM(
        model=str(args.model),
        quantization=None if args.config == "bf16" else "pearl",
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=256,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        compilation_config={"cudagraph_capture_sizes": SIZES, "max_cudagraph_capture_size": SIZES[-1]},
        **({"attention_backend": args.attention_backend} if args.attention_backend else {}),
    )
    # Passes before this are vLLM's warm-up, partly outside its graphs.
    ready = time.time()
    result = {"config": args.config, "startup_s": round(ready - started), "ready": ready}
    # Every prompt starts with the token that starts a text, as a served request does.
    first, *text = english(llm.get_tokenizer(), PROMPTS * (LENGTH - 1) + 1)

    def generate(requests, prompt_tokens, tokens):
        starts = [random.randrange(len(text) - prompt_tokens) for _ in range(requests)]
        prompts = [{"prompt_token_ids": [first, *text[s : s + prompt_tokens - 1]]} for s in starts]
        return llm.generate(prompts, SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True), use_tqdm=False)

    if tiles:
        try:
            result |= check_tiles(args, generate)
        except Exception:  # The rest of the test has its own answers.
            traceback.print_exc()
            result["error"] = traceback.format_exc().strip().splitlines()[-1]

    random.seed(0)
    # Generation: 32 requests of 128 tokens in and 256 out. The first run warms up.
    generate(32, 128, 16)
    since = time.time()
    done = generate(32, 128, 256)
    seconds = time.time() - since
    result["generation_tok_s"] = round(sum(len(o.outputs[0].token_ids) for o in done) / seconds)
    if args.config.startswith("noisy"):
        from vllm_miner.step_log import LOG

        run = args.out / f"{args.config}-coverage"
        run.mkdir(exist_ok=True)
        (run / "steps.jsonl").write_text("\n".join(json.dumps(step) for step in read_steps(LOG)))
        (run / "serving_since").write_text(str(since))
        (run / "config.json").write_text((Path(args.model) / "config.json").read_text())

    # The likeliest next token at every position of an English text, and the loss on the true one.
    parts = [{"prompt_token_ids": [first, *text[i : i + LENGTH - 1]]} for i in range(0, len(text), LENGTH - 1)]
    top, right, loss = [], 0, 0.0
    for output in llm.generate(parts, SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1), use_tqdm=False):
        for token, choices in zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:]):
            top.append(next(t for t, choice in choices.items() if choice.rank == 1))
            right += top[-1] == token
            loss -= choices[token].logprob
    result |= {"next_tokens": top, "right": right / len(top), "log_loss": loss / len(top)}
    (args.out / f"{args.config}.json").write_text(json.dumps(result))


def tiles_summary(rounds, uneven):
    lines, problems = ["Tiles that the GPU hashed, recomputed by the verifier's library"], []
    for keys in (STEADY, CHANGING):
        part = [r for r in rounds if r["keys"] == keys]
        lines.append(f"   With {keys}, {len(part)} passes")
        checked, differ, refused = Counter(), Counter(), {}
        for r in part:
            here = Counter({name: len(columns) for name, columns in r["differ"].items()})
            checked.update(r["checked"])
            differ.update(here)
            for name, reasons in r["refused"].items():
                refused.setdefault(name, []).extend(reasons)
            lines.append(
                f"      {r['requests']} requests, {r['tokens']} tokens in the pass{', ' * bool(r['note'])}{r['note']}:"
                f" {sum(here.values())} of {sum(r['checked'].values())} hashes differ, {r['filtered']} tiles filtered,"
                f" {len(r['problems'])} problems{', a newer key had come since' * r.get('newer_key_since', False)}"
            )
            problems += [f"{keys}, {r['requests']} requests: {problem}" for problem in r["problems"]]
        wrong, total = sum(differ.values()), sum(checked.values())
        lines.append(f"      together: {wrong} of {total} hashes differ, and no known rounding explains them")
        lines += [f"         {name}: {differ[name]} of {checked[name]}" for name in sorted(differ)]
        lines.append(
            f"      right only with the GPU's rounding of a row's norm: {sum(r['gpu_rounding'] for r in part)}"
        )
        since = sum(r.get("newer_key_since", False) for r in part)
        lines.append(f"      passes checked after a newer key had come: {since}")
        if not total or wrong > UNEXPLAINED * total:
            problems.append(f"{keys}: {wrong} of {total} hashes differ, more than {UNEXPLAINED:.1%}")
        for name, reasons in sorted(refused.items()):
            lines.append(f"      {name}: the library can't recompute {len(reasons)} of {checked[name]}: {reasons[0]}")
            problems.append(f"{keys}, {name}: the library can't recompute {len(reasons)} of {checked[name]} tiles")
    tiles, filtered = (sum(r[name] for r in rounds) for name in ("uneven_tiles", "uneven_filtered"))
    lines.append(f"   the most uneven row of each matrix: {filtered} of {tiles} tiles filtered.")
    lines.append(f"      The worst is in {uneven[0]}, where one value holds {uneven[1]:.0%} of the sum of squares")
    rows, not_zero = (sum(r[name] for r in rounds) for name in ("padding_rows", "padding_rows_not_zero"))
    lines.append(f"   padding: {not_zero} of {rows} rows aren't zeros")
    if not_zero:
        problems.append(f"{not_zero} of {rows} padding rows hold old tokens, which the verifier credits as work")
    missing = {128, 256, 512, 1024} - {leaf for r in rounds for leaf in r["leaves"]}
    if missing:
        lines.append(f"   no batch used leaves of {sorted(missing)} bytes, so those are untested")
    return lines, problems


def noise_summary(steps, layers):
    """Whether every pass ran all five multiplications noisy, by the size of the pass."""
    seen = {}
    for step in steps:
        launches = Counter()
        for launch in step["noisy"]:
            launches[launch["n"], launch["k"]] += launch["launches"]
        # The largest n is the output layer's. It has a launch for each sampling step, and more for log-probabilities.
        counts = [count for _, count in sorted(launches.items())]
        whole = len(counts) == 5 and counts[:-1] == [layers] * 4
        size = next(s for s in (1, 4, 64, 256, 1024, 4096, sys.maxsize) if step["tokens"] <= s)
        seen.setdefault(size, []).append(whole)
    lines = ["Passes that ran every multiplication by a weight with noise"]
    lines += [f"   up to {size} tokens: {sum(whole)} of {len(whole)}" for size, whole in sorted(seen.items())]
    return lines, [f"a pass of up to {size} tokens ran without some noise" for size, w in seen.items() if not all(w)]


def summary(out):
    from pouw.coverage import RunCoverage

    found = {c: json.loads((out / f"{c}.json").read_text()) for c in CONFIGS if (out / f"{c}.json").exists()}
    lines, failed = [], [f"{c} left no result" for c in CONFIGS if c not in found]
    for c in ("noisy", "noisy-head"):
        if "error" in found.get(c, {}):
            failed.append(f"{c}: the tile check stopped: {found[c]['error']}")
        elif "rounds" in found.get(c, {}):
            part, problems = tiles_summary(found[c]["rounds"], found[c]["uneven"])
            lines += [f"{c}: {part[0]}", *part[1:]]
            failed += [f"{c}: {problem}" for problem in problems]
    if head := found.get("noisy-head"):
        layers = json.loads((out / "noisy-head-coverage" / "config.json").read_text())["num_hidden_layers"]
        steps = [json.loads(line) for line in (out / "noisy-head.steps.jsonl").read_text().splitlines()]
        part, problems = noise_summary([step for step in steps if step["time"] >= head["ready"]], layers)
        lines += part
        failed += problems
    lines.append("Next tokens over an English text")
    for c, r in found.items():
        mine, same = r["next_tokens"], []
        for other in found.keys() - {c}:
            equal = sum(a == b for a, b in zip(mine, found[other]["next_tokens"]))
            same.append(f"{equal / len(mine):.2%} as {other}")
        lines.append(
            f"   {c}: right {r['right']:.2%}, log loss {r['log_loss']:.4f}; same choice: {', '.join(sorted(same))}"
        )
    lines.append("Generation, 32 requests, rough")
    base = found.get("fp8", {}).get("generation_tok_s")
    for c, r in found.items():
        slower = f", {base / r['generation_tok_s']:.2f} times slower than fp8" if base else ""
        lines.append(f"   {c}: {r['generation_tok_s']} tokens/s{slower}; started in {r['startup_s']} s")
    for run in sorted(out.glob("*-coverage")):
        report = RunCoverage(run).report()
        left = ", ".join(f"{reason} {share:.2%}" for reason, share in report["uncovered_share"].items())
        lines.append(f"   {run.name.removesuffix('-coverage')}: {report['noisy_share']:.2%} covered; left: {left}")
    lines += ["PASSED" if not failed else "FAILED", *(f"   {problem}" for problem in failed)]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return bool(failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=CONFIGS)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--tiles", action="store_true", help="check the tiles of noisy too, without the output layer")
    p.add_argument(
        "--attention-backend", help="such as FLASH_ATTN on a B300 without nvcc, where vLLM's choice needs it"
    )
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    if args.summary:
        sys.exit(summary(args.summary))
    args.out.mkdir(parents=True, exist_ok=True)
    main(args)
