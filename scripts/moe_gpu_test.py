"""A short test of the patch that writes the tile hashes of expert layers, on one B200 or B300.

  python moe_gpu_test.py
  python moe_gpu_test.py --model <an fp8 mixture-of-experts checkpoint> --moe-backend deep_gemm

Without --model it first writes a small model with random weights, which
needs no download and no compiler.

It serves prompts that fill a forward pass of 8,192 tokens, from which the
plugin adds noise to the experts. For the expert layers of the first, a middle
and the last layer, it compares what the GPU left behind with the CPU: the
stacked weights, the Merkle roots of the activations and of the routing, and
the hashes of some tiles. It also checks every choice of an expert with the
declared router, as the verifier does for the tiles it opens. Then it opens a
commitment to those layers' tiles to pouw's verifier. The last line says PASSED
or FAILED.

A few honest tiles can have another hash, where the GPU and upstream's library
round a row's norm to different steps. Those are counted, and fail nothing.

A model of your own has to fit on one GPU, with 1.25 bytes more for each
weight of its experts. The plugin takes at most 64 experts on a GPU. If each
row goes to 8 of them, their inner size has to be 2,048: its kernels for
generation take no other, and a layer that they refuse runs without noise in
prefill too. DeepGEMM's kernels need nvcc, and triton's don't.
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROWS = 8192
PROMPT = 1024
PICKS, TILES_EACH = 60, 40
# Rows per expert that went elsewhere, to see how many of them the router check would let pass for it.
OTHER_ROWS = 200
# How close to the middle of two steps a norm has to be for the GPU to round it another way.
ROUNDING = 2**-16
W_INTERVAL_S = 300
HEADS, KEY_VALUE_HEADS, HEAD_SIZE = 16, 4, 128
# The small model, in the shape that upstream tests its kernels for generation with.
SMALL = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "moe_intermediate_size": 2048,
    "num_experts": 32,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 3,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KEY_VALUE_HEADS,
    "head_dim": HEAD_SIZE,
    "vocab_size": 32768,
    "max_position_embeddings": 8192,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
    "norm_topk_prob": True,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "rope_theta": 1e6,
    "attention_bias": False,
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
}


def set_environment():
    os.environ |= {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
        "HF_HUB_OFFLINE": "1",
        # Its sampler is compiled when vLLM starts, and a GPU server may have no compiler.
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "MINER_NO_GATEWAY": "true",
        "MINER_WRITE_TILE_HASHES": "1",
        # The patch writes no hashes of dense layers on these GPUs, so noise goes to the experts alone.
        "PEARL_IGNORED_LAYERS": r"re:^(?!model\.layers\.[0-9]+\.mlp\.experts$).*",
    }


def write_small_model(folder, config=SMALL):
    """A checkpoint with random weights: its experts in fp8, everything else in bf16."""
    import torch
    from safetensors.torch import save_file

    generator, tensors, in_bf16 = torch.Generator().manual_seed(0), {}, ["lm_head"]
    hidden, inner = config["hidden_size"], config["moe_intermediate_size"]
    heads, key_value_heads = config["num_attention_heads"], config["num_key_value_heads"]

    def random_weights(rows, columns):
        return torch.randn(rows, columns, generator=generator) * columns**-0.5

    def write(name, rows, columns):
        tensors[f"{name}.weight"] = random_weights(rows, columns).to(torch.bfloat16)

    def write_norm(name, size=hidden):
        tensors[f"{name}.weight"] = torch.ones(size, dtype=torch.bfloat16)

    # The embeddings are larger than what a layer adds, so different tokens keep choosing different experts.
    tensors["model.embed_tokens.weight"] = torch.randn(config["vocab_size"], hidden, generator=generator).to(
        torch.bfloat16
    )
    write("lm_head", config["vocab_size"], hidden)
    write_norm("model.norm")
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        for name, count in (("q", heads), ("k", key_value_heads), ("v", key_value_heads)):
            write(f"{prefix}.self_attn.{name}_proj", count * config["head_dim"], hidden)
        write(f"{prefix}.self_attn.o_proj", hidden, heads * config["head_dim"])
        write(f"{prefix}.mlp.gate", config["num_experts"], hidden)
        in_bf16 += [f"{prefix}.self_attn.{name}_proj" for name in "qkvo"] + [f"{prefix}.mlp.gate"]
        for name in ("self_attn.q_norm", "self_attn.k_norm"):
            write_norm(f"{prefix}.{name}", config["head_dim"])
        for name in ("input_layernorm", "post_attention_layernorm"):
            write_norm(f"{prefix}.{name}")
        for expert in range(config["num_experts"]):
            for part, shape in (("gate", (inner, hidden)), ("up", (inner, hidden)), ("down", (hidden, inner))):
                name = f"{prefix}.mlp.experts.{expert}.{part}_proj.weight"
                tensors[name], tensors[f"{name}_scale_inv"] = to_fp8(random_weights(*shape))
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    fp8 = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": in_bf16,
    }
    (folder / "config.json").write_text(json.dumps({**config, "quantization_config": fp8}, indent=1))


def to_fp8(weights):
    """The weights as fp8 codes, and the scale of each block of 128 x 128."""
    import torch

    rows, columns = weights.shape
    blocks = weights.view(rows // 128, 128, columns // 128, 128)
    scales = blocks.abs().amax(dim=(1, 3)) / 448
    codes = (blocks / scales[:, None, :, None]).view(rows, columns).to(torch.float8_e4m3fn)
    return codes, scales


def configured(model, name):
    config = json.loads((model / "config.json").read_text())
    return config.get("text_config", config)[name]


def expert_layers(model):
    """The first, a middle and the last layer that has experts."""
    layers = {int(name.split(".")[2]) for name in weight_files(model) if ".mlp.experts." in name}
    if not layers:
        raise SystemExit("the checkpoint has no experts")
    layers = sorted(layers)
    return sorted({layers[0], layers[len(layers) // 2], layers[-1]})


def weight_files(model):
    """The checkpoint's file for each tensor."""
    index = model / "model.safetensors.index.json"
    if index.exists():
        return {name: model / file for name, file in json.loads(index.read_text())["weight_map"].items()}
    from safetensors import safe_open

    with safe_open(str(model / "model.safetensors"), framework="pt") as f:
        return dict.fromkeys(f.keys(), model / "model.safetensors")


def declared_experts(model, layers, power_of_two_scales, experts_per_row):
    """The stacked experts of these layers and their routers, as the verifier declares them."""
    from safetensors import safe_open

    from pouw.setup.block_fp8 import decode
    from pouw.setup.declared_weights import BLOCK_SCALES, EXPERT_PART, ROUTER, DeclaredWeights

    files, tensors = weight_files(model), {}

    def read(name):
        with safe_open(str(files[name]), framework="pt") as f:
            return f.get_tensor(name)

    for name in files:
        if (EXPERT_PART.match(name) or ROUTER.match(name)) and int(name.split(".")[2]) in layers:
            tensors[name] = read(name)
            if name + BLOCK_SCALES in files:
                tensors[name] = decode(tensors[name], read(name + BLOCK_SCALES), power_of_two_scales)
    return DeclaredWeights.quantize(tensors, experts_per_row=experts_per_row)


def check_router(name, router, rows, routing):
    """Whether the declared router chooses each expert that the GPU sent a row to, as far as 8 bits can tell."""
    import numpy as np

    from pouw.setup.router import TOLERANCE
    from pouw.upstream import QuantizedMatrix

    def behind(expert, some):
        return router.behind(QuantizedMatrix(rows.codes[some], rows.scales[some]), expert)

    everyone = range(rows.shape[0])
    others = [sorted(set(everyone) - set(chosen)) for chosen in routing]
    others = [random.sample(rest, min(OTHER_ROWS, len(rest))) for rest in others]
    own, elsewhere = (
        np.concatenate([behind(expert, some) for expert, some in enumerate(lists) if some])
        for lists in (routing, others)
    )
    print(
        f"   {name}: {len(own)} choices of an expert, {(own > 0).sum()} others in 8 bits, the farthest by"
        f" {own.max():.2f} of the {TOLERANCE:.0f} allowed; {(elsewhere <= TOLERANCE).mean():.2%} of other experts"
        " would pass",
        flush=True,
    )
    refused = int((own > TOLERANCE).sum())
    return [f"{name}: the router check refuses {refused} of {len(own)} choices"] if refused else []


def rounds_either_way(opened, matrix):
    """Whether the norm of a row in this tile is about halfway between two of the steps that it is rounded to."""
    import numpy as np

    from pouw.upstream import QuantizedMatrix

    cols = opened.rows[1]
    for rows in (opened.activations, QuantizedMatrix(matrix.codes[cols], matrix.scales[cols])):
        # In units of a bf16 value's last place, from 128 to 256. It is rounded to bf16, and then to a multiple of 4.
        norms = np.frexp(np.sqrt((rows.values() ** 2).mean(axis=1)))[0] * 256
        if (np.abs((norms + 0.5) % 4 - 2) < ROUNDING * norms).any():
            return True
    return False


def check_layer(name, matrix, router, keys, key_age, kept, leaf):
    """The layer's multiplication again on the CPU, the GPU's tile hashes, and what differs between the two."""
    import numpy as np
    import torch

    from pouw.commitment import Claim
    from pouw.upstream import EXPERT_FORMAT, GPU_TILE, NoisyProduct, QuantizedMatrix

    starts = kept.m_indptr.tolist()
    table = kept.tokens.cpu().tolist()
    routing = [table[start:end] for start, end in zip(starts, starts[1:])]
    scales = kept.scales.cpu().view(torch.int16).numpy().view(np.uint16)
    rows = QuantizedMatrix(kept.codes.cpu().numpy(), scales)
    product = NoisyProduct(
        keys,
        rows,
        matrix,
        replace(EXPERT_FORMAT, activations_leaf=leaf),
        key_age,
        routing,
    )
    problems = check_router(name, router, rows, routing)
    if (bytes(kept.root_codes.cpu().numpy()), bytes(kept.root_scales.cpu().numpy())) != product.a_roots:
        problems.append(f"{name}: the GPU's Merkle roots of the activations differ")
    if bytes(kept.commitments[:32].cpu().numpy()) != product.routing.root:
        problems.append(f"{name}: the GPU's Merkle root of the routing differs")
    claim = Claim(*product.shape, product.a_roots, product.b_roots, product.weights_key, product.routing)
    digests = kept.tile_hashes(GPU_TILE.rows).cpu().numpy()
    own = [bytes(digest) for digest in digests]
    if len(own) != claim.tiles:
        return claim, product, own, [*problems, f"{name}: {len(own)} hashes for {claim.tiles} tiles"]
    tiles = random.sample(range(claim.tiles), min(TILES_EACH, claim.tiles))
    wrong = filtered = rounded = 0
    for tile in tiles:
        opened = product.open(*claim.corner(tile))
        recomputed = opened.recompute_hash(keys.activations_key)
        filtered += recomputed is None
        if recomputed not in (None, own[tile]):
            either = rounds_either_way(opened, matrix)
            rounded += either
            wrong += not either
    print(
        f"   {name}: {len(tiles)} of {claim.tiles} tiles, {filtered} filtered, {wrong} with another hash,"
        f" {rounded} more that rounding explains",
        flush=True,
    )
    if wrong:
        problems.append(f"{name}: {wrong} of {len(tiles)} tiles have another hash")
    return claim, product, own, problems


def check_commitment(verifier, keys, products, hashes):
    """One commitment to every tile of the layers, and the openings of the tiles that its hash picks."""
    from pouw.commitment import Commitment
    from pouw.merkle_tree import MerkleTree
    from pouw.verifier.check import Check

    tree = MerkleTree(hashes)
    commitment = Commitment(keys.activations_key, tree.root, tuple(products))
    committed = verifier.commit({"keys": keys.message(), **commitment.to_dict()}, now=keys.issued_at + 1)
    if not committed.accepted:
        return [f"the verifier refused the commitment: {committed.reason}"]
    problems, credit, rounded = [], None, 0
    for tile in commitment.picks(PICKS):
        claim, *corner = commitment.tile(tile)
        opened = products[claim].open(*corner)
        opening = {
            "commitment": commitment.digest.hex(),
            "tile": tile,
            "opened_tile": opened.encode(),
            "tile_hash": hashes[tile].hex(),
            "path": [node.hex() for node in tree.path(tile)],
        }
        verdict = verifier.open(opening)
        credit = verdict.credit if verdict.credit is not None else credit
        if verdict.check == Check.TILE_HASH and rounds_either_way(opened, verifier.weights.matrices[verdict.matrix]):
            rounded += 1
        elif not verdict.accepted:
            problems.append(f"the verifier refused tile {tile} of {verdict.matrix}: {verdict.reason}")
    if rounded:
        print(f"   no credit, as the verifier here takes only its own rounding, which {rounded} picks differ from")
    if credit is not None:
        print(f"   the commitment earned {credit / commitment.work:.1%} of its work, at {PICKS} picks", flush=True)
    return problems


def check_pass(verifier, states, keys):
    """Everything that the last forward pass left behind."""
    import torch
    from vllm_miner.mining.kept_launch import kept_launch
    from vllm_miner.mining.lottery import activation_commit_leaf

    torch.cuda.synchronize()
    products, hashes, problems = {}, [], []
    for name, matrix in verifier.weights.matrices.items():
        state = states.get(name)
        if state is None or state.job_ctx is None or kept_launch(state, ROWS) is None:
            problems.append(f"{name} doesn't run with noise; vLLM's log says why")
            continue
        codes, scales = state.host_planes(slice(0, 4096))
        declared_codes, declared_scales = matrix.planes()
        same = torch.equal(codes, declared_codes[:4096]) and torch.equal(
            scales.view(torch.int16), declared_scales[:4096].view(torch.int16)
        )
        if not same:
            problems.append(f"{name}: the GPU holds other weights than the declared ones")
            continue
        if bytes(state.job_ctx.job.incomplete_header_bytes) != keys.activations_key.raw:
            problems.append(f"{name} ran under another activations key")
            continue
        key_age = [key.raw for key in keys.weights_keys].index(bytes(state.job_ctx.b_proof.ancestor_header))
        leaf = activation_commit_leaf(ROWS, state.k, state.weight.device)
        kept = kept_launch(state, ROWS)
        claim, product, own, found = check_layer(
            name, matrix, verifier.weights.routers[name], keys, key_age, kept, leaf
        )
        problems += found
        products[claim] = product
        hashes += own
    return problems or check_commitment(verifier, keys, products, hashes)


def main(args):
    set_environment()
    if args.model is None:
        with tempfile.TemporaryDirectory() as folder:
            write_small_model(Path(folder))
            # vLLM's own choice of attention on this GPU needs kernels that are compiled or downloaded first.
            return run(Path(folder), args.moe_backend, attention_backend="TRITON_ATTN")
    return run(args.model, args.moe_backend)


def run(model, moe_backend, **options):
    from pearl_gateway.comm.dataclasses import MiningJob
    from vllm import LLM, SamplingParams
    from vllm_miner.layer_state import all_states
    from vllm_miner.plugin.runtime import try_get_async_manager

    from pouw.beacon.issuer import KeyIssuer
    from pouw.verifier.check import Verifier
    from pouw.verifier.key_source import IssuedKeys

    layers = expert_layers(model)
    weights = declared_experts(model, layers, moe_backend == "deep_gemm", configured(model, "num_experts_per_tok"))
    print(f"declared {', '.join(weights.matrices)}", flush=True)
    sizes = [1, 8, 64, 512, 1024, 2048, 4096, ROWS]
    llm = LLM(
        model=str(model),
        quantization="pearl",
        max_model_len=4096,
        max_num_batched_tokens=ROWS,
        max_num_seqs=64,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        kernel_config={"moe_backend": moe_backend},
        compilation_config={"cudagraph_capture_sizes": sizes, "max_cudagraph_capture_size": ROWS},
        **options,
    )
    issuer, now = KeyIssuer(a_interval_s=1, w_interval_s=W_INTERVAL_S, keep_s=10**9), time.time()
    verifier = Verifier(IssuedKeys(issuer), weights, PICKS, max_key_age_s=60)
    states = {f"{state.layer_name}.gate_up_proj.weight": state for state in all_states()}
    manager = try_get_async_manager()
    vocabulary, problems = configured(model, "vocab_size"), []
    # The second jump replaces every weights key.
    for keys_are, later_s in (("the first keys", 0), ("a new activations key", 5), ("new keys", 5 * W_INTERVAL_S)):
        now += later_s
        keys = issuer.issue(now)
        job = MiningJob.from_dict(keys.message())
        manager._client.get_mining_info = lambda job=job: job
        while manager.get_mining_job() != job:
            time.sleep(0.05)
        prompts = [
            {"prompt_token_ids": [random.randrange(1000, vocabulary - 1000) for _ in range(PROMPT)]}
            for _ in range(ROWS // PROMPT)
        ]
        llm.generate(prompts, SamplingParams(temperature=0, max_tokens=1, detokenize=False), use_tqdm=False)
        print(f"Under {keys_are}:", flush=True)
        problems += [f"{keys_are}: {problem}" for problem in check_pass(verifier, states, keys)]
    print("PASSED" if not problems else "\n".join([*problems, "FAILED"]))
    return bool(problems)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path)
    p.add_argument("--moe-backend", choices=("deep_gemm", "triton"), default="triton")
    sys.exit(main(p.parse_args()))
