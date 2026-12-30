"""Llama 3.1 8B on a CPU, with the plugin's noisy 8-bit multiplications simulated in fp32.

Runs each configuration on the same prompts, one layer at a time so that only
one layer's weights are in memory, and compares the next tokens. The arithmetic
follows upstream's zk-pow/src/v4/api: noise.rs, quantization.rs, prequant.rs.
Not simulated: the GPU's reduced-precision accumulation, and the bf16 rounding
of the noise correction.
"""

import json
import os
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

F = np.float32
MAX, RANK, BLOCK = F(448), 32, 8
POOL = ThreadPoolExecutor(os.cpu_count())
REPO = "https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/resolve/a2856192dd7c25b842431f39c179a6c2c2f627d1/"
LAYERS, H, HEADS, KV, D = 32, 4096, 32, 8, 128


def by_rows(fn, *arrays, rows=None, grain=256):
    """fn over chunks of rows, in threads, joined again."""
    n = rows or len(arrays[0])
    parts = list(POOL.map(lambda i: fn(*(a[i : i + grain] for a in arrays)), range(0, n, grain)))
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate(p) for p in zip(*parts))
    return np.concatenate(parts)


def bf16(x):
    u = np.ascontiguousarray(x, F).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(F).reshape(np.shape(x))


def e4m3(x):
    x = np.clip(x, -MAX, MAX).astype(F, copy=False)
    a = np.abs(x)
    u = a.view(np.uint32)
    r = ((u + np.uint32(0x7FFFF) + ((u >> 20) & 1)) & np.uint32(0xFFF00000)).view(F)
    r = np.where(a < F(2**-6), np.rint(a * F(512)) / F(512), r)
    return np.copysign(r, x)


def pre_quant(x):
    n, k = x.shape
    b = x.reshape(n, -1, BLOCK)
    s = bf16(np.maximum(np.abs(b).max(-1), F(2.0**-100)) * F(1 / 127))[..., None]
    return (np.clip(np.rint(b * (F(1) / s)), -127, 127) * s).reshape(n, k)


def noise_lines(rng, n):
    b = rng.integers(0, 256, (n, RANK))
    m = (b & 127) + 1.0
    v = np.where(b >> 7, -m, m).astype(F)
    norm = np.floor(np.sqrt((v.astype(np.float64) ** 2).sum(1) * 1024)).astype(F)
    return e4m3(bf16(v * bf16(F(8192) / bf16(norm))[:, None]))


def _noisy(x, e, f, delta, g, wrap):
    """What the product uses of a row once its noise is removed, and the row's scaled RMS.

    A row whose scaled RMS s is under 4 gives the replacement codes a negative
    exponent. The GPU keeps its low four bits, 15 (wrap), so they turn into the
    largest codes. The CPU code for the weights stops at 0.
    """
    l2 = bf16(np.sqrt((x.astype(np.float64) ** 2).mean(1)).astype(F))
    u = l2.view(np.uint32) >> 16
    l2 = np.maximum((((u + 2) & ~np.uint32(3)) << 16).astype(np.uint32).view(F), F(2.0**-32))
    linf = np.maximum(bf16(np.abs(x).max(1)), F(2.0**-32))
    ratio = delta * RANK**0.5
    alpha = bf16(MAX / bf16(bf16(np.full(1, ratio, F)) * l2 + linf))
    beta = bf16(bf16(alpha * l2) * bf16(np.full(1, ratio / 65536, F)))
    noise = (e @ f.T) * beta[:, None]
    mix = alpha[:, None] * x + noise
    q = e4m3(mix)
    s = alpha * l2
    bound = e4m3(np.where(s < 8, F(g[1]), F(g[0])) * s)
    inside = np.abs(q) < bound[:, None]
    inside &= np.repeat(((mix[:, ::4].view(np.uint32) >> 8) & 0x7F) < 112, 4, 1)
    field = np.frexp(s)[1] - 1 - 9 + 7
    field = np.where(field < 0, 15 if wrap else 0, field)
    r, c = np.nonzero(inside)
    a = np.abs(q[r, c])
    _, ex = np.frexp(np.maximum(a, F(2**-6)))
    man = np.where(a < 2**-6, np.rint(a * 512), np.rint(a * np.exp2(4.0 - ex)) - 8).astype(int) & 7 | 1
    fe = field[r]
    q[r, c] = np.copysign(np.where(fe == 0, man * 2.0**-9, (8 + man) * np.exp2(fe - 10.0)), mix[r, c])
    return ((q - noise) / alpha[:, None]).astype(F), s


def noisy(x, e, f, delta=1.0, g=(0.105, 0.105), wrap=True):
    return by_rows(lambda x, e: _noisy(x, e, f, delta, g, wrap), x, e, rows=len(x))


def fp8(x):
    s = np.maximum(np.abs(x).max(1, keepdims=True), F(1e-12)) / MAX
    return e4m3(x / s) * s


def hadamard(n):
    h = np.ones((1, 1), F)
    while len(h) < n:
        h = np.kron(h, np.array([[1, 1], [1, -1]], F))
    return h


SIGNS = {k: np.random.default_rng(119042 + k).choice(np.array([-1, 1], F), k) for k in (4096, 14336)}


def rotate(x):
    """A Hadamard transform of each 2,048 columns, after fixed signs. Orthogonal."""
    b = hadamard(64) / F(8)
    a = hadamard(32) / F(32**0.5)

    def one(x):
        z = (x * SIGNS[x.shape[1]]).reshape(-1, 32, 64) @ b
        return bf16((a @ z).reshape(x.shape))

    return by_rows(one, x)


# ---- the checkpoint ----


def get(url, start=None, end=None):
    for attempt in range(6):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return r.read()
        except OSError:
            time.sleep(2**attempt)
    raise OSError(url)


class Checkpoint:
    def __init__(self):
        self.shard = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
        self.headers = {}
        for name in set(self.shard.values()):
            n = struct.unpack("<Q", get(REPO + name, 0, 7))[0]
            self.headers[name] = (8 + n, json.loads(get(REPO + name, 8, 7 + n)))

    def tensor(self, name):
        shard = self.shard[name]
        base, header = self.headers[shard]
        a, b = header[name]["data_offsets"]
        parts = POOL.map(lambda i: get(REPO + shard, base + i, base + min(i + 2**26, b) - 1), range(a, b, 2**26))
        u = np.frombuffer(b"".join(parts), np.uint16).astype(np.uint32) << 16
        return u.view(F).reshape(header[name]["shape"])


# ---- the model ----


def norm(x, w):
    return bf16(x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-5).astype(F) * w)


def rope(length):
    inv = 1.0 / 500000.0 ** (np.arange(0, D, 2) / D)
    wavelen = 2 * np.pi / inv
    smooth = (8192 / wavelen - 1) / 3
    mid = (1 - smooth) * inv / 8 + smooth * inv
    inv = np.where(wavelen > 8192, inv / 8, np.where(wavelen < 2048, inv, mid))
    t = np.outer(np.arange(length), inv)
    return np.cos(t).astype(F), np.sin(t).astype(F)


def turn(x, cos, sin):
    a, b = x[..., : D // 2], x[..., D // 2 :]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def attention(qkv, spans):
    out = np.empty((len(qkv), H), F)
    for start, stop in spans:
        t = stop - start
        cos, sin = rope(t)
        q, k, v = np.split(qkv[start:stop], [H, H + KV * D], 1)
        q = turn(q.reshape(t, HEADS, D).transpose(1, 0, 2), cos, sin)
        k = np.repeat(turn(k.reshape(t, KV, D).transpose(1, 0, 2), cos, sin), HEADS // KV, 0)
        v = np.repeat(v.reshape(t, KV, D).transpose(1, 0, 2), HEADS // KV, 0)
        z = q @ k.transpose(0, 2, 1) / F(D**0.5)
        z[:, np.triu(np.ones((t, t), bool), 1)] = -np.inf
        z -= z.max(-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(-1, keepdims=True)
        out[start:stop] = (p @ v).transpose(1, 0, 2).reshape(t, H)
    return bf16(out)


PRODUCTS = ("qkv", "o", "gate_up", "down")
ALL = dict.fromkeys(PRODUCTS)
# For each product: how the activations and the weights are quantized.
CONFIGS = {
    "bf16": dict.fromkeys(PRODUCTS, "exact"),
    "fp8": dict.fromkeys(PRODUCTS, "fp8"),
    "noisy": dict.fromkeys(PRODUCTS, "wrap"),
    "noisy, exponent stopped at 0": dict.fromkeys(PRODUCTS, "stop"),
    "noisy except down": dict.fromkeys(PRODUCTS, "wrap") | {"down": "fp8"},
    "noisy down only": dict.fromkeys(PRODUCTS, "fp8") | {"down": "wrap"},
    "noisy, down rotated": dict.fromkeys(PRODUCTS, "wrap") | {"down": "rotated"},
    "noisy, down in fp8 for uneven rows": dict.fromkeys(PRODUCTS, "wrap") | {"down": "mixed"},
    "plain batch on noisy weights": dict.fromkeys(PRODUCTS, "noisy weights"),
    "noisy, B200": dict.fromkeys(PRODUCTS, "b200"),
}
B200 = dict(delta=0.5, g=(0.08, 0.1))


class Product:
    """One weight matrix, and its product with activations under each way to quantize."""

    def __init__(self, w, seed, ways):
        self.rng = np.random.default_rng(seed)
        n, k = w.shape
        self.f = noise_lines(self.rng, k), noise_lines(self.rng, k)
        self.seed = seed
        e = noise_lines(self.rng, n)
        planes = by_rows(pre_quant, w)
        self.w = {"exact": w}
        self.s = {}
        if ways & {"wrap", "stop", "noisy weights", "mixed"}:
            self.w["noisy"], s = noisy(planes, e, self.f[1])
            self.s["weights"] = float(s.min())
        if "b200" in ways:
            self.w["b200"], s = noisy(planes, e, self.f[1], **B200)
            self.s["weights, B200"] = float(s.min())
        if ways & {"fp8", "mixed"}:
            self.w["fp8"] = by_rows(fp8, planes)
        if "rotated" in ways:
            self.w["rotated"], s = noisy(by_rows(pre_quant, rotate(w)), e, self.f[1])
            self.s["weights, rotated"] = float(s.min())

    def times(self, x, way):
        """The product, and the scaled RMS of each row of activations if noise is added."""
        if way == "exact":
            return bf16(x @ self.w["exact"].T), None
        if way == "fp8":
            return bf16(by_rows(fp8, x) @ self.w["fp8"].T), None
        if way == "noisy weights":
            return bf16(by_rows(fp8, x) @ self.w["noisy"].T), None
        e = noise_lines(np.random.default_rng((*self.seed, 1)), len(x))
        if way == "rotated":
            x = rotate(x)
        options = dict(wrap=way != "stop") | (B200 if way == "b200" else {})
        a, s = noisy(by_rows(pre_quant, x), e, self.f[0], **options)
        out = bf16(a @ self.w[{"rotated": "rotated", "b200": "b200"}.get(way, "noisy")].T)
        if way == "mixed":
            uneven = s < 4
            if uneven.any():
                out[uneven] = bf16(fp8(x[uneven]) @ self.w["fp8"].T)
        return out, s


def run(tokens, spans, out, layers=LAYERS, configs=CONFIGS):
    ck = Checkpoint()
    embed = ck.tensor("model.embed_tokens.weight")
    start = embed[tokens]
    del embed
    hidden = {name: start.copy() for name in configs}
    firsts = np.array([a for a, _ in spans])
    sample = np.sort(np.concatenate([firsts, np.random.default_rng(0).choice(len(tokens), 160, replace=False)]))
    report = {"layers": []}
    for i in range(layers):
        t0 = time.time()
        p = f"model.layers.{i}."
        part = {
            "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "o": ["self_attn.o_proj"],
            "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
            "down": ["mlp.down_proj"],
        }
        products, info = {}, {"layer": i, "weights_s": {}, "rows": {}, "errors": {}}
        for j, name in enumerate(PRODUCTS):
            w = np.concatenate([ck.tensor(f"{p}{x}.weight") for x in part[name]])
            products[name] = Product(w, (i, j), {c[name] for c in configs.values()} | {"exact"})
            info["weights_s"][name] = products[name].s
        n1, n2 = ck.tensor(p + "input_layernorm.weight"), ck.tensor(p + "post_attention_layernorm.weight")

        def product(config, name, x):
            y, s = products[name].times(x, configs[config][name])
            if s is not None:
                low = np.nonzero(s < 4)[0]
                info["rows"].setdefault(config, {})[name] = {
                    "min_s": float(s.min()),
                    "under_4": len(low),
                    "of_them_first": int(np.isin(low, firsts).sum()),
                }
            if config == "bf16":
                square = x.astype(np.float64) ** 2
                share = square.max(1) / np.maximum(square.sum(1), 1e-30)
                info["rows"].setdefault(config, {})[name] = {
                    "largest_share_first": float(share[firsts].max()),
                    "largest_share_other": float(np.delete(share, firsts).max()),
                    "over_half": int((share > 0.5).sum()),
                }
                # Every way on the same activations.
                for way in sorted({c[name] for c in configs.values()} - {"exact"}):
                    z, _ = products[name].times(x[sample], way)
                    e = ((z.astype(np.float64) - y[sample]) ** 2).sum(1) ** 0.5
                    e /= np.maximum((y[sample].astype(np.float64) ** 2).sum(1) ** 0.5, 1e-30)
                    is_first = np.isin(sample, firsts)
                    info["errors"].setdefault(name, {})[way] = {
                        "first": float(np.median(e[is_first])),
                        "first_max": float(e[is_first].max()),
                        "other": float(np.median(e[~is_first])),
                        "other_max": float(e[~is_first].max()),
                    }
            return y

        for c in configs:
            h = hidden[c]
            y = attention(product(c, "qkv", norm(h, n1)), spans)
            h = bf16(h + product(c, "o", y))
            y = product(c, "gate_up", norm(h, n2))
            gate, up = y[:, : y.shape[1] // 2], y[:, y.shape[1] // 2 :]
            gate = bf16(gate / (1 + np.exp(-np.clip(gate, -80, 80))))
            hidden[c] = bf16(h + product(c, "down", bf16(gate * up)))
        report["layers"].append(info)
        print(f"layer {i} done in {time.time() - t0:.0f} s", flush=True)
        json.dump(report, open(out, "w"))
    final, head = ck.tensor("model.norm.weight"), ck.tensor("lm_head.weight")
    top, loss = {}, {}
    target = np.append(tokens[1:], 0)
    for c in configs:
        x, a, b = norm(hidden[c], final), [], []
        for at in range(0, len(x), 256):
            z = (x[at : at + 256] @ head.T).astype(np.float64)
            z -= z.max(1, keepdims=True)
            a.append(z.argmax(1))
            b.append(np.log(np.exp(z).sum(1)) - z[np.arange(len(z)), target[at : at + 256]])
        top[c], loss[c] = np.concatenate(a), np.concatenate(b)
    scored = np.ones(len(tokens), bool)
    scored[[b - 1 for _, b in spans]] = False
    # Amir's 144 predictions: positions 127 to 135 of the 16 short prompts.
    amir = np.zeros(len(tokens), bool)
    for a, b in spans:
        if b - a == 137:
            amir[a + 127 : a + 136] = True
    report["scores"] = {
        label: {
            c: {
                "correct": int((top[c] == target)[mask].sum()),
                "of": int(mask.sum()),
                "same_as_bf16": int((top[c] == top["bf16"])[mask].sum()),
                "loss": float(loss[c][mask].mean()),
            }
            for c in configs
        }
        for label, mask in (("amir", amir), ("all", scored))
    }
    json.dump(report, open(out, "w"))


def prompts():
    from tokenizers import Tokenizer

    from pydoc_data.topics import topics

    open("tokenizer.json", "wb").write(get(REPO + "tokenizer.json"))
    tokenizer = Tokenizer.from_file("tokenizer.json")
    passages = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "passages.json")))
    rows = []
    for i in range(16):
        text = f"Case {i + 1}: Read the notes and explain the options, evidence, and next steps.\n\n"
        text += "".join(passages[(i + t) % len(passages)] + "\n\n" for t in range(4))
        rows.append(tokenizer.encode(text).ids[:137])
    names = sorted(topics)
    for i in range(4):
        text = "\n\n".join(topics[n] for n in names[i * 15 : (i + 1) * 15])
        rows.append(tokenizer.encode(text).ids[:512])
    ends = np.cumsum([len(r) for r in rows])
    assert all(r[0] == 128000 for r in rows) and [len(r) for r in rows] == [137] * 16 + [512] * 4
    return np.concatenate(rows), [(int(e - len(r)), int(e)) for e, r in zip(ends, rows)]


GROUPS = {
    "main": ["bf16", "fp8", "noisy", "noisy, exponent stopped at 0"],
    "where": ["bf16", "noisy except down", "noisy down only", "noisy, down rotated"],
    "other": ["bf16", "plain batch on noisy weights", "noisy, B200", "noisy, down in fp8 for uneven rows"],
    "first": ["bf16", "fp8", "noisy", "noisy, exponent stopped at 0", "noisy, down rotated", "noisy, B200"],
}

if __name__ == "__main__":
    group = sys.argv[1]
    run(*prompts(), sys.argv[2], 3 if group == "first" else LAYERS, {c: CONFIGS[c] for c in GROUPS[group]})
