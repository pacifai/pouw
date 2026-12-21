"""Matched clean and corrected BF16 generation with the same uninstrumented dense kernel."""

import hashlib
import statistics
from pathlib import Path
from time import perf_counter

import torch
from serving import ORDER, PROMPT, REVISION, STEPS, Serving, _different, _snapshot, require

# Original prose fixtures. Windows may share context, but target spans are disjoint.
_PASSAGES = """
The last train to the coast left at six on Fridays. Andrea carried a rolled map, a small tin of
pencils and an envelope from the town surveyor. Her assignment was to draw the new footpath beside
the salt marsh. She expected to finish by noon on Saturday, leaving time to swim before the return
journey. At the station she discovered that the wooden bridge had washed away in a storm. The local
boatman offered to take her across, but he would have to wait for the tide. They spread the map over
an upturned crate and began to mark the points where the old path disappeared under the water.

An orchestra preparing a new score sometimes asks the composer to sit in the middle of the hall.
The balance the conductor hears from the podium can be quite different from the blend that reaches
the audience. A quiet line in the clarinets may carry clearly across several rows of seats while
a louder figure in the lower strings loses definition. During a rehearsal the conductor can try
a different arrangement of the players or ask one section to shorten a note. It helps to change
one thing at a time and listen from several seats before settling on a solution.

What would it take to keep a small greenhouse warm overnight? A class decided to compare two
identical glass boxes on a sunny windowsill. The students filled a dark container with water and
placed it inside one box. They put an empty container of the same size in the other. At sunset
they moved both boxes away from the window and recorded the temperature every five minutes.
The first graph showed an unexpected jump near the end of the experiment. A note in the class
diary explained that the caretaker had opened the door just as the last readings were taken.

Cities often publish estimates of how long it takes to reach a park on foot. The answer depends
on the entrances marked on the map. A family living beside a fenced garden may have to walk
around an entire block to find the gate. A railway line can add a much longer detour. Our planning
team tried drawing routes from every residential street to the nearest public entrance. We then
compared the results with journeys recorded by volunteers, paying special attention to crossings
where people waited through several cycles of the traffic lights.

A shop receives twelve boxes of paper on Monday morning. Each box holds twenty packs, and every
pack contains five hundred sheets. The first customer orders three full boxes and seven extra
packs. The second customer buys half the remaining packs, rounded down to the nearest whole pack.
How many sheets of paper are left in the shop? Begin by converting all the boxes to packs. There
are two hundred and forty packs at the start of the day. After subtracting the first order we
can work out the quantity available to the second customer.

When I started repairing old cameras I kept every screw in a single tray. It took only one
complicated shutter to convince me to change my system. Two screws that looked alike under the
desk lamp differed in length by less than a millimetre. The longer one stopped a lever from moving
freely when I put the mechanism back together. I now draw a rough outline of the camera on a
sheet of cardboard and press each screw into the spot where it belongs. A photograph of each
stage also helps when several springs cross the same part of the frame.

The museum wanted to make its collection of handwritten letters easier to search. Volunteers
had entered thousands of names into a spreadsheet, but the same person often appeared under
several spellings. An editor proposed assigning a number to each correspondent and keeping
the spelling from each letter alongside it. The group tested the idea on a single family archive.
They found that dates and addresses were as useful as signatures when deciding which relative
had written a particular letter. Uncertain matches were set aside for a second reader.
"""


def _tokens(tokenizer, count):
    ids = tokenizer(_PASSAGES, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    width = PROMPT + STEPS - 1
    bos = tokenizer.bos_token_id
    require(bos is not None and count > 0 and len(ids) >= width + (count - 1) * STEPS, "insufficient prose")
    starts = [i * (len(ids) - width) // max(count - 1, 1) for i in range(count)]
    rng = torch.Generator().manual_seed(471)
    rows = [[bos, *ids[start : start + width]] for start in starts]
    require(len({tuple(row[:PROMPT]) for row in rows}) == count, "repeated prompts")
    require(len({tuple(row[PROMPT:]) for row in rows}) == count, "repeated target span")
    return torch.tensor(rows, dtype=torch.long, device="cpu")[torch.randperm(count, generator=rng, device="cpu")]


def _metrics(clean, noisy, targets):
    require(clean.shape[:-1] == targets.shape and targets.numel() > 0, "misaligned targets")
    changed = int(_different(clean, noisy))
    x, y = clean.double(), noisy.double()
    error = y - x
    # Break ties by token ID, including at the boundary of the top five.
    a = torch.argsort(x, descending=True, stable=True)[..., :5].contiguous()
    b = torch.argsort(y, descending=True, stable=True)[..., :5].contiguous()
    log_p, log_q = x.log_softmax(-1), y.log_softmax(-1)
    return dict(
        predictions=targets.numel(),
        logit_values=clean.numel(),
        bit_mismatches=changed,
        top1_changes=int((a[..., 0] != b[..., 0]).sum()),
        top5_overlap=int((a.unsqueeze(-1) == b.unsqueeze(-2)).sum()),
        clean_correct=int((a[..., 0] == targets).sum()),
        noisy_correct=int((b[..., 0] == targets).sum()),
        squared_error=float(error.square().sum()),
        reference_energy=float(x.square().sum()),
        max_abs_error=float(error.abs().max()),
        clean_ce_sum=float(-log_p.gather(-1, targets.unsqueeze(-1)).sum()),
        noisy_ce_sum=float(-log_q.gather(-1, targets.unsqueeze(-1)).sum()),
        kl_sum=float((log_p.exp() * (log_p - log_q)).sum()),
    )


class _Dispatch:
    """Use the same interval-zero path in Serving for both arms."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.names = {}
        self.noisy = None

    def prepare(self, modules, head):
        matrices = [(key, mod.weight) for key, mod in modules.items() if key[1] != "attention"]
        matrices.append(((32, "head"), head.weight))
        require([key for key, _ in matrices] == [k for k in ORDER if k[1] != "attention"], "incomplete weights")
        for (layer, projection), weight in matrices:
            name = f"{layer}.{projection}"
            require(id(weight) not in self.names, "duplicate weight")
            self.names[id(weight)] = name
            self.kernel.prepare(weight, name)

    def __call__(self, x, w, interval):
        require(interval == 0 and self.noisy is not None and id(w) in self.names, "unplanned projection")
        y = self.kernel.linear(x, w, self.names[id(w)], self.noisy)
        require(y.dtype == torch.bfloat16 and y.device == x.device, "invalid kernel output")
        return y, None

    def run(self, serving, tokens, seed, noisy):
        self.kernel.begin(seed)
        self.noisy = noisy
        try:
            return serving.generate(tokens, 0, audit=False)
        finally:
            self.noisy = None


@torch.no_grad()
def _batch(serving, tokens, log, repeats, dispatch=None):
    batch = len(tokens)
    targets = tokens[:, PROMPT:].T.contiguous()
    if dispatch is None:
        dispatch = serving.kernel
    seed_base = batch * 100_000
    _, ref = dispatch.run(serving, tokens, seed_base, False)
    dispatch.run(serving, tokens, seed_base, True)
    pairs = []
    for repeat in range(repeats):
        seed = seed_base + repeat + 1
        order = ["clean", "noisy"] if repeat % 2 == 0 else ["noisy", "clean"]
        logits, times = {}, {}
        for arm in order:
            trial, logits[arm] = dispatch.run(serving, tokens, seed, arm == "noisy")
            times[arm] = trial.timings()
            del trial
        require(not int(_different(ref, logits["clean"])), "clean baseline changed")
        x, y = logits["clean"], logits["noisy"]
        log(
            dict(
                event="noise_serving_trial",
                batch=batch,
                repeat=repeat,
                seed=seed,
                order=order,
                **times,
                prefill=_metrics(x[:1], y[:1], targets[:1]),
                decode=_metrics(x[1:], y[1:], targets[1:]),
            )
        )
        pairs.append(times)

    stats = {}
    for metric in ("prefill_ms", "decode_ms", "generate_ms"):
        stats[metric] = dict(
            clean=statistics.median(t["clean"][metric] for t in pairs),
            noisy=statistics.median(t["noisy"][metric] for t in pairs),
            ratio=statistics.median(t["noisy"][metric] / t["clean"][metric] for t in pairs),
        )
    log(dict(event="noise_serving_summary", batch=batch, **stats))


def run_noise_serving(model_path, kernel, log, batches=(1, 2, 4, 8, 16), repeats=3):
    from vllm import LLM, SamplingParams, __version__

    require(__version__.startswith("0.28.0"), "requires vLLM 0.28.0")
    require(batches and min(batches) > 0 and len(set(batches)) == len(batches) and 0 < repeats < 100_000, "bad sweep")
    _snapshot(Path(model_path))
    torch.cuda.empty_cache()
    llm = LLM(
        model=str(model_path),
        dtype="bfloat16",
        load_format="safetensors",
        trust_remote_code=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_chunked_prefill=False,
        tensor_parallel_size=1,
        max_num_seqs=max(batches),
        max_model_len=256,
        max_num_batched_tokens=max(max(batches) * PROMPT, 256),
        kv_cache_memory_bytes=2048 * 1024**2,
        attention_config={"backend": "FLASH_ATTN"},
        seed=471,
        disable_log_stats=True,
        generation_config="vllm",
    )
    tokens = _tokens(llm.get_tokenizer(), sum(batches))
    params = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True, detokenize=False)
    dispatch = _Dispatch(kernel)
    serving = Serving(llm, params, dispatch)
    log(
        dict(
            event="noise_serving_start",
            vllm=__version__,
            revision=REVISION,
            token_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
            noise_scale=kernel.noise_scale,
            rank=32,
            prompt_tokens=PROMPT,
            decode_steps=STEPS - 1,
            batches=batches,
            repeats=repeats,
            teacher_forced=True,
            attention="native FlashAttention",
            weighting="fixed per projection",
            activation_noise="resampled per invocation",
            corpus="original prose windows with disjoint targets",
            unique_positions=STEPS * len(tokens),
        )
    )
    with torch.no_grad():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        start = perf_counter()
        dispatch.prepare(serving.modules, serving.model.lm_head)
        torch.cuda.synchronize()
        log(
            dict(
                event="noise_weight_prep",
                elapsed_ms=1000 * (perf_counter() - start),
                allocated_bytes=torch.cuda.memory_allocated() - initial,
                peak_extra_bytes=torch.cuda.max_memory_allocated() - initial,
                matrices=len(dispatch.names),
            )
        )
    torch.cuda.reset_peak_memory_stats()
    for group in tokens.split(list(batches)):
        _batch(serving, group.cuda(), log, repeats)
    log(dict(event="noise_serving_complete", peak_bytes=torch.cuda.max_memory_allocated()))
