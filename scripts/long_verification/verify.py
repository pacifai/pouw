"""Audit one full_run.py JSONL. Usage: python3 verify.py long.jsonl [--partial]

Checks the recorded numbers against an independent workload reconstruction.
This file has no proof bodies, committed tensors, or independent clock. It
cannot authenticate the log or re-run the cryptographic or numerical verifier.
--partial allows a stopped prefix. Only windows with verdicts earn credit.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

CONFIG = {"pv96": (24, 8192, 96), "long": (24, 8192, 1024), "smoke": (4, 256, 5)}
LONG_SCHEDULE = "3ad6de5d57fad61d71741f3ce129a939fec9c7721c2fe0815dd83142d6a47c5f"
PHASES = ("prefill", "decode")
WIDTH, VOCAB, LAYERS = 4096, 128256, 32
PROJECTIONS = {"qkv": 6144, "o": 4096, "gate_up": 28672, "down": 14336}
STATUSES = {"match", "zero", "policy", "roots", "mismatch", "invalid", "late"}
PICKS = 4414


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    d = dict(pairs)
    require(len(pairs) == len(d), "duplicate JSON field")
    return d


def close(a, b):
    return type(a) in (float, int) and math.isclose(a, b, rel_tol=2e-13, abs_tol=1e-12)


def counts(d):
    require(isinstance(d, dict) and all(type(v) is int and v > 0 for v in d.values()), "bad count")
    return Counter(d)


def credited_share(bad):
    """Solve KL(observed bad fraction || hidden bad fraction) = 64 log(2) / picks."""
    if not bad:
        return 2 ** (-64 / PICKS)
    if bad == PICKS:
        return 0.0
    q = bad / PICKS
    lo, hi = q, 1.0
    for _ in range(64):
        p = (lo + hi) / 2
        if p == hi or p == lo:
            break
        divergence = q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
        if divergence * PICKS > 64 * math.log(2):
            hi = p
        else:
            lo = p
    return 1 - hi


class Schedule:
    """Build one layer's body and each step's final vocabulary projections separately."""

    def __init__(self, mode):
        batch, length, outputs = CONFIG[mode]
        self.geometry = dict(batch=batch, length=length, outputs=outputs)
        self.steps, self.rows, self.expected = Counter(), Counter(), Counter()
        self.layers, self.progress, self.products = [], {}, [0]
        digest = hashlib.sha256()
        pos, serial = [0] * batch, [0] * batch
        end = length + outputs - 1
        while min(pos) < end:
            entries, budget = [], length
            body, heads = Counter(), Counter()
            phases = set()
            inputs = products = groups = head_rows = remaining = 0
            previous = None
            for req, start in enumerate(pos):
                if start == end:
                    continue
                prompt = start < length
                phase = PHASES[0 if prompt else 1]
                phases.add(phase)
                n = min(length - start, budget) if prompt else 1
                entries.append([req, start, n, serial[req]])
                pos[req] += n
                inputs += n
                serial[req] += math.ceil(n / 128)
                products += len(PROJECTIONS) * math.ceil(n / 128)
                for op, dim in PROJECTIONS.items():
                    body[f"{phase}/{op}"] += n * dim * WIDTH
                # Each query sees itself and all previous keys, including in mixed steps.
                pairs = sum(range(start + 1, start + n + 1))
                for op in ("qk", "pv"):
                    body[f"{phase}/{op}"] += pairs * WIDTH
                for banks in range(start // 128 + 1, math.ceil((start + n) / 128) + 1):
                    products += 2 * banks
                    if previous != phase or remaining < banks:
                        groups += 1
                        remaining = 64 if prompt else 512
                    previous = phase
                    remaining -= banks
                if start + n >= length:
                    heads[f"{phase}/head"] += WIDTH * VOCAB
                    head_rows += 1
                budget -= n
                if not budget:
                    break
            digest.update(json.dumps(entries).encode())
            kind = "mixed" if len(phases) == 2 else "prefill"
            if "prefill" not in phases:
                kind = "decode_full" if inputs == batch else "decode_tail"
            self.steps[kind] += 1
            decode = sum(s >= length for _, s, _, _ in entries)
            self.rows[kind + "_decode"] += decode
            self.rows[kind + "_prefill"] += inputs - decode
            launches = 4 * len(phases) + 2 * groups
            for i in range(LAYERS):
                last = i == LAYERS - 1
                work = body + heads if last else body
                self.layers.append((work, launches + (8 if last else 0)))
                self.expected.update(work)
                self.products.append(self.products[-1] + products + (8 * head_rows if last else 0))
            self.progress[len(self.layers) // LAYERS] = (kind, sum(pos))
        self.digest = digest.hexdigest()
        if mode == "long":
            require(self.digest == LONG_SCHEDULE, "changed reference schedule")
            require(sum(self.expected.values()) == 1_823_609_827_885_056, "changed reference work")
            require(self.products[-1] == 114_458_048, "changed reference product count")

    def index(self, pair):
        step, layer = pair
        require(
            type(step) is type(layer) is int and 0 <= step < len(self.progress) and 0 <= layer < LAYERS,
            "bad window endpoint",
        )
        return step * LAYERS + layer

    def check_generation(self, row):
        n = len(self.progress)
        b, _, g = self.geometry.values()
        check(
            row,
            **self.geometry,
            schedule=self.digest,
            steps=dict(self.steps),
            rows=dict(self.rows),
            projection_calls=n * LAYERS * 4,
            attention_calls=n * LAYERS,
            head_rows=b * g,
        )
        for phase, size in zip(PHASES, (b, b * (g - 1))):
            accuracy = row[phase]
            require(
                accuracy["n"] == size and 0 <= accuracy["correct"] <= size and 0 <= accuracy["nll"] < math.inf,
                "invalid prediction summary",
            )


def compare_native(row, seconds):
    """Use the median complete BF16 trial and include the last PoUW verdict."""
    native = row["bf16"]
    check(native, schedule=row["schedule"], steps=row["steps"], rows=row["rows"], projection_calls=0)
    trials = native["trials_s"]
    require(len(trials) == 3 and all(0 < x < math.inf for x in trials), "invalid BF16 trials")
    baseline = sorted(trials)[1]
    require(native["seconds"] == baseline and 0 < seconds < math.inf, "invalid matched runtime")
    accuracy = {}
    for phase in PHASES:
        a, b = row[phase], native[phase]
        n = a["n"]
        check(b, n=n)
        require(0 <= b["correct"] <= n and 0 <= b["nll"] < math.inf, "invalid BF16 accuracy")
        matches = a["agree_bf16"]
        require(0 <= matches <= n - abs(a["correct"] - b["correct"]), "invalid top-1 agreement")
        accuracy[phase] = dict(
            n=n,
            agreement=matches / n,
            bf16_accuracy=b["correct"] / n,
            pouw_accuracy=a["correct"] / n,
            bf16_nll=b["nll"],
            pouw_nll=a["nll"],
        )
    return dict(
        bf16_seconds=baseline,
        bf16_trials_s=trials,
        end_to_end_multiple=seconds / baseline,
        overhead_percent=100 * (seconds / baseline - 1),
        accuracy=accuracy,
    )


def check(row, **fields):
    for key, value in fields.items():
        require(row[key] == value and type(value) is type(row[key]), f"wrong {key}")


def groups(work):
    """Group the same MACs for separate bounds. Never sum bounds across different partitions."""
    totals = Counter()
    for tag, value in work.items():
        phase, op = tag.split("/")
        for key in ("total", phase, op, tag):
            totals[key] += value
    return totals


class Audit:
    def __init__(self, row):
        self.mode = row["mode"]
        self.plan = Schedule(self.mode)
        check(row, event="start", **self.plan.geometry)
        self.ready = self.stopped = self.finalized = self.complete = self.aborted = False
        self.generation = self.execution = self.sealed = None
        self.roots = set()
        self.done = self.windows = self.completed = self.step = self.refused = 0
        self.credited = self.max_commit_age = self.max_open_age = 0.0
        self.audited, self.minimum, self.prorated = Counter(), Counter(), Counter()
        self.statuses, self.draws = Counter(), defaultdict(Counter)
        self.by_mix = defaultdict(Counter)

    def seal(self, row):
        check(row, window=self.windows)
        stop = self.plan.index(row["last"]) + 1
        require(self.plan.index(row["first"]) == self.done < stop, "gap, overlap or reversed window")
        require(self.generation is None or stop == len(self.plan.layers), "unexpected final window")
        root = row["root"]
        require(len(root) == 64 and len(bytes.fromhex(root)) == 32 and root not in self.roots, "invalid or reused root")
        self.roots.add(root)
        work, batches = Counter(), 0
        for part, count in self.plan.layers[self.done : stop]:
            work.update(part)
            batches += count
        check(row, batches=batches)
        require(1 <= row["selected"] <= min(batches, PICKS), "invalid selected batch count")
        self.sealed = row, stop, work

    def verdict(self, row):
        seal, stop, work = self.sealed
        check(
            row,
            **{k: seal[k] for k in ("window", "first", "last", "root")},
            picks=PICKS,
            work=dict(work),
            commit_age_s=seal["seconds"],
        )
        statuses = counts(row["statuses"])
        distinct = sum(statuses.values())
        require(statuses.keys() <= STATUSES and seal["selected"] <= distinct <= PICKS, "invalid distinct verdicts")
        unresolved = distinct - statuses["match"] - statuses["zero"]
        draws = Counter()
        for tag, table in row["draws"].items():
            require(tag in work, "draw outside window")
            values = counts(table)
            require(
                values and (tag.split("/")[1] not in ("qk", "pv") or not values["zero"]),
                "empty draw group or attention policy disclosure",
            )
            draws.update(values)
            for k in groups({tag: 1}):
                self.draws[k].update(values)
        require(
            draws.keys() == statuses.keys()
            and sum(draws.values()) == PICKS
            and all(draws[k] >= n for k, n in statuses.items()),
            "inconsistent draw multiplicities",
        )
        age, latest = row["commit_age_s"], row["max_open_age_s"]
        require(0 <= age <= age + row["assemble_s"] <= latest <= row["wall_s"] < math.inf, "impossible timing")
        require((latest > 60) == bool(statuses["late"]), "wrong opening deadline")
        accepted = age <= 15
        complete = accepted and not unresolved
        check(
            row, accepted=accepted, complete=complete, distinct=distinct, unresolved=unresolved, bad_draws=draws["zero"]
        )
        total = sum(work.values())
        credit = total * credited_share(draws["zero"]) if complete else 0.0
        require(close(row["credited"], credit), "incorrect window credit")
        split = groups(work)
        kind = "mixed" if split["prefill"] and split["decode"] else "decode" if split["decode"] else "prefill"
        self.by_mix[kind]["windows"] += 1
        for key, macs in split.items():
            # All of a window's deduction could be concentrated in this subset.
            minimum = max(0.0, credit - (total - macs))
            prorated = macs * credit / total
            self.minimum[key] += minimum
            self.prorated[key] += prorated
            if key in PHASES:
                self.by_mix[kind][key + "_macs"] += macs
                self.by_mix[kind][key + "_minimum_credit"] += minimum
                self.by_mix[kind][key + "_proportional_credit"] += prorated
        self.audited.update(work)
        self.statuses.update(statuses)
        self.credited += credit
        self.max_commit_age = max(self.max_commit_age, age)
        self.max_open_age = max(self.max_open_age, latest)
        self.windows += 1
        self.completed += complete
        self.refused += not accepted
        self.done = stop
        self.sealed = None

    def summary(self, row):
        unresolved = sum(v for k, v in self.statuses.items() if k not in ("match", "zero"))
        check(
            row,
            windows=self.windows,
            completed=self.completed,
            audited=dict(self.audited),
            expected=dict(self.plan.expected),
            schedule=self.plan.digest,
            distinct=sum(self.statuses.values()),
            unresolved=unresolved,
        )
        require(
            close(row["credited"], self.credited)
            and close(row["credited_fraction"], self.credited / sum(self.plan.expected.values())),
            "wrong totals",
        )
        require(
            row["proportional_credit"].keys() == self.audited.keys()
            and all(close(v, self.prorated[k]) for k, v in row["proportional_credit"].items()),
            "wrong credit attribution",
        )
        # An aborted run can already have launched products outside the last verdict.
        low = self.sealed[1] if self.sealed else self.done
        n = row["steps"]
        require(max(self.step, low // LAYERS) <= n <= len(self.plan.progress), "wrong completed steps")
        lo, hi = max(low, n * LAYERS), min((n + 1) * LAYERS, len(self.plan.layers))
        require(self.plan.products[lo] <= row["products"] <= self.plan.products[hi], "impossible product count")
        if self.stopped:
            check(row, steps=self.done // LAYERS, products=self.plan.products[self.done])

    def consume(self, row):
        event = row["event"]
        check(row, mode=self.mode)
        require(not self.complete and not self.aborted, "data after terminal event")
        if event == "aborted":
            self.summary(row)
            self.aborted = True
            return
        require(not self.stopped and (not self.sealed or event == "verdict"), "interrupted window or stopped run")
        if not self.ready:
            if event == "ledger_ready":
                check(
                    row,
                    schedule=self.plan.digest,
                    expected=dict(self.plan.expected),
                    picks=PICKS,
                    layout="pouw/experimental/long-live/v1/",
                )
                self.ready = True
            else:
                require(
                    event
                    in ("loading", "prompts", "integer_weights", "prepared", "ready", "full_warm", "preparing_cpu"),
                    "unexpected setup event",
                )
        elif self.finalized:
            if self.execution is None:
                check(row, event="full_execution", **self.generation)
                require(row["end_to_end_seconds"] >= row["generation_seconds"] > 0, "invalid runtime")
                self.execution = row["end_to_end_seconds"]
            else:
                check(row, event="complete", **self.plan.geometry)
                self.complete = True
        elif event == "sealed":
            self.seal(row)
        elif event == "verdict":
            require(self.sealed is not None, "unsealed verdict")
            self.verdict(row)
        elif event == "engine_step":
            n = row["step"]
            require(not self.generation and self.step < n and n * LAYERS >= self.done, "step regression")
            kind, inputs = self.plan.progress[n]
            check(row, kind=kind, inputs=inputs)
            self.step = n
        elif event == "cache_recycle":
            check(row, verified_windows=self.windows)
            require(
                not self.generation and row["rows"] > 0 and self.done == row["step"] * LAYERS,
                "a cache row was reused before the previous step was checked",
            )
        elif event == "budget_stop":
            require(
                not self.generation and self.plan.index((row["step"], row["layer"])) == self.done,
                "budget stop outside next layer",
            )
            self.stopped = True
        elif event == "full_generation":
            require(not self.generation, "duplicate generation")
            self.plan.check_generation(row)
            self.generation = {k: v for k, v in row.items() if k not in ("event", "ts")}
        elif event == "full_credit":
            require(self.generation and self.done == len(self.plan.layers), "incomplete ledger")
            self.summary(row)
            self.finalized = True
        else:
            raise ValueError(f"unexpected event {event}")

    def result(self, partial):
        require(self.complete or (partial and self.ready), "incomplete run (use --partial for a ledger prefix)")
        audited = groups(self.audited)
        coverage = {}
        for key, n in groups(self.plan.expected).items():
            coverage[key] = dict(
                expected=n,
                audited=audited[key],
                audited_fraction=audited[key] / n,
                minimum_credit=self.minimum[key],
                minimum_fraction=self.minimum[key] / n,
                proportional_credit=self.prorated[key],
                proportional_fraction=self.prorated[key] / n,
                draws=self.draws[key],
            )
        result = dict(
            mode=self.mode,
            complete_run=self.complete,
            schedule=self.plan.digest,
            verdicts=self.windows,
            completed_windows=self.completed,
            refused_commits=self.refused,
            pending_seal=bool(self.sealed),
            audited_steps_and_layers=divmod(self.done, LAYERS),
            audited_products=self.plan.products[self.done],
            distinct_statuses=self.statuses,
            max_commit_age_s=self.max_commit_age,
            max_open_age_s=self.max_open_age,
            end_to_end_seconds=self.execution,
            by_window_type=self.by_mix,
            coverage=coverage,
        )
        if self.execution is not None and "bf16" in self.generation:
            result["comparison"] = compare_native(self.generation, self.execution)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--partial", action="store_true", help="accept an interrupted prefix")
    args = parser.parse_args()
    number = 0
    audit = None
    try:
        with args.jsonl.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line, object_pairs_hook=unique)
                if audit is None:
                    audit = Audit(row)
                else:
                    audit.consume(row)
        require(audit is not None, "empty file")
        print(json.dumps(audit.result(args.partial), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        parser.exit(1, f"{args.jsonl}:{number}: {error}\n")


if __name__ == "__main__":
    main()
