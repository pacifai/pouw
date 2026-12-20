"""Report coverage, credit and timing from a complete long benchmark ledger."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .verify import LAYERS, PHASES, PROJECTIONS, Audit, close, groups, require, unique
else:
    from verify import LAYERS, PHASES, PROJECTIONS, Audit, close, groups, require, unique

DIRECT = (*PROJECTIONS, "head")
ATTENTION = ("qk", "pv", "attention_shared")
INTERPRETATION = """Compare incremental live MAC coverage and measured time in a complete full-long ledger.

Coverage points are percentages of all live MACs. The dense and attention
subtotals overlap their individual products. Engine steps can contain both
phases and verification of earlier steps. Window and CUDA event times overlap
these steps. CUDA events include waits. Removing a product can change other
timings. {credit} Synchronous flushes
include GPU synchronization and are charged to the step that waits, or
to the final verdict after generation. Worker CPU seconds sum parallel
opening tasks, excluding staging. Native wall time uses the median run.
Native CUDA events come from a separate instrumented trial."""


def work_by_kind(plan):
    """Use the independent schedule, including causal pairs and selected vocabulary rows."""
    by_kind = defaultdict(Counter)
    for index, (macs, _) in enumerate(plan.layers):
        kind, _ = plan.progress[index // LAYERS + 1]
        by_kind[kind].update(macs)
    require(sum(by_kind.values(), Counter()) == plan.selected, "incomplete step coverage")
    if plan.policy:
        for kind, macs in by_kind.items():
            for tag in plan.expected:
                phase, _ = tag.split("/")
                if plan.rows[kind + "_" + phase]:
                    macs.setdefault(tag, 0)
    return by_kind


def coverage(work, total):
    def share(macs):
        return dict(macs=macs, coverage_points=100 * macs / total)

    def split(ops):
        return dict(**share(sum(ops.values())), by_product={op: share(n) for op, n in ops.items()})

    products = Counter()
    phases = defaultdict(Counter)
    for tag, n in work.items():
        phase, op = tag.split("/")
        products[op] += n
        phases[phase][op] += n
    require(phases.keys() <= set(PHASES) and products.keys() == {*DIRECT, "qk", "pv"}, "bad work inventory")
    return dict(
        **split(products),
        dense_projections=share(sum(products[op] for op in PROJECTIONS)),
        attention=share(products["qk"] + products["pv"]),
        by_phase={phase: split(ops) for phase, ops in phases.items()},
    )


def interval(pouw, native=None):
    require(type(pouw) in (int, float) and 0 <= pouw < math.inf, "invalid PoUW time")
    result = dict(pouw_s=pouw)
    if native is not None:
        require(type(native) in (int, float) and 0 <= native < math.inf, "invalid native time")
        multiple = pouw / native if native else None
        result.update(bf16_s=native, extra_s=pouw - native, multiple=multiple)
        result["overhead_percent"] = 100 * (multiple - 1) if multiple is not None else None
    return result


def timing_names(plan, kind):
    names = set(DIRECT)
    shadow = plan.policy and plan.policy["output"] == "bf16-shadow"
    if shadow or any(plan.rows[kind + "_" + phase] and ops.isdisjoint({"qk", "pv"}) for phase, ops in plan.ops.items()):
        names.add("attention")
    for phase, ops in plan.ops.items():
        if plan.rows[kind + "_" + phase] and ops.intersection({"qk", "pv"}):
            names.update(("attention_shared", "qk"))
            if not shadow or "pv" in ops:
                names.add("pv")
    return names


def devices(record, expected):
    samples = record.get("device_seconds")
    if samples is None:
        return {}
    require(samples.keys() == expected.keys(), "incorrect CUDA step inventory")
    total = Counter()
    for kind, values in samples.items():
        require(values.keys() == expected[kind], "incorrect CUDA product inventory")
        require(all(type(v) in (int, float) and 0 <= v < math.inf for v in values.values()), "invalid CUDA interval")
        total.update(values)
    return {**samples, "all": total}


def compare_device(pouw, native):
    result = {op: interval(pouw[op], native.get(op)) for op in DIRECT}
    parts = {op: pouw[op] for op in ATTENTION if op in pouw}
    if "attention" in pouw:
        parts["native_attention"] = pouw["attention"]
    result["attention"] = interval(sum(parts.values()), native.get("attention"))
    result["attention"]["pouw_components_s"] = parts
    return result


def window(row, plan):
    first, last = row["first"], row["last"]
    kinds = sorted({plan.progress[s + 1][0] for s in range(first[0], last[0] + 1)})
    record = dict(
        window=row["window"],
        first=first,
        last=last,
        step_kinds=kinds,
        macs=sum(row["work"].values()),
        credited_macs=row["credited"],
        complete=row["complete"],
        unresolved=row["unresolved"],
        wall_s=row["wall_s"],
        issue_to_seal_s=row["commit_age_s"],
        assemble_s=row["assemble_s"],
        after_assembly_s=row["wall_s"] - row["commit_age_s"] - row["assemble_s"],
    )
    if "flush_s" in row or "flush_in_step" in row:
        stop = plan.index(last) + 1
        step = row["flush_in_step"]
        if step is None:
            require(plan.empty(stop, len(plan.layers)), "premature final flush")
        else:
            require(
                type(step) is int
                and stop // LAYERS <= step < len(plan.progress)
                and plan.empty(stop, max(stop, step * LAYERS)),
                "incorrect flush step",
            )
        seconds = row["flush_s"]
        require(type(seconds) in (int, float) and 0 <= seconds < math.inf, "invalid flush time")
        record.update(flush_s=seconds, flush_in_step=step)
    if "worker_cpu_s" in row:
        cpu = row["worker_cpu_s"]
        require(cpu.keys() == row["draws"].keys(), "incomplete worker timing")
        require(all(type(t) in (int, float) and 0 <= t < math.inf for t in cpu.values()), "invalid worker time")
        record["worker_cpu_s"] = cpu
    if "commitments" in row:
        record["commitments"] = {
            key: dict(
                root=c["root"],
                macs=sum(c["work"].values()),
                credited_macs=c["credited"],
                accepted=c["accepted"],
                complete=c["complete"],
                unresolved=c["unresolved"],
                distinct_statuses=c["statuses"],
                picks=c["picks"],
                bad_draws=c["bad_draws"],
                max_open_age_s=c["max_open_age_s"],
            )
            for key, c in row["commitments"].items()
        }
    return record


def timing_totals(windows, plan):
    times = {k: sum(w[k] for w in windows) for k in ("wall_s", "issue_to_seal_s", "assemble_s", "after_assembly_s")}
    flush = Counter()
    if any("flush_s" in w for w in windows):
        for w in windows:
            step = w["flush_in_step"]
            kind = plan.progress[step + 1][0] if step is not None else "after_generation"
            flush[kind] += w["flush_s"]
        times.update(flush_s=sum(flush.values()), after_generation_flush_s=flush["after_generation"])
    if any("worker_cpu_s" in w for w in windows):
        cpu = Counter()
        for w in windows:
            cpu.update(w["worker_cpu_s"])
        # Each partition reports the same worker seconds at a different granularity.
        times["worker_cpu_s"] = groups(cpu)
    return times, flush


def eligibility_label(fraction):
    if fraction is None:
        return "unknown"
    if 0.99999 < fraction < 1:
        return ">99.999%"
    if 0 < fraction < 0.00001:
        return "<0.001%"
    return f"{fraction:.3%}"


def commitment_summary(rows, shadow):
    """Compare each independent verdict group to its schedule and the entire workload."""
    title = "Independent shadow commitments" if shadow else "Independent commitments"
    lines = [
        "",
        f"### {title}",
        "",
        "A window can earn partial credit. Each active phase and product group has its own verdict.",
        "Credit uses scheduled work, including skipped products. Eligibility estimates cover audited work.",
        "Credited multiply-accumulates (MACs) are rounded to the nearest whole MAC.",
        "",
        "| Group | Phase | Complete | Eligible | Credited MACs | % of row | % of workload |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    outcomes = []
    for key, label in (("dense", "Dense + head"), ("qk", "QK"), ("pv", "PV"), ("total", "All")):
        for phase in (*PHASES, "both"):
            scope = key if phase == "both" else phase if key == "total" else f"{phase}/{key}"
            row = rows[scope]
            count, fraction = row["commitments"], row["estimated_eligible_fraction"]
            complete = f"{row['completed']}/{count}" if count else "—"
            eligible = eligibility_label(fraction) if count else "—"
            lines.append(
                f"| {label} | {phase.capitalize()} | {complete} | {eligible} | {row['credited_macs']:,.0f} | "
                f"{row['credited_fraction']:.4%} | {row['credited_workload_fraction']:.4%} |"
            )
            if "/" in scope:
                reasons = [f"`{s}` × {n:,}" for s, n in sorted(row["distinct_statuses"].items()) if s != "match" and n]
                if row["refused_commits"]:
                    reasons.append(f"{row['refused_commits']:,} refused commitments")
                if reasons:
                    outcomes.append(f"- {label}, {phase} — " + ", ".join(reasons))
    if outcomes:
        lines.extend(["", "Distinct opening exceptions and refused commitments", "", *outcomes])
    return lines


def summary(audit, checked):
    """Render a completed run with its own BF16 control and live-work denominator."""
    plan, generation = audit.plan, audit.generation
    policy = plan.policy or {"output": "pouw"}
    shadow = policy["output"] == "bf16-shadow"
    total = checked["coverage"]["total"]
    eligible = audit.eligibility("total", total["audited"])
    share = audit.credited / total["expected"]
    b, length, outputs = plan.geometry.values()
    lines = [
        f"### {audit.mode} · {b} requests × {length} prompt tokens × {outputs} predictions",
        "",
        f"Output mode `{policy['output']}`",
    ]
    for phase in PHASES:
        names = ", ".join(sorted(plan.ops[phase])) or "none"
        lines.append(f"- {phase.capitalize()} proofs — {names}")
    lines.extend(["", f"**Through the last verdict** {audit.execution:.3f} s"])
    if "comparison" in checked:
        ref = checked["comparison"]
        lines[-1] += (
            f" vs {ref['bf16_seconds']:.3f} s native BF16 "
            f"({ref['end_to_end_multiple']:.2f}×, {ref['overhead_percent']:+.1f}%)"
        )
    lines.extend(
        [
            "",
            "| Phase | Correct | BF16 correct | Agrees with BF16 | Proof path |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for phase in PHASES:
        acc = generation[phase]
        native = agreement = "unmeasured"
        if "comparison" in checked:
            native = f"{generation['bf16'][phase]['correct']:,}/{acc['n']:,}"
            agreement = f"{acc['agree_bf16']:,}/{acc['n']:,}"
        fraction = checked["coverage"][phase]["audited_fraction"]
        lines.append(
            f"| {phase.capitalize()} | {acc['correct']:,}/{acc['n']:,} | {native} | {agreement} | {fraction:.4%} |"
        )
    lines.extend(
        [
            "",
            "Correct counts use the supplied next tokens. Proof path uses each phase's live matrix work.",
            "",
            f"- Audited against the full schedule — {total['audited']:,}/{total['expected']:,} multiply-accumulates "
            f"({total['audited_fraction']:.4%})",
            f"- Estimated numerical eligibility of audited work — {eligibility_label(eligible)}",
            f"- Credited against the full schedule — {share:.4%} ({audit.completed}/{audit.windows} windows complete)",
        ]
    )
    if shadow:
        lines.append(f"- Native logits matched at {checked['logit_check']['rows']:,} prediction positions.")
        lines.append("- All audited work and credit belong to the shadow path. Native BF16 products earn zero.")
    elif "comparison" in checked:
        lines.append("- Agreement measures top predictions only. Logit equality remains unknown.")
    if audit.statuses.keys() - {"match"}:
        counts = ", ".join(f"{n:,} {k}" for k, n in sorted(audit.statuses.items()))
        lines.append(f"- Distinct opening outcomes — {counts}")
    if "commitment_groups" in checked:
        lines.extend(commitment_summary(checked["commitment_groups"], shadow))
    return "\n".join(lines)


def report(ledger, *, markdown=False):
    windows = []
    with ledger.open(encoding="utf-8") as src:
        first = next(src, None)
        require(first is not None, "empty ledger")
        audit = Audit(json.loads(first, object_pairs_hook=unique))
        for line in src:
            row = json.loads(line, object_pairs_hook=unique)
            audit.consume(row)
            if row["event"] == "verdict":
                windows.append(window(row, audit.plan))
    checked = audit.result(False)
    generation = audit.generation
    native = generation.get("bf16", {})
    kinds = audit.plan.steps.keys()
    require(generation["step_seconds"].keys() == kinds, "incorrect PoUW step times")
    if native:
        require(native["step_seconds"].keys() == kinds, "incorrect BF16 step times")
    p = devices(generation, {k: timing_names(audit.plan, k) for k in kinds})
    b = devices(native, {k: {*DIRECT, "attention"} for k in kinds})
    if audit.plan.policy:
        require(p and b, "missing CUDA timing profile")
    total = sum(audit.plan.expected.values())
    times, flush = timing_totals(windows, audit.plan)
    by_step = {}
    for kind, work in work_by_kind(audit.plan).items():
        seconds = interval(generation["step_seconds"][kind], native.get("step_seconds", {}).get(kind))
        by_step[kind] = dict(steps=audit.plan.steps[kind], wall=seconds, coverage=coverage(work, total))
        if flush:
            by_step[kind]["flush_s"] = flush[kind]
            by_step[kind]["wall_without_flush"] = interval(seconds["pouw_s"] - flush[kind], seconds.get("bf16_s"))
        if p:
            by_step[kind]["cuda"] = compare_device(p[kind], b.get(kind, {}))

    require(sum(w["macs"] for w in windows) == sum(audit.plan.selected.values()), "wrong window work")
    credited = sum(w["credited_macs"] for w in windows)
    require(close(credited, audit.credited), "wrong window credit")
    after_generation = audit.execution - generation["generation_seconds"]
    require(flush["after_generation"] <= after_generation, "invalid final flush duration")
    if "profile_seconds" in native:
        require(0 < native["profile_seconds"] < math.inf and b, "invalid BF16 profile")
    credit = "Work credit applies to whole windows only."
    if "commitment_groups" in checked:
        credit = (
            "Credit is independent for dense projections including the head, QK and PV in each phase. "
            "Each window counts time once even when some commitments fail. "
            "In commitment_groups, credited_fraction uses the group's scheduled MACs and "
            "credited_workload_fraction uses the full schedule. Totals overlap their constituent groups."
        )
    result = dict(
        mode=audit.mode,
        schedule=audit.plan.digest,
        coverage=coverage({k: audit.audited[k] for k in audit.plan.expected}, total),
        by_step_kind=by_step,
        end_to_end=interval(audit.execution, native.get("seconds")),
        pouw_generation_s=generation["generation_seconds"],
        pouw_after_generation_s=after_generation,
        bf16_trials_s=native.get("trials_s"),
        bf16_profile_s=native.get("profile_seconds"),
        cuda=compare_device(p["all"], b.get("all", {})) if p else None,
        window_totals=dict(count=len(windows), complete=audit.completed, credited_macs=credited, **times),
        windows=windows,
        interpretation=INTERPRETATION.format(credit=credit),
    )
    if "commitment_groups" in checked:
        result.update(commitment_mode=checked["commitment_mode"], commitment_groups=checked["commitment_groups"])
    if audit.plan.policy:
        result["interpretation"] += (
            " Coverage and credited fractions use the entire scheduled workload. "
            "Eligibility estimates apply to audited work. Native operations and the "
            "BF16 shadow path contribute time without earning additional credit."
        )
        result.update(
            policy=audit.plan.policy,
            output_accounting=checked["output_accounting"],
            workload=coverage(audit.plan.expected, total),
            comparison=checked["comparison"],
            credited_fraction=credited / total,
            estimated_eligible_fraction=checked["coverage"]["total"]["estimated_eligible_fraction"],
        )
        if "logit_check" in checked:
            result["logit_check"] = checked["logit_check"]
    return summary(audit, checked) if markdown else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--summary", action="store_true", help="print a Markdown summary instead of the full JSON")
    args = parser.parse_args()
    try:
        result = report(args.ledger, markdown=args.summary)
        print(result if args.summary else json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        parser.exit(1, f"{error}\n")
