"""Tables of a live run: speed by configuration, and what became of the committed work.

  python tally.py <folder>                          a server's folder, or a run's with many servers in it
  python tally.py --wait <commitments.jsonl> <s>    returns once the committer has caught up, or fails after s seconds

Writes speed.csv and committing.csv into the folder. Reads what server.sh leaves.
"""

import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

LOADS = ("full", "mixed", "chat", "generation")
CONFIGS = {
    "bf16": "vLLM alone, bf16",
    "plain": "8-bit, no noise",
    "noise": "noise",
    "hashes": "noise and hashes",
    "commit": "committing live",
}
# After the last pass, its key's commitment follows within this time.
LAST_COMMITMENT_S = 9


def read(path):
    """The lines of a log, without a last one that is still being written."""
    lines = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            lines.append(json.loads(line))
        except ValueError:
            pass
    return lines


def wait(path, seconds):
    started = time.time()
    while time.time() - started < seconds:
        lines = read(path)[-400:]
        loads = [line for line in lines if "load" in line]
        last = max([line["time"] for line in lines if "commitments" in line], default=0)
        if loads and time.time() - max(last, started) > LAST_COMMITMENT_S and loads[-1]["time"] > last + 1:
            if not any(loads[-1][name] for name in ("passes_waiting", "keys_to_copy", "steps_to_send")):
                return True
        time.sleep(2)
    return False


def number(path):
    return float(path.read_text())


def servers(folder):
    return sorted(path.parent for path in [*folder.glob("setup.txt"), *folder.glob("**/*/setup.txt")])


def order(load):
    return LOADS.index(load) if load in LOADS else len(LOADS) + int(load.split("-")[-1]) if "-" in load else 99


def speeds(folder):
    """Tokens a second, and the slowdown against the configurations that ran on the same GPU (the server's parent)."""
    found = defaultdict(dict)
    for server in servers(folder):
        config = (server / "setup.txt").read_text().splitlines()[0]
        for bench in server.glob("*/bench.json"):
            found[bench.parent.name, config][server.parent] = json.loads(bench.read_text())
    rows = []
    for load, config in sorted(found, key=lambda one: (order(one[0]), list(CONFIGS).index(one[1]))):
        runs = found[load, config]
        rates = [bench["total_token_throughput"] for bench in runs.values()]
        row = {"load": load, "what": CONFIGS[config], "repeats": len(runs), "tokens/s": round(statistics.median(rates))}
        row |= {"lowest": round(min(rates)), "highest": round(max(rates))}
        row["ms a token"] = round(statistics.median(bench["median_tpot_ms"] for bench in runs.values()), 2)
        for other in ("bf16", "plain", "hashes"):
            base = found.get((load, other), {})
            ratios = [
                base[where]["total_token_throughput"] / bench["total_token_throughput"]
                for where, bench in runs.items()
                if where in base
            ]
            row[f"times slower than {CONFIGS[other]}"] = f"{statistics.median(ratios):.2f}" if ratios else ""
        rows.append(row)
    return rows


def committing(folder):
    rows = []
    for server in servers(folder):
        lines = read(server / "commitments.jsonl")
        if not lines:
            continue
        verdicts = {}
        for verdict in read(server / "verdicts.jsonl"):
            verdicts.setdefault(verdict["commitment"], []).append(verdict)
        opened = {line["commitment"]: line for line in lines if "commitment" in line}
        for load in sorted((path.parent for path in server.glob("*/until")), key=lambda path: order(path.name)):
            rows.append({"server": str(server.relative_to(folder)), **_of_load(load, lines, opened, verdicts)})
    return rows


def _of_load(load, lines, opened, verdicts):
    since, until = number(load / "since"), number(load / "until")
    later = [number(path) for path in load.parent.glob("*/since")]
    ends = min([start for start in later if start >= until], default=float("inf"))
    here = [line for line in lines if since < line.get("time", 0) < ends]
    keys, loads = [line for line in here if "commitments" in line], [line for line in here if "load" in line]
    during = [line for line in loads if line["time"] < until]
    made = [one for line in keys for one in line["commitments"]]
    ages = [one["key_age_s"] for one in made]
    passes = sum(line["passes"] for line in keys)
    launches, left_out = sum(line["launches"] for line in keys), sum(line["left_out"] for line in keys)
    errors = [one["error"] for one in made if "error" in one]
    row = {
        "load": load.name,
        "keys": len(keys),
        "commitments": len(made),
        "median age, s": round(statistics.median(ages), 2) if ages else "",
        "oldest, s": max(ages, default=""),
        "passes": passes,
        "left out": f"{left_out / max(1, launches + left_out):.2%}",
        "held a pass, ms": round(sum(line["held_ms"] for line in keys) / max(1, passes), 2),
    }
    total = sum(line["load"] for line in during) or 1
    row["copied, GB/s"] = round(sum(line["copied_gb"] for line in during) / total, 2)
    row["busy copying"] = f"{sum(line['copying_s'] for line in during) / total:.0%}"
    row["busy committing"] = f"{sum(line['committing_s'] for line in during) / total:.0%}"
    row["most keys behind"] = max((line["keys_to_copy"] for line in loads), default="")
    row["caught up after, s"] = round(max((line["time"] for line in loads if _behind(line)), default=until) - until)
    names = [one["digest"] for one in made if one["digest"] in verdicts]
    openings = [verdict for name in names for verdict in verdicts[name] if "tile" in verdict]
    picks = sum(opened[name]["picks"] for name in names if name in opened)
    errors += [opened[name]["error"] for name in names if "error" in opened.get(name, {})]
    refused = [verdict for name in names for verdict in verdicts[name] if not verdict["accepted"]]
    work = sum(one["work"] for one in made) or 1
    row |= {
        "picks": picks,
        "opened": len(openings),
        "ignored by the filter": sum(bool(verdict["filtered"]) for verdict in openings),
        "refused": len(refused),
        "credited": f"{sum(verdict['credit'] or 0 for verdict in openings) / work:.1%}",
        "errors": len(errors),
    }
    for reason in sorted({verdict["reason"] for verdict in refused} | set(errors))[:3]:
        print(f"{load}: {reason}")
    return row


def _behind(line):
    return line["passes_waiting"] > 5 or line["keys_to_copy"] or line["steps_to_send"]


def show(folder, file, title, rows):
    print(f"\n{title}\n")
    if not rows:
        return print("nothing found")
    with (folder / file).open("w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]))
    for row in rows:
        print("| " + " | ".join(str(value) for value in row.values()) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "--wait":
        sys.exit(not wait(Path(sys.argv[2]), float(sys.argv[3])))
    folder = Path(sys.argv[1])
    show(folder, "speed.csv", "Speed", speeds(folder))
    show(folder, "committing.csv", "What was committed, opened and checked", committing(folder))
    for server in servers(folder):
        checking = [
            number(server / f"check-{name}") for name in ("since", "until") if (server / f"check-{name}").exists()
        ]
        if len(checking) == 2:
            print(f"\n{server.name}: checking all openings took {checking[1] - checking[0]:.0f} s")
