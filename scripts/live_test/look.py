"""What a server's folder says about its commitments, whether or not the check of its openings finished.

python look.py <server's folder>
"""

import statistics
import sys
from collections import Counter
from pathlib import Path

from tally import number, read


def spread(values):
    values = sorted(values)
    if not values:
        return "none"
    at = [values[min(len(values) - 1, int(len(values) * share))] for share in (0.5, 0.9, 1)]
    return "half {:.2f}, nine in ten {:.2f}, most {:.2f}".format(*at)


folder = Path(sys.argv[1])
lines, verdicts = read(folder / "commitments.jsonl"), read(folder / "verdicts.jsonl")
print(lines[:1])
opened = {line["commitment"]: line for line in lines if "commitment" in line}
loads = sorted((number(path / "since"), path.name) for path in folder.iterdir() if (path / "since").exists())
for (since, name), (until, _) in zip([(0, "warm-up"), *loads], [*loads, (float("inf"), "")]):
    keys = [line for line in lines if "commitments" in line and since <= line["time"] < until]
    made = [one for line in keys for one in line["commitments"]]
    after = [opened[one["digest"]] for one in made if one["digest"] in opened]
    print(f"\n{name}: {len(keys)} keys, {len(made)} commitments, {sum(line['passes'] for line in keys)} passes")
    print("  the key's age at the commitment, s:", spread([one["key_age_s"] for one in made]))
    print("  the key's age at the last opening, s:", spread([one["key_age_s"] for one in after if "key_age_s" in one]))
    print("  opening took, s:", spread([one["took_s"] for one in after if "took_s" in one]))
    print("  launches committed, left out:", *(sum(line[one] for line in keys) for one in ("launches", "left_out")))
    print("  keys without a commitment:", sum(not line["commitments"] for line in keys if line["launches"]))
    print("  answers and errors:", dict(Counter(one.get("error", one.get("commitment")) for one in made)))
    print("  opening errors:", dict(Counter(one["error"] for one in after if "error" in one)))
    held = [line["held_ms"] / line["passes"] for line in keys if line["passes"]]
    print("  a pass was held, ms:", round(statistics.mean(held), 2) if held else "")
kinds = Counter(("opening" if "tile" in one else "commitment", one["accepted"], one["reason"][:90]) for one in verdicts)
print("\nverdicts so far:", *(f"  {count} {what}" for what, count in kinds.most_common(12)), sep="\n")
print("filtered:", sum(bool(one.get("filtered")) for one in verdicts))
