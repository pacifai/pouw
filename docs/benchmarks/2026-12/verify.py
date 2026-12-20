"""Check the archived inference measurements from a full Git checkout."""
import gzip
import hashlib
import io
import json
import re
import statistics
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def manifest():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        wanted, name = line.split("  ", 1)
        item = (ROOT / name).resolve()
        require(item.is_relative_to(ROOT) and item.is_file(), name)
        require(digest(item) == wanted, name)


def read(name):
    return json.loads((ROOT / "results" / name).read_text())


def check_sources():
    revisions = json.loads((ROOT / "revisions.json").read_text())
    require(set(revisions) == {p.name for p in (ROOT / "results").glob("*.json")}, "record list")
    for name, entry in revisions.items():
        data = read(name)
        commit = entry["commit"]
        require(re.fullmatch("[0-9a-f]{40}", commit), "invalid commit")
        patch = gzip.decompress((ROOT / entry["patch"]).read_bytes())
        if "patch_sha256" in data:
            require(hashlib.sha256(patch).hexdigest() == data["patch_sha256"], name)
        hashes = data.get("source_sha256")
        if not isinstance(hashes, dict):
            continue
        raw = subprocess.check_output(
            ["git", "archive", "--format=tar", commit], cwd=ROOT.parents[2]
        )
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tree:
            for path, expected in hashes.items():
                member = tree.getmember(path)
                require(member.isfile(), path)
                require(hashlib.sha256(tree.extractfile(member).read()).hexdigest() == expected, path)
        print(name, len(hashes), "source files matched", commit[:8])


def main():
    manifest()
    long = read("long-h100-measurements.json")
    profile = read("profile-h100-measurements.json")
    blackwell = read("pearl-reproduction-measurements.json")
    check_sources()
    prompts = next(r["hashes"][:24] for r in blackwell["events"]
                   if r["event"] == "long_prompts" and r["model"] == "llama")
    B, L, D = 24, 8192, 1023
    dense = 32 * 4096 * (6144 + 4096 + 3 * 14336)
    head = 128256 * 4096
    prefill = B * (L * (dense + 32 * 4096 * (L + 1)) + head)
    decode = B * D * (dense + 32 * 4096 * (2 * L + D + 1) + head)
    for run in (long, profile):
        require(run.get("termination_verified_at"), "termination record missing")
        observed = [r for r in run["events"] if r["event"] == "prompts"]
        require(len(observed) == 2 and all(r["hashes"] == prompts for r in observed), "prompt mismatch")
        for r in run["events"]:
            if r["event"] not in ("timing", "audit", "trace", "quality"):
                continue
            c = r["coverage"]
            if r["outputs"] == 1024:
                require(c["prefill"]["total"] == prefill and c["decode"]["total"] == decode, "MACs")
                require(r["steps"] == dict(prefill=1, mixed=24, decode_full=999, decode_tail=24), "schedule")
            for name, part in c.items():
                require(part["covered"] == sum(part["by_projection"].values()), "projection sums")
                require(part["fraction"] == part["covered"] / part["total"], "coverage fraction")
            if r["mode"] in ("wait", "matched", "pearl", "reference", "join", "rotate") and r["outputs"] > 1:
                require(r["projection_calls"] == 3072 and not r["declined"], "eligible projection skipped")
                require(c["prefill"]["covered"] == 196354*dense and c["decode"]["covered"] == 254*dense,
                        "coverage changed")
            if r["mode"] == "dense" and r["outputs"] == 1024:
                require(r["projection_calls"] == 134144 and c["total"]["covered"] == B*(L+D)*dense,"dense rows")
            if r["mode"] == "on":
                require(sum(r["declined"].values()) == r["slots_busy"], "declined count")
            if r["event"] == "audit":
                require(r["passed"] and set(r["equal"].values()) == {3072} and r["decode_equal"] == [2944]*4,
                        "equivalence")
    require(len([r for r in profile["events"] if r["event"] == "audit"]) == 3, "audit count")
    for run in (long, profile):
        for name, record in run["summary"].items():
            elapsed = [r["seconds"] for r in run["events"] if r["event"] == "timing"
                       and r["mode"] == name and r["outputs"] == 1024]
            median = statistics.median(elapsed)
            saved = record["generation_s"]["median"] if run is long else record["median_s"]
            require(median == saved, "median mismatch")
            print(name, len(elapsed), "full trials", round(median, 4), "s median")
    print("Checks passed for the archive and saved arithmetic. Remote proof acceptance requires a separate audit.")


if __name__ == "__main__":
    main()
