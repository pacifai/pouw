"""Independent commitments for each nonempty phase and product family."""

import hashlib
from collections import Counter, defaultdict

from blake3 import blake3

from .full_layout import DENSE, DYNAMIC, SPLIT_DOMAIN, draw, encode, require


def scope(tag):
    phase, name = tag.split("/")
    require(phase in ("prefill", "decode"), "unknown phase")
    require(name in DENSE or name in DYNAMIC or name == "head", "unknown product")
    return phase + "/" + (name if name in DYNAMIC else "dense")


class Group:
    def __init__(self, key, raw, session, seq, first, last):
        self.transcript = blake3(SPLIT_DOMAIN + b"submission" + session + raw + encode([seq, first, last, key]))
        self.work = Counter()
        self.entries = []
        self.ends = []

    def append(self, j, submission, tag, macs):
        batch = submission.layout
        indices = None
        if len(batch.work) > 1:
            # A mixed head shares one launch. Keep original row numbers
            # for openings but bind evidence only from this phase.
            require(batch.name == "head" and batch.size == len(batch.coords), "unexpected mixed batch")
            indices = [i for i, label in enumerate(batch.types) if label == tag]
            require(len(indices) * batch.n * batch.k == macs, "head partition size")
        submission.consume(self.transcript, indices)
        self.work[tag] += macs
        self.ends.append((self.ends[-1] if self.ends else 0) + macs)
        self.entries.append((j, tag, indices))

    def picks(self, root, submissions):
        require(root == self.transcript.digest(), "commitment root changed")
        selected = defaultdict(dict)
        for entry, mac in draw(root, self.ends, SPLIT_DOMAIN):
            j, tag, indices = self.entries[entry]
            batch = submissions[j].layout
            if indices is not None:
                width = batch.n * batch.k
                i, offset = divmod(mac, width)
                mac = indices[i] * width + offset
            key, actual = batch.pick(mac)
            require(tag == actual, "draw crossed phase boundary")
            selected[j].setdefault(key, Counter())[tag] += 1
        return selected


def partition(raw, session, seq, first, last, submissions):
    groups = {}
    for j, submission in enumerate(submissions):
        batch = submission.layout
        require(sum(batch.work.values()) == batch.total > 0, "incorrect batch work")
        for tag, macs in batch.work.items():
            key = scope(tag)
            if key not in groups:
                groups[key] = Group(key, raw, session, seq, first, last)
            groups[key].append(j, submission, tag, macs)
    require(groups, "empty split window")
    roots = {key: group.transcript.hexdigest() for key, group in groups.items()}
    require(len(set(roots.values())) == len(groups), "duplicate group root")
    envelope = hashlib.sha256(SPLIT_DOMAIN + b"envelope" + encode([seq, first, last, sorted(roots.items())]))
    return envelope.digest(), roots, groups


def aggregate(reports):
    require(reports, "missing group verdicts")
    first = next(iter(reports.values()))
    total = dict(
        commitments=reports,
        accepted=all(r["accepted"] for r in reports.values()),
        complete=all(r["complete"] for r in reports.values()),
        commit_age_s=first["commit_age_s"],
        max_open_age_s=max(r["max_open_age_s"] for r in reports.values()),
        examples=[],
        work=Counter(),
        draws={},
        statuses=Counter(),
    )
    for key, r in reports.items():
        require(r["commit_age_s"] == total["commit_age_s"], "different commitment timestamps")
        require(r["work"] and all(scope(tag) == key for tag in r["work"]), "misassigned work")
        require(r["draws"].keys() <= r["work"].keys(), "misassigned draws")
        total["work"].update(r["work"])
        total["draws"].update(r["draws"])
        total["statuses"].update(r["statuses"])
        total["examples"].extend(r["examples"][: 6 - len(total["examples"])])
    for field in ("picks", "distinct", "unresolved", "bad_draws", "credited", "proof_bytes"):
        total[field] = sum(r[field] for r in reports.values())
    return total
