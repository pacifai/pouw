"""Explicit, immutable product selection for the long serving experiment."""

from collections import Counter
from dataclasses import dataclass

DENSE = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (28672, 4096), "down": (4096, 14336)}
DYNAMIC = ("qk", "pv")
ALL = frozenset((*DENSE, *DYNAMIC, "head"))
OUTPUTS = ("pouw", "bf16-shadow")
MODEL_REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"


def _products(spec):
    if spec == "all":
        return ALL
    if spec == "none":
        return frozenset()
    selected = set()
    for name in spec.split(","):
        group = {"dense": DENSE, "attention": DYNAMIC}.get(name, (name,))
        if not ALL.issuperset(group) or selected.intersection(group):
            raise ValueError(f"unknown or repeated PoUW product {name!r}")
        selected.update(group)
    return frozenset(selected)


@dataclass(frozen=True)
class Policy:
    prefill: frozenset = ALL
    decode: frozenset = ALL
    output: str = "pouw"

    def __post_init__(self):
        for group in (self.prefill, self.decode):
            if not isinstance(group, frozenset) or not group <= ALL:
                raise ValueError("invalid PoUW product set")
        if self.output not in OUTPUTS or not (self.prefill or self.decode):
            raise ValueError("select an output mode and at least one PoUW product")

    @classmethod
    def parse(cls, prefill="all", decode="all", output="pouw"):
        return cls(_products(prefill), _products(decode), output)

    @property
    def shadow(self):
        return self.output == "bf16-shadow"

    @property
    def raw_cache(self):
        # Cache representation must stay fixed as prompt rows become a decode prefix.
        return self.shadow or any(group.isdisjoint(DYNAMIC) for group in (self.prefill, self.decode))

    def enabled(self, name, prefill):
        if name not in ALL:
            raise ValueError(f"unknown product {name!r}")
        return name in (self.prefill if prefill else self.decode)

    def as_dict(self):
        return dict(prefill=sorted(self.prefill), decode=sorted(self.decode), output=self.output)

    def argv(self):
        def spec(group):
            return ",".join(sorted(group)) or "none"

        return [
            f"--pouw-prefill={spec(self.prefill)}",
            f"--pouw-decode={spec(self.decode)}",
            f"--pouw-output={self.output}",
        ]

    def select(self, workload):
        return Counter({k: n for k, n in workload.items() if self.enabled(k.split("/")[1], k.startswith("prefill/"))})

    def plan(self, batch, length, outputs):
        workload = required(batch, length, outputs)
        selected = self.select(workload)
        return dict(
            policy=self.as_dict(),
            workload_macs=workload,
            selected_macs=selected,
            selected_fraction=sum(selected.values()) / sum(workload.values()),
            selected_output_macs=0 if self.shadow else sum(selected.values()),
        )


def arguments(parser):
    parser.add_argument(
        "--split-commitments",
        action="store_true",
        help="full-long only. Verify dense plus head, QK and PV separately in each phase",
    )
    for phase in ("prefill", "decode"):
        parser.add_argument(
            f"--pouw-{phase}",
            metavar="PRODUCTS",
            help="full-long only. all (default), none, or comma-separated "
            + ", ".join(sorted(ALL))
            + ". dense selects the four projections and attention selects qk,pv",
        )
    parser.add_argument("--pouw-output", choices=OUTPUTS, help="full-long output path (default pouw)")


def parse_policy(args, full_long):
    raw = (args.pouw_prefill, args.pouw_decode, args.pouw_output)
    if not full_long and (args.split_commitments or any(x is not None for x in raw)):
        raise ValueError("PoUW selection requires --suite=full-long")
    return Policy.parse(*(v if v is not None else d for v, d in zip(raw, ("all", "all", "pouw"), strict=True)))


def required(batch, length, outputs):
    result = Counter()
    for phase, tokens, head, last in (
        ("prefill", length, 1, length),
        ("decode", outputs - 1, outputs - 1, length + outputs - 1),
    ):
        for name, (n, k) in DENSE.items():
            result[phase + "/" + name] = batch * 32 * tokens * n * k
        pairs = tokens * (2 * last - tokens + 1) // 2
        for name in DYNAMIC:
            result[phase + "/" + name] = batch * 32 * 4096 * pairs
        result[phase + "/head"] = batch * head * 4096 * 128256
    return result
