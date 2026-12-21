"""Check the equality classes of exact products of two normalized BF16 significands."""

import json
from collections import Counter, defaultdict
from itertools import pairwise
from math import factorial, isqrt, prod

S = range(128, 256)

# Each row c*P must use the same permutation of P. The c*q witnesses are fixed.
# (P, cofactors, q)
FAMILIES = (
    ((67, 71, 73, 79, 83), (2, 3), 70),
    ((53, 59, 61), (3, 4), 56),
    ((43, 47), (3, 4, 5), 48),
    ((37, 41), (4, 5, 6), 40),
    ((29, 31), (5, 6, 7, 8), 30),
)


def prime(n):
    return n > 1 and all(n % d for d in range(2, isqrt(n) + 1))


ISOLATED = tuple(x for x in S if prime(x) or (x % 2 == 0 and x // 2 > 85 and prime(x // 2)))


def refine(partition, multiplicity):
    """Compare exact multisets of ordered product counts and partner classes."""
    color = {x: i for i, row in enumerate(partition) for x in row}
    groups = defaultdict(list)
    for x in S:
        signature = tuple(sorted((multiplicity[x * y], color[y]) for y in S))
        groups[signature].append(x)
    return [tuple(row) for row in groups.values()]


def generators():
    """Adjacent swaps generate each symmetric group."""
    for labels, cofactors, _ in ((ISOLATED, (1,), None), *FAMILIES):
        for a, b in pairwise(labels):
            perm = {x: x for x in S}
            for c in cofactors:
                perm[c * a], perm[c * b] = c * b, c * a
            yield perm


def product_map(left, right):
    """Build the product permutation, rejecting any split or merged equality class."""
    for perm in left, right:
        if sorted(perm) != list(S) or sorted(perm.values()) != list(S):
            raise ValueError("expected a permutation of 128..255")
    image = {}
    for x in S:
        for y in S:
            code = left[x] * right[y]
            if image.setdefault(x * y, code) != code:
                raise ValueError(f"product {x * y} has two codes")
    if set(image.values()) != set(image):
        raise ValueError("the code is not a bijection on products")
    return image


def check():
    counts = Counter(x * y for x in S for y in S)
    first = refine([S], counts)
    second = refine(first, counts)
    fixed = [row[0] for row in second if len(row) == 1]
    rows = [row for row in second if len(row) > 1]
    expected_first = [ISOLATED]
    expected_second = [ISOLATED]
    for labels, cofactors, q in FAMILIES:
        for p in labels:
            if not prime(p) or tuple(x // p for x in S if x % p == 0) != cofactors:
                raise ValueError(f"wrong prime or cofactor window for {p}")
        family_rows = []
        for c in cofactors:
            if c * q not in fixed:
                raise ValueError(f"witness {c * q} is not fixed")
            family_rows.append(tuple(c * p for p in labels))
        expected_second.extend(family_rows)
        # Only the two-cofactor families remain merged after one round.
        if len(cofactors) == 2:
            expected_first.append(tuple(sorted(x for row in family_rows for x in row)))
        else:
            expected_first.extend(family_rows)

    if [row for row in first if len(row) > 1] != sorted(expected_first):
        raise ValueError("unexpected first-round product classes")
    if rows != sorted(expected_second):
        raise ValueError("unexpected second-round product classes")

    checked = 0
    for perm in generators():
        if len(product_map(perm, perm)) != len(counts):
            raise ValueError("incomplete product map")
        checked += 1
    summary = dict(
        ordered_pairs=counts.total(),
        products=len(counts),
        refinement_classes=[len(first), len(second)],
        fixed_count=len(fixed),
        isolated_count=len(ISOLATED),
        generators_checked=checked,
        group_order=factorial(len(ISOLATED)) * prod(factorial(len(ps)) for ps, _, _ in FAMILIES),
    )
    if summary != dict(
        ordered_pairs=16384,
        products=7102,
        refinement_classes=[74, 76],
        fixed_count=61,
        isolated_count=31,
        generators_checked=39,
        group_order=47363550648064835430099242188800000000,
    ):
        raise ValueError(f"unexpected classification counts {summary}")
    return dict(**summary, fixed=fixed, nonsingletons=rows)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
