"""Per-opening policy and attention observations. No effect on pick selection."""

import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from .full_layout import require


def describe(submission, key, tags):
    """Map the selected tile back to its request and absolute query position."""
    b = submission.layout
    idx, row, col = key
    group = bisect_right(b.bases, idx) - 1
    require(0 <= group < len(b.coords) and len(tags) == 1, "ambiguous sample")
    req, pos, count, first, banks = b.coords[group]
    tag, n = next(iter(tags.items()))
    require(tag == b.types[group] and n >= 1, "sample category changed")
    obs = dict(step=b.step, layer=b.layer, request=req, tag=tag, draws=n)
    if not b.dynamic:
        obs.update(position=pos + row, last_position=pos + min(row + 4, count) - 1)
        return obs
    bank = idx - b.bases[group] + first
    t = row // 4
    require(0 <= t < count and first <= bank < first + banks and bank * 128 <= pos + t, "non-live sample")
    obs.update(position=pos + t, bank=bank, context=pos + t + 1, live_keys=min(128, pos + t + 1 - bank * 128))
    if b.name == "pv":
        data = submission.source.pv_metrics(idx, row)
        for field in ("context", "live_keys", "bank"):
            require(data[field] == obs[field], "PV metadata disagrees with verifier")
        obs.update(data)
    return obs


def observe(path, window, root, issued, observations, metadata, checks, tasks):
    """Keep all PV controls, and all nonmatches from every kind of product."""
    details = []
    for obs, (batch, key, _), (state, reason, arrived, _), task in zip(
        observations, metadata, checks, tasks, strict=True
    ):
        on_time = 0 <= arrived - issued <= 60
        pv = obs["tag"].endswith("/pv")
        if not pv and state == "match" and on_time:
            continue
        if state in ("policy", "zero"):
            require(
                isinstance(reason, dict) and reason.get("report") and reason.get("checks"),
                "missing numerical diagnostic",
            )
        if pv:
            _, row, _ = key
            codes = task[2].codes[row : row + 4]
            require(codes.shape == (4, 1024), "missing packed PV rows")
            obs["code_zeros"] = codes.size - int(np.count_nonzero(codes))
            # Decode the committed BF16 scale planes, grouped exactly as in fused_pack.
            scales = task[2].scales[row : row + 4].astype(np.uint32)
            weighted = codes.astype(np.float32).reshape(4, 128, 8) * (scales << 16).view(np.float32)[:, :, None]
            rms = np.sqrt(np.mean(np.square(weighted.reshape(32, 128), dtype=np.float64), axis=1))
            obs["packed_min_rms"] = float(rms.min())
            obs["packed_max_rms"] = float(rms.max())
        details.append(dict(**obs, batch=batch, coord=key, status=state, reason=reason, on_time=on_time))
    data = dict(window=window, root=root.hex(), observations=details)
    line = json.dumps(data, allow_nan=False, separators=(",", ":"))
    with Path(path).open("a", encoding="utf-8") as output:
        output.write(line + "\n")
