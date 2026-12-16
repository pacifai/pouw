"""Replay the batch-16 pinned archive through the causal commitment protocol."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import CommittedProduct, EncodedMatrix, JobHeader, Target, WeightsKey
from pouw.verifier.commitments import CommittedTilesVerifier, ProductClaim
from pouw.verifier.jobs import Job, JobIssuer
from pouw.verifier.summary import CommittedWork

from .analyze_prep_sweep import load_index
from .audit import _omitted_mask
from .causal_prefill import BATCH, LAYERS, CausalPrefill
from .noise_regression import A_HEADER, B_HEADER
from .scale_replay import N, decode_record


def run(folder: Path, draws: int = 4414):
    """Use an isolated issuer and simulated timestamps. No remote submission."""
    prompts, index = load_index()
    header = JobHeader(bytes.fromhex(A_HEADER))
    target = Target.from_bits(int.from_bytes(header.raw[-4:], "little"))
    now = float(int.from_bytes(header.raw[-8:-4], "little"))
    job = Job(header, target, now, (WeightsKey(bytes.fromhex(B_HEADER)),))
    issuer = JobIssuer(target, 60, 60, 300)
    issuer.remember(job)
    verifier = CommittedTilesVerifier(issuer, DeclaredWeights({}), picks=draws)
    prefill = CausalPrefill(job.message())
    trusted = []
    for layer in range(LAYERS):
        data = (folder / f"{layer:02}.bin").read_bytes()
        if len(data) != len(prompts) * N:
            raise ValueError("incomplete dense capture")
        planes, slots = [], []
        for seq in range(BATCH):
            record = data[seq * N : (seq + 1) * N]
            ac, asc, bc, bs, _, hashes = decode_record(record, index[layer, seq]["sha256"])
            # Only the pinned reference determines the expected job schedule.
            a, b = EncodedMatrix(ac, asc), EncodedMatrix(bc, bs)
            reference = CommittedProduct(header, job.weights_keys, a, b).proof(508, 64)
            trusted.append(
                ProductClaim(
                    *reference.shape, reference.activation_roots, reference.weight_roots, reference.weights_key
                )
            )
            planes.append((*a.planes(), *b.planes()))
            hashes[_omitted_mask()] = 0
            slots.append(torch.from_numpy(hashes))
        prefill.capture(layer, planes, torch.stack(slots))
    verifier.expect_qk(job, tuple(trusted))
    sender = prefill.committer()
    verdict = verifier.commit(sender.commit_params(), now=now + 1)
    if not verdict.accepted:
        raise RuntimeError(verdict.reason)
    log = [asdict(verdict)]
    chars = 0
    seconds = 0.0
    for payload in sender.openings(draws):
        chars += len(payload["plain_proof"])
        start = time.perf_counter()
        opening = verifier.open(payload, now=now + 2)
        seconds += time.perf_counter() - start
        if not opening.accepted or not opening.hashed:
            raise RuntimeError(opening.reason)
        log.append(asdict(opening))
    if sum(o["draws"] for o in log[1:]) != draws or not log[-1]["completes"] or CommittedWork(log[:-1]).credited():
        raise RuntimeError("inconsistent completion or credit")
    return dict(
        draws=draws, opened=len(log) - 1, base64_bytes=chars, verify_seconds=seconds, work=CommittedWork(log).qk_work()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder)))
