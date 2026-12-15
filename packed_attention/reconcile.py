"""Localize an excluded digest mismatch using two independent CPU replays."""

import torch


def compare_tile(pipe, p, total, seq, i, j, real, digest):
    from miner_base.protocol import Device, a_keys, noise_line_key, noise_seed_b
    from vllm_miner import b_prepare_cpu as bp

    from pouw.upstream import CommittedProduct, EncodedMatrix

    from .packed_qk import fp8window, prepared, ticket

    a, b = (EncodedMatrix.encode(t[seq].cpu().contiguous()) for t in (p.a, p.b))
    product = CommittedProduct(pipe.header, (pipe.key,), a, b)
    config = product._config
    ka, kb = pipe.keys
    seed = noise_seed_b(product._b_tree.commitment.digest, kb, config.p_b(p.b.shape[1]))
    keys = a_keys(product._a_tree.commitment.digest, seed, ka, config.p_a(p.a.shape[1]))
    nb = noise_line_key(seed)
    f1, f2 = (bp._lines(nb, label, 1024).T.contiguous() for label in (bp.LABEL_F1, bp.LABEL_F2))
    e1 = bp._lines(keys.noise_line_key, bytes((0, 0)), p.a.shape[1])
    e2 = bp._lines(nb, bp.LABEL_E2, p.b.shape[1])
    x, _, _ = prepared(a, e1, f2, f1, bp.ARITHMETIC[Device.HOPPER])
    y, _, _ = prepared(b, e2, f1, f2, bp.ARITHMETIC[Device.HOPPER])
    x, y = x[i : i + 4], y[j : j + 64]
    gx = p.ready.x[seq, i : i + 4].float().cpu()
    gy = p.ready.y[seq, j : j + 64].float().cpu()
    actual = total[seq, i : i + 4, j : j + 64].cpu()

    def replay(a, b):
        acc = torch.zeros_like(actual)
        for pos in range(0, 1024, 128):
            acc += fp8window(a[:, pos : pos + 128], b[:, pos : pos + 128])
        return acc

    ref, gpu_inputs = replay(x, y), replay(gx, gy)

    def error_info(a, b):
        return dict(
            count=int((a != b).sum()),
            max_abs=float((a - b).abs().max()),
            samples=[[r, c, float(a[r, c]), float(b[r, c])] for r, c in (a != b).nonzero()[:3].tolist()],
        )

    return dict(
        sequence=seq,
        row=i,
        column=j,
        useful_macs=real,
        a_noise=error_info(x, gx),
        b_noise=error_info(y, gy),
        total_from_gpu_inputs=error_info(gpu_inputs, actual),
        total_from_cpu_inputs=error_info(ref, actual),
        cpu_replay_matches_verifier=ticket(ref, keys.jackpot_key) == digest,
        gpu_inputs_replay_matches_verifier=ticket(gpu_inputs, keys.jackpot_key) == digest,
    )
