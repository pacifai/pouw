"""Isolated dynamic-B GPU prototype; it installs no verifier or serving hooks.

The callback returns the existing noisy kernel's output, not a shadow result.
Proofs go only to an explicitly supplied local diagnostic sink. Acceptance of
dynamic operands, credit policy, and provenance are deliberately absent.
One launch at a time bounds ownership; this is not a throughput implementation.
"""

from dataclasses import dataclass, field
from threading import Lock
from types import SimpleNamespace


@dataclass(frozen=True)
class PreparedB:
    job: object
    config: object
    key_a: bytes
    key_b: bytes
    seed_b: bytes
    codes: object
    scales: object
    buffers: object


@dataclass(frozen=True)
class Launch:
    output: object
    event: object
    keys: object
    signal: object
    tag: int


@dataclass(frozen=True)
class LocalReceipt:
    product: object
    proof: object
    upstream_wins: bool
    reason: str
    accepted_credit: int = field(default=0, init=False)


class DynamicPearlMatmul:
    def __init__(self, job_provider, local_receipt_sink, *, runtime=None):
        if not callable(job_provider) or not callable(local_receipt_sink):
            raise TypeError("a job provider and explicit local receipt sink are required")
        self.job_provider = job_provider
        self.local_receipt_sink = local_receipt_sink
        self.runtime = runtime if runtime is not None else HopperRuntime()
        self._lock = Lock()
        self._tag = 0
        self._failed = False

    def __call__(self, product, a, b):
        with self._lock:
            if self._failed:
                raise RuntimeError("dynamic callback stopped after an execution failure")
            if (
                product.kind not in ("qk", "pv")
                or a.shape != (product.m, product.k)
                or b.shape != (product.n, product.k)
            ):
                raise ValueError("attention product and padded operand shapes disagree")
            self.runtime.validate(product, a, b)
            job = self.job_provider()
            if job is None:
                raise RuntimeError("no fresh verifier job; refusing an uncovered product")
            self._tag += 1
            if self._tag >= 1 << 32:
                raise RuntimeError("dynamic launch tag space exhausted")
            try:
                prepared = self.runtime.prepare(job, b)
                launch = self.runtime.launch(prepared, a, self._tag)
                receipt = self.runtime.finish(product, prepared, launch)
                if receipt is not None:
                    self.local_receipt_sink(receipt)
                return launch.output
            except BaseException:
                self._failed = True
                self.runtime.fence(a)
                raise


class HopperRuntime:
    def __init__(self, *, max_m=8192, max_n=8192, max_k=8192):
        self.max_m = max_m
        self.max_n = max_n
        self.max_k = max_k
        self._signal = None
        self._device = None

    def validate(self, product, a, b):
        import torch

        if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or not a.is_cuda or a.device != b.device:
            raise ValueError("the GPU callback requires same-device CUDA BF16 operands")
        if not a.is_contiguous() or not b.is_contiguous():
            raise ValueError("the GPU callback requires contiguous operands")
        if torch.cuda.get_device_capability(a.device)[0] != 9:
            raise ValueError("this prototype supports Hopper only")
        if product.m > self.max_m or product.n > self.max_n or product.k > self.max_k:
            raise ValueError("product exceeds configured hit-snapshot memory bound")
        if product.m <= 0 or product.n <= 0 or product.m % 64 or product.n % 64 or product.k < 1024 or product.k % 512:
            raise ValueError("product is outside this prototype's Hopper shape envelope")
        if self._device is not None and a.device != self._device:
            raise ValueError("one callback instance owns one GPU")

    def prepare(self, job, b):
        import torch
        from miner_base.protocol import Device
        from pearl_gemm import HitSignal, HitSignalConfig, pre_quant, pre_quant_output_shapes
        from vllm_miner.job_prep import _prepare_b_on_gpu
        from vllm_miner.mining_config import commitment_keys_for, mining_configuration, threshold_bytes_for
        from vllm_miner.runtime import apply_cutlass_46_compat
        from vllm_miner.state import _allocate_buffers

        apply_cutlass_46_compat()
        if self._signal is None:
            self._device = b.device
            self._signal = HitSignal(HitSignalConfig(self.max_m, self.max_k), device=b.device)
        n, k = b.shape
        config = mining_configuration(k, n, device=Device.HOPPER)
        codes_shape, scales_shape = pre_quant_output_shapes(n, k)
        codes = torch.empty(codes_shape, dtype=torch.int8, device=b.device)
        scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=b.device)
        pre_quant(b, codes, scales)
        buffers = _allocate_buffers(n, k, b.device)
        key_a, key_b = commitment_keys_for(job)
        seed_b = _prepare_b_on_gpu(
            SimpleNamespace(weight=codes, weight_scale=scales), key_a, key_b, config.p_b(n), buffers
        )
        threshold = threshold_bytes_for(job, k, n, device=Device.HOPPER)
        buffers.threshold_dev.copy_(torch.tensor(list(threshold), dtype=torch.uint8))
        return PreparedB(job, config, key_a, key_b, seed_b, codes, scales, buffers)

    def launch(self, prepared, a, tag):
        import torch
        from vllm_miner.pipeline import _launch_stages

        _, _, keys, output = _launch_stages(
            prepared.buffers, prepared.config, a, self._signal, layer_id=tag, record_hits=True
        )
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(a.device))
        return Launch(output, event, keys, self._signal, tag)

    def finish(self, product, prepared, launch):
        from vllm_miner.mining_config import threshold_bytes_for

        launch.event.synchronize()
        owner = bytes(launch.keys[64:96].cpu().tolist())
        hit = launch.signal.take_owned_hit(owner)
        if hit is None:
            if launch.signal.doorbell():
                raise RuntimeError("foreign winner in a private dynamic-product signal")
            return None
        expected = (product.m, product.n, product.k, prepared.config.tile_rows, prepared.config.tile_cols, launch.tag)
        actual = (hit.m, hit.n, hit.k, hit.ltile_rows, hit.ltile_cols, hit.layer_id)
        if not hit.valid or actual != expected or hit.commitment_hash_B != prepared.seed_b:
            raise RuntimeError("dynamic winner geometry or B identity mismatch")
        if hit.target != threshold_bytes_for(prepared.job, product.k, product.n, device=prepared.config.device):
            raise RuntimeError("dynamic winner target mismatch")
        if hit.codes is None or hit.scales is None:
            raise RuntimeError("dynamic winner has no owned activation snapshot")
        return build_local_receipt(product, prepared, hit)

    def fence(self, a):
        import torch

        torch.cuda.current_stream(a.device).synchronize()
        if self._signal is not None:
            self._signal.discard_hit()


def build_local_receipt(product, prepared, hit):
    from miner_base.block_submission import OpenedBlockInfo, PrebuiltCommitment, create_proof
    from miner_base.commitment import commit_planes
    from miner_base.protocol import a_keys, noise_seed_b

    from .job_header import JobHeader
    from .proofs import Proof

    codes_b = prepared.codes.detach().cpu().clone()
    scales_b = prepared.scales.detach().cpu().clone()
    config = prepared.config
    comm_a = commit_planes([hit.codes, hit.scales], prepared.key_a, config.a_hash_id)
    comm_b = commit_planes([codes_b, scales_b], prepared.key_b, config.b_hash_id)
    if noise_seed_b(comm_b.digest, prepared.key_b, config.p_b(product.n)) != prepared.seed_b:
        raise RuntimeError("owned B snapshot disagrees with launch seed")
    expected_key = a_keys(comm_a.digest, prepared.seed_b, prepared.key_a, config.p_a(product.m)).jackpot_key
    if expected_key != hit.commitment_hash_A:
        raise RuntimeError("owned A snapshot disagrees with launch key")
    row, col = hit.tile_row * config.tile_rows, hit.tile_column * config.tile_cols
    opening = OpenedBlockInfo(
        a_row_indices=tuple(range(row, row + config.tile_rows)),
        b_column_indices=tuple(range(col, col + config.tile_cols)),
        a_codes=hit.codes,
        a_scales=hit.scales,
        b_codes=codes_b,
        b_scales=scales_b,
        mining_config=config,
        b_commitment=PrebuiltCommitment(comm_b, prepared.key_b),
        a_commitment=PrebuiltCommitment(comm_a, prepared.key_a),
    )
    header = JobHeader(bytes(prepared.job.incomplete_header_bytes))
    proof = Proof(create_proof(opening, header.upstream(), bytes(prepared.job.parent_header), []))
    wins, reason = proof.wins(header)
    return LocalReceipt(product, proof, wins, reason)
