"""Jobs name the weights keys a proof may use, and upstream's own client reads them."""

import base64

from miner_base.gateway_client import MiningClient
from pearl_gateway.config import MinerRpcConfig
from pearl_mining import BlockHeader

from pouw.json_rpc import stop_server
from pouw.setup.declared_weights import DeclaredWeights
from pouw.upstream import PROOF_FORMAT_VERSION, WEIGHTS_KEYS_PER_JOB, Target
from pouw.verifier.checks import Verifier
from pouw.verifier.jobs import JobIssuer
from pouw.verifier.service import VerifierService

JOB_S = 5
KEY_S = 300
GPU = "GPU-aaaaaaaa-0000-0000-0000-000000000000"


def _issuer():
    return JobIssuer(Target.for_win_probability(1 / 50, 2048), JOB_S, max_age_s=15, weights_key_interval_s=KEY_S)


def test_job_header_names_its_newest_weights_key():
    job = _issuer().current(now=0)
    assert bytes(job.header.upstream().prev_block) == job.weights_keys[0].hash
    assert job.message().to_dict()["ancestor_headers"] == [base64.b64encode(job.weights_keys[0].raw).decode()]


def test_jobs_differ_but_share_a_weights_key_until_its_interval_passes():
    issuer = _issuer()
    first = issuer.current(now=0)
    later = issuer.current(now=KEY_S - JOB_S)
    assert later.header != first.header and later.header.random_value != first.header.random_value
    assert later.weights_keys == first.weights_keys

    rotated = issuer.current(now=KEY_S)
    assert rotated.weights_keys == (rotated.weights_keys[0], *first.weights_keys)
    assert bytes(rotated.header.upstream().prev_block) == rotated.weights_keys[0].hash


def test_each_weights_key_names_the_one_before_it_and_a_job_lists_the_last_four():
    issuer = _issuer()
    jobs = [issuer.current(now=i * KEY_S) for i in range(WEIGHTS_KEYS_PER_JOB + 2)]
    keys = jobs[-1].weights_keys
    assert len(keys) == WEIGHTS_KEYS_PER_JOB
    assert keys == tuple(job.weights_keys[0] for job in reversed(jobs))[:WEIGHTS_KEYS_PER_JOB]
    for newer, older in zip(keys, keys[1:]):
        assert bytes(BlockHeader.from_bytes(newer.raw).incomplete.prev_block) == older.hash


def test_a_weights_key_is_listed_for_four_intervals_even_if_nobody_asks_for_jobs():
    issuer = _issuer()
    first = issuer.current(now=0).weights_keys[0]
    second = issuer.current(now=KEY_S).weights_keys[0]
    idle = issuer.current(now=4 * KEY_S)
    assert idle.weights_keys == (idle.weights_keys[0], second)
    assert first not in issuer.current(now=4 * KEY_S + JOB_S).weights_keys
    assert len(issuer.current(now=40 * KEY_S).weights_keys) == 1


def test_every_gpu_id_shares_the_weights_keys():
    issuer = _issuer()
    assert issuer.current(now=0, gpu_id=GPU).weights_keys == issuer.current(now=0).weights_keys


def test_upstream_client_reads_the_job_and_sends_its_gpu_id(tmp_path):
    sock = str(tmp_path / "gw.sock")
    verifier = Verifier(_issuer(), DeclaredWeights({}), attribute_gpus=True)
    server = VerifierService(verifier).start(sock)
    try:
        with MiningClient(MinerRpcConfig(transport="uds", socket_path=sock), gpu_id=GPU) as client:
            job = client.get_mining_info()
    finally:
        stop_server(server)
    issued = verifier.issue({"gpu_id": GPU})
    assert job.incomplete_header_bytes == issued.header.raw
    assert (job.target, int(job.cert_version)) == (issued.target.value, PROOF_FORMAT_VERSION)
    assert job.parent_header == issued.weights_keys[0].raw
    assert job.keeps_ancestor(issued.weights_keys[0].raw)
