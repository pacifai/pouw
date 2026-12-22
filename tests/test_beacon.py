"""The beacon signs the jobs it issues and the time it sees a commitment, and a public key checks both."""

import base64
import os
import stat

import pytest
from miner_base.gateway_client import MiningClient
from pearl_gateway.config import MinerRpcConfig

from pouw.beacon.service import BeaconCall, BeaconService
from pouw.beacon.signatures import BEACON, BeaconKey
from pouw.json_rpc import stop_server
from pouw.upstream import PluginCall, Target
from pouw.verifier.jobs import JobIssuer

TARGET = Target.for_win_probability(1 / 50, 2048)
ISSUED, SEEN = 1000.5, 1007.25
DIGEST = bytes(range(32))


@pytest.fixture
def key():
    return BeaconKey(bytes(32))


@pytest.fixture
def beacon(key):
    return BeaconService(JobIssuer(TARGET, interval_s=5, max_age_s=15, weights_key_interval_s=300), key)


def test_public_key_reads_a_signed_job_with_its_issue_time(beacon, key):
    signed = beacon.dispatch(PluginCall.GET_JOB, None, now=ISSUED)
    job = key.public.job(signed, TARGET)
    assert job == beacon.issuer.current(now=ISSUED) and job.issued_at == ISSUED
    assert job.message().to_dict() == {name: value for name, value in signed.items() if name != BEACON}


def test_job_with_anything_changed_is_not_the_beacon_s(beacon, key):
    signed = beacon.dispatch(PluginCall.GET_JOB, None, now=ISSUED)
    later = beacon.dispatch(PluginCall.GET_JOB, None, now=ISSUED + 300)
    header, keys = "incomplete_header_bytes", "ancestor_headers"
    raw_header, raw_key = base64.b64decode(signed[header]), base64.b64decode(signed[keys][0])
    changed = [
        {**signed, BEACON: {**signed[BEACON], "issued_at": ISSUED + 1}},
        {**signed, header: later[header]},
        {**signed, keys: later[keys]},
        {**signed, keys: []},
        # The same bytes in a row, split elsewhere between the header and the key.
        {
            **signed,
            header: base64.b64encode(raw_header + raw_key[:4]).decode(),
            keys: [base64.b64encode(raw_key[4:]).decode()],
        },
        {**signed, BEACON: BeaconKey(os.urandom(32)).signed_job(beacon.issuer.current(now=ISSUED))[BEACON]},
        {name: value for name, value in signed.items() if name != BEACON},
        {**signed, BEACON: {"issued_at": "soon", "signature": "zz"}},
        {**signed, BEACON: [], keys: 7},
        None,
    ]
    assert [key.public.job(message, TARGET) for message in changed] == [None] * len(changed)


def test_public_key_reads_the_time_the_beacon_saw_a_digest(beacon, key):
    stamp = beacon.dispatch(BeaconCall.TIMESTAMP, {"commitment": DIGEST.hex()}, now=SEEN)
    assert key.public.stamped_time(DIGEST, stamp) == SEEN
    forged = [
        {**stamp, "time": SEEN - 1},
        {**stamp, "signature": BeaconKey(os.urandom(32)).timestamp(DIGEST, SEEN)["signature"]},
        {"time": SEEN},
        {"time": True, "signature": stamp["signature"]},
        None,
    ]
    assert [key.public.stamped_time(DIGEST, one) for one in forged] == [None] * len(forged)
    assert key.public.stamped_time(DIGEST[::-1], stamp) is None


def test_job_s_signature_is_no_timestamp(beacon, key):
    signed = beacon.dispatch(PluginCall.GET_JOB, None, now=ISSUED)
    stamp = {"time": ISSUED, "signature": signed[BEACON]["signature"]}
    assert key.public.stamped_time(DIGEST, stamp) is None


@pytest.mark.parametrize("params", [None, {}, {"commitment": 7}, {"commitment": "zz"}, {"commitment": "00" * 31}])
def test_only_a_32_byte_digest_is_stamped(beacon, params):
    with pytest.raises(ValueError):
        beacon.dispatch(BeaconCall.TIMESTAMP, params, now=SEEN)


def test_key_file_is_made_once_and_only_its_owner_reads_it(tmp_path):
    path = tmp_path / "beacon.key"
    made = BeaconKey.load(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert BeaconKey.load(path).public.raw == made.public.raw != BeaconKey.load(tmp_path / "other.key").public.raw


def test_upstream_client_reads_a_signed_job(beacon, tmp_path):
    sock = str(tmp_path / "gw.sock")
    server = beacon.start(sock)
    try:
        with MiningClient(MinerRpcConfig(transport="uds", socket_path=sock)) as client:
            job = client.get_mining_info()
    finally:
        stop_server(server)
    assert job.incomplete_header_bytes == beacon.issuer.current().header.raw
