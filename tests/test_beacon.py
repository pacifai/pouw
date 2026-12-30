"""ISSUE_KEYS: when keys change, what upstream's plugin reads, and what the beacon's signatures cover."""

import base64
import os
import stat

import pytest
from helpers import new_issuer
from miner_base.gateway_client import MiningClient
from pearl_gateway.config import MinerRpcConfig
from pearl_mining import CERT_VERSION_PLAIN_FP8, BlockHeader

from pouw.beacon.issuer import KeyIssuer
from pouw.beacon.service import TIMESTAMP_CALL, BeaconService
from pouw.beacon.signatures import SIGNATURE, BeaconKey
from pouw.json_rpc import start_server, stop_server
from pouw.upstream import GET_KEYS, LISTED_WEIGHTS_KEYS, Keys
from pouw.upstream.keys import TARGET

A_S, W_S = 5, 300
ISSUED, SEEN = 1000, 1007.25
DIGEST = bytes(range(32))


@pytest.fixture
def issuer():
    return KeyIssuer(A_S, W_S)


@pytest.fixture
def key():
    return BeaconKey(bytes(32))


@pytest.fixture
def beacon(issuer, key):
    return BeaconService(issuer, key)


def test_activations_key_changes_every_a_interval_and_the_weights_key_every_w_interval(issuer):
    first = issuer.issue(now=0)
    assert issuer.issue(now=A_S - 1) == first
    later = issuer.issue(now=A_S)
    assert later.activations_key != first.activations_key and later.weights_keys == first.weights_keys
    renewed = issuer.issue(now=W_S)
    assert renewed.weights_keys == (renewed.weights_keys[0], *first.weights_keys)
    assert renewed.issued_at == W_S


def test_keys_from_before_a_backward_clock_step_are_replaced(issuer):
    before, after = issuer.issue(now=3600), issuer.issue(now=0)
    assert after.activations_key != before.activations_key and not {*after.weights_keys} & {*before.weights_keys}


def test_keys_still_name_each_other_after_a_small_step_back(issuer):
    for now in (0, W_S, 2 * W_S):
        issuer.issue(now)
    keys = issuer.issue(now=2 * W_S - 1).weights_keys
    assert len(keys) == 1


def test_a_short_interval_is_kept_to_the_fraction_of_a_second():
    issuer = KeyIssuer(0.5, W_S)
    first = issuer.issue(now=1000.6)
    assert issuer.issue(now=1001.0) == first != issuer.issue(now=1001.2)


def test_each_key_names_the_weights_key_before_it_and_the_last_four_are_listed(issuer):
    issued = [issuer.issue(now=i * W_S) for i in range(LISTED_WEIGHTS_KEYS + 2)]
    keys = issued[-1].weights_keys
    assert keys == tuple(k.weights_keys[0] for k in reversed(issued))[:LISTED_WEIGHTS_KEYS]
    assert bytes(issued[-1].activations_key.upstream().prev_block) == keys[0].hash
    for newer, older in zip(keys, keys[1:]):
        assert bytes(BlockHeader.from_bytes(newer.raw).incomplete.prev_block) == older.hash


def test_a_weights_key_expires_after_four_intervals_even_if_nobody_asks_for_keys(issuer):
    first = issuer.issue(now=0).weights_keys[0]
    second = issuer.issue(now=W_S).weights_keys[0]
    idle = issuer.issue(now=4 * W_S)
    assert idle.weights_keys == (idle.weights_keys[0], second) and first not in idle.weights_keys
    assert len(issuer.issue(now=40 * W_S).weights_keys) == 1


def test_issuer_remembers_keys_for_as_long_as_asked():
    issuer = new_issuer()
    first = issuer.issue(now=0)
    issuer.issue(now=issuer.keep_s)
    assert issuer.lookup(first.activations_key) == first
    issuer.issue(now=issuer.keep_s + issuer.a_interval_s)
    assert issuer.lookup(first.activations_key) is None


def test_public_key_reads_signed_keys(beacon, key):
    signed = beacon.dispatch(GET_KEYS, None, now=ISSUED)
    keys = key.public.keys(signed)
    assert keys == beacon.issuer.issue(now=ISSUED) and keys.issued_at == ISSUED


def test_keys_with_anything_changed_are_not_the_beacon_s(beacon, key):
    signed = beacon.dispatch(GET_KEYS, None, now=ISSUED)
    later = beacon.dispatch(GET_KEYS, None, now=ISSUED + W_S)
    header, listed = "incomplete_header_bytes", "ancestor_headers"
    longer = base64.b64encode(base64.b64decode(signed[header]) + base64.b64decode(signed[listed][0])[:4]).decode()
    changed = [
        {**signed, header: later[header]},
        {**signed, header: longer},
        {**signed, listed: later[listed]},
        {**signed, listed: []},
        {**signed, listed: 7},
        {**signed, SIGNATURE: BeaconKey(os.urandom(32)).signed(Keys.read(signed))[SIGNATURE]},
        {**signed, SIGNATURE: "zz"},
        {name: value for name, value in signed.items() if name != SIGNATURE},
        None,
    ]
    assert [key.public.keys(message) for message in changed] == [None] * len(changed)


def test_public_key_reads_the_time_the_beacon_saw_a_digest(beacon, key):
    stamp = beacon.dispatch(TIMESTAMP_CALL, {"commitment": DIGEST.hex()}, now=SEEN)
    assert key.public.stamped_time(DIGEST, stamp) == SEEN
    forged = [
        {**stamp, "time": SEEN - 1},
        {**stamp, "time": 10**400},
        {**stamp, "signature": BeaconKey(os.urandom(32)).timestamp(DIGEST, SEEN)["signature"]},
        {"time": SEEN},
        {"time": True, "signature": stamp["signature"]},
        None,
    ]
    assert [key.public.stamped_time(DIGEST, one) for one in forged] == [None] * len(forged)
    assert key.public.stamped_time(DIGEST[::-1], stamp) is None


@pytest.mark.parametrize("params", [None, {}, {"commitment": 7}, {"commitment": "zz"}, {"commitment": "00" * 31}])
def test_only_a_32_byte_digest_is_stamped(beacon, params):
    with pytest.raises(ValueError):
        beacon.dispatch(TIMESTAMP_CALL, params, now=SEEN)


def test_key_file_is_made_once_and_only_its_owner_reads_it(tmp_path):
    path = tmp_path / "beacon.key"
    made = BeaconKey.load(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert BeaconKey.load(path).public.raw == made.public.raw != BeaconKey.load(tmp_path / "other.key").public.raw


def test_upstream_s_plugin_reads_signed_keys(beacon, tmp_path):
    sock = str(tmp_path / "beacon.sock")
    server = start_server(beacon.dispatch, sock)
    try:
        with MiningClient(MinerRpcConfig(transport="uds", socket_path=sock)) as client:
            read = client.get_mining_info()
            client.increment_inner_hash_counter(1)
    finally:
        stop_server(server)
    keys = beacon.issuer.issue()
    assert read.incomplete_header_bytes == keys.activations_key.raw
    assert (read.target, int(read.cert_version)) == (TARGET, CERT_VERSION_PLAIN_FP8)
    assert read.parent_header == keys.weights_keys[0].raw and read.keeps_ancestor(keys.weights_keys[0].raw)
