"""The optional GIL policy preserves the native acquire-load doorbell."""

import ctypes
import importlib.util
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    upstream = Path("/opt/upstream/miner/pearl-gemm/src/pearl_gemm")
    if not upstream.exists():
        pytest.skip("the Docker image supplies the pinned upstream package")
    root = tmp_path_factory.mktemp("atomic-poll")
    package = root / "miner/pearl-gemm/src/pearl_gemm"
    (package / "pow").mkdir(parents=True)
    shutil.copy(upstream / "pow/_hit_signal.py", package / "pow/_hit_signal.py")
    shutil.copy(upstream / "protocol_constants.py", package / "protocol_constants.py")
    patch = Path(__file__).resolve().parents[1] / "patches/0009-keep-gil-atomic-poll.patch"
    check = subprocess.run(["git", "apply", "--check", str(patch)], cwd=root, capture_output=True)
    if check.returncode == 0:
        subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    else:
        subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=root, check=True)
    return package


@pytest.fixture
def load(source, monkeypatch):
    def load_module(flag):
        if flag is None:
            monkeypatch.delenv("PEARL_KEEP_GIL_ATOMIC_POLL", raising=False)
        else:
            monkeypatch.setenv("PEARL_KEEP_GIL_ATOMIC_POLL", flag)
        name = "_atomic_poll_under_test"
        for suffix, path in (("", source), (".pow", source / "pow")):
            package = ModuleType(name + suffix)
            package.__path__ = [str(path)]
            monkeypatch.setitem(sys.modules, name + suffix, package)
        spec = importlib.util.spec_from_file_location(name + ".pow._hit_signal", source / "pow/_hit_signal.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    yield load_module
    sys.modules.pop("_atomic_poll_under_test.protocol_constants", None)


@pytest.mark.parametrize("flag,keep_gil", [(None, False), ("false", False), ("true", True), (" TRUE ", True)])
def test_native_load_values_and_binding_policy(load, flag, keep_gil):
    module = load(flag)
    load_u32 = module._bind_atomic_load_u32()
    assert load_u32.restype is ctypes.c_uint32
    assert load_u32.argtypes == (ctypes.c_void_p, ctypes.c_int)
    assert bool(load_u32._flags_ & ctypes._FUNCFLAG_PYTHONAPI) is keep_gil
    word = ctypes.c_uint32()
    signal = module.HitSignal.__new__(module.HitSignal)
    signal._status_addr = ctypes.addressof(word)
    signal._poisoned_error = None
    for value in (0, 1, 42, 2**32 - 1, 0):
        word.value = value
        assert load_u32(signal._status_addr, module._ATOMIC_ACQUIRE) == value
        assert signal.doorbell() is bool(value)


@pytest.mark.parametrize("flag", [None, "true"])
def test_no_hit_uses_acquire_load_without_payload_or_reset(load, monkeypatch, flag):
    module = load(flag)
    calls = []

    def acquire(address, order):
        calls.append((address, order))
        return 0

    monkeypatch.setattr(module, "_atomic_load_u32", acquire)
    signal = module.HitSignal.__new__(module.HitSignal)
    signal._status_addr = 1234
    signal._poisoned_error = None
    signal._consumer_mu = threading.Lock()
    assert signal.take_owned_hit(bytes(32)) is None
    assert calls == [(1234, 2)]


def test_flag_is_fixed_at_import_and_binding_is_cached(load, monkeypatch):
    module = load(None)
    monkeypatch.setenv("PEARL_KEEP_GIL_ATOMIC_POLL", "true")
    load_u32 = module._bind_atomic_load_u32()
    assert not load_u32._flags_ & ctypes._FUNCFLAG_PYTHONAPI
    assert module._bind_atomic_load_u32() is load_u32


@pytest.mark.parametrize("flag,loader", [(None, "CDLL"), ("true", "PyDLL")])
def test_missing_atomic_library_still_fails_closed(load, monkeypatch, flag, loader):
    module = load(flag)

    def missing(name):
        assert name == "libatomic.so.1"
        raise OSError("missing library")

    monkeypatch.setattr(module.ctypes, loader, missing)
    with pytest.raises(RuntimeError, match="requires libatomic.so.1"):
        module._bind_atomic_load_u32()
    assert module._atomic_load_u32 is None
