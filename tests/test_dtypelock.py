"""audioanalizer._dtypelock: model constructions on two threads, one at a time."""

from __future__ import annotations

import sys
import threading
import types

import pytest

from audioanalizer import _dtypelock


def _other_thread_gets_lock() -> bool:
    got: list[bool] = []

    def probe() -> None:
        ok = _dtypelock.LOCK.acquire(timeout=0.05)
        if ok:
            _dtypelock.LOCK.release()
        got.append(ok)

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return got[0]


def test_guard_runs_the_function_under_the_lock_once_wrapped():
    seen: list[bool] = []
    mod = types.SimpleNamespace(build=lambda x, *, y=0: (seen.append(_other_thread_gets_lock()), x + y)[1])
    original = mod.build
    assert _dtypelock.guard(mod, "build")
    assert mod.build(2, y=3) == 5
    assert seen == [False]  # held while it ran
    assert _other_thread_gets_lock()  # and let go after
    assert _dtypelock.guard(mod, "build")  # wrapped once
    assert _dtypelock.unwrapped(mod.build) is original
    assert not _dtypelock.guard(mod, "missing")


def test_guard_is_reentrant_and_releases_on_error():
    def inner():
        raise ValueError("boom")

    mod = types.SimpleNamespace(inner=inner)
    _dtypelock.guard(mod, "inner")
    outer = types.SimpleNamespace(outer=lambda: mod.inner())
    _dtypelock.guard(outer, "outer")
    with pytest.raises(ValueError, match="boom"):
        outer.outer()  # the same thread takes the lock again inside
    assert _other_thread_gets_lock()


def test_turned_off_the_guard_takes_no_lock(monkeypatch):
    monkeypatch.setenv(_dtypelock.ENV, "0")
    seen: list[bool] = []
    mod = types.SimpleNamespace(build=lambda: seen.append(_other_thread_gets_lock()))
    _dtypelock.guard(mod, "build")
    mod.build()
    assert seen == [True]


def test_install_without_transformers_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "transformers.modeling_utils", raising=False)
    assert not _dtypelock.install()


def test_install_wraps_a_stand_in_modeling_utils_once(monkeypatch):
    import contextlib

    calls: list[tuple] = []

    @contextlib.contextmanager
    def local_torch_dtype(dtype, name=None):
        calls.append((dtype, name, _other_thread_gets_lock()))
        yield

    mu = types.ModuleType("transformers.modeling_utils")
    mu.local_torch_dtype = local_torch_dtype
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", mu)
    assert _dtypelock.install()
    wrapped = mu.local_torch_dtype
    assert wrapped is not local_torch_dtype
    assert _dtypelock.install() and mu.local_torch_dtype is wrapped  # once
    with mu.local_torch_dtype("f16", "M"):
        inside = _other_thread_gets_lock()
    assert calls == [("f16", "M", False)] and not inside
    assert _other_thread_gets_lock()
    assert _dtypelock.unwrapped(mu.local_torch_dtype) is local_torch_dtype


# ------------------------------------------------- the race itself, with transformers' own code


def _tiny_model_classes():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    hooks: dict[str, object] = {}

    class TinyConfig(transformers.PretrainedConfig):
        model_type = "aa-dtypelock-tiny"

    class Tiny(transformers.PreTrainedModel):
        config_class = TinyConfig

        def __init__(self, config):
            super().__init__(config)
            self.first = torch.nn.Linear(2, 2)
            hook = hooks.get(threading.current_thread().name)
            if hook is not None:
                hook()
            self.second = torch.nn.Linear(2, 2)

    return torch, transformers, hooks, TinyConfig, Tiny


def _interleave(locked: bool, monkeypatch):
    """Thread a builds in float16 and stops after its first layer, waiting (up to 1 s) for
    thread b, which builds in float32 and stops after its first layer until a is done."""
    torch, _transformers, hooks, TinyConfig, Tiny = _tiny_model_classes()
    import transformers.modeling_utils as mu

    if not locked:
        monkeypatch.setenv(_dtypelock.ENV, "0")
    assert _dtypelock.install()
    a_mid, b_mid, a_done = threading.Event(), threading.Event(), threading.Event()
    hooks["a"] = lambda: (a_mid.set(), b_mid.wait(1.0))
    hooks["b"] = lambda: (b_mid.set(), a_done.wait(1.0))
    built: dict[str, object] = {}

    def build(name: str, dtype) -> None:
        built[name] = Tiny._from_config(TinyConfig(), dtype=dtype)
        if name == "a":
            a_done.set()

    before = torch.get_default_dtype()
    ta = threading.Thread(target=build, args=("a", torch.float16), name="a")
    tb = threading.Thread(target=lambda: (a_mid.wait(5.0), build("b", torch.float32)), name="b")
    try:
        ta.start()
        tb.start()
        ta.join(10)
        tb.join(10)
        after = torch.get_default_dtype()
    finally:
        torch.set_default_dtype(before)
    assert mu.local_torch_dtype is not None
    dtypes = {k: (m.first.weight.dtype, m.second.weight.dtype) for k, m in built.items()}
    return torch, dtypes, after


def test_unlocked_constructions_on_two_threads_mix_their_dtypes(monkeypatch):
    torch, dtypes, after = _interleave(False, monkeypatch)
    # a's second layer is built in b's float32, and b's restore leaves float16 behind
    assert dtypes["a"] == (torch.float16, torch.float32)
    assert after == torch.float16


def test_locked_constructions_each_get_their_own_dtype(monkeypatch):
    torch, dtypes, after = _interleave(True, monkeypatch)
    assert dtypes["a"] == (torch.float16, torch.float16)
    assert dtypes["b"] == (torch.float32, torch.float32)
    assert after == torch.float32
