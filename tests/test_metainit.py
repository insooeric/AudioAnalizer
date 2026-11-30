"""audioanalizer._metainit: a tensor without memory is not filled."""

from __future__ import annotations

import subprocess
import sys
import threading
import types

import pytest

from audioanalizer import _metainit


class Tensor:
    def __init__(self, meta: bool):
        self.is_meta, self.value = meta, None


def _init(monkeypatch):
    calls = []

    def fill(tensor, *args, **kwargs):
        calls.append((args, kwargs))
        tensor.value = "filled"
        return tensor

    mod = types.ModuleType("torch.nn.init")
    for name in _metainit.FILLS[:-1]:
        setattr(mod, name, fill)
    mod.zeros_ = fill
    monkeypatch.setitem(sys.modules, "torch.nn.init", mod)
    return mod, calls


def test_a_meta_tensor_is_returned_as_it_is_and_any_other_filled(monkeypatch):
    mod, calls = _init(monkeypatch)
    real = mod.zeros_
    assert _metainit.install() == len(_metainit.FILLS) - 1  # one of them this torch does not have
    assert mod.zeros_ is real and not hasattr(mod, _metainit.FILLS[-1])
    meta, own = Tensor(True), Tensor(False)
    assert mod._no_grad_normal_(meta, 0.0, 1.0) is meta and meta.value is None and not calls
    assert mod._no_grad_normal_(own, 0.0, 1.0, generator=None) is own and own.value == "filled"
    assert calls == [((0.0, 1.0), {"generator": None})]
    assert mod._no_grad_normal_(tensor=meta, mean=0.0) is meta  # as torch's overrides call it


def test_each_is_wrapped_once_and_the_switch_leaves_them(monkeypatch):
    mod, _ = _init(monkeypatch)
    monkeypatch.setenv(_metainit.ENV, "0")
    before = dict(vars(mod))
    assert _metainit.install() == 0 and vars(mod) == before
    monkeypatch.delenv(_metainit.ENV)
    assert _metainit.install() > 0
    after = dict(vars(mod))
    assert _metainit.install() == 0 and vars(mod) == after


def test_without_torch_there_is_nothing_to_wrap(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch.nn.init", raising=False)
    assert _metainit.install() == 0


CODE = """
import sys
import torch
from audioanalizer import _metainit

def made(device):
    with torch.device(device):
        return torch.nn.Sequential(torch.nn.Embedding(7, 4, padding_idx=0), torch.nn.Linear(4, 3),
                                   torch.nn.Conv1d(4, 3, 3), torch.nn.LayerNorm(4), torch.nn.BatchNorm1d(4))

torch.manual_seed(1)
before = {k: v.clone() for k, v in made("cpu").state_dict().items()}
assert _metainit.install() == len(_metainit.FILLS), _metainit.FILLS
torch.manual_seed(1)
state = torch.get_rng_state()
meta = made("meta").state_dict()
assert torch.equal(torch.get_rng_state(), state)
assert "torch._dynamo" not in sys.modules, "a meta tensor was filled"
now = made("cpu").state_dict()
assert list(now) == list(before) == list(meta)
assert all(torch.equal(now[k], before[k]) for k in now)
assert all(meta[k].is_meta and meta[k].shape == now[k].shape and meta[k].dtype == now[k].dtype for k in now)
x = torch.empty(3, 5)
for fill in (torch.nn.init.trunc_normal_, torch.nn.init.xavier_uniform_, torch.nn.init.ones_,
             torch.nn.init.kaiming_normal_, torch.nn.init.zeros_):
    assert fill(x) is x and bool(torch.isfinite(x).all())
    y = torch.empty(3, 5, device="meta")
    assert fill(y) is y
"""


def test_torch_s_modules_are_made_as_before():
    pytest.importorskip("torch")
    run = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-3000:]


def test_arange_is_the_cpu_s_while_a_model_is_made_on_this_thread(monkeypatch):
    calls = []
    torch = types.ModuleType("torch")
    torch.arange = lambda *args, **kwargs: calls.append(kwargs) or "made"
    torch.empty_like = lambda *args, **kwargs: "like"
    monkeypatch.setitem(sys.modules, "torch", torch)
    real = torch.arange
    with _metainit.making():
        assert torch.arange(3) == "made"
        torch.arange(3, device=None)
        torch.arange(3, device="cuda")
        torch.arange(3, out="there")
        other = threading.Thread(target=lambda: torch.arange(3))
        other.start()
        other.join()
        with _metainit.making():
            torch.arange(1, 5)
        torch.arange(2)
    assert calls == [{"device": "cpu"}, {"device": "cpu"}, {"device": "cuda"}, {"out": "there"}, {},
                     {"device": "cpu"}, {"device": "cpu"}]
    assert torch.arange is real
    with pytest.raises(OSError, match="no file"), _metainit.making():
        raise OSError("no file")
    assert torch.arange is real
    monkeypatch.setenv(_metainit.ENV, "0")
    with _metainit.making():
        assert torch.arange is real


def test_a_torch_without_them_is_left_alone(monkeypatch):
    torch = types.ModuleType("torch")  # a test's stand-in
    monkeypatch.setitem(sys.modules, "torch", torch)
    with _metainit.making():
        assert not hasattr(torch, "arange")


def test_guard_runs_a_function_as_a_model_is_made_once_wrapped(monkeypatch):
    torch = types.ModuleType("torch")
    torch.arange = lambda *args, **kwargs: kwargs
    torch.empty_like = lambda *args, **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "torch", torch)
    mod = types.SimpleNamespace(build=lambda x, *, y: (x, y, torch.arange(2)), other=3)
    assert _metainit.guard(mod, "build") and mod.build(1, y=2) == (1, 2, {"device": "cpu"})
    wrapped = mod.build
    assert _metainit.guard(mod, "build") and mod.build is wrapped  # once
    assert not _metainit.guard(mod, "other") and not _metainit.guard(mod, "none")
    assert torch.arange(2) == {}


ARANGE = """
import sys
import torch
from audioanalizer import _metainit

with torch.device("meta"):
    assert torch.arange(4).is_meta  # as torch does it: through its references
with _metainit.making(), torch.device("meta"):
    steps = torch.arange(0, 8, 2, dtype=torch.int64).to(device=None, dtype=torch.float)
    assert steps.device.type == "cpu" and steps.tolist() == [0.0, 2.0, 4.0, 6.0]
    assert torch.arange(3, device="meta").is_meta and torch.zeros(3).is_meta
with torch.device("meta"):
    assert torch.arange(4).is_meta
assert torch.arange(4).device.type == "cpu"
"""

LEAN = """
import sys
import torch
from audioanalizer import _metainit

assert _metainit.install() == len(_metainit.FILLS)
with _metainit.making(), torch.device("meta"):
    table = 1.0 / 10000 ** (torch.arange(0, 8, 2).float() / 8)
    assert torch.empty_like(table, device="cpu").shape == (4,)
    meta = torch.empty(2, 3, dtype=torch.float16)
    assert meta.is_meta
    own = torch.empty_like(meta, device=torch.device("cpu"))
    assert own.device.type == "cpu" and own.shape == (2, 3) and own.dtype == torch.float16
    net = torch.nn.Linear(3, 2)
    assert net.weight.is_meta
with _metainit.making():
    net.to_empty(device="cpu")
assert net.weight.device.type == "cpu" and net.weight.requires_grad and net.weight.shape == (2, 3)
assert "torch._dynamo" not in sys.modules and "sympy" not in sys.modules
with torch.device("meta"):
    assert torch.arange(4).is_meta
assert torch.empty_like(torch.empty(2, device="meta"), device="cpu").shape == (2,)  # as torch does it
"""


@pytest.mark.parametrize("code", [ARANGE, LEAN])
def test_arange_under_the_meta_device(code):
    pytest.importorskip("torch")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
