"""audioanalizer._torchahead: torch imported on a thread beside a run's start."""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from audioanalizer import _torchahead


class _Finder:
    """Stands in for torch on sys.meta_path: an import of it waits to be let go, then gives a fake or fails."""

    def __init__(self, error=None):
        self.go, self.asked, self.threads, self.error = threading.Event(), [], [], error

    def find_spec(self, name, path=None, target=None):
        if name != "torch":
            return None
        import importlib.machinery

        return importlib.machinery.ModuleSpec("torch", self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        self.threads.append(threading.current_thread().name)
        assert self.go.wait(30)
        if self.error is not None:
            raise self.error
        module.cuda = SimpleNamespace(is_available=lambda: self.asked.append("cuda"))


@pytest.fixture
def finder(monkeypatch):
    def put(error=None):
        f = _Finder(error)
        monkeypatch.setattr(sys, "meta_path", [f, *sys.meta_path])
        return f

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_torchahead, "_thread", None)
    monkeypatch.delenv(_torchahead.ENV, raising=False)
    yield put
    if _torchahead._thread is not None:
        _torchahead._thread.join(30)
    sys.modules.pop("torch", None)


def test_torch_is_imported_on_a_thread_and_its_driver_started(finder):
    f = finder()
    _torchahead.start()
    assert _torchahead.importing()
    first = _torchahead._thread
    _torchahead.start()  # importing already: nothing more
    assert _torchahead._thread is first
    f.go.set()
    first.join(30)
    assert not _torchahead.importing()
    assert f.threads == ["torch-import"] and f.asked == ["cuda"]
    assert "torch" in sys.modules
    assert not first.daemon  # a command that ends early waits for it
    _torchahead.start()  # imported already
    assert _torchahead._thread is first


def test_a_failing_import_is_left_to_where_it_is_needed(finder):
    f = finder(error=OSError("a DLL is missing"))
    f.go.set()
    _torchahead.start()
    _torchahead._thread.join(30)
    assert not _torchahead.importing()
    assert "torch" not in sys.modules
    with pytest.raises(OSError, match="a DLL is missing"):
        import torch  # noqa: F401


def test_off(finder, monkeypatch):
    f = finder()
    monkeypatch.setenv(_torchahead.ENV, "0")
    _torchahead.start()
    assert not _torchahead.importing() and f.threads == []


def test_nothing_where_torch_is_imported(finder, monkeypatch):
    f = finder()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    _torchahead.start()
    assert not _torchahead.importing() and f.threads == []


def test_no_thread_to_be_had(finder, monkeypatch):
    f = finder()

    def start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", start)
    _torchahead.start()
    assert not _torchahead.importing() and f.threads == []


def test_the_cli_starts_it_for_a_run_it_will_make(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from audioanalizer import cli

    calls = []
    monkeypatch.setattr(_torchahead, "start", lambda: calls.append("start"))
    wav = tmp_path / "talk.wav"
    wav.write_bytes(b"not audio" * 8)
    for args in (["-c", str(tmp_path / "none.yaml")], ["-o", str(tmp_path)]):
        res = CliRunner().invoke(cli.app, ["analyze", str(wav), *args])
        assert res.exit_code != 0 and calls == []  # an error known before it: nothing started
    res = CliRunner().invoke(cli.app, ["analyze", str(wav)])
    assert res.exit_code != 0 and calls == ["start"]
