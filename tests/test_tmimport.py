"""audioanalizer._tmimport: torchmetrics imported without its transformers-backed metrics."""

from __future__ import annotations

import sys
import textwrap

import pytest

from audioanalizer import _tmimport


@pytest.fixture
def fake_torchmetrics(tmp_path, monkeypatch):
    """A torchmetrics stand-in on sys.path: its __init__ imports a text metric module that reads
    the flags of torchmetrics.utilities.imports at import time, as torchmetrics' bert.py does, and
    a plot module that reads its matplotlib flag, as torchmetrics.utilities.plot does."""
    root = tmp_path / "torchmetrics"
    (root / "utilities").mkdir(parents=True)
    (root / "__init__.py").write_text("from torchmetrics import text_metric\n"
                                      "from torchmetrics.utilities import plot\n", encoding="utf-8")
    (root / "utilities" / "__init__.py").write_text("", encoding="utf-8")
    (root / "utilities" / "imports.py").write_text(textwrap.dedent("""
        _TRANSFORMERS_AVAILABLE = True
        _TRANSFORMERS_GREATER_EQUAL_4_4 = True
        _TRANSFORMERS_GREATER_EQUAL_4_10 = True
        _MATPLOTLIB_AVAILABLE = True
        OTHER = True
    """), encoding="utf-8")
    (root / "utilities" / "plot.py").write_text(textwrap.dedent("""
        from torchmetrics.utilities.imports import _MATPLOTLIB_AVAILABLE
        WOULD_IMPORT_MATPLOTLIB = bool(_MATPLOTLIB_AVAILABLE)
    """), encoding="utf-8")
    (root / "text_metric.py").write_text(textwrap.dedent("""
        from torchmetrics.utilities.imports import (
            _TRANSFORMERS_GREATER_EQUAL_4_4, _TRANSFORMERS_GREATER_EQUAL_4_10, OTHER)
        WOULD_IMPORT_TRANSFORMERS = bool(_TRANSFORMERS_GREATER_EQUAL_4_4)
        CLIP = bool(_TRANSFORMERS_GREATER_EQUAL_4_10)
        OTHER_FLAG = OTHER
    """), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in list(sys.modules):
        if name == "torchmetrics" or name.startswith("torchmetrics."):
            monkeypatch.delitem(sys.modules, name)
    meta = list(sys.meta_path)
    # a finder an earlier test's pyannote load put in place (its fake pyannote never imported
    # torchmetrics, so it is still waiting) is set aside for the test
    sys.meta_path[:] = [f for f in meta if not isinstance(f, _tmimport._Finder)]
    yield
    sys.meta_path[:] = meta
    for name in list(sys.modules):
        if name == "torchmetrics" or name.startswith("torchmetrics."):
            del sys.modules[name]


def _finders():
    return [f for f in sys.meta_path if isinstance(f, _tmimport._Finder)]


def test_the_flags_are_off_before_any_metric_reads_them(fake_torchmetrics):
    assert _tmimport.install()
    assert len(_finders()) == 1
    import torchmetrics

    assert torchmetrics.text_metric.WOULD_IMPORT_TRANSFORMERS is False
    assert torchmetrics.text_metric.CLIP is False
    assert torchmetrics.text_metric.OTHER_FLAG is True  # nothing else touched
    imports = sys.modules["torchmetrics.utilities.imports"]
    assert [getattr(imports, f) for f in _tmimport.FLAGS] == [False, False, False, False]
    assert torchmetrics.utilities.plot.WOULD_IMPORT_MATPLOTLIB is False
    assert not _finders()  # gone at its first use


def test_off_torchmetrics_is_as_it_is(fake_torchmetrics, monkeypatch):
    monkeypatch.setenv(_tmimport.ENV, "0")
    assert not _tmimport.install()
    import torchmetrics

    assert torchmetrics.text_metric.WOULD_IMPORT_TRANSFORMERS is True
    assert torchmetrics.utilities.plot.WOULD_IMPORT_MATPLOTLIB is True


def test_nothing_once_torchmetrics_is_imported(fake_torchmetrics):
    import torchmetrics  # noqa: F401

    assert not _tmimport.install()
    assert not _finders()


def test_one_finder_however_often_installed(fake_torchmetrics):
    assert _tmimport.install()
    assert not _tmimport.install()
    assert len(_finders()) == 1


def test_other_imports_pass_through(fake_torchmetrics):
    _tmimport.install()
    import json  # noqa: F401 - found by the usual finders
    import textwrap as tw

    assert tw.dedent("  x") == "x"
    assert len(_finders()) == 1  # still waiting for torchmetrics


def test_patch_without_the_flags():
    class M:
        pass

    assert not _tmimport.patch(M())
