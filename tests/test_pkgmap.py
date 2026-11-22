"""importlib.metadata.packages_distributions kept on disk per environment (audioanalizer._pkgmap)."""

from __future__ import annotations

import importlib.metadata as md
import json

import pytest

from audioanalizer import _pkgmap


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """The standard library's function replaced by a counting stub, the cache in a temporary folder."""
    calls = []

    def original():
        calls.append(1)
        return {"yaml": ["PyYAML"], "_yaml": ["PyYAML"], "numpy": ["numpy"]}

    monkeypatch.setattr(md, "packages_distributions", original)
    monkeypatch.setenv("AUDIOANALIZER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("AUDIOANALIZER_PKGMAP_CACHE", raising=False)
    return calls, original, tmp_path / "cache"


def test_the_first_call_stores_what_the_standard_library_computes_and_later_runs_read_it(stub, monkeypatch):
    calls, original, folder = stub
    _pkgmap.install()
    got = md.packages_distributions()
    assert got == original() and len(calls) == 2  # one through the wrapper, one here
    files = list(folder.glob("pkgmap-*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text(encoding="utf-8"))["mapping"] == got
    # a new process: importlib.metadata as it was, then installed again; the file answers
    monkeypatch.setattr(md, "packages_distributions", original)
    calls.clear()
    _pkgmap.install()
    assert md.packages_distributions() == original() and len(calls) == 1  # only the reference call here
    _pkgmap.install()  # installing twice wraps once
    assert getattr(md.packages_distributions, "__wrapped__", None) is original


def test_each_call_returns_a_fresh_copy(stub):
    _pkgmap.install()
    first = md.packages_distributions()
    first["yaml"].append("changed")
    first["new"] = ["x"]
    assert md.packages_distributions() == {"yaml": ["PyYAML"], "_yaml": ["PyYAML"], "numpy": ["numpy"]}


def test_a_distribution_added_on_sys_path_changes_the_key(stub, monkeypatch, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    before = _pkgmap.environment_key()
    (site / "foo-1.0.dist-info").mkdir()
    (site / "foo-1.0.dist-info" / "RECORD").write_text("foo/__init__.py,,\n", encoding="utf-8")
    after = _pkgmap.environment_key()
    assert after != before
    (site / "foo-1.0.dist-info" / "RECORD").write_text("foo/__init__.py,,\nfoo/bar.py,,\n", encoding="utf-8")
    assert _pkgmap.environment_key() != after  # RECORD rewritten (an upgrade in place)
    (site / "unrelated.txt").write_text("x", encoding="utf-8")
    assert _pkgmap.environment_key() == _pkgmap.environment_key()


def test_a_damaged_or_foreign_cache_file_is_computed_again(stub):
    calls, original, folder = stub
    folder.mkdir(parents=True)
    key = _pkgmap.environment_key()
    path = folder / f"pkgmap-{key[:24]}.json"
    for bad in ("not json", json.dumps({"format": 1, "key": "other", "mapping": {}}),
                json.dumps({"format": 1, "key": key, "mapping": {"a": "not a list"}})):
        path.write_text(bad, encoding="utf-8")
        import importlib

        importlib.reload(_pkgmap)  # a fresh wrapper (its in-process memo empty)
        md.packages_distributions = original
        calls.clear()
        _pkgmap.install()
        assert md.packages_distributions() == original() and len(calls) == 2


def test_off_by_environment_variable(stub, monkeypatch):
    _calls, original, _folder = stub
    monkeypatch.setenv("AUDIOANALIZER_PKGMAP_CACHE", "0")
    _pkgmap.install()
    assert md.packages_distributions is original


def test_the_real_mapping_round_trips(monkeypatch, tmp_path):
    """On this environment's own distributions: the cached answer is the standard library's."""
    real = getattr(md.packages_distributions, "__wrapped__", md.packages_distributions)
    monkeypatch.setattr(md, "packages_distributions", real)
    monkeypatch.setenv("AUDIOANALIZER_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("AUDIOANALIZER_PKGMAP_CACHE", raising=False)
    want = real()
    _pkgmap.install()
    assert md.packages_distributions() == want
    monkeypatch.setattr(md, "packages_distributions", real)
    _pkgmap.install()
    assert md.packages_distributions() == want  # read from the file
