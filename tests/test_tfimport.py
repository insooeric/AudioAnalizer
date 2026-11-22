"""transformers' lazy-import structure of its models folder kept on disk (audioanalizer._tfimport).

A small package shaped like transformers stands in for it: its import_utils computes a structure
from the files under models/ and counts its calls; the package's __init__ and models/__init__ call
it the way transformers' do (the folder as a Path with prefix "models", models/__init__.py as a str).
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from audioanalizer import _tfimport

_IMPORT_UTILS = '''
import functools, os
CALLS = []

@functools.lru_cache
def define_import_structure(module_path, prefix=None):
    """the stand-in's own docstring"""
    CALLS.append((str(module_path), prefix))
    folder = str(module_path)
    if os.path.isfile(folder):
        folder = os.path.dirname(folder)
    out = {}
    for sub in sorted(os.listdir(folder)):
        path = os.path.join(folder, sub)
        if not os.path.isdir(path) or sub == "__pycache__":
            continue
        for leaf in sorted(os.listdir(path)):
            if not leaf.endswith(".py") or leaf == "__init__.py":
                continue
            with open(os.path.join(path, leaf), encoding="utf-8") as f:
                names = f.read().split()
            backends = frozenset({"torch"}) if leaf.startswith("modeling_") else frozenset()
            out.setdefault(backends, {})[f"{sub}.{leaf[:-3]}"] = set(names)
    if prefix is not None:
        out = {k: {f"{prefix}.{kk}": vv for kk, vv in v.items()} for k, v in out.items()}
    return out
'''


@pytest.fixture
def fake(monkeypatch, tmp_path, request):
    """A package `name` like transformers under tmp_path/site, the cache in tmp_path/cache, and an
    `load()` that imports it afresh (as a new process would) through the finder."""
    name = f"aa_fake_tf_{request.node.name[-30:].replace('[', '_').replace(']', '_')}"
    root = tmp_path / "site" / name
    (root / "utils").mkdir(parents=True)
    (root / "models" / "alpha").mkdir(parents=True)
    (root / "models" / "beta").mkdir()
    (root / "__init__.py").write_text(textwrap.dedent("""
        __version__ = "1.0"
        from pathlib import Path
        from .utils.import_utils import define_import_structure
        STRUCT = define_import_structure(Path(__file__).parent / "models", prefix="models")
        from . import models
    """), encoding="utf-8")
    (root / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (root / "utils" / "import_utils.py").write_text(_IMPORT_UTILS, encoding="utf-8")
    (root / "models" / "__init__.py").write_text(textwrap.dedent("""
        from ..utils.import_utils import define_import_structure
        STRUCT = define_import_structure(__file__)
    """), encoding="utf-8")
    (root / "models" / "alpha" / "__init__.py").write_text("", encoding="utf-8")
    (root / "models" / "alpha" / "modeling_alpha.py").write_text("AlphaModel AlphaPre", encoding="utf-8")
    (root / "models" / "beta" / "configuration_beta.py").write_text("BetaConfig", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setenv("AUDIOANALIZER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("AUDIOANALIZER_TFIMPORT_CACHE", raising=False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    target = f"{name}.utils.import_utils"

    def forget():
        for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[mod]

    def load():
        forget()
        importlib.invalidate_caches()
        sys.meta_path.insert(0, _tfimport._Finder(target))
        pkg = importlib.import_module(name)
        return pkg, sys.modules[target]

    yield load, root, tmp_path / "cache"
    forget()


def test_the_first_import_stores_both_structures_and_the_next_reads_them(fake):
    load, _root, cache = fake
    pkg, iu = load()
    assert [p for _path, p in iu.CALLS] == ["models", None]  # both computed by the package
    assert len(list(cache.glob("tfimport-*.json"))) == 2
    want_pkg, want_models = pkg.STRUCT, pkg.models.STRUCT
    assert want_pkg == {frozenset({"torch"}): {"models.alpha.modeling_alpha": {"AlphaModel", "AlphaPre"}},
                        frozenset(): {"models.beta.configuration_beta": {"BetaConfig"}}}
    assert getattr(iu.define_import_structure, "_audioanalizer_tfimport", False)
    assert not any(getattr(f, "target", None) == iu.__name__ for f in sys.meta_path)  # removed itself

    pkg2, iu2 = load()  # a new process
    assert iu2 is not iu and iu2.CALLS == []  # read from the files
    assert pkg2.STRUCT == want_pkg and pkg2.models.STRUCT == want_models
    assert list(pkg2.STRUCT) == list(want_pkg)  # the order of the backends kept
    assert iu2.define_import_structure.__doc__ == "the stand-in's own docstring"


def test_the_same_call_twice_returns_the_same_object_as_the_lru_cache_does(fake):
    load, root, _cache = fake
    pkg, iu = load()
    again = iu.define_import_structure(root / "models", prefix="models")
    assert again is pkg.STRUCT


def test_a_changed_or_added_file_is_computed_again(fake):
    load, root, _cache = fake
    load()
    (root / "models" / "alpha" / "modeling_alpha.py").write_text("AlphaModel AlphaPre AlphaNew",
                                                                 encoding="utf-8")
    pkg, iu = load()
    assert len(iu.CALLS) == 2
    assert pkg.STRUCT[frozenset({"torch"})]["models.alpha.modeling_alpha"] == {
        "AlphaModel", "AlphaPre", "AlphaNew"}
    (root / "models" / "gamma").mkdir()
    (root / "models" / "gamma" / "modeling_gamma.py").write_text("GammaModel", encoding="utf-8")
    pkg, iu = load()
    assert len(iu.CALLS) == 2 and "models.gamma.modeling_gamma" in pkg.STRUCT[frozenset({"torch"})]
    pkg, iu = load()
    assert iu.CALLS == []  # and then read again


def test_other_folders_go_to_the_package_s_own_function(fake):
    load, root, cache = fake
    _pkg, iu = load()
    before = len(list(cache.glob("tfimport-*.json")))
    got = iu.define_import_structure(str(root / "models" / "alpha" / "__init__.py"))
    assert got == {} and iu.CALLS[-1][0].endswith("__init__.py")
    assert len(list(cache.glob("tfimport-*.json"))) == before


def test_a_damaged_or_foreign_cache_file_is_computed_again(fake):
    load, _root, cache = fake
    pkg, iu = load()
    want = pkg.STRUCT
    for bad in ("not json", json.dumps({"format": 1, "key": "other", "structure": []}),
                None):  # None: the right key, a structure of another shape
        for f in cache.glob("tfimport-*.json"):
            if bad is None:
                data = json.loads(f.read_text(encoding="utf-8"))
                data["structure"] = [[["torch"], [["a.b", "not a list"]]]]
                f.write_text(json.dumps(data), encoding="utf-8")
            else:
                f.write_text(bad, encoding="utf-8")
        pkg, iu = load()
        assert len(iu.CALLS) == 2 and pkg.STRUCT == want


def test_off_by_environment_variable(fake, monkeypatch):
    monkeypatch.setenv("AUDIOANALIZER_TFIMPORT_CACHE", "0")
    monkeypatch.setattr(_tfimport, "_TARGET", "aa_fake_tf_never.utils.import_utils")
    _tfimport.install()
    assert not any(getattr(f, "target", None) == _tfimport._TARGET for f in sys.meta_path)


def test_install_puts_one_finder_in_front(fake, monkeypatch):
    monkeypatch.setattr(_tfimport, "_TARGET", "aa_fake_tf_never.utils.import_utils")
    _tfimport.install()
    _tfimport.install()
    finders = [f for f in sys.meta_path if getattr(f, "target", None) == _tfimport._TARGET]
    assert len(finders) == 1 and sys.meta_path[0] is finders[0]


_REAL = r'''
import json, sys
import audioanalizer, transformers
from pathlib import Path
from transformers.utils import import_utils as iu
f = iu.define_import_structure
models = Path(transformers.__file__).parent / "models"
def dump(s):
    return [[sorted(b), [[m, sorted(o)] for m, o in v.items()]] for b, v in s.items()]
print(json.dumps({"wrapped": bool(getattr(f, "_audioanalizer_tfimport", False)),
                  "a": dump(f(models, prefix="models")), "b": dump(f(str(models / "__init__.py")))}))
'''


def test_the_real_transformers_structure_round_trips(tmp_path):
    """On this environment's transformers, in fresh processes: the structures the lazy modules get with the
    cache (computed and stored, then read from the files) are the ones transformers computes without it, orders
    kept. (Not against a second computation in one process: transformers' own differs there, 67 modules of 2026-11-17's
    5.22.2, from state its first computation leaves.)"""
    pytest.importorskip("transformers")
    import os

    def run(cache: str | None) -> dict:
        env = {**os.environ, "AUDIOANALIZER_CACHE_DIR": str(tmp_path)}
        env.pop("AUDIOANALIZER_TFIMPORT_CACHE", None)
        if cache is not None:
            env["AUDIOANALIZER_TFIMPORT_CACHE"] = cache
        out = subprocess.run([sys.executable, "-c", _REAL], check=False, env=env, capture_output=True,
                             text=True, encoding="utf-8", timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        return json.loads(out.stdout.strip().splitlines()[-1])

    off = run("0")
    assert not off["wrapped"]
    stored, read = run(None), run(None)
    assert stored["wrapped"] and read["wrapped"]
    assert len(list(Path(tmp_path).glob("tfimport-*.json"))) == 2
    for got in (stored, read):
        assert got["a"] == off["a"] and got["b"] == off["b"]
