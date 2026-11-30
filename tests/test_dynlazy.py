"""audioanalizer._dynlazy: lightning imported without torch._dynamo."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest

from audioanalizer import _dynlazy

FAKE_IMPORT = "from fake_dynamo_mod import OptimizedModule\n"  # stands in for _dynlazy._IMPORT in the stand-ins

WRAPPERS = textwrap.dedent('''
    """A stand-in for lightning.fabric.wrappers: OptimizedModule in isinstance, a tuple and annotations."""
    from typing import Any, Union
    import fake_dynamo_mod
    from fake_dynamo_mod import OptimizedModule


    def is_wrapped(obj) -> bool:
        types = [int]
        types.append(OptimizedModule)
        return isinstance(obj, tuple(types))


    def unwrap(obj: Union[Any, OptimizedModule]):
        if isinstance(obj, OptimizedModule):
            return obj.orig
        return obj


    def where() -> int:
        import inspect
        return inspect.currentframe().f_lineno
''')

RESULT = textwrap.dedent('''
    """A stand-in for lightning's logger_connector.result: two methods under the decorator line."""
    import fake_dynamo_mod


    class Collection:
        @fake_dynamo_mod.disable
        def log(self, x):
            return ("log", x)

        @fake_dynamo_mod.disable
        def update_metrics(self, x):
            return ("update", x)
''')
FAKE_DISABLE = "    @fake_dynamo_mod.disable\n"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """A package `dynstand` with the two stand-ins, a `fake_dynamo_mod` that records being imported and whose
    `disable` marks what it wraps, and SOURCES / _NEW pointed at them."""
    pkg = tmp_path / "dynstand"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "wrappers.py").write_text(WRAPPERS, encoding="utf-8", newline="\n")
    (pkg / "result.py").write_text(RESULT, encoding="utf-8", newline="\n")
    (tmp_path / "fake_dynamo_mod.py").write_text(textwrap.dedent("""
        import sys
        sys.fake_dynamo_imported = getattr(sys, "fake_dynamo_imported", 0) + 1

        class OptimizedModule:
            pass

        def disable(fn):
            def wrapped(*a, **k):
                return ("disabled",) + fn(*a, **k)
            wrapped.disabled = True
            return wrapped
    """), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_dynlazy, "SOURCES", {
        "dynstand.wrappers": (_sha(WRAPPERS), {FAKE_IMPORT: 1}),
        "dynstand.result": (_sha(RESULT), {FAKE_DISABLE: 2}),
    })
    monkeypatch.setattr(_dynlazy, "_NEW", {
        FAKE_IMPORT: _dynlazy._NEW[_dynlazy._IMPORT],
        FAKE_DISABLE: _dynlazy._NEW[_dynlazy._DISABLE],
    })
    for name in ("dynstand", "dynstand.wrappers", "dynstand.result", "fake_dynamo_mod"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    meta = list(sys.meta_path)
    sys.meta_path[:] = [f for f in meta if not isinstance(f, _dynlazy._Finder)]
    monkeypatch.delattr(sys, "fake_dynamo_imported", raising=False)
    yield pkg
    sys.meta_path[:] = meta
    for name in ("dynstand", "dynstand.wrappers", "dynstand.result", "fake_dynamo_mod"):
        sys.modules.pop(name, None)


def _finders():
    return [f for f in sys.meta_path if isinstance(f, _dynlazy._Finder)]


def _install(monkeypatch):
    # install() refuses when torch._dynamo is imported already (another test may have imported it)
    monkeypatch.delitem(sys.modules, "torch._dynamo", raising=False)
    assert _dynlazy.install()


def test_the_stand_ins_get_the_replacements(stand_ins, monkeypatch):
    _install(monkeypatch)
    assert len(_finders()) == 1
    import dynstand.wrappers as w

    assert w.OptimizedModule is _dynlazy.OptimizedModule
    # one line for one: the line numbers stay those of the file
    assert w.where() == WRAPPERS.splitlines().index("    return inspect.currentframe().f_lineno") + 1
    assert w.__file__ == str(stand_ins / "wrappers.py")
    # the module still imports fake_dynamo_mod itself (its other import line runs as written)
    assert sys.fake_dynamo_imported == 1
    import dynstand.result as r

    assert _finders() == []  # both seen: the finder is gone
    assert not hasattr(r.Collection.log, "disabled")  # not wrapped yet: done at the first call
    assert r.Collection.log.__name__ == "log" and r.Collection.update_metrics.__qualname__.endswith(
        "Collection.update_metrics")


def test_isinstance_follows_the_real_class_once_it_exists(stand_ins, monkeypatch):
    _install(monkeypatch)
    import dynstand.wrappers as w

    class Real:
        pass

    class Sub(Real):
        pass

    monkeypatch.delitem(sys.modules, _dynlazy._REAL, raising=False)
    assert not isinstance(Sub(), w.OptimizedModule) and not w.is_wrapped(Sub())
    assert w.is_wrapped(3) and w.unwrap(4) == 4
    assert not issubclass(Sub, w.OptimizedModule)
    monkeypatch.setitem(sys.modules, _dynlazy._REAL, types.SimpleNamespace(OptimizedModule=Real))
    obj = Sub()
    obj.orig = "inner"
    assert isinstance(obj, w.OptimizedModule) and w.is_wrapped(obj) and w.unwrap(obj) == "inner"
    assert issubclass(Sub, w.OptimizedModule) and not issubclass(int, w.OptimizedModule)
    assert not isinstance(object(), w.OptimizedModule)
    # a module there without the class yet (torch._dynamo.eval_frame half imported): False
    monkeypatch.setitem(sys.modules, _dynlazy._REAL, types.SimpleNamespace())
    assert not isinstance(obj, w.OptimizedModule)


def test_disable_is_applied_at_the_first_call(monkeypatch):
    torch = pytest.importorskip("torch")
    made = []

    def fake_disable(fn, recursive=True):
        made.append(fn if recursive else (fn, "itself"))

        def run(*a, **k):
            return ("disabled", fn(*a, **k))

        return run

    monkeypatch.setattr(torch.compiler, "disable", fake_disable)

    def f(x, y=1):
        """doc"""
        return x + y

    g = _dynlazy.disable(f)
    assert made == [] and g.__name__ == "f" and g.__doc__ == "doc" and g.__wrapped__ is f
    assert g(1, y=2) == ("disabled", 3)
    assert g(5) == ("disabled", 6)
    assert made == [f]  # made once
    h = _dynlazy.disable(recursive=False)(f)
    assert made == [f] and h(1) == ("disabled", 2) and made == [f, (f, "itself")]


def test_another_source_runs_as_it_is(stand_ins, monkeypatch):
    monkeypatch.setattr(_dynlazy, "SOURCES", {
        "dynstand.wrappers": ("0" * 64, {FAKE_IMPORT: 1}),
        "dynstand.result": (_sha(RESULT), {FAKE_DISABLE: 3}),  # the line is there twice, not three times
    })
    _install(monkeypatch)
    import dynstand.result as r
    import dynstand.wrappers as w

    assert w.OptimizedModule is sys.modules["fake_dynamo_mod"].OptimizedModule
    assert r.Collection().log(1) == ("disabled", "log", 1)  # the module's own decorator


def test_code_checks_the_lines(monkeypatch):
    src = "a = 1\n" + FAKE_IMPORT + "b = 2\n"
    monkeypatch.setattr(_dynlazy, "SOURCES", {"m": (_sha(src), {FAKE_IMPORT: 1})})
    monkeypatch.setattr(_dynlazy, "_NEW", {FAKE_IMPORT: "OptimizedModule = 'ours'\n"})
    ns: dict = {}
    exec(_dynlazy.code("m", src, "m.py"), ns)  # noqa: S102
    assert ns["OptimizedModule"] == "ours" and ns["b"] == 2
    assert _dynlazy.code("other", src, "m.py") is None
    assert _dynlazy.code("m", None, "m.py") is None
    assert _dynlazy.code("m", src + "\n", "m.py") is None  # another source
    inline = "x = 1; " + FAKE_IMPORT  # the line not at a line's start
    monkeypatch.setattr(_dynlazy, "SOURCES", {"m": (_sha(inline), {FAKE_IMPORT: 1})})
    assert _dynlazy.code("m", inline, "m.py") is None


def test_install_refuses(monkeypatch, stand_ins):
    monkeypatch.setenv(_dynlazy.ENV, "0")
    assert not _dynlazy.install()
    monkeypatch.delenv(_dynlazy.ENV)
    monkeypatch.setitem(sys.modules, "torch._dynamo", types.ModuleType("torch._dynamo"))
    assert not _dynlazy.install()
    monkeypatch.delitem(sys.modules, "torch._dynamo")
    monkeypatch.setitem(sys.modules, "dynstand.wrappers", types.ModuleType("dynstand.wrappers"))
    assert not _dynlazy.install()
    monkeypatch.delitem(sys.modules, "dynstand.wrappers")
    assert _dynlazy.install()
    assert not _dynlazy.install()  # one finder at a time
    assert len(_finders()) == 1


_PROBE = textwrap.dedent("""
    import json, sys
    from audioanalizer import _dynlazy
    installed = _dynlazy.install()
    import torch
    import lightning.pytorch
    import lightning.fabric.wrappers as W
    import lightning.pytorch.utilities.compile as C
    from lightning.pytorch.trainer.connectors.logger_connector import result as R
    out = {"installed": installed, "dynamo_after_import": "torch._dynamo" in sys.modules,
           "ours": [W.OptimizedModule is _dynlazy.OptimizedModule, C.OptimizedModule is _dynlazy.OptimizedModule],
           "log_marked_before": hasattr(R._ResultCollection.log, "_torchdynamo_disable")}

    def safe(fn):
        try:
            return fn()
        except Exception as e:
            return "raised " + type(e).__name__

    class LM(lightning.pytorch.LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    lm = LM()
    out["plain"] = [safe(lambda: W.is_wrapped(lm)), safe(lambda: W._unwrap_compiled(lm)[0] is lm),
                    safe(lambda: C._maybe_unwrap_optimized(lm) is lm), safe(lambda: C.from_compiled(lm))]
    comp = torch.compile(lm)
    out["compiled"] = [isinstance(comp, W.OptimizedModule), isinstance(comp, C.OptimizedModule),
                       safe(lambda: W.is_wrapped(comp)), safe(lambda: W._unwrap_compiled(comp)[0] is lm),
                       safe(lambda: type(C._maybe_unwrap_optimized(torch.compile(LM()))).__name__)]
    print(json.dumps(out))
""")


def _probe(env_value: str) -> dict:
    env = dict(os.environ, **{_dynlazy.ENV: env_value, "PYTHONWARNINGS": "ignore"})
    r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, env=env, timeout=600,
                       check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_real_lightning_answers_the_same():
    lightning = pytest.importorskip("lightning")
    if lightning.__version__ != "2.6.6":
        pytest.skip(f"the sources were read for lightning 2.6.6, not {lightning.__version__}")
    on, off = _probe("1"), _probe("0")
    assert on["installed"] and on["ours"] == [True, True]
    assert on["dynamo_after_import"] is False and off["dynamo_after_import"] is True
    assert on["log_marked_before"] is False and off["log_marked_before"] is True
    assert on["plain"] == off["plain"] and on["compiled"] == off["compiled"]
    assert on["compiled"][:2] == [True, True] and on["plain"][:3] == [False, True, True]
