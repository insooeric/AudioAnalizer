"""audioanalizer._scidoc: scipy's array-API notes left out of the docstrings its import rewrites."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest

from audioanalizer import _scidoc


# a stand-in for scipy._lib._array_api: its decorator as scipy 1.18.1 writes it (USE), FunctionDoc from a stand-in
# docscrape that rewrites the docstring visibly (upper case, the notes after it)
def _array_api_source() -> str:
    head = textwrap.dedent('''\
        from fake_docscrape import FunctionDoc
        xp_capabilities_table = {}


        def _make_capabilities_note(name, capabilities, extra_note=None):
            return f"NOTE {name}"


        def xp_capabilities(*, np_only=False, out_of_scope=False, extra_note=None, tag="t"):
            capabilities = {"tag": tag, "np_only": np_only}
            sphinx_capabilities = {"numpy": "yes"}

            def decorator(f):
                xp_capabilities_table[f] = capabilities
    ''')
    tail = ("        try:\n"
            "            f.__doc__ = doc\n"
            "        except AttributeError:\n"
            "            pass\n"
            "        return f\n"
            "    return decorator\n")
    return head + _scidoc.USE + tail


FUNCS = textwrap.dedent('''\
    from scistand._array_api import xp_capabilities


    @xp_capabilities(tag="a")
    def first(x):
        """
        First line.

            Indented detail.
        """
        return x + 1


    @xp_capabilities(np_only=True, tag="b")
    def second(x):
        return 2 * x


    @xp_capabilities(tag="c")
    class Third:
        """Third's doc."""
''')

DOCSCRAPE = textwrap.dedent('''\
    import sys

    class FunctionDoc:
        def __init__(self, f):
            sys.fake_docscrape_made = getattr(sys, "fake_docscrape_made", 0) + 1
            self.doc = (f.__doc__ or "").strip().upper()
            self.sections = {"Notes": []}

        def __getitem__(self, key):
            return self.sections[key]

        def __str__(self):
            return "SIGNATURE\\n" + self.doc + "".join("\\n" + n for n in self.sections["Notes"])
''')


def _raw_first_doc() -> str:
    """`first`'s docstring as this Python compiles it (3.13 and later strip its indentation)."""
    ns: dict = {}
    exec(FUNCS.split('@xp_capabilities(tag="a")\n', 1)[1].split("\n\n\n", 1)[0], ns)  # noqa: S102
    return ns["first"].__doc__


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A package `scistand` (its _array_api and functions it decorates) and `fake_docscrape` on sys.path, with
    TARGET and SOURCES pointed at the stand-in."""
    src = _array_api_source()
    pkg = tmp_path / "scistand"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_array_api.py").write_text(src, encoding="utf-8", newline="\n")
    (pkg / "funcs.py").write_text(FUNCS, encoding="utf-8", newline="\n")
    (tmp_path / "fake_docscrape.py").write_text(DOCSCRAPE, encoding="utf-8", newline="\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_scidoc, "TARGET", "scistand._array_api")
    monkeypatch.setattr(_scidoc, "SOURCES", {"scistand._array_api": _sha(src)})
    names = ("scistand", "scistand._array_api", "scistand.funcs", "fake_docscrape")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(sys, "fake_docscrape_made", raising=False)
    meta = list(sys.meta_path)
    sys.meta_path[:] = [f for f in meta if not isinstance(f, _scidoc._Finder)]
    yield src
    sys.meta_path[:] = meta
    for name in names:
        sys.modules.pop(name, None)


def _finders():
    return [f for f in sys.meta_path if isinstance(f, _scidoc._Finder)]


def test_the_decorator_keeps_the_docstrings_as_written(stand_in):
    assert _scidoc.install()
    assert len(_finders()) == 1
    import scistand._array_api as aa
    from scistand import funcs

    assert _finders() == []  # removed at its lookup
    assert aa.FunctionDoc is _scidoc.PlainDoc
    assert not hasattr(sys, "fake_docscrape_made")  # the stand-in's FunctionDoc never made
    assert funcs.first.__doc__ == _raw_first_doc().lstrip(" \n")
    assert funcs.second.__doc__ == ""
    assert funcs.Third.__doc__ == "Third's doc."
    # the table is made as before
    assert {f.__name__: c["tag"] for f, c in aa.xp_capabilities_table.items()} == {
        "first": "a", "second": "b", "Third": "c"}
    assert funcs.first(1) == 2 and funcs.second(3) == 6


def test_another_source_is_left_as_it_is(stand_in, monkeypatch):
    monkeypatch.setattr(_scidoc, "SOURCES", {"scistand._array_api": "0" * 64})
    assert _scidoc.install()
    import scistand._array_api as aa
    from scistand import funcs

    assert aa.FunctionDoc is not _scidoc.PlainDoc
    assert sys.fake_docscrape_made == 3
    assert funcs.first.__doc__ == _raw_first_doc().strip().upper() + "\nNOTE first"


def test_patch_checks_the_use(stand_in, tmp_path, monkeypatch):
    # the same hash, but a source where FunctionDoc is used once more: refused
    src = stand_in + "\nOTHER = FunctionDoc\n"
    path = tmp_path / "other_api.py"
    path.write_text(src, encoding="utf-8", newline="\n")
    module = types.ModuleType("other_api")
    module.__file__ = str(path)
    module.FunctionDoc = type("FunctionDoc", (), {})
    monkeypatch.setattr(_scidoc, "SOURCES", {"other_api": _sha(src)})
    assert not _scidoc.patch(module)
    assert module.FunctionDoc is not _scidoc.PlainDoc
    no_file = types.ModuleType("other_api")
    no_file.FunctionDoc = type("FunctionDoc", (), {})
    assert not _scidoc.patch(no_file)


def test_install_refuses(stand_in, monkeypatch):
    monkeypatch.setenv(_scidoc.ENV, "0")
    assert not _scidoc.install()
    monkeypatch.delenv(_scidoc.ENV)
    monkeypatch.setitem(sys.modules, "scistand._array_api", types.ModuleType("scistand._array_api"))
    assert not _scidoc.install()
    monkeypatch.delitem(sys.modules, "scistand._array_api")
    assert _scidoc.install()
    assert not _scidoc.install()  # one finder at a time
    assert len(_finders()) == 1


def test_plain_doc():
    def f():
        """  Doc."""

    d = _scidoc.PlainDoc(f)
    d["Notes"].append("x")
    d["Other"] = ["y"]
    assert str(d).split("\n", 1)[1].lstrip(" \n") == "Doc."
    assert str(_scidoc.PlainDoc(types.SimpleNamespace(__doc__=5))) == "\n"  # not a string: no docstring
    assert str(_scidoc.PlainDoc(types.SimpleNamespace(__doc__=None))) == "\n"


_PROBE = textwrap.dedent("""
    import hashlib, inspect, json, re, sys, time
    import numpy as np
    t = time.perf_counter()
    import audioanalizer
    from audioanalizer import _scidoc
    import scipy.signal as sig
    import scipy._lib._array_api as aa
    seconds = time.perf_counter() - t
    table = {f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', repr(f))}": repr(c)
             for f, c in aa.xp_capabilities_table.items()}

    def sign(f):
        try:
            return re.sub(r" at 0x[0-9A-Fa-f]+", " at 0x", str(inspect.signature(f)))  # defaults' addresses
        except (TypeError, ValueError):
            return None

    rng = np.random.default_rng(0)
    x = rng.standard_normal(48000)
    sos = sig.butter(4, 0.2, output="sos")
    outs = [sig.resample_poly(x, 1, 3), sig.sosfilt(sos, x), sig.lfilter([1, -0.97], [1], x),
            sig.find_peaks(x, distance=5)[0], sig.firwin(161, 0.33, window=("kaiser", 5.0)),
            sig.welch(x, fs=16000, nperseg=512)[1], np.abs(sig.ShortTimeFFT(sig.get_window("hann", 400), 160, 16000).stft(x))]
    print(json.dumps({
        "patched": aa.FunctionDoc is _scidoc.PlainDoc, "seconds": seconds, "n": len(table),
        "table": hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest(),
        "signatures": hashlib.sha256(json.dumps(sorted((k, sign(f)) for k, f in zip(table, aa.xp_capabilities_table))).encode()).hexdigest(),
        "names": hashlib.sha256(json.dumps(sorted(dir(sig))).encode()).hexdigest(),
        "outputs": hashlib.sha256(b"".join(np.ascontiguousarray(o).tobytes() for o in outs)).hexdigest(),
        "notes": sum("Array API Standard Support" in (getattr(f, "__doc__", None) or "") for f in aa.xp_capabilities_table),
    }))
""")


def _probe(env_value: str) -> dict:
    env = dict(os.environ, **{_scidoc.ENV: env_value, "PYTHONWARNINGS": "ignore"})
    r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, env=env, timeout=300,
                       check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_real_scipy_the_same_but_its_docstrings():
    scipy = pytest.importorskip("scipy")
    if scipy.__version__ != "1.18.1":
        pytest.skip(f"the source was read for scipy 1.18.1, not {scipy.__version__}")
    on, off = _probe("1"), _probe("0")
    assert on["patched"] and not off["patched"]
    assert on["n"] == off["n"] > 600
    for key in ("table", "signatures", "names", "outputs"):
        assert on[key] == off[key], key
    assert on["notes"] == 0 and off["notes"] > 500
