"""audioanalizer._pyatele: pyannote.audio's telemetry imported without OpenTelemetry while its metrics are off."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import types

import pytest

from audioanalizer import _pyatele

# a stand-in for pyannote.audio.telemetry.metrics: its seven lines as they are there, the module's other shapes
# around them (a config value read before the exporter, functions that use the tracer only when the metrics are on,
# the log level set for OpenTelemetry's loggers at the end)
_STAND_IN_LINES = (
    "from __future__ import annotations\n",
    "\n",
    "import logging\n",
    "import os\n",
    "\n",
    "from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter\n",
    "from opentelemetry.sdk.trace import TracerProvider\n",
    "from opentelemetry.sdk.trace.export import BatchSpanProcessor\n",
    "\n",
    "OTLP_ENDPOINT = 'https://example.invalid/v1/traces'\n",
    "OTLP_HEADERS = {'h': 'v'}\n",
    "DEFAULT_LOG_LEVEL = 'CRITICAL'\n",
    "\n",
    "exporter = OTLPSpanExporter(endpoint=OTLP_ENDPOINT, headers=OTLP_HEADERS, timeout=5)\n",
    "provider = TracerProvider(shutdown_on_exit=False)\n",
    ("provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=500,"
     " export_timeout_millis=5000))\n"),
    "tracer = provider.get_tracer(__name__)\n",
    "\n",
    "\n",
    "def is_metrics_enabled():\n",
    "    return os.environ['PYANNOTE_METRICS_ENABLED'].lower() in ['true', '1']\n",
    "\n",
    "\n",
    "def track_model_init(model):\n",
    "    if is_metrics_enabled():\n",
    "        with tracer.start_as_current_span('oss-model-init') as span:\n",
    "            span.set_attributes({'origin': getattr(model, '_otel_origin', 'unknown')})\n",
    "\n",
    "\n",
    "def set_opentelemetry_log_level(level):\n",
    "    for name in logging.root.manager.loggerDict:\n",
    "        if name.startswith('opentelemetry'):\n",
    "            logging.getLogger(name).setLevel(getattr(logging, level))\n",
    "\n",
    "\n",
    "set_opentelemetry_log_level(DEFAULT_LOG_LEVEL)\n",
)
STAND_IN = "".join(_STAND_IN_LINES)
NAME = "telestand.metrics"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def otel(monkeypatch):
    """Fake OpenTelemetry modules in sys.modules whose classes record what is made with which arguments, in order
    (`calls`); the provider's construction makes a logger the way OpenTelemetry's import makes its own."""
    calls: list = []

    class OTLPSpanExporter:
        def __init__(self, **kw):
            calls.append(("exporter", kw))

    class Span:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def set_attributes(self, attrs):
            calls.append(("attributes", self.name, attrs))

    class Tracer:
        def __init__(self, name):
            self.name = name

        def start_as_current_span(self, name):
            calls.append(("span", self.name, name))
            return Span(name)

    class TracerProvider:
        def __init__(self, **kw):
            calls.append(("provider", kw))
            logging.getLogger("opentelemetry.fake_sdk")

        def add_span_processor(self, proc):
            calls.append(("add", type(proc).__name__, type(proc.exporter).__name__, proc.kw))

        def get_tracer(self, name):
            calls.append(("tracer", name))
            return Tracer(name)

    class BatchSpanProcessor:
        def __init__(self, exporter, **kw):
            calls.append(("processor", kw))
            self.exporter, self.kw = exporter, kw

    mods = {
        "opentelemetry": {}, "opentelemetry.exporter": {}, "opentelemetry.exporter.otlp": {},
        "opentelemetry.exporter.otlp.proto": {}, "opentelemetry.exporter.otlp.proto.http": {},
        "opentelemetry.exporter.otlp.proto.http.trace_exporter": {"OTLPSpanExporter": OTLPSpanExporter},
        "opentelemetry.sdk": {}, "opentelemetry.sdk.trace": {"TracerProvider": TracerProvider},
        "opentelemetry.sdk.trace.export": {"BatchSpanProcessor": BatchSpanProcessor},
    }
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__path__ = []  # a package, so its submodules import
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
    for name in [n for n in logging.root.manager.loggerDict if n.startswith("opentelemetry.fake")]:
        del logging.root.manager.loggerDict[name]
    yield calls
    for name in [n for n in logging.root.manager.loggerDict if n.startswith("opentelemetry.fake")]:
        del logging.root.manager.loggerDict[name]


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Package `telestand` with the stand-in as its `metrics` on sys.path, TARGET and SHA256 pointed at it, the
    metrics off, and any finder an earlier test (a pyannote load) left in place set aside."""
    pkg = tmp_path / "telestand"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "metrics.py").write_bytes(STAND_IN.encode("utf-8"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_pyatele, "TARGET", NAME)
    monkeypatch.setattr(_pyatele, "SHA256", _sha(STAND_IN))
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "0")
    monkeypatch.delenv(_pyatele.ENV, raising=False)
    for name in ("telestand", NAME):
        monkeypatch.delitem(sys.modules, name, raising=False)
    meta = list(sys.meta_path)
    sys.meta_path[:] = [f for f in meta if not isinstance(f, _pyatele._Finder)]
    yield pkg
    sys.meta_path[:] = meta
    for name in ("telestand", NAME):
        sys.modules.pop(name, None)


def _finders():
    return [f for f in sys.meta_path if isinstance(f, _pyatele._Finder)]


def _import_fresh():
    import importlib

    sys.modules.pop(NAME, None)
    return importlib.import_module(NAME)


def test_metrics_off_nothing_of_opentelemetry_is_made(stand_in, otel):
    assert _pyatele.install()
    m = _import_fresh()
    assert otel == []  # no exporter, provider, processor or tracer made at the import
    assert m.exporter is None and m.provider is None
    assert isinstance(m.tracer, _pyatele.LazyTracer)
    assert not hasattr(m, "OTLPSpanExporter")
    assert m.track_model_init(object()) is None
    assert otel == []  # metrics off: the tracer is never used
    assert not _finders()  # gone at its first lookup


def test_the_lines_keep_their_numbers(stand_in, otel):
    _pyatele.install()
    m = _import_fresh()
    plain = {}
    exec(compile(STAND_IN, str(stand_in / "metrics.py"), "exec"), plain)  # noqa: S102 - the stand-in as it is
    for name in ("is_metrics_enabled", "track_model_init", "set_opentelemetry_log_level"):
        assert getattr(m, name).__code__.co_firstlineno == plain[name].__code__.co_firstlineno


def test_the_first_span_makes_what_the_lines_made(stand_in, otel, monkeypatch):
    # the module as it is, metrics on: what its import makes, then a span
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    plain = _import_fresh()
    plain.track_model_init(types.SimpleNamespace(_otel_origin="hf"))
    expected = list(otel)
    otel.clear()
    # through the finder, metrics off at the import, then turned on: the same, made at the first span
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "0")
    del sys.modules[NAME]
    assert _pyatele.install()
    m = _import_fresh()
    assert otel == []
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    m.track_model_init(types.SimpleNamespace(_otel_origin="hf"))
    assert otel == expected
    assert [c[0] for c in otel] == ["exporter", "provider", "processor", "add", "tracer", "span", "attributes"]
    assert otel[0] == ("exporter", {"endpoint": m.OTLP_ENDPOINT, "headers": m.OTLP_HEADERS, "timeout": 5})
    assert otel[4] == ("tracer", NAME)
    # the module holds what its import held
    for name in ("exporter", "provider", "OTLPSpanExporter", "TracerProvider", "BatchSpanProcessor"):
        assert type(getattr(m, name)) is type(getattr(plain, name)) or getattr(m, name) is getattr(plain, name)
    m.track_model_init(None)  # made once
    assert [c[0] for c in otel].count("provider") == 1


def test_opentelemetry_loggers_made_then_get_the_default_level(stand_in, otel, monkeypatch):
    _pyatele.install()
    m = _import_fresh()
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    m.track_model_init(None)
    assert logging.getLogger("opentelemetry.fake_sdk").level == logging.CRITICAL


def test_metrics_on_when_it_runs_the_module_runs_as_it_is(stand_in, otel, monkeypatch):
    assert _pyatele.install()
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "true")
    m = _import_fresh()
    assert [c[0] for c in otel][:5] == ["exporter", "provider", "processor", "add", "tracer"]
    assert not isinstance(m.tracer, _pyatele.LazyTracer)


def test_another_source_runs_as_it_is(stand_in, otel, monkeypatch):
    monkeypatch.setattr(_pyatele, "SHA256", "0" * 64)
    assert _pyatele.install()
    m = _import_fresh()
    assert [c[0] for c in otel][:5] == ["exporter", "provider", "processor", "add", "tracer"]
    assert not isinstance(m.tracer, _pyatele.LazyTracer)


def test_code_checks_the_lines(monkeypatch):
    monkeypatch.setattr(_pyatele, "SHA256", _sha(STAND_IN))
    assert _pyatele.code(STAND_IN, "x.py") is not None
    assert _pyatele.code(None, "x.py") is None
    assert _pyatele.code(STAND_IN + "# more\n", "x.py") is None  # another source
    for changed in (STAND_IN.replace("tracer = provider.get_tracer(__name__)\n", "tracer = None\n"),
                    STAND_IN + "tracer = provider.get_tracer(__name__)\n"):
        assert _pyatele.code(changed, "x.py") is None  # another source
        monkeypatch.setattr(_pyatele, "SHA256", _sha(changed))
        assert _pyatele.code(changed, "x.py") is None  # the hash fits, the lines do not
        monkeypatch.setattr(_pyatele, "SHA256", _sha(STAND_IN))
    indented = STAND_IN.replace("tracer = provider", "  tracer = provider")
    monkeypatch.setattr(_pyatele, "SHA256", _sha(indented))
    assert _pyatele.code(indented, "x.py") is None  # not at a line's start


def test_install_refuses(stand_in, monkeypatch):
    monkeypatch.setenv(_pyatele.ENV, "0")
    assert not _pyatele.install()
    monkeypatch.delenv(_pyatele.ENV)
    for on in ("1", "true", "True"):
        monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", on)
        assert not _pyatele.install()
    monkeypatch.delenv("PYANNOTE_METRICS_ENABLED")
    assert not _pyatele.install()  # unset is on (the module's config default)
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "0")
    monkeypatch.setitem(sys.modules, NAME, types.ModuleType(NAME))
    assert not _pyatele.install()
    monkeypatch.delitem(sys.modules, NAME)
    assert _pyatele.install()
    assert not _pyatele.install()  # one finder at a time
    assert len(_finders()) == 1


_PROBE = r"""
import json, os, sys
on = sys.argv[1] == "on"
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
if not on:
    os.environ["AUDIOANALIZER_PYATELE"] = "0"
from audioanalizer import _pyatele
installed = _pyatele.install()
import pyannote.audio.telemetry.metrics as m
out = {
    "installed": installed,
    "otel": sorted(n for n in sys.modules if n == "opentelemetry" or n.startswith("opentelemetry.")),
    "lazy": isinstance(m.tracer, _pyatele.LazyTracer),
    "exporter_none": m.exporter is None,
    "track": [m.track_model_init(None), m.track_pipeline_init(None)],
    "lines": {k: getattr(m, k).__code__.co_firstlineno for k in dir(m)
              if callable(getattr(m, k, None)) and getattr(getattr(m, k), "__module__", None) == m.__name__
              and hasattr(getattr(m, k), "__code__")},
    "names": sorted(k for k in dir(m) if not k.startswith("_") and k not in (
        "exporter", "provider", "tracer", "OTLPSpanExporter", "TracerProvider", "BatchSpanProcessor")),
    "env": os.environ["PYANNOTE_METRICS_ENABLED"],
    "threads": sorted(t.name for t in __import__("threading").enumerate() if "Otel" in t.name or "Span" in t.name),
}
print(json.dumps(out))
"""


def test_real_pyannote_telemetry_on_and_off():
    """pyannote.audio's own telemetry module in two fresh processes, the hook on and off (MSI: pyannote.audio
    4.0.7 is not on the laptop)."""
    pytest.importorskip("pyannote.audio")
    pytest.importorskip("opentelemetry.sdk.trace")
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    env.pop(_pyatele.ENV, None)
    res = {}
    for mode in ("on", "off"):
        p = subprocess.run([sys.executable, "-c", _PROBE, mode], capture_output=True, text=True, env=env,
                           timeout=600, check=False)
        assert p.returncode == 0, p.stderr[-2000:]
        res[mode] = json.loads(p.stdout.strip().splitlines()[-1])
    on, off = res["on"], res["off"]
    if not on["installed"]:
        pytest.skip("another pyannote.audio telemetry source: the hook stands aside")
    assert on["otel"] == [] and on["lazy"] and on["exporter_none"] and on["threads"] == []
    assert off["otel"] and not off["lazy"] and not off["exporter_none"] and not off["installed"]
    assert on["track"] == off["track"] == [None, None]
    assert on["lines"] == off["lines"]
    assert on["names"] == off["names"]
    assert on["env"] == off["env"] == "0"
