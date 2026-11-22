"""pyannote.audio's telemetry imported without OpenTelemetry while its metrics are off (2026-11-19).

pyannote.audio.telemetry.metrics, which pyannote.audio's own import runs first (core.model imports
track_model_init from it), builds an OTLP span exporter, a TracerProvider and a BatchSpanProcessor at its import,
importing OpenTelemetry's SDK, its HTTP exporter and requests for them: 0.41 s of the pyannote.audio import on the
MSI (pyimp, -X importtime), on the front's critical path (the main thread waits for pyannote's load on its
thread). The processor also starts a worker thread that wakes every 0.5 s for the rest of the process. All of it
is used only by track_model_init, track_pipeline_init and track_pipeline_apply, through the module's ``tracer``,
and each of them does nothing unless is_metrics_enabled(). A run here turns the metrics off before pyannote is
imported (PYANNOTE_METRICS_ENABLED=0: config.py, and diarization._prepare_pyannote with set_telemetry_metrics), so
the exporter, the provider and the thread are never used.

``install()``, when the metrics are off, puts a finder at the front of sys.meta_path that runs that module from its
own source, when it is the one read here (pyannote.audio 4.0.7, by its SHA-256), with seven lines replaced, each by
one line, so the line numbers stay the same and every other line runs as written: the three OpenTelemetry imports
and the four lines that build the exporter, the provider, its processor and the tracer. ``tracer`` is then a
``LazyTracer``, which builds them as those lines did (the same classes, arguments and order) at the first use of
the tracer, that is at the first span a turned-on metric starts; then puts exporter, provider and the three classes
in the module as its import did, and gives OpenTelemetry's loggers made by that import the module's default level
(the module set it at its import for the loggers there were). Metrics off, nothing of OpenTelemetry is imported or
made.

Another source, another loader, the module imported already or the metrics on: it runs as it is. The finder removes
itself at its first lookup. AUDIOANALIZER_PYATELE=0 leaves it as it is.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import sys
import threading

ENV = "AUDIOANALIZER_PYATELE"
TARGET = "pyannote.audio.telemetry.metrics"
# the module's source as the import system decodes it (pyannote.audio 4.0.7)
SHA256 = "8e30a0a1082914fdd453ce4e7757421c7eb8f06c4a0ff4795e80f02152fa2fd3"
_ME = __name__
# each line (once in the source, at a line's start) -> the one line it is replaced by
LINES = {
    "from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter\n":
        f"import {_ME} as _audioanalizer_pyatele  # OpenTelemetry imported by its tracer at the first span\n",
    "from opentelemetry.sdk.trace import TracerProvider\n": "pass\n",
    "from opentelemetry.sdk.trace.export import BatchSpanProcessor\n": "pass\n",
    "exporter = OTLPSpanExporter(endpoint=OTLP_ENDPOINT, headers=OTLP_HEADERS, timeout=5)\n":
        "exporter = provider = None  # made by the tracer at the first span\n",
    "provider = TracerProvider(shutdown_on_exit=False)\n": "pass\n",
    "provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=500,"
    " export_timeout_millis=5000))\n": "pass\n",
    "tracer = provider.get_tracer(__name__)\n":
        "tracer = _audioanalizer_pyatele.LazyTracer(globals(), OTLP_ENDPOINT, OTLP_HEADERS, __name__)\n",
}


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip() != "0"


def metrics_off() -> bool:
    """PYANNOTE_METRICS_ENABLED as pyannote's is_metrics_enabled reads it: anything but true / 1 is off; unset is
    on (the module would set it from its config file, metrics_enabled: true)."""
    value = os.environ.get("PYANNOTE_METRICS_ENABLED")
    return value is not None and value.lower() not in ("true", "1")


def _otel_build(endpoint, headers):
    """The module's three imports and its exporter, provider and processor, as its lines make them."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers, timeout=5)
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=500, export_timeout_millis=5000))
    return {"OTLPSpanExporter": OTLPSpanExporter, "TracerProvider": TracerProvider,
            "BatchSpanProcessor": BatchSpanProcessor, "exporter": exporter, "provider": provider}


class LazyTracer:
    """The module's tracer, made at its first use (see the module's docstring); every attribute is the real
    tracer's."""

    def __init__(self, namespace: dict, endpoint, headers, name: str) -> None:
        self._ns, self._args, self._name = namespace, (endpoint, headers), name
        self._real = None
        self._lock = threading.Lock()

    def _tracer(self):
        with self._lock:
            if self._real is None:
                before = set(logging.root.manager.loggerDict)
                made = _otel_build(*self._args)
                self._ns.update(made)
                level = self._ns.get("DEFAULT_LOG_LEVEL")
                if isinstance(level, str) and hasattr(logging, level.upper()):
                    for name in list(logging.root.manager.loggerDict):
                        if name.startswith("opentelemetry") and name not in before:
                            logging.getLogger(name).setLevel(getattr(logging, level.upper()))
                self._real = made["provider"].get_tracer(self._name)
            return self._real

    def __getattr__(self, attr):
        return getattr(self._tracer(), attr)


def code(source: str | None, origin: str):
    """The code object of `source` (the module's, file `origin`) with LINES replaced, or None when it is not the
    source read here or does not hold each line once, at a line's start."""
    if not isinstance(source, str) or hashlib.sha256(source.encode("utf-8")).hexdigest() != SHA256:
        return None
    for line in LINES:
        if source.count(line) != 1 or ("\n" + source).count("\n" + line) != 1:
            return None
    for line, new in LINES.items():
        source = source.replace(line, new)
    return compile(source, origin, "exec", dont_inherit=True)


class _Finder:
    """Waits on sys.meta_path for TARGET, lets the other finders find it, and runs it through ``code`` when that
    gives one. Removes itself at that first lookup."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = False

    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        with self.lock:
            if self.done:
                return None
            self.done = True
            with contextlib.suppress(ValueError):
                sys.meta_path.remove(self)
        try:
            spec = None
            for finder in list(sys.meta_path):
                find = getattr(finder, "find_spec", None)
                if finder is self or find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    break
            loader = getattr(spec, "loader", None)
            run = getattr(loader, "exec_module", None)
            get_source = getattr(loader, "get_source", None)
            origin = getattr(spec, "origin", None)
            if run is None or get_source is None or not origin:
                return None  # the import system asks the other finders itself

            def exec_module(module):
                compiled = None
                if metrics_off():  # still off when the module runs; else it runs as it is
                    with contextlib.suppress(Exception):  # the module as it is
                        compiled = code(get_source(fullname), origin)
                if compiled is None:
                    run(module)
                else:
                    exec(compiled, module.__dict__)  # noqa: S102 - the module's own source, its lines replaced

            loader.exec_module = exec_module
            return spec
        except Exception:  # noqa: BLE001 - the import system finds it as it would without us
            return None


def install() -> bool:
    """Put the finder in place before pyannote.audio's telemetry is imported; False when it is off, when the
    metrics are on, when the module is imported (or importing) already, or when a finder is in place."""
    if not enabled() or not metrics_off():
        return False
    if TARGET in sys.modules:
        return False
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _Finder())
    return True
