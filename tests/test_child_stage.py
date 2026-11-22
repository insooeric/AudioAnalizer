"""audioanalizer._child_stage and runner._IN_CHILD: a stage computed in a child process sets
what it sets in the run's own process (float for float, NaN included; a set's order, which
string hashing makes differ between processes, left out), and a child that cannot start or
fails leaves the stage to run in its place as before. Starts real child processes (this
interpreter)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from audioanalizer import _child_stage
from audioanalizer.config import Config
from audioanalizer.pipeline import runner as R
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.runner import run
from audioanalizer.pipeline.stages import DEFAULT_STAGES
from audioanalizer.pipeline.stages import prosody as prosody_stage
from audioanalizer.pipeline.stages.prosody import Prosody
from tests._child_fakes import Echo, RaisesInChild
from tests.synth import natural_conversation
from tests.test_e2e_model_free import _ArrayIngest, _comparable


def _before_prosody() -> Context:
    """The model-free run's context as prosody finds it (every stage before it run)."""
    audio, _, _ = natural_conversation()
    ctx = Context(config=Config.model_free(), input_path=Path("synthetic.wav"))
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    for st in stages[: [s.name for s in stages].index("prosody")]:
        st(ctx)
    assert ctx.diar_segments
    return ctx


def _canon(x):
    """`x` as plain values that compare equal only when every float has the same bits."""
    from pydantic import BaseModel

    if isinstance(x, BaseModel):
        return ("model", type(x).__name__, _canon(x.model_dump()))
    if isinstance(x, dict):
        return ("dict", [(k, _canon(v)) for k, v in x.items()])
    if isinstance(x, list | tuple):
        return (type(x).__name__, [_canon(v) for v in x])
    if isinstance(x, set | frozenset):
        return ("set", sorted(repr(_canon(v)) for v in x))
    if isinstance(x, np.ndarray):
        return ("array", x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, float):
        return ("float", struct.pack("<d", x))
    return x


def _pickled(ctx: Context, names) -> dict[str, object]:
    return {k: _canon(getattr(ctx, k)) for k in names}


def test_prosody_in_a_child_sets_what_it_sets_in_the_run_s_own_process():
    here, there = _before_prosody(), _before_prosody()
    n_here, n_there = len(here.warnings), len(there.warnings)
    Prosody()(here)
    child = _child_stage.start(Prosody(), there)
    assert child is not None
    res = child.result()
    assert res is not None and res["seconds"] > 0
    _child_stage.apply(Prosody(), res, there)
    assert _pickled(there, Prosody.child_writes) == _pickled(here, Prosody.child_writes)
    assert _canon(there.pipeline_info.prosody) == _canon(here.pipeline_info.prosody)
    assert ([w.model_dump() for w in there.warnings[n_there:]]
            == [w.model_dump() for w in here.warnings[n_here:]])
    assert child.proc.poll() is not None  # gone once it answered


def test_prosody_reads_and_writes_only_the_fields_it_names_for_the_child():
    full = _before_prosody()
    bare = Context(config=full.config, input_path=full.input_path)
    for k in Prosody.child_reads:
        setattr(bare, k, getattr(full, k))
    names = [k for k in vars(full) if k != "extras"]
    before = _pickled(full, names)
    Prosody()(full)
    Prosody()(bare)
    changed = {k for k, v in _pickled(full, names).items() if v != before[k]}
    assert changed <= {*Prosody.child_writes, "pipeline_info", "warnings"}
    assert _pickled(bare, Prosody.child_writes) == _pickled(full, Prosody.child_writes)
    assert _canon(bare.pipeline_info.prosody) == _canon(full.pipeline_info.prosody)


def _with_a_model(name: str) -> Config:
    """The model-free config with one model stage that prosody's child would run beside."""
    cfg = Config.model_free()
    if name == "stt":
        cfg.stt.backend = "tiered"
    elif name == "ast":
        cfg.audio_events.backend = "ast"
    elif name == "laughter":
        cfg.audio_events.laughter_backend = "jrgillick"
    return cfg


@pytest.mark.parametrize("model", ["stt", "ast", "laughter"])
def test_prosody_asks_for_a_child_only_for_diarized_audio_of_a_minute_or_more(model):
    ctx = Context(config=_with_a_model(model), input_path=Path("x.wav"))
    ctx.audio = np.zeros(int(prosody_stage.CHILD_MIN_SEC * 16000), dtype=np.float32)
    assert not Prosody.child_worth(ctx)  # no speaker
    ctx.diar_segments = _before_prosody().diar_segments
    assert Prosody.child_worth(ctx)
    ctx.audio = ctx.audio[:-1]
    assert not Prosody.child_worth(ctx)


def test_prosody_asks_for_no_child_when_no_model_stage_runs_beside_it():
    ctx = Context(config=Config.model_free(), input_path=Path("x.wav"))
    ctx.audio = np.zeros(int(prosody_stage.CHILD_MIN_SEC * 16000) * 2, dtype=np.float32)
    ctx.diar_segments = _before_prosody().diar_segments
    assert not Prosody.child_worth(ctx)


def test_a_model_free_run_of_a_minute_or_more_starts_no_child(monkeypatch):
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    monkeypatch.setattr(prosody_stage, "CHILD_MIN_SEC", 0.0)
    starts: list = []
    monkeypatch.setattr(_child_stage, "start", lambda st, ctx: starts.append(st.name))
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    assert starts == []
    assert out.analysis.stage_times_sec["prosody"] > 0


def _spy(monkeypatch) -> list:
    """(stage, its answer) for every stage that had a child (None: the child failed)."""
    seen: list = []
    real = R._from_child

    def spy(st, child, ctx):
        got = real(st, child, ctx)
        if child is not None:
            seen.append((st.name, got))
        return got

    monkeypatch.setattr(R, "_from_child", spy)
    return seen


def test_a_run_with_prosody_in_a_child_gives_the_output_it_gives_without(monkeypatch):
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    monkeypatch.setattr(prosody_stage, "CHILD_MIN_SEC", 0.0)
    monkeypatch.setattr(Prosody, "child_worth", staticmethod(lambda ctx: True))  # model-free has none
    seen = _spy(monkeypatch)
    child = run(Path("synthetic.wav"), Config.model_free(), stages)
    assert [n for n, _ in seen] == ["prosody"]
    assert seen[0][1] is not None  # the child answered
    monkeypatch.setattr(R, "_IN_CHILD", {})
    here = run(Path("synthetic.wav"), Config.model_free(), stages)
    assert _comparable(child) == _comparable(here)
    assert list(child.analysis.stage_times_sec) == [st.name for st in stages]


class _Joiner:
    """Requires what the fake beside it provides; records the fields it finds."""

    name = "fake_joiner"
    requires = ("echo_out",)
    provides = ()

    def __init__(self, seen):
        self.seen = seen

    def __call__(self, ctx):
        self.seen.append((ctx.frame_sec, list(ctx.f0_track_hz)))
        ctx.warn("FAKE_JOINER", "joined")


class _Middle:
    name = "fake_middle"
    requires = ("audio",)
    provides = ()

    def __call__(self, ctx):
        ctx.warn("FAKE_MIDDLE", "middle")


def _fake_run(monkeypatch, fake, *, beside: bool):
    monkeypatch.setattr(R, "_IN_CHILD", {fake.name: "stt"})
    monkeypatch.setattr(R, "_BESIDE", (fake.name,) if beside else ())
    seen: list = []
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:], fake, _Middle(), _Joiner(seen)]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    codes = [w.code for w in out.analysis.warnings
             if w.code in ("FAKE_ECHO", "FAKE_MIDDLE", "FAKE_JOINER", "STAGE_FAILED")]
    return audio, seen, codes


@pytest.mark.parametrize("beside", [True, False])
def test_a_child_s_fields_and_warnings_come_back_in_the_stage_s_own_place(monkeypatch, beside):
    answers = _spy(monkeypatch)
    audio, seen, codes = _fake_run(monkeypatch, Echo(), beside=beside)
    assert [(n, got is not None) for n, got in answers] == [("fake_echo", True)]
    assert len(seen) == 1  # one join
    frame_sec, f0 = seen[0]
    assert frame_sec == float(np.asarray(audio, dtype=np.float64).sum())
    assert f0[1:] == [16000, True]  # computed in the child
    assert codes == ["FAKE_ECHO", "FAKE_MIDDLE", "FAKE_JOINER"]  # the given order


def test_a_stage_that_raises_in_its_child_runs_in_its_own_place(monkeypatch):
    answers = _spy(monkeypatch)
    _, seen, codes = _fake_run(monkeypatch, RaisesInChild(), beside=True)
    assert answers == [("fake_raises", None)]
    assert seen[0][1][2] is False  # computed in the run's own process
    assert codes == ["FAKE_ECHO", "FAKE_MIDDLE", "FAKE_JOINER"]  # no STAGE_FAILED


def test_a_stage_whose_child_cannot_start_runs_in_its_own_place(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "executable", str(Path(__file__).parent / "no-such-python.exe"))
    starts: list = []
    real = _child_stage.start
    monkeypatch.setattr(_child_stage, "start", lambda st, ctx: starts.append(real(st, ctx)))
    _, seen, codes = _fake_run(monkeypatch, Echo(), beside=True)
    assert starts == [None]
    assert seen[0][1][2] is False
    assert codes == ["FAKE_ECHO", "FAKE_MIDDLE", "FAKE_JOINER"]


@pytest.mark.parametrize("cut", ["head", "tail"])
def test_a_child_whose_answer_is_cut_short_gives_none(cut):
    ctx = _before_prosody()
    child = _child_stage.start(Echo(), ctx)
    assert child is not None
    child._reader.join(60)
    whole = child._answer
    assert whole is not None and whole.startswith(_child_stage._MAGIC)
    child._answer = whole[3:] if cut == "head" else whole[:-3]  # what is left does not parse
    assert child.result() is None


def test_a_child_is_gone_once_it_answered_before_its_answer_is_taken():
    """Prosody's answer (frame tracks) is larger than a pipe's buffer: it is read as it
    comes, so the child ends then, not at the stage's place in the order."""
    import time

    ctx = _before_prosody()
    child = _child_stage.start(Prosody(), ctx)
    assert child is not None
    end = time.monotonic() + 120
    while child.proc.poll() is None and time.monotonic() < end:
        time.sleep(0.05)
    assert child.proc.poll() == 0  # exited without anyone calling result()
    assert len(child._answer) > 16 * 1024  # several pipe buffers (4 KB on Windows)
    res = child.result()
    assert res is not None and res["ok"]


def test_closing_a_child_that_never_answered_stops_it():
    ctx = _before_prosody()
    child = _child_stage.start(Prosody(), ctx)
    assert child is not None
    child.close()
    assert child.proc.poll() is not None
    assert not child._reader.is_alive()
