"""End-to-end: synthetic two-speaker audio -> full model-free pipeline -> valid JSON.

Runs under the no_network guard: the analyzer must never open a socket.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.runner import _check_order, run
from audioanalizer.pipeline.stages import DEFAULT_STAGES
from audioanalizer.schema import AnalysisOutput
from tests.synth import natural_conversation


class _ArrayIngest:
    """Replaces the ffmpeg-based ingest so the test needs no mp3 on disk."""

    name = "ingest"
    requires: tuple[str, ...] = ()
    provides = ("audio", "input_info")

    def __init__(self, audio: np.ndarray, sr: int):
        self.audio, self.sr = audio, sr

    def __call__(self, ctx: Context) -> None:
        from audioanalizer.schema import output as S

        ctx.audio = self.audio
        ctx.sample_rate = self.sr
        ctx.input_info = S.InputInfo(
            file_name="synthetic.wav", sha256="0" * 64, format="wav",
            duration_sec=len(self.audio) / self.sr, sample_rate_hz=self.sr, channels=1,
        )


@pytest.fixture(scope="module")
def result() -> AnalysisOutput:
    audio, _turns, _dur = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    _check_order(stages)
    return run(Path("synthetic.wav"), Config.model_free(), stages)


def test_runs_offline(no_network):
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    assert out.schema_version


def test_output_validates_and_roundtrips(result):
    text = result.model_dump_json(by_alias=True)
    again = AnalysisOutput.model_validate(json.loads(text))
    assert again.input.duration_sec == pytest.approx(30.0, abs=0.01)


def test_two_speakers_found(result):
    assert result.conversation.speaker_count == 2
    assert len(result.speakers) == 2
    shares = sorted(result.conversation.speech_share.values(), reverse=True)
    assert shares[0] > 0.5 and shares[1] < 0.3  # A dominates


def test_main_speaker_is_the_dominant_one(result):
    top = result.main_speaker_candidates[0]
    dominant = max(result.conversation.speech_share, key=result.conversation.speech_share.get)
    assert top.speaker_id == dominant
    assert top.signals.spoke_first


def test_acoustic_tier_reported(result):
    assert result.language_support, "language_support must be filled even without STT"
    assert all(ls.tier_reached == "acoustic" for ls in result.language_support)
    assert result.transcript.segments == []


def test_voice_and_affect_present(result):
    for spk in result.speakers:
        assert spk.voice.f0_median_hz is not None
        assert spk.affect.arousal_index_mean is not None
    medians = sorted(s.voice.f0_median_hz for s in result.speakers)
    assert 100 < medians[0] < 145   # A ~120 Hz
    assert 180 < medians[1] < 240   # B ~210 Hz


def test_excited_turn_flagged(result):
    dominant = max(result.conversation.speech_share, key=result.conversation.speech_share.get)
    spk = next(s for s in result.speakers if s.id == dominant)
    hits = [h for h in spk.affect.high_arousal_segments if h.end_sec > 16.0 and h.start_sec < 22.0]
    assert hits, "A's raised-pitch, louder turn at 16-22 s should be flagged"


def test_audio_quality_filled(result):
    q = result.audio_quality
    assert q.integrated_loudness_lufs is not None
    assert q.snr_db is not None and q.snr_db > 20
    assert q.clipping_ratio == pytest.approx(0.0, abs=1e-4)


def test_timeline_resolution(result):
    tl = result.timeline
    assert tl.resolution_sec == 1.0
    # ceil(30 s / 1 s) bins, the same bins as the loudness and f0 arrays
    assert len(tl.speaker_activity) == 30
    assert len(tl.loudness_lufs_short_term) == 30
    assert any(f.active for f in tl.speaker_activity)


@pytest.mark.parametrize("failing", [st.name for st in DEFAULT_STAGES[1:]])
def test_a_failing_stage_is_a_warning_not_a_lost_run(failing, monkeypatch):
    """Any stage after ingest that raises (a CUDA out-of-memory error, a model bug) is
    reported and skipped; the JSON is still built from everything else."""
    audio, _, _ = natural_conversation()

    class Broken:
        def __init__(self, stage):
            self.name, self.requires, self.provides = stage.name, stage.requires, stage.provides

        def __call__(self, ctx):
            raise RuntimeError("CUDA out of memory (simulated)")

    stages = [_ArrayIngest(audio, 16000)] + [
        Broken(st) if st.name == failing else st for st in DEFAULT_STAGES[1:]
    ]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    failed = [w for w in out.analysis.warnings if w.code == "STAGE_FAILED"]
    assert [w.message.split(":")[0] for w in failed] == [failing]
    AnalysisOutput.model_validate(json.loads(out.model_dump_json(by_alias=True)))


def test_prefetches_start_once_ingest_has_the_audio_and_before_the_vad():
    audio, _, _ = natural_conversation()
    events = []

    class Ahead:
        name, requires, provides = "ahead", ("audio",), ()

        def prefetch(self, ctx):
            events.append(("prefetch", ctx.audio is not None, len(ctx.speech_regions)))

        def __call__(self, ctx):
            events.append(("call", len(ctx.speech_regions) > 0))

    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:], Ahead()]
    run(Path("synthetic.wav"), Config.model_free(), stages)
    assert events == [("prefetch", True, 0), ("call", True)]


def test_early_runs_start_once_ingest_has_the_audio_after_the_prefetches_and_before_the_vad():
    """RUN-01 (2026-11-21): ``start_early`` once ingest has the audio, after every prefetch,
    before the VAD has run; an ingest that fails starts none."""
    audio, _, _ = natural_conversation()
    events = []

    class Early:
        name, requires, provides = "early", ("audio",), ()

        def prefetch(self, ctx):
            events.append("prefetch")

        def start_early(self, ctx):
            events.append(("start_early", ctx.audio is not None, len(ctx.speech_regions)))

        def __call__(self, ctx):
            events.append("call")

    run(Path("synthetic.wav"), Config.model_free(), [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:], Early()])
    assert events == ["prefetch", ("start_early", True, 0), "call"]


def test_an_ingest_that_fails_starts_no_early_run(tmp_path, monkeypatch):
    from audioanalizer import media
    from audioanalizer.pipeline.stages.ingest import Ingest

    def broken(self, *args):
        raise media.MediaError("could not decode talk.wav: broken")

    monkeypatch.setattr(Ingest, "_read", broken)
    audio, _, _ = natural_conversation()
    events = []

    class Early(_Prefetching):
        def start_early(self, ctx):
            self.events.append(("start_early", True))

    with pytest.raises(media.MediaError, match="broken"):
        run(_wav(tmp_path / "talk.wav", audio), Config.model_free(), [Ingest(), *DEFAULT_STAGES[1:], Early(events)])
    assert events == [("prefetch", False), ("settle", True)]


class _Prefetching:
    """A later stage that logs when its prefetch starts (whether ingest had the audio yet) and
    when the runner settles it."""

    name, requires, provides = "prefetching", ("audio",), ()

    def __init__(self, events):
        self.events = events

    def prefetch(self, ctx):
        self.events.append(("prefetch", ctx.audio is not None))

    def settle_prefetch(self, timeout):
        self.events.append(("settle", timeout > 0))

    def __call__(self, ctx):
        self.events.append(("call", True))


def _wav(path: Path, audio: np.ndarray, sr: int = 16000) -> Path:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@pytest.mark.parametrize("at", ["probe", "audio"])
def test_prefetches_start_from_ingest_s_probe_beside_the_decoding(tmp_path, monkeypatch, at):
    """2026-11-19: the loads start once ingest's probe has found the stream it decodes (the
    decoding not done: no audio yet), or once it has the audio (AUDIOANALIZER_PREFETCH_AT=audio,
    as before); the stages after ingest see the same either way."""
    from audioanalizer.pipeline import runner

    monkeypatch.setenv(runner.PREFETCH_AT_ENV, at)
    audio, _, _ = natural_conversation()
    events = []
    stages = [*DEFAULT_STAGES, _Prefetching(events)]
    run(_wav(tmp_path / "talk.wav", audio), Config.model_free(), stages)
    assert events == [("prefetch", at == "audio"), ("call", True)]


def test_an_ingest_that_fails_after_its_probe_settles_the_prefetches(tmp_path, monkeypatch):
    from audioanalizer import media
    from audioanalizer.pipeline.stages.ingest import Ingest

    def broken(self, *args):
        raise media.MediaError("could not decode talk.wav: broken")

    monkeypatch.setattr(Ingest, "_read", broken)
    audio, _, _ = natural_conversation()
    events = []
    with pytest.raises(media.MediaError, match="broken"):
        run(_wav(tmp_path / "talk.wav", audio), Config.model_free(),
            [Ingest(), *DEFAULT_STAGES[1:], _Prefetching(events)])
    assert events == [("prefetch", False), ("settle", True)]


class _Front:
    """A front stage holding a model, which logs when the runner lets it go."""

    name, requires, provides = "front_model", ("audio",), ()

    def __init__(self, events):
        self.events = events

    def release_front(self):
        self.events.append("release")

    def __call__(self, ctx):
        self.events.append("front")


class _LoggedStt:
    def __init__(self, real, events):
        self.real, self.events = real, events
        self.name, self.requires, self.provides = real.name, real.requires, real.provides

    def __call__(self, ctx):
        self.events.append("stt")
        self.real(ctx)


@pytest.mark.parametrize("single", [True, False])
def test_a_single_run_lets_the_front_s_models_go_at_the_stt_stage_s_start(single):
    """Review LME-06 / LGP-02: the CLI's run (single) lets go of pyannote's pipeline and the
    language ID classifier before the STT stage; a process that runs several keeps them."""
    audio, _, _ = natural_conversation()
    events = []
    rest = [_LoggedStt(s, events) if s.name == "stt" else s for s in DEFAULT_STAGES[1:]]
    k = [s.name for s in rest].index("stt")
    stages = [_ArrayIngest(audio, 16000), *rest[:k], _Front(events), *rest[k:]]
    out = run(Path("synthetic.wav"), Config.model_free(), stages, single=single)
    assert events == (["front", "release", "stt"] if single else ["front", "stt"])
    assert out.transcript is not None


def test_the_cli_s_run_is_single(tmp_path, monkeypatch):
    from audioanalizer import cli
    from audioanalizer.pipeline import runner

    seen = {}
    real = runner.run

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr("audioanalizer.pipeline.run", spy)
    audio, _, _ = natural_conversation()
    wav = _wav(tmp_path / "talk.wav", audio)
    cfg = Path(__file__).resolve().parents[1] / "configs" / "model_free.yaml"
    from typer.testing import CliRunner

    res = CliRunner().invoke(cli.app, ["analyze", str(wav), "-c", str(cfg), "-o", str(tmp_path / "o.json")])
    assert res.exit_code == 0, res.output
    assert seen.get("single") is True


def test_a_file_without_audio_starts_no_prefetch(tmp_path):
    from audioanalizer import media

    bad = tmp_path / "notes.wav"
    bad.write_bytes(b"not audio at all " * 64)
    events = []
    with pytest.raises(media.MediaError):
        run(bad, Config.model_free(), [*DEFAULT_STAGES, _Prefetching(events)])
    assert events == []


class _Loading:
    """A diarization stage whose prefetched load is in flight (or not): ``ahead`` gives a
    context that logs its entry and exit."""

    name, requires, provides = "diarization", ("audio", "speech_regions"), ("diar_segments",)

    def __init__(self, events, loading=True):
        self.events, self.loading = events, loading

    def prefetch(self, ctx):
        self.events.append("prefetch")

    @contextlib.contextmanager
    def _inside(self):
        self.events.append("enter")
        try:
            yield
        finally:
            self.events.append("exit")

    def ahead(self, ctx):
        return self._inside() if self.loading else None

    def __call__(self, ctx):
        self.events.append("diarization")
        ctx.warn("DIAR_NOTE", "from diarization")


class _Lid:
    name, requires, provides = "language_id", ("audio", "speech_regions"), ("language",)

    def __init__(self, events, fail=False):
        self.events, self.fail = events, fail

    def __call__(self, ctx):
        self.events.append("language_id")
        ctx.warn("LID_NOTE", "from language ID")
        if self.fail:
            raise RuntimeError("CUDA out of memory (simulated)")


def _run_with(diar, lid):
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:3], diar, lid, *DEFAULT_STAGES[5:]]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    codes = [w.code for w in out.analysis.warnings if w.code in ("DIAR_NOTE", "LID_NOTE",
                                                                    "STAGE_FAILED")]
    return out, stages, codes


def test_language_id_runs_inside_diarization_s_load_and_is_listed_in_its_own_place():
    events: list[str] = []
    out, stages, codes = _run_with(_Loading(events), _Lid(events))
    assert events == ["prefetch", "enter", "language_id", "exit", "diarization"]
    assert codes == ["DIAR_NOTE", "LID_NOTE"]  # the given order: diarization's first
    assert list(out.analysis.stage_times_sec) == [st.name for st in stages]


def test_without_a_load_in_flight_the_stages_keep_their_order():
    events: list[str] = []
    out, stages, codes = _run_with(_Loading(events, loading=False), _Lid(events))
    assert events == ["prefetch", "diarization", "language_id"]
    assert codes == ["DIAR_NOTE", "LID_NOTE"]
    assert list(out.analysis.stage_times_sec) == [st.name for st in stages]


def test_a_stage_run_ahead_that_fails_is_reported_in_its_own_place():
    events: list[str] = []
    _, _, codes = _run_with(_Loading(events), _Lid(events, fail=True))
    assert events == ["prefetch", "enter", "language_id", "exit", "diarization"]
    assert codes == ["DIAR_NOTE", "LID_NOTE", "STAGE_FAILED"]


def _comparable(out) -> dict:
    """The output without what differs between any two runs (when and how long)."""
    d = out.model_dump(mode="json")
    for key in ("processing_time_sec", "stage_times_sec", "created_at"):
        d["analysis"].pop(key)
    return d


def test_prosody_beside_the_tail_gives_what_it_gives_in_its_own_place(monkeypatch):
    from audioanalizer.pipeline import runner as R

    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    assert R._runs_beside(stages, [st.name for st in stages].index("prosody"))
    beside = run(Path("synthetic.wav"), Config.model_free(), stages)
    monkeypatch.setattr(R, "_BESIDE", ())
    inline = run(Path("synthetic.wav"), Config.model_free(), stages)
    assert _comparable(beside) == _comparable(inline)
    assert list(beside.analysis.stage_times_sec) == [st.name for st in stages]


class _Fake:
    """A stage that runs `act(ctx)`, records its name and thread, and warns."""

    def __init__(self, name, requires, provides, events, act=None):
        self.name, self.requires, self.provides = name, requires, provides
        self.events, self.act = events, act

    def __call__(self, ctx):
        import threading

        self.events.append((self.name, threading.current_thread() is threading.main_thread()))
        if self.act is not None:
            self.act(ctx)
        ctx.warn(self.name.upper(), f"from {self.name}")


def _beside_run(monkeypatch, beside_act, *, middle=True):
    """The model-free stages, then fake_beside (in _BESIDE), fake_middle, fake_joiner (it
    requires what fake_beside provides; _LOAD_AT preloads it from fake_beside's start)."""
    import threading

    from audioanalizer.pipeline import runner as R

    monkeypatch.setattr(R, "_BESIDE", ("fake_beside",))
    monkeypatch.setattr(R, "_LOAD_AT", {"fake_joiner": "fake_beside"})
    events: list = []
    middle_ran = threading.Event()

    def in_middle(ctx):
        middle_ran.set()
        events.append(("middle sees", ctx.frame_sec))

    def at_joiner(ctx):
        events.append(("joiner sees", ctx.frame_sec))

    joiner = _Fake("fake_joiner", ("beside_out",), (), events, at_joiner)
    joiner.preload = lambda ctx: events.append(("preload", None))
    fakes = [_Fake("fake_beside", ("audio",), ("beside_out",), events,
                   lambda ctx: beside_act(ctx, middle_ran, events))]
    if middle:
        fakes.append(_Fake("fake_middle", ("audio",), (), events, in_middle))
    fakes.append(joiner)
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:], *fakes]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    codes = [w.code for w in out.analysis.warnings
             if w.code in ("FAKE_BESIDE", "FAKE_MIDDLE", "FAKE_JOINER", "STAGE_FAILED")]
    return out, stages, events, codes


def test_a_beside_stage_runs_on_its_thread_and_comes_back_in_its_own_place(monkeypatch):
    def act(ctx, middle_ran, events):
        events.append(("beside saw the middle run", middle_ran.wait(10)))
        ctx.frame_sec = 0.5  # on its copy until it is joined

    out, stages, events, codes = _beside_run(monkeypatch, act)
    names = [e for e in events if e[0] in ("fake_beside", "fake_middle", "fake_joiner")]
    assert ("fake_beside", False) in names and ("fake_middle", True) in names
    assert ("beside saw the middle run", True) in events
    assert events.index(("preload", None)) < events.index(("fake_middle", True))
    assert ("middle sees", 0.5) not in events and ("joiner sees", 0.5) in events
    assert codes == ["FAKE_BESIDE", "FAKE_MIDDLE", "FAKE_JOINER"]  # the given order
    assert list(out.analysis.stage_times_sec) == [st.name for st in stages]


def test_a_beside_stage_that_fails_is_reported_in_its_own_place(monkeypatch):
    def act(ctx, middle_ran, events):
        middle_ran.wait(10)
        ctx.frame_sec = 0.5
        raise RuntimeError("CUDA out of memory (simulated)")

    out, _, events, codes = _beside_run(monkeypatch, act)
    assert codes == ["STAGE_FAILED", "FAKE_MIDDLE", "FAKE_JOINER"]
    assert ("joiner sees", 0.5) in events  # what it set before it raised stays, as inline
    failed = [w for w in out.analysis.warnings if w.code == "STAGE_FAILED"]
    assert failed[0].message.startswith("fake_beside: RuntimeError")


def test_a_beside_stage_whose_next_stage_needs_it_runs_in_its_place(monkeypatch):
    def act(ctx, middle_ran, events):
        ctx.frame_sec = 0.5

    _, _, events, codes = _beside_run(monkeypatch, act, middle=False)
    assert ("fake_beside", True) in events  # on the main thread
    assert ("joiner sees", 0.5) in events
    assert codes == ["FAKE_BESIDE", "FAKE_JOINER"]


def test_the_load_place_can_be_moved_for_a_measurement(monkeypatch):
    """AUDIOANALIZER_LOAD_AT replaces _LOAD_AT's entries it names (review LCP-04's A/B); malformed parts are left out."""
    from audioanalizer.pipeline import runner as R

    monkeypatch.setattr(R, "_LOAD_AT", {"text_metrics": "prosody"})
    monkeypatch.delenv(R.LOAD_AT_ENV, raising=False)
    assert R._load_at() == {"text_metrics": "prosody"}
    monkeypatch.setenv(R.LOAD_AT_ENV, " text_metrics = speaker_stt ,bogus, x=")
    assert R._load_at() == {"text_metrics": "speaker_stt"}
    assert R._LOAD_AT == {"text_metrics": "prosody"}
