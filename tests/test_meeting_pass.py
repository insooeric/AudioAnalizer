"""The first pass of a file DiCoW (stage speaker_stt) will write: Parakeet, or one Whisper,
greedy, in batches (``stt.meeting_route``), in place of the tiers' models. Fakes as in
test_stt_router."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import speaker_stt as T
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.stt import Chunk, Route, Stt, meeting_route, merge_route
from tests.test_stt import FakeWhisper, fake_whisper  # noqa: F401 - fixture
from tests.test_stt_router import (  # noqa: F401 - llms: a fixture
    EN,
    FakeAligner,
    FakeLlm,
    FakeParakeet,
    _codes,
    _ctx,
    _models,
    _windows,
    llms,
)

SR = 16000
ULTRA = "moondream/parakeet-ultra"
TURBO = "openai/whisper-large-v3-turbo"
LARGE = "openai/whisper-large-v3"
CY = {"cy": 0.9, "en": 0.08}
NL = {"nl": 0.95, "en": 0.02}
TALK = [(0.5 * i, 0.5 * i + 0.4, f"S{i % 2}") for i in range(80)]  # 2 speakers, 120 turns a minute


class FakeMeetingWhisper(FakeWhisper):
    """FakeWhisper with the batched decode; what it detects depends on the clip's length."""

    batches: ClassVar[list[tuple[int, int, str, int]]] = []  # (model's number, clips, language, beam)
    heard: ClassVar[dict[float, list[tuple[str, float]]]] = {}  # clip seconds -> ranking
    break_batches: ClassVar[bool] = False
    loop_sec: ClassVar[float | None] = None  # a clip this long decodes to a loop, on turbo

    def transcribe(self, clip, sr, **kw):
        out = super().transcribe(clip, sr, **kw)
        if self.repo == TURBO and round(len(clip) / sr, 1) == self.loop_sec:
            out.text = "so " * 120
        return out

    def transcribe_many(self, clips, sr, *, language, beam_size, keywords, word_timestamps):
        if self.break_batches:
            raise RuntimeError("CUDA out of memory")
        n = FakeWhisper.instances.index(self)
        FakeMeetingWhisper.batches.append((n, len(clips), language, beam_size))
        return [self.transcribe(
            c, sr, language=language, beam_size=beam_size, keywords=keywords,
            word_timestamps=word_timestamps) for c in clips]

    def detect_language(self, clip, sr):
        self.detected.append(len(clip) / sr)
        ranked = self.heard.get(round(len(clip) / sr, 1), [("en", 0.97)])
        return ranked[0][0], ranked[0][1], list(ranked)


@pytest.fixture
def meeting(monkeypatch, llms):  # noqa: F811 - the imported fixture
    FakeMeetingWhisper.batches, FakeMeetingWhisper.heard = [], {}
    FakeMeetingWhisper.break_batches, FakeMeetingWhisper.loop_sec = False, None
    monkeypatch.setattr(M, "Whisper", FakeMeetingWhisper)
    monkeypatch.setattr(T, "weights_here", lambda ctx, repo: True)
    return FakeMeetingWhisper


def _meeting_ctx(regions, windows, duration=40.0, backend="whisper"):
    ctx = _ctx(regions, windows, duration=duration, diar=TALK)
    ts = ctx.config.stt.target_speaker
    ts.backend = "dicow"
    if backend == "whisper":
        ts.first_pass_backend, ts.first_pass_model = "whisper", TURBO
    return ctx


def _english(end=40.0):
    return _windows([(i, i + 2, EN) for i in np.arange(0.0, end, 2.0)])


def test_a_meeting_is_first_transcribed_by_turbo_in_batches(meeting, llms):  # noqa: F811
    ctx = _meeting_ctx([(0, 10), (11, 20), (21, 29.5), (30, 40)], _english())
    Stt()(ctx)
    assert [w.repo for w in FakeWhisper.instances] == [TURBO]  # no detection, no Granite, no aligner
    assert llms.loads == [] and FakeMeetingWhisper.batches == [(0, 2, "en", 1)]
    assert {m for _t, m in _models(ctx)} == {TURBO}
    assert [i.model for i in ctx.pipeline_info.stt_models] == [TURBO]
    assert ctx.pipeline_info.stt_models[0].languages == ["en"]
    assert all(s.words for s in ctx.stt_segments)  # DTW times, kept (no forced alignment)
    assert _codes(ctx) == []


def test_speech_language_id_misplaces_takes_english_when_whisper_hears_some(meeting, llms):  # noqa: F811
    welsh = (10, 12, 20, 22)
    windows = _windows([(i, i + 2, CY if i in welsh else EN) for i in range(0, 40, 2)])
    ctx = _meeting_ctx([(0, 9.5), (10, 13.5), (14.5, 19.5), (20, 23), (24, 40)], windows)
    ctx.config.stt.redecode_minority = False  # it would ask again with the speech around
    ctx.config.stt.target_speaker.min_language_share = 0.5  # every segment has two words
    # 3.5 s: Welsh with some English; 3.0 s: next to no English
    FakeMeetingWhisper.heard = {3.5: [("cy", 0.7), ("en", 0.2)], 3.0: [("cy", 0.95), ("en", 0.02)]}
    Stt()(ctx)
    large, turbo = FakeWhisper.instances[:2]
    assert (large.repo, turbo.repo) == (LARGE, TURBO)
    assert set(large.detected) == {3.0, 3.5}
    # the one Whisper hears no English in runs first, on the model that heard it, still loaded
    assert [round(d, 1) for d, _l in large.calls] == [3.0]
    assert FakeMeetingWhisper.batches == [(1, 2, "en", 1)]  # 0-19.5 s and 24-40 s
    assert [(s.start_sec, s.language) for s in ctx.stt_segments] == [(0, "en"), (20, "cy"), (24, "en")]
    assert llms.loads == []


def test_too_much_of_another_language_after_all_runs_the_tiers(meeting, llms):  # noqa: F811
    """12 s of Dutch in 40 s: the English share of the words falls short of DiCoW's 0.95."""
    windows = [w for w in _english() if w.end_sec <= 28] + _windows(
        [(i, i + 2, NL) for i in np.arange(28.0, 40.0, 2.0)])
    ctx = _meeting_ctx([(0, 13), (14, 27), (28, 40)], windows)
    FakeMeetingWhisper.heard = {12.0: [("nl", 0.98)]}
    FakeLlm.reply["qwen"] = ("Goedemorgen allemaal.", "nl")
    ctx.config.stt.target_speaker.first_pass_min_share = 0.6
    ctx.warn("EARLIER", "kept")
    assert meeting_route(ctx) is not None
    Stt()(ctx)
    assert llms.loads.count("granite") == 1  # the full pass
    assert {s.language for s in ctx.stt_segments} == {"en", "nl"}
    assert not any(m == TURBO for _t, m in _models(ctx))
    assert TURBO not in [i.model for i in ctx.pipeline_info.stt_models]
    assert TURBO not in ctx.stt_model_used.values()
    assert _codes(ctx)[0] == "EARLIER" and _codes(ctx).count("EARLIER") == 1


def test_turbo_not_to_be_had_runs_the_tiers_with_a_warning(meeting, llms):  # noqa: F811
    FakeWhisper.fail_ids = {TURBO: OSError("no such repo")}
    ctx = _meeting_ctx([(0, 10), (11, 20)], _english(20.0), duration=20.0)
    ctx.diar_segments = [DiarSegment(a, b, s) for a, b, s in TALK if b <= 20]
    Stt()(ctx)
    assert llms.loads == ["granite"]
    assert {m for _t, m in _models(ctx)} == {"granite:ibm-granite/granite-speech-5.0-2b"}
    assert _codes(ctx).count("BACKEND_FALLBACK") == 1
    assert "tiers' models instead" in next(
        w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK")


def test_a_failed_batch_decodes_its_chunks_one_at_a_time(meeting, llms):  # noqa: F811
    FakeMeetingWhisper.break_batches = True
    ctx = _meeting_ctx([(0, 29), (30, 40)], _english())
    Stt()(ctx)
    (turbo,) = FakeWhisper.instances
    assert [(round(d), lang) for d, lang in turbo.calls] == [(29, "en"), (10, "en")]
    assert all(o == (1, [], True) for o in turbo.options)
    assert _codes(ctx) == []


def test_a_loop_goes_to_the_default_whisper(meeting, llms):  # noqa: F811
    FakeMeetingWhisper.loop_sec = 10.0
    ctx = _meeting_ctx([(0, 10), (11, 40)], _english())
    Stt()(ctx)
    assert [w.repo for w in FakeWhisper.instances] == [TURBO, LARGE]  # never Granite
    assert {(s.start_sec < 11, s.model) for s in ctx.stt_segments} == {(True, LARGE), (False, TURBO)}
    assert llms.loads == [] and _codes(ctx) == ["BACKEND_FALLBACK"]


@pytest.mark.parametrize("change", ["off", "backend", "whisper", "speeches", "share", "dicow", "pandemonium",
                                    "turbo", "no_language", "alone"])
def test_files_the_stage_will_not_write_go_to_the_tiers(meeting, monkeypatch, change):
    ctx = _meeting_ctx([(0, 10)], _english())
    assert meeting_route(ctx) == Route("whisper", TURBO, frozenset({"en"}), True)
    ts = ctx.config.stt.target_speaker
    if change == "off":
        ts.first_pass_model = None
    elif change == "backend":
        ts.backend = "none"
    elif change == "whisper":
        ctx.config.stt.backend = "whisper"
    elif change == "speeches":
        ctx.diar_segments = [DiarSegment(0, 15, "A"), DiarSegment(16, 30, "B")]
    elif change == "share":
        ctx.language.distribution = {"en": 0.09, "nl": 0.91}
    elif change in ("dicow", "turbo"):  # its weights are not on this computer
        missing = T.model_id(ts) if change == "dicow" else TURBO
        monkeypatch.setattr(T, "weights_here", lambda ctx, repo: repo != missing)
    elif change == "pandemonium":  # its file is not
        ts.backend, ctx.config.models_dir = "pandemonium", Path("nowhere")
    elif change == "no_language":
        ctx.language = None
    else:
        ctx.diar_segments = [DiarSegment(a, b, "S0") for a, b, _s in TALK]
    assert meeting_route(ctx) is None


# ---------------------------------------- a meeting language ID hears partly in other languages

# 19 s of English and, between them, 14 s of Welsh by language ID
DOUBTED = [(0, 6), (7, 10.4), (11, 16), (17, 20), (21, 26), (27, 31), (32, 35), (36.4, 40)]
SECONDS = (3.4, 3.0, 4.0, 3.6)  # the Welsh pieces'


def _doubted_ctx(backend="whisper"):
    windows = _windows([(i, min(i + 2, b), CY if k % 2 else EN) for k, (a, b) in enumerate(DOUBTED)
                        for i in np.arange(float(a), b, 2.0)])
    ctx = _meeting_ctx(DOUBTED, windows, backend=backend)
    ctx.config.stt.language_by_reading = False  # its tests: test_read_first
    ctx.config.stt.redecode_minority = False
    ctx.config.stt.target_speaker.min_language_share = 0.5
    share = stt_mod._language_id_share(ctx, frozenset({"en"}))
    assert ctx.config.stt.target_speaker.first_pass_try_share <= share < 0.7
    return ctx


@pytest.mark.parametrize("backend", ["whisper", "parakeet"])
def test_a_meeting_language_id_doubts_is_taken_when_whisper_hears_english(meeting, llms, backend):  # noqa: F811
    FakeMeetingWhisper.heard = {s: [("cy", 0.8), ("en", 0.15)] for s in SECONDS}
    ctx = _doubted_ctx(backend)
    Stt()(ctx)
    assert sorted(FakeWhisper.instances[0].detected) == sorted(SECONDS)
    assert FakeWhisper.instances[0].calls == []  # it only listened
    assert {m for _t, m in _models(ctx)} == {TURBO if backend == "whisper" else f"parakeet:{ULTRA}"}
    assert llms.loads == ([] if backend == "whisper" else ["parakeet"])
    assert {s.language for s in ctx.stt_segments} == {"en"}
    assert _codes(ctx) == []


@pytest.mark.parametrize(("heard", "asked"), [
    ({}, [4.0, 3.6]),  # the two longest are English: so is the rest, unasked
    ({3.6: [("cy", 0.95), ("en", 0.02)]}, [4.0, 3.6, 3.4, 3.0]),  # one is not: all are asked
    ({3.0: [("cy", 0.95), ("en", 0.02)]}, [4.0, 3.6]),  # nor one shorter than what is asked
])
def test_a_meeting_s_longest_pieces_are_asked_about_first(meeting, llms, monkeypatch, heard, asked):  # noqa: F811
    FakeMeetingWhisper.heard = {s: [("cy", 0.8), ("en", 0.15)] for s in SECONDS} | heard
    ctx = _doubted_ctx()
    Stt()(ctx)
    all_asked = [(s.start_sec, s.end_sec, s.text, s.language) for s in ctx.stt_segments]
    assert sorted(FakeWhisper.instances[0].detected) == sorted(SECONDS)
    FakeWhisper.instances.clear()
    monkeypatch.setattr(stt_mod, "_HEARD_FEW", 2)
    monkeypatch.setattr(stt_mod, "_HEARD_SEC", 10.0)
    ctx = _doubted_ctx()
    Stt()(ctx)
    assert FakeWhisper.instances[0].detected[:len(asked)] == asked
    assert 3.6 in heard or len(FakeWhisper.instances[0].detected) == len(asked)
    got = [(s.start_sec, s.end_sec, s.text, s.language) for s in ctx.stt_segments]
    if 3.0 in heard:  # it alone was not English, and is written with the rest
        assert got != all_asked and {s[3] for s in got} == {"en"}
    else:
        assert got == all_asked
    # ... and those of _HEARD_SEC or more whatever their number
    FakeWhisper.instances.clear()
    monkeypatch.setattr(stt_mod, "_HEARD_SEC", 3.4)
    Stt()(_doubted_ctx())
    assert set(asked) | {3.4} <= set(FakeWhisper.instances[0].detected)


def test_pieces_left_unasked_have_the_pass_s_language(meeting):
    ctx = _doubted_ctx()
    fast, whisper = meeting_route(ctx), Route("whisper", LARGE)
    state = stt_mod._Pass(fast=fast)
    unknown = [Chunk(float(i), i + 0.5, None, [(float(i), i + 0.5)]) for i in range(40)]
    check = [Chunk(50.0, 51.0, "cy", [(50.0, 51.0)], whisper)]
    check[0].add_evidence({"cy": 0.9}, 1.0)
    rounds = Stt._rounds(ctx, unknown, check, state)
    some, doubtful = next(rounds)
    assert len(some) == stt_mod._HEARD_FEW - 1 and doubtful == check
    for c in (*some, *doubtful):  # Whisper hears English in each
        c.posterior, c.route = {"en": 1.0}, fast
    assert list(rounds) == []
    assert all(c.route == fast and c.language == "en" and c.posterior == {"en": 1.0}
               for c in unknown[len(some):])
    assert state.detected == {id(c) for c in unknown[len(some):]}
    # language ID has no language for the file: each is asked, for the report's
    ctx.extras["language_from_stt"] = True
    assert list(Stt._rounds(ctx, unknown, check, state)) == [(unknown, check)]
    # too much is elsewhere after the first round: nothing more is asked
    del ctx.extras["language_from_stt"]
    state.most_elsewhere = 1.0
    rounds = Stt._rounds(ctx, unknown, check, state)
    for c in next(rounds)[0]:
        c.route = whisper
    assert list(rounds) == []


def test_the_share_after_the_check_is_the_first_pass_s(meeting, llms):  # noqa: F811
    """One piece of 4 s left elsewhere of 33 s (12 %): taken; with a share of 0.9 asked, the tiers."""
    FakeMeetingWhisper.heard = {s: [("cy", 0.8), ("en", 0.15)] for s in SECONDS}
    FakeMeetingWhisper.heard[4.0] = [("cy", 0.95), ("en", 0.02)]
    ctx = _doubted_ctx()
    Stt()(ctx)
    assert TURBO in {m for _t, m in _models(ctx)} and "granite" not in llms.loads
    ctx = _doubted_ctx()
    ctx.config.stt.target_speaker.first_pass_min_share = 0.9
    Stt()(ctx)
    assert TURBO not in {m for _t, m in _models(ctx)} and "granite" in llms.loads


def test_a_meeting_in_two_languages_runs_the_tiers_before_anything_is_decoded(meeting, llms):  # noqa: F811
    """Whisper hears no English in what language ID calls Welsh: the same transcript, warnings and
    models as without a first pass of its own, on the Whisper that heard it."""
    def run(first_pass=True):
        FakeWhisper.instances.clear()
        FakeMeetingWhisper.batches, FakeLlm.loads = [], []
        FakeMeetingWhisper.heard = {s: [("cy", 0.95), ("en", 0.02)] for s in SECONDS}
        ctx = _doubted_ctx()
        if not first_pass:
            ctx.config.stt.target_speaker.first_pass_model = None
        ctx.warn("EARLIER", "kept")
        Stt()(ctx)
        left = ([(s.start_sec, s.end_sec, s.text, s.language, s.model) for s in ctx.stt_segments],
                [(w.code, w.message, w.start_sec) for w in ctx.warnings],
                [i.model_dump() for i in ctx.pipeline_info.stt_models], dict(ctx.stt_model_used))
        return left, list(FakeWhisper.instances), FakeMeetingWhisper.batches, list(FakeLlm.loads)

    new, whispers, batches, loads = run()
    old, before, _b, loads_old = run(first_pass=False)
    assert new == old and loads == loads_old
    assert batches == [] and len(whispers) == len(before)
    # 30 % of 33 s is 9.9 s: three of the four pieces (10.4 s) settle it
    first, then = whispers[0].detected[:3], whispers[0].detected[3:]
    assert first == [3.4, 3.0, 4.0] and then == before[0].detected


def test_without_the_check_a_doubted_meeting_runs_the_tiers(meeting, llms):  # noqa: F811
    ctx = _doubted_ctx()
    ctx.config.stt.whisper_route_check = False
    Stt()(ctx)
    assert FakeMeetingWhisper.batches == [] and "granite" in llms.loads


def test_a_first_pass_without_a_lower_share_to_try(meeting):
    ctx = _doubted_ctx()
    assert meeting_route(ctx) is not None
    ctx.config.stt.target_speaker.first_pass_try_share = 1.0  # no lower than the share needed
    assert meeting_route(ctx) is None


def test_the_weights_are_looked_for_on_this_computer_only(tmp_path, monkeypatch):
    ctx = _ctx([(0, 10)], _english(10.0))
    seen = []

    def lookup(repo, cache_dir, offline):
        seen.append((repo, offline))
        raise OSError("not cached")

    monkeypatch.setattr(T, "_weights_file", lookup)
    assert not T.weights_here(ctx, TURBO) and seen == [(TURBO, True)]
    monkeypatch.undo()
    assert not T.weights_here(ctx, str(tmp_path))  # a local folder
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert T.weights_here(ctx, str(tmp_path))


def test_merge_route_joins_neighbours_of_the_route_only():
    fast, other = Route("whisper", "t", frozenset({"en"})), Route("whisper", "l")
    a = Chunk(0, 5, "en", [(0, 5)], fast)
    a.add_evidence({"en": 0.9}, 5)
    b = Chunk(6, 8, "en", [(6, 8)], fast, span_trusted=True)
    b.add_evidence({"en": 1.0}, 2)
    c = Chunk(8, 9, "cy", [(8, 9)], other)
    d = Chunk(9, 20, "en", [(9, 20)], fast)
    e = Chunk(21, 40, "en", [(21, 40)], fast)
    got = merge_route([a, b, c, d, e], fast, 30.0)
    assert [(x.start_sec, x.end_sec, x.route) for x in got] == [
        (0, 8, fast), (8, 9, other), (9, 20, fast), (21, 40, fast)]
    assert got[0].pieces == [(0, 5), (6, 8)]
    assert got[0].posterior == pytest.approx({"en": (0.9 * 5 + 2) / 7})
    assert a.end_sec == 5  # the chunks given are not changed


def test_takes_needs_the_first_passes_share_of_words():
    ctx = _ctx([(0, 10)], _english(10.0), diar=TALK)
    ctx.config.stt.target_speaker.backend = "dicow"

    def seg(lang, n):
        words = [SttWord(text=f"w{i}", start_sec=i, end_sec=i + 0.5, confidence=0.9) for i in range(n)]
        return SttSegment(start_sec=0, end_sec=n, text=" ".join(w.text for w in words), language=lang,
                          avg_logprob=-0.1, no_speech_prob=0.0, words=words)

    assert not T.takes(ctx)  # nothing written
    ctx.stt_segments = [seg("en", 95), seg("cy", 5)]
    assert T.takes(ctx)
    ctx.stt_segments = [seg("en", 94), seg("cy", 6)]
    assert not T.takes(ctx)
    ctx.stt_segments = [seg("cy", 6)]
    assert not T.takes(ctx)


def test_parakeet_writes_the_first_pass_by_default(meeting, llms):  # noqa: F811
    ctx = _meeting_ctx([(0, 10), (11, 20), (21, 29.5), (30, 40)], _english(), backend="parakeet")
    assert meeting_route(ctx) == Route("parakeet", ULTRA, frozenset({"en"}), False)
    Stt()(ctx)
    assert llms.loads == ["parakeet"] and FakeWhisper.instances == []
    assert FakeAligner.loads == 0 and FakeMeetingWhisper.batches == []
    assert FakeParakeet.batches == [len(llms.calls)]
    assert {m for _t, m in _models(ctx)} == {f"parakeet:{ULTRA}"}
    assert all(s.words and s.language == "en" for s in ctx.stt_segments)
    assert _codes(ctx) == []


def test_parakeet_first_pass_fits_its_languages_and_its_weights(meeting, monkeypatch):
    ctx = _meeting_ctx([(0, 10)], _english(), backend="parakeet")
    ctx.config.stt.target_speaker.languages = ["en", "ko"]
    assert meeting_route(ctx) is None  # Korean is not one of them
    ctx.config.stt.target_speaker.languages = ["en", "de"]
    assert meeting_route(ctx).languages == {"en", "de"}
    monkeypatch.setattr(T, "weights_here", lambda ctx, repo: repo != ULTRA)
    assert meeting_route(ctx) is None


def test_a_parakeet_loop_goes_to_the_default_whisper(meeting, llms):  # noqa: F811
    FakeParakeet.text = "and so on " * 80
    ctx = _meeting_ctx([(0, 10), (11, 40)], _english(), backend="parakeet")
    Stt()(ctx)
    assert llms.loads == ["parakeet"]  # never Granite
    assert [w.repo for w in FakeWhisper.instances] == [LARGE]
    assert {m for _t, m in _models(ctx)} == {LARGE}


def test_speech_parakeet_is_not_given_is_heard_by_the_detection_first(meeting, llms):  # noqa: F811
    """Welsh, by language ID and by Whisper: it runs on the Whisper that detected it."""
    welsh = (10, 12, 20, 22)
    windows = _windows([(i, i + 2, CY if i in welsh else EN) for i in range(0, 40, 2)])
    ctx = _meeting_ctx([(0, 9.5), (10, 13.5), (14.5, 19.5), (20, 23), (24, 40)], windows,
                       backend="parakeet")
    ctx.config.stt.redecode_minority = False
    ctx.config.stt.language_by_reading = False  # its tests: test_read_first
    ctx.config.stt.target_speaker.min_language_share = 0.5
    FakeMeetingWhisper.heard = {3.5: [("cy", 0.7), ("en", 0.2)], 3.0: [("cy", 0.95), ("en", 0.02)]}
    Stt()(ctx)
    (large,) = FakeWhisper.instances
    assert set(large.detected) == {3.0, 3.5} and [round(d, 1) for d, _l in large.calls] == [3.0]
    assert llms.loads == ["parakeet"]
    assert [(round(s.start_sec), s.language) for s in ctx.stt_segments] == [(0, "en"), (20, "cy"), (24, "en")]


def test_meeting_pass_is_on_by_default():
    ts = Config().stt.target_speaker
    assert (ts.first_pass_backend, ts.first_pass_model) == ("parakeet", ULTRA)
    assert ts.first_pass_batch == 8
    assert stt_mod._route_language(Route("whisper", TURBO, frozenset({"en"})), None) == "en"
