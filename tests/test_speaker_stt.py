"""Stage speaker_stt (DiCoW per diarized speaker): masks, windows, borrowed format, gating, and
the stage end to end with a stand-in model. The FDDT tests need torch and safetensors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import speaker_stt as T
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.align import Align

SR = 16000


def _w(text, a, b, raw=None):
    return SttWord(text=text, start_sec=a, end_sec=b, confidence=0.9, raw=raw)


def _seg(words, language="en"):
    return SttSegment(start_sec=words[0].start_sec, end_sec=words[-1].end_sec,
                      text=" ".join(w.text for w in words), language=language, avg_logprob=-0.2,
                      no_speech_prob=0.01, words=words, model="granite:x")


# ------------------------------------------------------------------- masks and windows


def test_stno_mask_classes_partition_every_frame():
    act = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 0, 0]], dtype=np.float32)
    m = T.stno_mask(act, 0)
    assert m.shape == (4, 5)
    assert np.allclose(m.sum(axis=0), 1.0)
    #            silence      target alone   others alone   overlap
    assert m[:, 0].tolist() == [0, 1, 0, 0]
    assert m[:, 1].tolist() == [0, 0, 0, 1]
    assert m[:, 2].tolist() == [0, 0, 1, 0]
    assert m[:, 3].tolist() == [1, 0, 0, 0]
    assert m[:, 4].tolist() == [0, 1, 0, 0]
    assert T.stno_mask(act, 1)[:, 2].tolist() == [0, 1, 0, 0]


def test_stno_mask_single_speaker():
    m = T.stno_mask(np.array([[0, 1]], dtype=np.float32), 0)
    assert m[:, 0].tolist() == [1, 0, 0, 0] and m[:, 1].tolist() == [0, 1, 0, 0]


def test_activity_frames_from_window_start():
    diar = [DiarSegment(10.0, 10.1, "A"), DiarSegment(10.04, 10.2, "B"), DiarSegment(0, 1, "C")]
    act = T.activity(diar, ["A", "B"], 10.0, 10)
    assert act[0].tolist() == [1] * 5 + [0] * 5
    assert act[1].tolist() == [0, 0] + [1] * 8


def test_speaker_windows_merge_pack_and_cut():
    audio = np.random.default_rng(0).normal(0, 0.1, 120 * SR).astype(np.float32)
    spans = [(1.0, 3.0), (3.5, 6.0), (20.0, 25.0), (40.0, 100.0)]
    wins = T.speaker_windows(spans, audio, SR, max_sec=30.0, merge_gap=2.0, pad=0.3)
    assert all(b - a <= 30.0 + 1e-6 for a, b, _ in wins)
    assert wins[0][0] == pytest.approx(0.7)  # 1.0 - pad
    assert wins[0][2] == [(1.0, 3.0), (3.5, 6.0), (20.0, 25.0)]  # joined runs share a window
    long = [w for w in wins if w[0] >= 39.0]
    assert len(long) >= 3  # 60 s cut into pieces of at most 29.4 s
    assert long[0][0] == pytest.approx(39.7) and long[-1][1] == pytest.approx(100.3)
    covered = sum(min(b, 100.0) - max(a, 40.0) for a, b, _ in long)
    assert covered == pytest.approx(60.0 + 0.6 * (len(long) - 1), abs=0.01)


# ------------------------------------------------------------------------- format


def test_borrow_format_takes_nearest_first_pass_word():
    first = [_w("OK.", 1.0, 1.3), _w("So", 1.5, 1.7), _w("we've", 1.8, 2.0), _w("ok", 9.0, 9.2),
             _w("Paris?", 2.6, 3.0)]
    words = [_w("ok", 1.1, 1.3), _w("so", 1.6, 1.8), _w("i", 2.0, 2.1), _w("paris", 2.7, 3.0),
             _w("ok", 5.0, 5.2), _w("i'm", 6.0, 6.2)]
    assert T.borrow_format(words, first, 1.0) == 3
    assert [w.text for w in words] == ["OK.", "So", "I", "Paris?", "ok", "I'm"]
    assert [w.raw for w in words][:2] == [" OK.", " So"]


def test_borrow_format_off():
    words = [_w("ok", 1.0, 1.2)]
    assert T.borrow_format(words, [_w("OK.", 1.0, 1.2)], 0.0) == 0
    assert words[0].text == "ok"


def test_join_letters_makes_the_first_pass_acronym():
    first = [_w("the", 1.0, 1.1), _w("GCC.", 1.2, 1.6), _w("AI", 5.0, 5.3)]
    words = [_w("the", 1.0, 1.1), _w("g", 1.2, 1.3), _w("c", 1.3, 1.4), _w("c", 1.4, 1.6),
             _w("a", 3.0, 3.1), _w("b", 3.1, 3.2),  # no first-pass "AB": left alone
             _w("a", 4.9, 5.0), _w("a", 5.0, 5.1), _w("i", 5.1, 5.3)]  # "a" then "AI"
    out = T.join_letters(words, first, 1.0)
    assert [(w.text, w.start_sec, w.end_sec) for w in out] == [
        ("the", 1.0, 1.1), ("gcc", 1.2, 1.6), ("a", 3.0, 3.1), ("b", 3.1, 3.2), ("a", 4.9, 5.0),
        ("ai", 5.0, 5.3)]
    assert out[1].confidence == pytest.approx(0.9)
    T.borrow_format(out, first, 1.0)
    assert [w.text for w in out][:2] == ["the", "GCC."]
    assert T.join_letters(words, first, 0.0) is words


def test_word_key():
    assert T.word_key("We've,") == "we've"
    assert T.word_key("'Hello!'") == "hello"
    assert T.word_key("--") == ""


def test_capitalize_first():
    seg = _seg([_w("so", 0, 1, " so"), _w("Paris", 1, 2, " Paris")])
    T.capitalize_first(seg)
    assert seg.text == "So Paris" and seg.words[0].text == "So"


# -------------------------------------------------------------------------- stage


class _FakeDicow:
    """Writes "<speaker> said hello" for whichever speaker the mask targets, timed 0.2-0.6 s
    into the window."""

    def __init__(self):
        self.calls = []

    def transcribe_speaker(self, clip, sr, stno, *, language, beam_size):
        target = stno[1] + stno[3]
        self.calls.append((len(clip) / sr, float(target.sum()) / T.FPS))
        words = [M.WhisperWord(" ok", 0.2, 0.4, 0.9), M.WhisperWord(" so", 0.4, 0.6, 0.8)]
        return M.WhisperTranscript("ok so", language, None, -0.1, 0.01, words)

    def transcribe_speakers(self, clips, sr, stnos, *, language, beam_size):
        self.batches = [*getattr(self, "batches", []), len(clips)]
        return [self.transcribe_speaker(c, sr, s, language=language, beam_size=beam_size)
                for c, s in zip(clips, stnos, strict=True)]


def _stage_ctx(segments, diar, seconds=12.0):
    cfg = Config.model_free()
    cfg.stt.backend = "tiered"
    cfg.stt.target_speaker.backend = "dicow"
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ctx.audio = np.zeros(int(seconds * SR), dtype=np.float32)
    ctx.sample_rate = SR
    ctx.device = "cpu"
    ctx.stt_segments = segments
    ctx.diar_segments = diar
    return ctx


DIAR2 = [DiarSegment(1.0, 4.0, "SPK_00"), DiarSegment(3.5, 6.0, "SPK_01")]


def test_stage_replaces_transcript_with_speaker_attributed_words(monkeypatch):
    fake = _FakeDicow()
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    first = [_seg([_w("OK.", 1.2, 1.4), _w("So", 1.4, 1.6)])]
    ctx = _stage_ctx(first, DIAR2)
    T.SpeakerStt()(ctx)
    assert len(fake.calls) == 2
    assert fake.calls[0][1] == pytest.approx(3.0)  # SPK_00's 3 s are the target in its window
    got = [(s.speaker_id, s.text, s.model) for s in ctx.stt_segments]
    assert got == [("SPK_00", "OK.", "dicow:BUT-FIT/DiCoW_v3_3"), ("SPK_00", "So", "dicow:BUT-FIT/DiCoW_v3_3"),
                   ("SPK_01", "Ok so", "dicow:BUT-FIT/DiCoW_v3_3")]
    assert ctx.pipeline_info.stt.name == "dicow"
    assert ctx.stt_model_used["en"] == "dicow:BUT-FIT/DiCoW_v3_3"
    Align()(ctx)  # keeps the speakers DiCoW wrote for
    assert [s.speaker_id for s in ctx.stt_segments] == ["SPK_00", "SPK_00", "SPK_01"]
    assert all(w.speaker_id == s.speaker_id for s in ctx.stt_segments for w in s.words)


def test_stage_keeps_other_languages_and_drops_dicow_words_there(monkeypatch):
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: _FakeDicow())
    ko = _seg([_w("안녕", 3.65, 3.95)], language="ko")
    en = [_seg([_w(f"w{i}", 1.0 + 0.05 * i, 1.04 + 0.05 * i) for i in range(40)])]
    ctx = _stage_ctx(en + [ko], DIAR2)
    T.SpeakerStt()(ctx)
    assert ko in ctx.stt_segments
    # SPK_01's window starts at 3.2 s: its words at 3.4-3.8 s; the one inside the Korean span goes
    assert [w.text for s in ctx.stt_segments if s.speaker_id == "SPK_01" for w in s.words] == ["Ok"]


@pytest.mark.parametrize("change", ["backend_none", "one_speaker", "foreign"])
def test_stage_leaves_the_transcript_alone(monkeypatch, change):
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: _FakeDicow())
    first = [_seg([_w("Hello", 1.2, 1.4)], language="fr" if change == "foreign" else "en")]
    diar = DIAR2[:1] if change == "one_speaker" else DIAR2
    ctx = _stage_ctx(list(first), diar)
    if change == "backend_none":
        ctx.config.stt.target_speaker.backend = "none"
    T.SpeakerStt()(ctx)
    assert ctx.stt_segments == first
    assert [w.code for w in ctx.warnings] == (["TARGET_SPEAKER_SKIPPED"] if change == "foreign" else [])


def test_speaker_changes_per_minute():
    diar = [DiarSegment(0.0, 10.0, "A"), DiarSegment(10.2, 20.0, "A"),  # one turn (gap < 0.5 s)
            DiarSegment(19.0, 30.0, "B"), DiarSegment(31.0, 40.0, "A"), DiarSegment(41.0, 60.0, "A")]
    # turns A, B, A, A: two changes over 57.8 s of speech
    assert T.speaker_changes_per_min(diar) == pytest.approx(60 * 2 / 57.8)
    assert T.speaker_changes_per_min([]) == 0.0


def test_stage_leaves_speeches_to_the_first_pass(monkeypatch):
    """Two speakers taking long turns (3 changes a minute): no DiCoW, no warning."""
    fake = _FakeDicow()
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    first = [_seg([_w("Hello", 1.2, 1.4)])]
    diar = [DiarSegment(0.0, 20.0, "SPK_00"), DiarSegment(20.5, 40.0, "SPK_01"),
            DiarSegment(40.5, 60.0, "SPK_00")]
    ctx = _stage_ctx(list(first), diar, seconds=60.0)
    T.SpeakerStt()(ctx)
    assert ctx.stt_segments == first and fake.calls == [] and ctx.warnings == []
    assert ctx.extras["target_speaker"].startswith("skipped: 2.0 speaker changes a minute")
    ctx.config.stt.target_speaker.min_changes_per_min = 0.0
    T.SpeakerStt()(ctx)
    assert fake.calls


def _many_windows_ctx():
    """Three speakers taking turns of 1-3 s for a minute: many windows of different lengths."""
    diar, t, i = [], 0.0, 0
    while t < 58.0:
        dur = 1.0 + (i * 7 % 5) * 0.5
        diar.append(DiarSegment(t, t + dur, f"SPK_0{i % 3}"))
        t += dur + 2.5
        i += 1
    first = [_seg([_w(f"w{j}", 0.5 * j, 0.5 * j + 0.3) for j in range(110)])]
    ctx = _stage_ctx(first, diar, seconds=60.0)
    ctx.config.stt.target_speaker.max_window_sec = 4.0  # about a window per turn
    return ctx


def _segments(ctx):
    return [(s.speaker_id, s.start_sec, s.end_sec, s.text, [(w.text, w.start_sec, w.end_sec) for w in s.words])
            for s in ctx.stt_segments]


@pytest.mark.parametrize("batch", [2, 3, 8, 100])
def test_batched_windows_give_what_one_at_a_time_gives(monkeypatch, batch):
    one, many = _FakeDicow(), _FakeDicow()
    ctx1, ctxb = _many_windows_ctx(), _many_windows_ctx()
    ctx1.config.stt.target_speaker.batch_windows = 1
    ctxb.config.stt.target_speaker.batch_windows = batch
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: one)
    T.SpeakerStt()(ctx1)
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: many)
    T.SpeakerStt()(ctxb)
    assert not hasattr(one, "batches") and len(one.calls) > 8
    assert sorted(many.calls) == sorted(one.calls)  # the same windows and masks
    n = len(one.calls)
    assert many.batches == [batch] * (n // batch) + ([n % batch] if n % batch else []) or batch >= n
    lens = [c[0] for c in many.calls]
    assert lens == sorted(lens, reverse=True)  # longest first
    assert _segments(ctxb) == _segments(ctx1)


def test_a_batch_out_of_gpu_memory_is_split(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    class Tight(_FakeDicow):
        def transcribe_speakers(self, clips, sr, stnos, **kw):
            if len(clips) > 2:
                raise OutOfMemoryError("CUDA out of memory")
            return super().transcribe_speakers(clips, sr, stnos, **kw)

    ref, tight = _FakeDicow(), Tight()
    ctx1, ctxb = _many_windows_ctx(), _many_windows_ctx()
    ctx1.config.stt.target_speaker.batch_windows = 1
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: ref)
    T.SpeakerStt()(ctx1)
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: tight)
    T.SpeakerStt()(ctxb)  # batches of 8 -> 4 -> 2
    assert set(tight.batches) <= {1, 2} and _segments(ctxb) == _segments(ctx1)


def test_a_batch_generate_cannot_cut_decodes_its_windows_alone(monkeypatch):
    # transformers' Whisper generate, given encoder outputs, fails to drop a finished row
    # (TypeError in _maybe_reduce_batch, 2026-11-19 EN2002b): those windows one at a time
    def _maybe_reduce_batch(input_features):
        return input_features[:1]  # None: TypeError, as transformers' own

    class Cut(_FakeDicow):
        def transcribe_speakers(self, clips, sr, stnos, **kw):
            if len(clips) > 1 and len(getattr(self, "batches", [])) % 2 == 0:
                self.batches = [*getattr(self, "batches", []), -len(clips)]  # failed
                _maybe_reduce_batch(None)
            return super().transcribe_speakers(clips, sr, stnos, **kw)

    ref, cut = _FakeDicow(), Cut()
    ctx1, ctxb = _many_windows_ctx(), _many_windows_ctx()
    ctx1.config.stt.target_speaker.batch_windows = 1
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: ref)
    T.SpeakerStt()(ctx1)
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: cut)
    T.SpeakerStt()(ctxb)
    assert any(b < 0 for b in cut.batches) and 1 in cut.batches
    assert _segments(ctxb) == _segments(ctx1)
    assert not ctxb.warnings or all(w.code != "STAGE_FAILED" for w in ctxb.warnings)


def test_whisper_batch_cut_is_only_generates_batch_cut():
    def _maybe_reduce_batch(x):
        return x[:1]

    def elsewhere(x):
        return x[:1]

    for fn, want in ((_maybe_reduce_batch, True), (elsewhere, False)):
        try:
            fn(None)
        except TypeError as exc:
            assert M.whisper_batch_cut(exc) is want
    assert not M.whisper_batch_cut(RuntimeError("x"))


def test_the_next_batchs_features_are_made_ahead_and_those_left_dropped_at_the_end(monkeypatch):
    class Ahead(_FakeDicow):
        def __init__(self):
            super().__init__()
            self.ahead: list = []
            self.forgot = 0

        def _features_ahead(self, clips, sr, *, thread=False, keep=False):
            done = len(getattr(self, "batches", []))
            self.ahead.append(([len(c) / sr for c in clips], thread, keep, done))

        def forget_encoding(self):
            self.forgot += 1

    fake = Ahead()
    ctx = _many_windows_ctx()
    ctx.config.stt.target_speaker.batch_windows = 3
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    T.SpeakerStt()(ctx)
    lens = [c[0] for c in fake.calls]  # decode order, batch after batch
    batches = [lens[i : i + 3] for i in range(0, len(lens), 3)]
    assert len(batches) > 2
    assert [a[0] for a in fake.ahead] == batches[1:]  # each batch's next one
    assert [a[3] for a in fake.ahead] == list(range(len(batches) - 1))  # before it decodes
    assert all(thread and keep for _l, thread, keep, _d in fake.ahead)
    assert fake.forgot == 1


def test_an_error_other_than_out_of_memory_is_not_retried(monkeypatch):
    class Broken(_FakeDicow):
        def transcribe_speakers(self, clips, sr, stnos, **kw):
            raise RuntimeError("cuDNN error")

    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: Broken())
    with pytest.raises(RuntimeError, match="cuDNN"):
        T.SpeakerStt()(_many_windows_ctx())


def test_stage_without_the_model_warns_and_keeps_the_first_pass(monkeypatch):
    def broken(self, ctx):
        raise OSError("model.safetensors not found")

    monkeypatch.setattr(T.SpeakerStt, "_load", broken)
    first = [_seg([_w("Hello", 1.2, 1.4)])]
    ctx = _stage_ctx(list(first), DIAR2)
    T.SpeakerStt()(ctx)
    assert ctx.stt_segments == first
    assert [w.code for w in ctx.warnings] == ["TARGET_SPEAKER_UNAVAILABLE"]


def test_target_speaker_is_on_by_default_for_english_conversation():
    ts = Config().stt.target_speaker
    assert ts.backend == "dicow" and ts.languages == ["en"] and ts.min_changes_per_min == 10.0


# --------------------------------------------------------------------------- FDDT


def test_fddt_is_the_per_class_affine_mix(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    d, n_layers = 6, 2
    g = torch.Generator().manual_seed(0)
    tensors = {}
    for name in ["model.encoder.initial_fddt"] + [f"model.encoder.fddts.{i}" for i in range(n_layers)]:
        for c in T._STNO:
            tensors[f"{name}.{c}_linear.weight"] = torch.randn(d, generator=g)
            tensors[f"{name}.{c}_linear.bias"] = torch.randn(d, generator=g)
    st.save_file(tensors, str(tmp_path / "model.safetensors"))
    scale, shift = T.fddt_weights(tmp_path / "model.safetensors", n_layers)
    assert scale.shape == shift.shape == (n_layers + 1, 4, d)

    model = object.__new__(T.Dicow)
    model._scale, model._shift = scale, shift
    mask = torch.tensor([[1.0, 0, 0, 0], [0, 0.25, 0.75, 0], [0, 0, 0, 1]])[None]
    model._mask = mask
    x = torch.randn(1, 3, d, generator=g)
    got = model._fddt(1, x)
    name = "model.encoder.fddts.0"
    want = sum(mask[0, :, k:k + 1] * (x[0] * tensors[f"{name}.{c}_linear.weight"]
                                      + tensors[f"{name}.{c}_linear.bias"])
               for k, c in enumerate(T._STNO))
    assert torch.allclose(got[0], want, atol=1e-5)


def test_fddt_weights_refuses_a_plain_whisper_file(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    st.save_file({"model.encoder.conv1.weight": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="not a DiCoW checkpoint"):
        T.fddt_weights(tmp_path / "model.safetensors", 1)
