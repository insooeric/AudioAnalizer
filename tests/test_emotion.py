from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from audioanalizer import emotion as E
from audioanalizer.config import Config, EmotionConfig
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import assemble
from audioanalizer.pipeline.stages import emotion as M
from audioanalizer.schema import output as S

SR = 16000


class _FakeVoice:
    """Frames at 50 per second; a frame's first feature is its samples' loudness. The head
    reads loud as "anger", quiet as "neutral" (softmax of [8 * level, 0.5])."""

    labels = ("anger", "neutral")
    dtype_name = "float32"
    dense = False

    def __init__(self):
        self.clips = []

    def frames(self, clip, sample_rate):
        assert sample_rate == SR
        self.clips.append(len(clip))
        n = max(1, round(len(clip) / SR * 50))
        level = [float(np.abs(c).mean()) if len(c) else 0.0 for c in np.array_split(clip, n)]
        return torch.tensor([[v, 1.0] for v in level], dtype=torch.float32)

    def probabilities(self, pooled):
        logits = torch.stack([8 * pooled[:, 0], torch.full_like(pooled[:, 0], 0.5)], dim=1)
        return torch.softmax(logits, dim=-1).numpy()


class _FakeText:
    """'great' -> joy, 'awful' -> anger, else neutral; a sigmoid each (multi-label)."""

    labels = ("joy", "anger", "neutral")
    dtype_name = "float32"
    multi_label = True
    thresholds: ClassVar[dict[str, float]] = {"joy": 0.3, "anger": 0.3, "neutral": 0.4}

    def __init__(self):
        self.seen = []

    def probabilities(self, texts, *, batch_size=64, max_tokens=256):
        self.seen.extend(texts)
        rows = []
        for t in texts:
            low = t.lower()
            joy, anger = 0.9 if "great" in low else 0.05, 0.9 if "awful" in low else 0.05
            rows.append([joy, anger, 0.1 if joy > 0.5 or anger > 0.5 else 0.8])
        return np.array(rows, dtype=np.float32)


def _words(text, start, step=0.4):
    out = []
    for i, w in enumerate(text.split()):
        s = start + i * step
        out.append(SttWord(w, s, s + step * 0.8, 0.9, raw=(" " if i else "") + w))
    return out


def _ctx(segments, seconds=12, loud=()):
    cfg = Config.model_free()
    cfg.emotion.voice_backend = "transformers"
    cfg.emotion.text_backend = "transformers"
    ctx = Context(config=cfg, input_path=Path("x.mp3"))
    audio = np.full(SR * seconds, 0.01, dtype=np.float32)
    for s, e in loud:
        audio[round(s * SR):round(e * SR)] = 0.8
    ctx.audio = audio
    for spk, text, start, lang in segments:
        words = _words(text, start)
        seg = SttSegment(start, words[-1].end_sec, text, lang, None, None, words=words, speaker_id=spk)
        for w in words:
            w.speaker_id = spk
        ctx.stt_segments.append(seg)
    ctx.diar_segments = [DiarSegment(s.start_sec, s.end_sec, s.speaker_id) for s in ctx.stt_segments]
    return ctx


def _stage(voice=None, text=None):
    st = M.EmotionStage()
    st._voice, st._voice_key = voice, ("Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual", "cpu")
    st._text, st._text_key = text, ("Horizon-Labs/multilingual-emotions-base", "cpu")
    return st


def test_short_stretches_are_heard_in_a_window_long_ones_in_equal_pieces():
    cfg = EmotionConfig(voice_min_sec=1.0, voice_max_sec=20.0)
    assert M.pieces(5.0, 5.4, 60.0, cfg) == [pytest.approx((4.7, 5.7))]
    assert M.pieces(0.1, 0.3, 60.0, cfg) == [pytest.approx((0.0, 1.0))]  # slides in at the start
    assert M.pieces(59.8, 59.9, 60.0, cfg) == [pytest.approx((59.0, 60.0))]  # and at the end
    parts = M.pieces(0.0, 45.0, 60.0, cfg)
    assert len(parts) == 3 and parts[0] == pytest.approx((0.0, 15.0)) and parts[-1][1] == pytest.approx(45.0)
    assert M.pieces(2.0, 10.0, 60.0, cfg) == [(2.0, 10.0)]


def test_a_word_window_is_centred_on_the_word_within_its_piece():
    words = [SttWord("a", 1.0, 1.2, None), SttWord("b", 9.6, 9.9, None), SttWord("c", 12.0, 12.4, None)]
    wins = M.word_windows(words, [(0.0, 10.0), (10.0, 20.0)], 1.5)
    assert wins[0] == (0, pytest.approx(0.35), pytest.approx(1.85))
    assert wins[1] == (0, pytest.approx(9.0), pytest.approx(10.0))  # cut at its piece's end
    assert wins[2] == (1, pytest.approx(11.45), pytest.approx(12.95))


def test_frame_ranges_cover_each_window_with_at_least_one_frame():
    assert E.frame_ranges(100, 0.0, 2.0, [(0.5, 1.0), (1.99, 2.0), (-1.0, 0.0)]) == [(25, 50), (99, 100), (0, 1)]
    frames = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    assert E.pooled_windows(frames, [(0, 2), (3, 4)]).tolist() == [[1.0, 2.0], [6.0, 7.0]]


def test_the_text_window_is_the_word_with_its_neighbours_wider_for_short_words():
    ws = _words("one two three four five six seven eight nine", 0.0)
    assert M.context_window(ws, 4, "en", 2, 0) == "three four five six seven"
    assert M.context_window(ws, 0, "en", 1, 0) == "one two"
    zh = [SttWord(c, i * 0.2, i * 0.2 + 0.15, None, raw=c) for i, c in enumerate("我们今天真的非常高兴见到你")]
    assert M.context_window(zh, 6, "zh", 1, 0) == "的非常"
    assert M.context_window(zh, 6, "zh", 1, 8) == "今天真的非常高兴见"  # widened to 8 characters or more


def test_segments_words_and_speakers_get_both_models_probabilities():
    ctx = _ctx([("SPK_00", "this is great news for all of us", 0.0, "en"),
                ("SPK_01", "that was awful and I am upset", 5.0, "en")], loud=[(5.0, 6.5)])
    voice, text = _FakeVoice(), _FakeText()
    _stage(voice, text)(ctx)
    calm, angry = ctx.segment_emotion[0], ctx.segment_emotion[1]
    assert calm.voice["neutral"] > 0.5 and angry.voice["anger"] > 0.9
    assert sum(calm.voice.values()) == pytest.approx(1.0, abs=1e-3)
    assert calm.text["joy"] == pytest.approx(0.9) and angry.text["anger"] == pytest.approx(0.9)
    # every word has both, and the word windows hear their own stretch
    w0 = ctx.word_emotion[0]
    assert len(w0) == len(ctx.stt_segments[0].words) and all(w.voice and w.text for w in w0)
    first, last = ctx.word_emotion[1][0], ctx.word_emotion[1][-1]
    assert first.voice["anger"] > last.voice["anger"]  # the loud part is the segment's start
    # the text window around "great" says joy; words far from it do not
    words0 = [w.text for w in ctx.stt_segments[0].words]
    assert w0[words0.index("great")].text["joy"] == pytest.approx(0.9)
    assert w0[words0.index("us")].text["joy"] == pytest.approx(0.05)
    spk0, spk1 = ctx.emotion_by_speaker["SPK_00"], ctx.emotion_by_speaker["SPK_01"]
    assert spk1.voice_top == "anger" and spk0.text_top == "joy"
    assert sum(spk0.voice_mix.values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(spk0.text_mix.values()) == pytest.approx(1.0, abs=1e-3)
    assert spk0.voice_top_share == {"anger": 0.0, "neutral": 1.0}
    assert spk0.text_words == 8 and spk1.voice_sec == pytest.approx(ctx.stt_segments[1].end_sec - 5.0)
    ov = ctx.emotion
    assert ov.voice_labels == ["anger", "neutral"] and ov.text_labels == ["joy", "anger", "neutral"]
    assert ov.text_thresholds == _FakeText.thresholds and ov.word_window_sec == 1.5
    assert ctx.pipeline_info.emotion.model == ctx.config.emotion.voice_model
    assert ctx.pipeline_info.text_emotion.model == ctx.config.emotion.text_model
    # each distinct text once
    assert len(text.seen) == len(set(text.seen))


def test_the_output_carries_the_emotion_of_segments_words_speakers_and_the_recording():
    ctx = _ctx([("SPK_00", "great to see you", 0.0, "en")])
    _stage(_FakeVoice(), _FakeText())(ctx)
    seg = assemble._transcript(ctx).segments[0]
    assert seg.emotion is not None and seg.emotion.text["joy"] == pytest.approx(0.9)
    assert all(w.emotion is not None for w in seg.words)
    spk = assemble._speaker(ctx, "SPK_00")
    assert spk.emotion is not None and spk.emotion.text_top == "joy"
    dumped = S.Segment.model_validate(seg.model_dump())
    assert dumped.words[0].emotion.voice is not None


def test_a_voice_label_at_its_language_s_tested_threshold_is_marked_sure():
    """Selective labels (schema 0.9.0): with the voice model's thresholds, segments and words at their language's
    threshold get voice_confident_at, and the overview lists each language heard with its test figures."""
    ctx = _ctx([("SPK_00", "this is great news for all of us", 0.0, "en-US"),
                ("SPK_01", "that was awful and I am upset", 5.0, "ko")], loud=[(5.0, 6.5)])
    voice = _FakeVoice()
    # calm: neutral at softmax([0.08, 0.5]) = 0.60, over en's 85 % threshold and under its 95 %
    voice.selective = {"format": E.THRESHOLDS_FORMAT, "targets": [0.95, 0.85], "tier_a_not_measurable": ["ko"],
                       "languages": {"en": {"tier": "A", "test_clips": 40, "top1": 0.7, "threshold_0.95": 0.999,
                                            "threshold_0.85": 0.5, "coverage_0.95": 0.1, "precision_0.95": 0.96,
                                            "coverage_0.85": 0.6, "precision_0.85": 0.86}}}
    _stage(voice, _FakeText())(ctx)
    assert ctx.segment_emotion[0].voice_confident_at == 0.85
    assert ctx.segment_emotion[1].voice_confident_at is None  # ko: no tests
    assert all(w.voice_confident_at == 0.85 for w in ctx.word_emotion[0])
    assert all(w.voice_confident_at is None for w in ctx.word_emotion[1])
    rows = ctx.emotion.voice_selective
    assert [r.language for r in rows] == ["en", "ko"] and rows[0].measured and rows[0].threshold_85 == 0.5
    assert not rows[1].measured and rows[1].tier == "A"
    assert ctx.emotion.voice_selective_method == M.SELECTIVE_METHOD
    seg = assemble._transcript(ctx).segments[0]
    assert seg.emotion.voice_confident_at == 0.85 and seg.words[0].emotion.voice_confident_at == 0.85
    # without thresholds nothing is marked
    ctx2 = _ctx([("SPK_00", "this is great news", 0.0, "en")])
    _stage(_FakeVoice(), _FakeText())(ctx2)
    assert ctx2.segment_emotion[0].voice_confident_at is None and ctx2.emotion.voice_selective == []
    assert ctx2.emotion.voice_selective_method is None


def test_one_model_alone_leaves_the_other_side_null():
    ctx = _ctx([("SPK_00", "great to see you", 0.0, "en")])
    ctx.config.emotion.voice_backend = "none"
    _stage(_FakeVoice(), _FakeText())(ctx)
    seg = ctx.segment_emotion[0]
    assert seg.voice is None and seg.text["joy"] == pytest.approx(0.9)
    assert all(w.voice is None and w.text for w in ctx.word_emotion[0])
    spk = ctx.emotion_by_speaker["SPK_00"]
    assert spk.voice_mix is None and spk.voice_sec == 0.0 and spk.text_top == "joy"
    assert ctx.emotion.voice_method is None and ctx.emotion.voice_labels == []
    assert ctx.pipeline_info.emotion is None


def test_voice_alone_without_a_transcript_gives_the_speakers_mix():
    ctx = _ctx([])
    ctx.diar_segments = [DiarSegment(0.0, 3.0, "SPK_00"), DiarSegment(4.0, 8.0, "SPK_01")]
    ctx.audio[round(4.0 * SR):round(8.0 * SR)] = 0.8
    st = _stage(_FakeVoice(), None)
    st(ctx)
    assert ctx.segment_emotion == {} and ctx.word_emotion == {}
    assert ctx.emotion_by_speaker["SPK_01"].voice_top == "anger"
    assert ctx.emotion_by_speaker["SPK_00"].text_mean is None
    assert ctx.emotion.voice_sec == pytest.approx(7.0)


def test_off_or_without_the_models_every_emotion_field_is_null(monkeypatch):
    ctx = _ctx([("SPK_00", "great to see you", 0.0, "en")])
    ctx.config.emotion.voice_backend = ctx.config.emotion.text_backend = "none"
    _stage(_FakeVoice(), _FakeText())(ctx)
    assert ctx.emotion is None and ctx.segment_emotion == {} and ctx.emotion_by_speaker == {}
    ctx.config.emotion.voice_backend = ctx.config.emotion.text_backend = "transformers"

    def missing(*a, **k):
        raise OSError("not cached")

    monkeypatch.setattr(E.VoiceEmotion, "load", classmethod(lambda cls, *a, **k: missing()))
    monkeypatch.setattr(E.TextEmotion, "load", classmethod(lambda cls, *a, **k: missing()))
    M.EmotionStage()(ctx)
    assert ctx.emotion is None
    assert [w.code for w in ctx.warnings] == ["BACKEND_FALLBACK", "BACKEND_FALLBACK"]


L7 = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
GOEMOTIONS = ("admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
              "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
              "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
              "remorse", "sadness", "surprise", "neutral")


def test_the_combined_plan_maps_both_models_onto_ekman_s_seven_or_is_none():
    plan = M.combine_plan(L7, GOEMOTIONS, True, 0.35)
    assert M.COMBINED_LABELS == L7 and [L7[i] for i in plan.voice_index] == list(L7)
    assert sorted(int(i) for g in plan.text_groups for i in g) == list(range(28))  # the 28 split among the 7
    happy = plan.text_groups[L7.index("happiness")]
    assert {GOEMOTIONS[i] for i in happy} >= {"joy", "amusement", "gratitude", "love"}
    assert plan.noisy_or and plan.voice_weight == 0.35
    # Aniemore's labels (enthusiasm, no surprise), a text model short of groups, or no weight: none
    aniemore = ("anger", "disgust", "enthusiasm", "fear", "happiness", "neutral", "sadness")
    assert M.combine_plan(aniemore, GOEMOTIONS, True, 0.35) is None
    assert M.combine_plan(L7, ("joy", "anger", "neutral"), True, 0.35) is None
    assert M.combine_plan(L7, GOEMOTIONS, True, None) is None
    # the voice's labels in any order, "joy" for happiness; a text model of the seven groups too
    mine = ("Joy", "surprise", "anger", "neutral", "fear", "sadness", "disgust")
    p = M.combine_plan(mine, ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"), False, 0.5)
    assert [mine[i] for i in p.voice_index] == ["anger", "disgust", "fear", "Joy", "neutral", "sadness", "surprise"]
    assert not p.noisy_or


def test_combined_is_the_softmax_of_the_weighted_log_probabilities():
    seven = M.combine_plan(L7, L7, False, 0.5)  # a softmax text model of the seven: each group its label
    v = np.array([0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1])
    t = np.array([0.1, 0.1, 0.1, 0.1, 0.4, 0.1, 0.1])
    # geometric means: happiness and neutral sqrt(0.04) = 0.2, the rest 0.1; normalised over 0.9
    np.testing.assert_allclose(M.combined(seven, v, t), [1 / 9, 1 / 9, 1 / 9, 2 / 9, 2 / 9, 1 / 9, 1 / 9])
    rng = np.random.default_rng(0)
    vs, ts = rng.dirichlet(np.ones(7), size=4), rng.uniform(0.01, 0.95, size=(4, 28))
    plan = M.combine_plan(L7, GOEMOTIONS, True, 0.35)
    both = M.combined(plan, vs, ts)
    np.testing.assert_allclose(both.sum(axis=1), 1.0)
    np.testing.assert_allclose(both[2], M.combined(plan, vs[2], ts[2]))  # a row alone is the same row
    voice_only = M.combine_plan(L7, GOEMOTIONS, True, 1.0)
    np.testing.assert_allclose(M.combined(voice_only, vs, ts), vs, rtol=1e-6)
    text_only = M.combine_plan(L7, GOEMOTIONS, True, 0.0)
    one = np.full(28, 0.01)
    one[GOEMOTIONS.index("amusement")] = 0.9  # the text says amusement: happiness, whatever the voice
    got = M.combined(text_only, vs[0], one)
    assert L7[int(np.argmax(got))] == "happiness" and got.max() > 0.85


class _FakeVoice7(_FakeVoice):
    """_FakeVoice with Ekman's seven: loud is anger, quiet neutral, the rest far behind."""

    labels = L7

    def probabilities(self, pooled, centre=None):
        a = 8 * pooled[:, 0]
        logits = torch.stack([a if lab == "anger" else torch.full_like(a, 0.5 if lab == "neutral" else -2.0)
                              for lab in L7], dim=1)
        return torch.softmax(logits, dim=-1).numpy()


class _FakeText7(_FakeText):
    """_FakeText's words on Ekman's seven (multi-label): 'great' -> joy, 'awful' -> anger."""

    labels = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")

    def probabilities(self, texts, *, batch_size=64, max_tokens=256):
        three = super().probabilities(texts, batch_size=batch_size, max_tokens=max_tokens)
        out = np.full((len(texts), 7), 0.02, dtype=np.float32)
        out[:, 3], out[:, 0], out[:, 4] = three[:, 0], three[:, 1], three[:, 2]
        return out


def test_segments_words_and_speakers_get_the_combined_probabilities_where_the_labels_map():
    ctx = _ctx([("SPK_00", "this is great news for all of us", 0.0, "en"),
                ("SPK_01", "that was awful and I am upset", 5.0, "en")], loud=[(5.0, 6.5)])
    _stage(_FakeVoice7(), _FakeText7())(ctx)
    calm, angry = ctx.segment_emotion[0], ctx.segment_emotion[1]
    assert list(calm.combined) == list(L7) and sum(calm.combined.values()) == pytest.approx(1.0, abs=1e-3)
    assert max(calm.combined, key=calm.combined.get) == "happiness"  # the words, the voice calm
    assert max(angry.combined, key=angry.combined.get) == "anger"  # both
    assert all(w.combined is not None for w in ctx.word_emotion[0])
    spk0 = ctx.emotion_by_speaker["SPK_00"]
    assert spk0.combined_top == "happiness" and sum(spk0.combined_mix.values()) == pytest.approx(1.0, abs=1e-3)
    ov = ctx.emotion
    assert ov.combined_labels == list(L7) and "weight 0.35" in ov.combined_method and ov.combined_mix
    # off: none of it
    ctx2 = _ctx([("SPK_00", "this is great news for all of us", 0.0, "en")])
    ctx2.config.emotion.combined_voice_weight = None
    _stage(_FakeVoice7(), _FakeText7())(ctx2)
    assert ctx2.segment_emotion[0].combined is None and ctx2.emotion_by_speaker["SPK_00"].combined_mix is None
    assert ctx2.emotion.combined_labels == [] and ctx2.emotion.combined_method is None


GO = ("anger", "annoyance", "disapproval", "disgust", "fear", "nervousness", "joy", "amusement", "excitement",
      "relief", "pride", "gratitude", "neutral", "sadness", "disappointment", "surprise", "confusion", "curiosity")


def _fam(fine_p):
    return {g: sum(p for f, p in zip(M.FINE_LABELS, fine_p, strict=True) if M.FINE_FAMILY[f] == g) for g in L7}


def test_fine_labels_split_each_family_and_sum_back_to_combined():
    assert len(M.FINE_LABELS) == 15 and set(M.FINE_FAMILY) == set(M.FINE_LABELS)
    assert set(M.FINE_FAMILY.values()) == set(L7)
    plan = M.combine_plan(L7, GO, True, 0.5)
    fp = M.fine_plan(plan, GO, 1.0, 4.0)
    fam = np.array([0.4, 0.05, 0.05, 0.3, 0.1, 0.05, 0.05])  # anger, disgust, fear, happiness, neutral ...
    t = np.full(len(GO), 0.05)
    f = M.fine(fp, fam, t, None)
    assert f.sum() == pytest.approx(1.0) and all(_fam(f)[g] == pytest.approx(p) for g, p in zip(L7, fam, strict=True))
    i = {lab: j for j, lab in enumerate(M.FINE_LABELS)}
    # no text lean, no arousal: annoyance (annoyance + disapproval) a little over anger
    assert f[i["annoyance"]] > f[i["anger"]]
    # loud and high for this speaker: rage over irritation; quiet: irritation
    hot, cold = M.fine(fp, fam, t, 1.5), M.fine(fp, fam, t, -1.5)
    assert hot[i["anger"]] > hot[i["annoyance"]] and cold[i["annoyance"]] > cold[i["anger"]]
    assert hot[i["excitement"]] > cold[i["excitement"]] and cold[i["relief"]] > hot[i["relief"]]
    # the words decide where they are clear
    t2 = t.copy()
    t2[GO.index("pride")] = 0.9
    assert M.fine_top(M.fine(fp, np.array([0.05, 0.05, 0.05, 0.7, 0.05, 0.05, 0.05]), t2, 0.0)) == "pride"
    # a laugh: amusement
    laugh = M.fine(fp, np.array([0.05, 0.05, 0.05, 0.7, 0.05, 0.05, 0.05]), t, 0.0, laughter=0.9)
    assert M.fine_top(laugh) == "amusement"
    # the top family's top label, not the fine argmax: happiness split five ways beats anger split in two
    split = np.zeros(15)
    split[[i["joy"], i["excitement"], i["amusement"], i["relief"], i["pride"]]] = 0.11
    split[[i["anger"], i["annoyance"]]] = [0.25, 0.2]
    assert M.fine_top(split) == "joy"
    # a text model of seven: a family is split by arousal and laughter alone
    fp7 = M.fine_plan(M.combine_plan(L7, L7, True, 0.5), L7, 1.0, 4.0)
    f7 = M.fine(fp7, fam, np.full(7, 0.1), 1.0)
    assert f7[i["anger"]] > f7[i["annoyance"]] and _fam(f7)["anger"] == pytest.approx(0.4)


def test_the_voices_fine_heads_split_a_family_and_leave_the_families_alone():
    i = {lab: j for j, lab in enumerate(M.FINE_LABELS)}
    plan = M.combine_plan(L7, GO, True, 0.5)
    vlab = list(reversed(M.FINE_LABELS))  # the voice's own order
    fp = M.fine_plan(plan, GO, 1.0, 4.0, vlab, 1.0)
    assert fp.voice_index is not None and [vlab[j] for j in fp.voice_index] == list(M.FINE_LABELS)
    fam = np.array([0.4, 0.05, 0.05, 0.3, 0.1, 0.05, 0.05])
    t = np.full(len(GO), 0.05)
    v = np.full(15, 0.02)
    v[vlab.index("anger")] = 0.7  # the voice hears rage, the words say nothing
    with_v, without = M.fine(fp, fam, t, None, voice_fine=v), M.fine(fp, fam, t, None)
    assert with_v[i["anger"]] > with_v[i["annoyance"]] and without[i["annoyance"]] > without[i["anger"]]
    assert all(_fam(with_v)[g] == pytest.approx(p) for g, p in zip(L7, fam, strict=True))
    # weight 0, or fine labels that are not FINE_LABELS: as without
    assert np.allclose(M.fine(M.fine_plan(plan, GO, 1.0, 4.0, vlab, 0.0), fam, t, None, voice_fine=v), without)
    other = M.fine_plan(plan, GO, 1.0, 4.0, [*vlab[:-1], "boredom"], 1.0)
    assert other.voice_index is None and np.allclose(M.fine(other, fam, t, None, voice_fine=v), without)


def test_span_arousal_reads_a_stretch_against_the_speakers_own_baseline():
    ctx = Context(config=Config.model_free(), input_path=Path("x.mp3"))
    ctx.frame_sec = 0.01
    f0 = np.full(1000, 150.0)
    f0[500:700] = 220.0  # 5-7 s: higher pitch
    f0[900:] = np.nan  # 9-10 s: unvoiced
    ctx.f0_track_hz = [None if np.isnan(v) else float(v) for v in f0]
    ctx.intensity_track_db = [70.0] * 500 + [78.0] * 200 + [70.0] * 300
    ctx.syllable_nuclei_sec = [x / 4 for x in range(40)]  # 4 a second
    st = float(12 * np.log2(150 / 27.5))
    ctx.affect_by_speaker["A"] = S.Affect(baseline=S.AffectBaseline(
        f0_median_semitones=st, f0_mad_semitones=1.0, intensity_median_db=70.0, intensity_mad_db=2.0,
        rate_median_syl_per_sec=4.0, rate_mad_syl_per_sec=0.5))
    ar = M.SpanArousal(ctx)
    calm, hot = ar("A", 1.0, 3.0), ar("A", 5.2, 6.8)
    assert calm == pytest.approx(0.0, abs=0.2) and hot > 2.0
    assert ar("A", 9.1, 9.9) is None and ar("B", 1.0, 3.0) is None  # unvoiced; no baseline


def test_segments_words_and_speakers_get_fine_labels_inside_the_combined_families():
    ctx = _ctx([("SPK_00", "this is great news for all of us", 0.0, "en"),
                ("SPK_01", "that was awful and I am upset", 5.0, "en")], loud=[(5.0, 6.5)])
    ctx.audio_events = S.AudioEvents(window_sec=1.0, hop_sec=0.5, events=[
        S.AudioEvent(start_sec=1.0, end_sec=2.0, type="laughter", confidence=0.9, speakers_active=["SPK_00"])])
    _stage(_FakeVoice7(), _FakeText7())(ctx)
    for g in (0, 1):
        e = ctx.segment_emotion[g]
        assert list(e.fine) == list(M.FINE_LABELS)
        assert all(_fam(list(e.fine.values()))[k] == pytest.approx(v, abs=2e-3) for k, v in e.combined.items())
    assert M.fine_top(list(ctx.segment_emotion[0].fine.values())) == "amusement"  # happy words and a laugh
    assert all(w.fine is not None for w in ctx.word_emotion[0])
    spk0 = ctx.emotion_by_speaker["SPK_00"]
    assert spk0.fine_top == "amusement" and sum(spk0.fine_mix.values()) == pytest.approx(1.0, abs=1e-3)
    ov = ctx.emotion
    assert ov.fine_labels == list(M.FINE_LABELS) and ov.fine_family == M.FINE_FAMILY and "laughter" in ov.fine_method
    ctx2 = _ctx([("SPK_00", "this is great news for all of us", 0.0, "en")])
    ctx2.config.emotion.fine_labels = False
    _stage(_FakeVoice7(), _FakeText7())(ctx2)
    assert ctx2.segment_emotion[0].fine is None and ctx2.segment_emotion[0].combined is not None
    assert ctx2.emotion.fine_labels == [] and ctx2.emotion.fine_method is None and ctx2.emotion.fine_family is None


class _FakeFineVoice(_FakeVoice7):
    """_FakeVoice7 with a speaker head and fine heads that hear pride (centred speakers only)."""

    speaker_norm = True
    speaker_min_sec = 1.0
    speaker_shrink_sec = 1.0
    fine_labels = tuple(reversed(M.FINE_LABELS))

    def fine_probabilities(self, pooled, centre):
        if centre is None:
            return None
        p = np.full((len(pooled), 15), 0.01)
        p[:, self.fine_labels.index("pride")] = 0.86
        return p / p.sum(1, keepdims=True)


def test_the_voices_fine_heads_split_the_families_of_segments_and_words():
    segs = [("SPK_00", "this is great news for all of us", 0.0, "en")]
    ctx = _ctx(segs)
    _stage(_FakeFineVoice(), _FakeText7())(ctx)
    e = ctx.segment_emotion[0]
    assert M.fine_top(list(e.fine.values())) == "pride"
    assert all(_fam(list(e.fine.values()))[k] == pytest.approx(v, abs=2e-3) for k, v in e.combined.items())
    assert all(M.fine_top(list(w.fine.values())) == "pride" for w in ctx.word_emotion[0] if w.combined["happiness"] > 0.5)
    assert "fine heads" in ctx.emotion.fine_method
    ctx2 = _ctx(segs)
    ctx2.config.emotion.fine_voice_weight = 0.0
    _stage(_FakeFineVoice(), _FakeText7())(ctx2)
    assert M.fine_top(list(ctx2.segment_emotion[0].fine.values())) != "pride"
    assert "fine heads" not in ctx2.emotion.fine_method
    assert ctx2.segment_emotion[0].combined == e.combined


def test_labels_that_do_not_map_or_one_model_alone_give_no_combined():
    ctx = _ctx([("SPK_00", "great to see you", 0.0, "en")])
    _stage(_FakeVoice(), _FakeText())(ctx)  # anger / neutral voice: not the seven
    assert ctx.segment_emotion[0].combined is None and ctx.emotion.combined_labels == []
    ctx = _ctx([("SPK_00", "great to see you", 0.0, "en")])
    ctx.config.emotion.text_backend = "none"
    _stage(_FakeVoice7(), _FakeText7())(ctx)
    assert ctx.segment_emotion[0].combined is None and ctx.emotion.combined_method is None


def test_release_late_lets_the_loaded_models_go():
    st = _stage(object(), object())
    st.release_late()
    assert st._voice is None and st._text is None and st._voice_key is None and st._text_key is None


def test_voice_min_over_max_is_rejected():
    with pytest.raises(ValueError):
        EmotionConfig(voice_min_sec=30.0, voice_max_sec=20.0)


def test_a_head_of_neither_kind_is_refused(tmp_path):
    from safetensors.torch import save_file

    save_file({"encoder.w": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text('{"model_type": "wav2vec2", "id2label": {"0": "a"}}', encoding="utf-8")
    with pytest.raises(E.LOAD_ERRORS):
        E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)


def _tiny_mix_model(tmp_path, labels=("anger", "neutral", "sadness")):
    """A tiny random wav2vec2 encoder saved with a layer-mix head (emo_finetune.py's export)."""
    transformers = pytest.importorskip("transformers")
    import json

    from safetensors.torch import save_file

    cfg = transformers.Wav2Vec2Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                                      intermediate_size=32, conv_dim=(8, 8), conv_kernel=(10, 3),
                                      conv_stride=(5, 2), num_conv_pos_embeddings=4,
                                      num_conv_pos_embedding_groups=2)
    torch.manual_seed(0)
    transformers.Wav2Vec2Model(cfg).save_pretrained(tmp_path, safe_serialization=True)
    transformers.Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, do_normalize=True,
                                          return_attention_mask=True).save_pretrained(tmp_path)
    g = torch.Generator().manual_seed(1)
    head = {"mix": torch.randn(3, generator=g), "norm.weight": torch.ones(16), "norm.bias": torch.zeros(16),
            "fc.weight": torch.randn(8, 16, generator=g), "fc.bias": torch.zeros(8),
            "out.weight": torch.randn(len(labels), 8, generator=g), "out.bias": torch.zeros(len(labels))}
    save_file(head, str(tmp_path / "head.safetensors"))
    (tmp_path / "emotion_head.json").write_text(json.dumps(
        {"format": E.MIX_FORMAT, "labels": list(labels), "layers": 3, "hidden": 8}), encoding="utf-8")
    return head


def test_a_layer_mix_head_reads_the_mix_of_every_hidden_state(tmp_path):
    import torch.nn.functional as F

    head = _tiny_mix_model(tmp_path)
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    assert m.layer_mix and m.labels == ["anger", "neutral", "sadness"]
    clip = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1
    frames = m.frames(clip, SR)
    x = m.extractor(clip, sampling_rate=SR, return_tensors="pt")["input_values"]
    with torch.no_grad():
        hs = m.encoder(input_values=x, output_hidden_states=True).hidden_states
    w = torch.softmax(head["mix"], 0)
    want = sum(w[i] * hs[i][0] for i in range(3))
    assert frames.shape == want.shape and torch.allclose(frames, want, atol=1e-5)
    p = m.probabilities(frames.mean(0, keepdim=True))
    z = F.gelu(F.linear(F.layer_norm(want.mean(0, keepdim=True), (16,)), head["fc.weight"], head["fc.bias"]))
    assert np.allclose(p, torch.softmax(F.linear(z, head["out.weight"]), -1).numpy(), atol=1e-5)
    assert abs(float(p.sum()) - 1) < 1e-5


def test_a_frozen_encoder_head_standardises_each_hidden_state_before_the_mix(tmp_path):
    from safetensors.torch import load_file, save_file

    _tiny_mix_model(tmp_path)
    head = load_file(str(tmp_path / "head.safetensors"))
    g = torch.Generator().manual_seed(2)
    head["layer_mu"], head["layer_sd"] = torch.randn(3, 16, generator=g), torch.rand(3, 16, generator=g) + 0.5
    save_file(head, str(tmp_path / "head.safetensors"))
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    clip = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1
    x = m.extractor(clip, sampling_rate=SR, return_tensors="pt")["input_values"]
    with torch.no_grad():
        hs = m.encoder(input_values=x, output_hidden_states=True).hidden_states
    w = torch.softmax(head["mix"], 0)
    want = sum(w[i] * (hs[i][0] - head["layer_mu"][i]) / head["layer_sd"][i] for i in range(3))
    assert torch.allclose(m.frames(clip, SR), want, atol=1e-5)


def test_a_layer_mix_head_of_another_format_or_size_is_refused(tmp_path):
    import json

    _tiny_mix_model(tmp_path, labels=("anger", "neutral"))  # 3 outputs written below, 2 labels
    from safetensors.torch import load_file, save_file

    h = load_file(str(tmp_path / "head.safetensors"))
    h["out.weight"], h["out.bias"] = torch.zeros(3, 8), torch.zeros(3)
    save_file(h, str(tmp_path / "head.safetensors"))
    with pytest.raises(E.LOAD_ERRORS):
        E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    (tmp_path / "emotion_head.json").write_text(json.dumps({"format": "other", "labels": ["a"]}), encoding="utf-8")
    with pytest.raises(E.LOAD_ERRORS):
        E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)


class _FakeNormVoice(_FakeVoice):
    """_FakeVoice with a speaker-normalised head: centred on the speaker, a loudness above the
    speaker's own mean reads as anger."""

    speaker_norm = True
    speaker_min_sec = 4.0
    speaker_shrink_sec = 1.0

    def __init__(self):
        super().__init__()
        self.centres = []

    def probabilities(self, pooled, centre=None):
        if centre is None:
            return super().probabilities(pooled)
        self.centres.append(float(centre[0, 0]))
        d = pooled[:, 0] - centre[0, 0]
        logits = torch.stack([40 * d, torch.zeros_like(d)], dim=1)
        return torch.softmax(logits, dim=-1).numpy()


def test_a_speaker_with_enough_speech_is_read_against_their_own_voice():
    # SPK_00 is loud throughout (a loud voice, not anger), with one louder stretch; SPK_01 speaks too little
    segs = [("SPK_00", "one two three four five six", 0.0, "en"), ("SPK_00", "seven eight nine ten", 3.0, "en"),
            ("SPK_00", "and now I shout it", 6.0, "en"), ("SPK_01", "short", 9.5, "en")]
    ctx = _ctx(segs, seconds=12, loud=[(0.0, 8.5)])
    ctx.audio[round(6.0 * SR):round(8.0 * SR)] = 0.95
    voice = _FakeNormVoice()
    _stage(voice, None)(ctx)
    plain = [_FakeVoice().probabilities(torch.tensor([[0.8, 1.0]]))[0, 0]]
    assert plain[0] > 0.99  # the plain head calls a loud voice angry
    assert ctx.segment_emotion[0].voice["anger"] < 0.5  # against SPK_00's own mean: not anger
    assert ctx.segment_emotion[2].voice["anger"] > 0.9  # louder than they usually are: anger
    # SPK_00 speaks 5.76 s, SPK_01 0.32 s; the recording weighs 1 s in each centre
    s0, s1 = ctx.emotion_by_speaker["SPK_00"], ctx.emotion_by_speaker["SPK_01"]
    assert s0.voice_centre == "speaker" and s0.voice_centre_own == pytest.approx(5.76 / 6.76, abs=1e-3)
    assert s1.voice_centre == "recording" and s1.voice_centre_own == pytest.approx(0.32 / 1.32, abs=1e-3)
    own, whole = (0.8 + 0.8 + 0.95) / 3, (0.8 + 0.8 + 0.95 + 0.01) / 4  # the units' pooled loudness
    w = 5.76 / 6.76
    assert voice.centres[0] == pytest.approx(w * own + (1 - w) * whole, abs=1e-3)
    ov = ctx.emotion.voice_speaker_norm
    assert "own mean" in ov and "4 s" in ov and "1 s" in ov
    words = ctx.word_emotion[2]
    assert all(w.voice is not None for w in words) and len(voice.centres) >= 4
    # off: everyone plain
    ctx2 = _ctx(segs, seconds=12, loud=[(0.0, 8.5)])
    ctx2.config.emotion.speaker_norm = "off"
    _stage(_FakeNormVoice(), None)(ctx2)
    assert ctx2.segment_emotion[0].voice["anger"] > 0.99
    assert ctx2.emotion_by_speaker["SPK_00"].voice_centre is None
    assert ctx2.emotion.voice_speaker_norm is None
    # a recording with less speech than the model's figure: the plain head for everyone
    ctx3 = _ctx(segs, seconds=12, loud=[(0.0, 8.5)])
    ctx3.config.emotion.speaker_norm_min_sec = 60.0
    _stage(_FakeNormVoice(), None)(ctx3)
    assert ctx3.segment_emotion[0].voice["anger"] > 0.99
    assert {ctx3.emotion_by_speaker[s].voice_centre for s in ("SPK_00", "SPK_01")} == {None}
    assert ctx3.emotion_by_speaker["SPK_00"].voice_centre_own is None
    assert "60 s" in ctx3.emotion.voice_speaker_norm


def test_the_recording_weighs_shrink_sec_in_each_speakers_centre():
    segs = [("SPK_00", "one two three four five six", 0.0, "en"), ("SPK_00", "seven eight nine ten", 3.0, "en"),
            ("SPK_00", "and now I shout it", 6.0, "en"), ("SPK_01", "short", 9.5, "en")]
    # 10 s: SPK_00's 5.76 s weigh less than the recording's, and the loud voice reads as anger again
    ctx = _ctx(segs, seconds=12, loud=[(0.0, 8.5)])
    ctx.config.emotion.speaker_norm_shrink_sec = 10.0
    _stage(_FakeNormVoice(), None)(ctx)
    s0 = ctx.emotion_by_speaker["SPK_00"]
    assert s0.voice_centre == "recording" and s0.voice_centre_own == pytest.approx(5.76 / 15.76, abs=1e-3)
    assert ctx.segment_emotion[0].voice["anger"] > 0.9
    # 0 s: everyone against their own mean only
    ctx2 = _ctx(segs, seconds=12, loud=[(0.0, 8.5)])
    ctx2.config.emotion.speaker_norm_shrink_sec = 0.0
    voice = _FakeNormVoice()
    _stage(voice, None)(ctx2)
    assert {ctx2.emotion_by_speaker[s].voice_centre_own for s in ("SPK_00", "SPK_01")} == {1.0}
    assert ctx2.emotion_by_speaker["SPK_01"].voice_centre == "speaker"
    assert sorted({round(c, 3) for c in voice.centres}) == [0.01, 0.8]  # each one's own loudness


def test_a_model_without_a_speaker_head_leaves_the_flags_null():
    ctx = _ctx([("SPK_00", "great to see you", 0.0, "en")])
    _stage(_FakeVoice(), None)(ctx)
    assert ctx.emotion_by_speaker["SPK_00"].voice_centre is None
    assert ctx.emotion.voice_speaker_norm is None


def _tiny_whisper_mix_model(tmp_path, labels=("anger", "neutral")):
    transformers = pytest.importorskip("transformers")
    import json

    from safetensors.torch import save_file
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    cfg = transformers.WhisperConfig(num_mel_bins=80, d_model=16, encoder_layers=2, decoder_layers=1,
                                     encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                                     decoder_ffn_dim=32, max_source_positions=1500)
    torch.manual_seed(0)
    WhisperEncoder(cfg).save_pretrained(tmp_path, safe_serialization=True)
    transformers.WhisperFeatureExtractor(feature_size=80).save_pretrained(tmp_path)
    g = torch.Generator().manual_seed(2)
    head = {"mix": torch.randn(3, generator=g), "norm.weight": torch.ones(16), "norm.bias": torch.zeros(16),
            "fc.weight": torch.randn(8, 16, generator=g), "fc.bias": torch.zeros(8),
            "out.weight": torch.randn(len(labels), 8, generator=g), "out.bias": torch.zeros(len(labels))}
    save_file(head, str(tmp_path / "head.safetensors"))
    spk = {"mu": torch.zeros(16), "sd": torch.ones(16), "norm.weight": torch.ones(16), "norm.bias": torch.zeros(16),
           "fc.weight": torch.randn(8, 16, generator=g), "fc.bias": torch.zeros(8),
           "out.weight": torch.randn(len(labels), 8, generator=g), "out.bias": torch.zeros(len(labels))}
    save_file(spk, str(tmp_path / "head_spk.safetensors"))
    (tmp_path / "emotion_head.json").write_text(json.dumps(
        {"format": E.MIX_FORMAT, "labels": list(labels), "encoder": "whisper",
         "speaker_norm": {"head": "head_spk.safetensors", "min_sec": 12.0}}), encoding="utf-8")


def test_a_whisper_encoder_model_hears_the_clip_at_its_own_length(tmp_path):
    _tiny_whisper_mix_model(tmp_path)
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    assert m.whisper and m.layer_mix and m.speaker_norm and m.speaker_min_sec == 12.0 and m.speaker_shrink_sec == 10.0
    clip = np.random.default_rng(1).standard_normal(SR * 2).astype(np.float32) * 0.1
    frames = m.frames(clip, SR)
    assert frames.shape == (100, 16)  # 2 s at 50 frames a second, not 30 s
    pooled = frames.mean(0, keepdim=True)
    p = m.probabilities(pooled)
    q = m.probabilities(pooled, pooled * 0.5)
    assert p.shape == q.shape == (1, 2) and abs(float(q.sum()) - 1) < 1e-5 and not np.allclose(p, q)
    # the hidden states match transformers' own encoder on the same frames (positions cut, not padded)
    feats = m.extractor(clip, sampling_rate=SR, return_tensors="pt", padding="longest")["input_features"]
    with torch.no_grad():
        hs = E.whisper_states(m.encoder, feats)
    assert len(hs) == 3 and hs[0].shape == (1, 100, 16)


def test_several_speaker_heads_give_the_mean_of_their_log_probabilities(tmp_path):
    """emo-voice-v2: speaker_norm's "heads" lists heads on the same centred vector; the model's
    probabilities are the softmax of their mean log-probability (one head: as before)."""
    import json

    from safetensors.torch import save_file

    _tiny_whisper_mix_model(tmp_path)
    g = torch.Generator().manual_seed(5)
    save_file({"mu": torch.zeros(16), "sd": torch.ones(16), "norm.weight": torch.ones(16), "norm.bias": torch.zeros(16),
               "fc.weight": torch.randn(8, 16, generator=g), "fc.bias": torch.zeros(8),
               "out.weight": torch.randn(2, 8, generator=g), "out.bias": torch.zeros(2)},
              str(tmp_path / "head_spk2.safetensors"))
    meta_path = tmp_path / "emotion_head.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def load(norm):
        meta_path.write_text(json.dumps({**meta, "speaker_norm": norm}), encoding="utf-8")
        return E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)

    a, b = load({"head": "head_spk.safetensors"}), load({"heads": ["head_spk2.safetensors"]})
    both = load({"heads": ["head_spk.safetensors", "head_spk2.safetensors"], "min_sec": 12.0})
    assert both.speaker_norm and both.speaker_min_sec == 12.0
    pooled = torch.randn(3, 16, generator=g)
    centre = pooled.mean(0, keepdim=True) * 0.5
    pa, pb, pab = (m.probabilities(pooled, centre) for m in (a, b, both))
    lp = (np.log(pa) + np.log(pb)) / 2
    want = np.exp(lp) / np.exp(lp).sum(1, keepdims=True)
    assert np.allclose(pab, want, atol=1e-5) and not np.allclose(pa, pb)
    assert np.allclose(a.probabilities(pooled), both.probabilities(pooled))  # the plain head is the same
    with pytest.raises(OSError, match="missing"):
        load({"heads": ["head_spk.safetensors", "head_spk3.safetensors"]})
    # head_weights (emo-voice-v3): the weighted mean of the log-probabilities; equal weights are the plain mean
    heavy = load({"heads": ["head_spk.safetensors", "head_spk2.safetensors"], "head_weights": [1, 3]})
    lp = (np.log(pa) + 3 * np.log(pb)) / 4
    assert np.allclose(heavy.probabilities(pooled, centre), np.exp(lp) / np.exp(lp).sum(1, keepdims=True), atol=1e-5)
    even = load({"heads": ["head_spk.safetensors", "head_spk2.safetensors"], "head_weights": [2, 2]})
    assert np.allclose(even.probabilities(pooled, centre), pab, atol=1e-5)
    for bad in ([1], [1, 0], [1, -2]):
        with pytest.raises(ValueError, match="head_weights"):
            load({"heads": ["head_spk.safetensors", "head_spk2.safetensors"], "head_weights": bad})


def _fine_head(path, n_out, seed):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    save_file({"mu": torch.zeros(16), "sd": torch.ones(16), "norm.weight": torch.ones(16), "norm.bias": torch.zeros(16),
               "fc.weight": torch.randn(8, 16, generator=g), "fc.bias": torch.zeros(8),
               "out.weight": torch.randn(n_out, 8, generator=g), "out.bias": torch.zeros(n_out)}, str(path))


def test_fine_heads_give_fifteen_label_probabilities_on_the_centred_vector_only(tmp_path):
    """speaker_norm's fine_heads: heads over fine_labels on the speaker-centred vector, the mean
    of their log-probabilities; the model's own labels and probabilities are unchanged."""
    import json

    _tiny_whisper_mix_model(tmp_path)
    _fine_head(tmp_path / "head_fine.safetensors", 15, 7)
    _fine_head(tmp_path / "head_fine2.safetensors", 15, 8)
    _fine_head(tmp_path / "head_fine3.safetensors", 3, 9)
    meta_path = tmp_path / "emotion_head.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fl = list(M.FINE_LABELS)

    def load(extra):
        meta_path.write_text(json.dumps({**meta, "speaker_norm": {**meta["speaker_norm"], **extra}}), encoding="utf-8")
        return E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)

    plain = load({})
    assert plain.fine_labels == [] and plain.fine_probabilities(torch.zeros(1, 16), torch.zeros(1, 16)) is None
    a = load({"fine_heads": ["head_fine.safetensors"], "fine_labels": fl})
    b = load({"fine_heads": ["head_fine2.safetensors"], "fine_labels": fl})
    ab = load({"fine_heads": ["head_fine.safetensors", "head_fine2.safetensors"], "fine_labels": fl})
    g = torch.Generator().manual_seed(4)
    pooled = torch.randn(3, 16, generator=g)
    centre = pooled.mean(0, keepdim=True) * 0.5
    pa, pb, pab = (m.fine_probabilities(pooled, centre) for m in (a, b, ab))
    assert pab.shape == (3, 15) and np.allclose(pab.sum(1), 1, atol=1e-5)
    lp = (np.log(pa) + np.log(pb)) / 2
    assert np.allclose(pab, np.exp(lp) / np.exp(lp).sum(1, keepdims=True), atol=1e-5)
    assert ab.fine_labels == fl and ab.fine_probabilities(pooled, None) is None
    assert ab.labels == plain.labels and np.allclose(ab.probabilities(pooled, centre), plain.probabilities(pooled, centre))
    with pytest.raises(ValueError, match="outputs"):
        load({"fine_heads": ["head_fine3.safetensors"], "fine_labels": fl})
    with pytest.raises(ValueError, match="fine_labels"):
        load({"fine_heads": ["head_fine.safetensors"]})
    with pytest.raises(OSError, match="missing"):
        load({"fine_heads": ["head_fine9.safetensors"], "fine_labels": fl})


def test_an_ensemble_has_fine_heads_only_when_every_member_has_them(tmp_path):
    import json

    _tiny_ensemble(tmp_path)
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    assert m.fine_labels == [] and m.fine_probabilities(torch.zeros(1, 32), torch.zeros(1, 32)) is None
    # member b (Whisper) given fine heads, a has none: still none; both: their weighted mix
    fl = list(M.FINE_LABELS)
    _fine_head(tmp_path / "b" / "head_fine.safetensors", 15, 3)
    mb = tmp_path / "b" / "emotion_head.json"
    meta = json.loads(mb.read_text(encoding="utf-8"))
    meta["speaker_norm"] = {**meta["speaker_norm"], "fine_heads": ["head_fine.safetensors"], "fine_labels": fl}
    mb.write_text(json.dumps(meta), encoding="utf-8")
    assert E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True).fine_labels == []
    two = tmp_path / "two"
    two.mkdir()
    for name in ("b", "c"):
        (two / name).mkdir()
        for f in (tmp_path / "b").iterdir():
            (two / name / f.name).write_bytes(f.read_bytes())
    _fine_head(two / "c" / "head_fine.safetensors", 15, 6)
    (two / E.ENSEMBLE_FILE).write_text(json.dumps({"format": E.ENSEMBLE_FORMAT, "members": [
        {"model": "b", "weight": 1.0}, {"model": "c", "weight": 3.0}]}), encoding="utf-8")
    m2 = E.VoiceEmotion.load(str(two), device="cpu", cache_dir=two, offline=True)
    assert m2.fine_labels == fl
    g = torch.Generator().manual_seed(2)
    pooled = torch.randn(2, 32, generator=g)
    centre = pooled.mean(0, keepdim=True) * 0.3
    pb = m2.members[0].fine_probabilities(pooled[:, :16], centre[:, :16])
    pc = m2.members[1].fine_probabilities(pooled[:, 16:], centre[:, 16:])
    lp = (np.log(np.maximum(pb, 1e-12)) + 3 * np.log(np.maximum(pc, 1e-12))) / 4  # the ensemble clamps as for its labels
    assert np.allclose(m2.fine_probabilities(pooled, centre), np.exp(lp) / np.exp(lp).sum(1, keepdims=True), atol=1e-6)


def test_a_whisper_head_of_the_frozen_encoder_hears_the_clip_padded_to_30_s(tmp_path):
    import json

    _tiny_whisper_mix_model(tmp_path)
    meta = json.loads((tmp_path / "emotion_head.json").read_text(encoding="utf-8"))
    (tmp_path / "emotion_head.json").write_text(json.dumps({**meta, "whisper_input": "padded"}), encoding="utf-8")
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    assert m.whisper_padded
    clip = np.random.default_rng(1).standard_normal(SR * 2).astype(np.float32) * 0.1
    frames = m.frames(clip, SR)
    feats = m.extractor(clip, sampling_rate=SR, return_tensors="pt")["input_features"]  # 30 s
    with torch.no_grad():
        hs = m.encoder(feats, output_hidden_states=True).hidden_states
    w = torch.softmax(m.head["mix"], 0)
    want = sum(w[i] * hs[i][0, :100] for i in range(3))  # the clip's own 100 frames of the 1500
    assert frames.shape == (100, 16) and torch.allclose(frames, want, atol=1e-5)


def _tiny_ensemble(tmp_path, weights=(1.0, 2.0)):
    import json

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _tiny_mix_model(tmp_path / "a", labels=("anger", "neutral"))
    _tiny_whisper_mix_model(tmp_path / "b", labels=("anger", "neutral"))
    (tmp_path / E.ENSEMBLE_FILE).write_text(json.dumps({"format": E.ENSEMBLE_FORMAT, "members": [
        {"model": "a", "weight": weights[0]}, {"model": "b", "weight": weights[1]}]}), encoding="utf-8")


def test_an_ensemble_hears_the_clip_with_every_member_and_mixes_their_log_probabilities(tmp_path):
    _tiny_ensemble(tmp_path)
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    assert isinstance(m, E.VoiceEnsemble) and m.labels == ["anger", "neutral"] and m.hidden_size == 32
    assert not m.speaker_norm  # member a has no speaker head
    clip = np.random.default_rng(3).standard_normal(SR).astype(np.float32) * 0.1
    a, b = (x.frames(clip, SR) for x in m.members)
    assert a.shape[0] > b.shape[0] == 50  # wav2vec2's tiny convs give far more frames than Whisper's 50 a second
    frames = m.frames(clip, SR)
    assert frames.shape == (50, 32) and torch.allclose(frames[:, 16:], b)
    pooled = frames.mean(0, keepdim=True)
    pa, pb = m.members[0].probabilities(pooled[:, :16]), m.members[1].probabilities(pooled[:, 16:])
    lp = (np.log(pa) + 2 * np.log(pb)) / 3
    want = np.exp(lp) / np.exp(lp).sum(-1, keepdims=True)
    assert np.allclose(m.probabilities(pooled), want, atol=1e-6)


def test_an_ensemble_member_outside_its_folder_is_refused(tmp_path):
    import json

    _tiny_ensemble(tmp_path)
    (tmp_path / E.ENSEMBLE_FILE).write_text(json.dumps({"format": E.ENSEMBLE_FORMAT, "members": [
        {"model": "../a"}]}), encoding="utf-8")
    with pytest.raises(E.LOAD_ERRORS):
        E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)


def _tiny_w2vbert_mix_model(tmp_path, labels=("anger", "neutral")):
    transformers = pytest.importorskip("transformers")
    import json

    from safetensors.torch import save_file

    cfg = transformers.Wav2Vec2BertConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                                          intermediate_size=32, output_hidden_size=16, conv_depthwise_kernel_size=5,
                                          feature_projection_input_dim=160, add_adapter=False)
    torch.manual_seed(0)
    transformers.Wav2Vec2BertModel(cfg).save_pretrained(tmp_path, safe_serialization=True)
    transformers.SeamlessM4TFeatureExtractor().save_pretrained(tmp_path)
    g = torch.Generator().manual_seed(3)
    head = {"mix": torch.randn(3, generator=g), "norm.weight": torch.ones(16), "norm.bias": torch.zeros(16),
            "fc.weight": torch.randn(8, 16, generator=g), "fc.bias": torch.zeros(8),
            "out.weight": torch.randn(len(labels), 8, generator=g), "out.bias": torch.zeros(len(labels))}
    save_file(head, str(tmp_path / "head.safetensors"))
    (tmp_path / "emotion_head.json").write_text(json.dumps(
        {"format": E.MIX_FORMAT, "labels": list(labels), "encoder": "w2vbert"}), encoding="utf-8")


@pytest.mark.parametrize("kind", ["masked", "padded", "same_length"])
def test_clips_heard_in_batches_get_the_frames_they_get_alone(tmp_path, kind):
    import json

    if kind == "masked":
        _tiny_w2vbert_mix_model(tmp_path)
    else:
        _tiny_whisper_mix_model(tmp_path)
        if kind == "padded":
            meta = json.loads((tmp_path / "emotion_head.json").read_text(encoding="utf-8"))
            (tmp_path / "emotion_head.json").write_text(json.dumps({**meta, "whisper_input": "padded"}),
                                                        encoding="utf-8")
    m = E.VoiceEmotion.load(str(tmp_path), device="cpu", cache_dir=tmp_path, offline=True)
    assert m._batch_kind() == kind
    rng = np.random.default_rng(5)
    lengths = [SR, round(1.37 * SR), SR, round(2.6 * SR), round(0.43 * SR), SR, round(1.37 * SR)]
    clips = [rng.standard_normal(n).astype(np.float32) * 0.1 for n in lengths]
    alone = [m.frames(c, SR) for c in clips]
    together = m.frames_many(clips, SR, batch_sec=4.0)  # small batches: several groups
    for a, b in zip(alone, together, strict=True):
        assert a.shape == b.shape and torch.allclose(a, b, atol=1e-4)
    # an ensemble hears them in batches too, member by member
    ens = E.VoiceEnsemble([m, m], [1.0, 1.0])
    for a, b in zip(alone, ens.frames_many(clips, SR), strict=True):
        assert torch.allclose(torch.cat([a, a], dim=1), b, atol=1e-4)


def test_the_voice_pieces_go_to_frames_many_when_the_model_has_it():
    class _Many(_FakeVoice):
        def __init__(self):
            super().__init__()
            self.calls = []

        def frames_many(self, clips, sample_rate, batch_sec=60.0):
            self.calls.append(len(clips))
            return [self.frames(c, sample_rate) for c in clips]

    segs = [("SPK_00", "one two three", 0.0, "en"), ("SPK_01", "four five", 2.0, "en")]
    ctx = _ctx(segs, loud=[(2.0, 3.0)])
    voice = _Many()
    _stage(voice, None)(ctx)
    assert voice.calls == [2] and ctx.segment_emotion[1].voice["anger"] > 0.9
