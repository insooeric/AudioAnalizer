"""Emotion from trained models, per segment, per word, per speaker and for the recording.

Voice (``emotion.voice_backend``): a speech emotion classifier (audioanalizer.emotion) on
each transcript segment's audio; a segment shorter than ``voice_min_sec`` is heard in a
window that long around its middle, a longer one than ``voice_max_sec`` in equal pieces. A
segment's probabilities are the head on the mean of all its frames; a word's are the head on
the mean of the frames in a ``word_window_sec`` window centred on the word, within the piece
its middle falls in. Softmax: they sum to 1. A model with a speaker-normalised head reads
each speaker against a centre, their own mean voice pulled toward the recording's by
``speaker_norm_shrink_sec`` (voice_probabilities).

Text (``emotion.text_backend``): a text emotion classifier on each segment's text, and on
each word with ``text_context_words`` words either side within its segment (more where that
window has under ``text_context_min_chars`` letters). Each label's own probability (a
multi-label model's sigmoids need not sum to 1).

Combined (``emotion.combined_voice_weight``): where a segment or word has both, one
distribution over Ekman's six emotions and neutral, the softmax of the voice's weighted
log-probabilities and the text's grouped into those seven (combine_plan, combined); only when
both models' labels map onto them.

Fine (``emotion.fine_labels``): where a segment or word has combined probabilities, fifteen
finer labels inside those seven families (FINE_LABELS), each family's probability split among
its own: by the text model's labels behind each, the speaker's prosodic arousal over the
stretch (SpanArousal: the affect arousal index's z-scores against their own baseline) toward
the family's high- or low-arousal label, laughter heard there toward amusement, and the voice
model's fine heads when it has them (trained on an audio language model's fifteen labels; only
for a speaker read against a centre) (fine).

Speakers and the recording: the voice mix is the mean of the segments' voice probabilities
weighted by segment seconds (with each label's share of the seconds whose segment it tops),
the combined mix likewise; the text mean is the mean of the segments' text probabilities
weighted by their words, and the text mix that mean normalised to sum to 1. Without a
transcript (no STT segments) the voice model hears the diarized segments, for the speakers'
and the recording's voice mix.

Selective labels: a voice model that ships per-language thresholds (``selective_thresholds.json``:
the top probability at which its labels on human-labelled test clips of a language were 95 % or
85 % right) marks each segment and word whose top voice probability reaches its language's
threshold (``voice_confident_at``), and the recording's emotion lists each language heard with
those test figures, or as not measured (``voice_selective``).

Both backends ``none``, or no model that loads (BACKEND_FALLBACK), leave every emotion field
None.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from audioanalizer import emotion as E
from audioanalizer.config import EmotionConfig
from audioanalizer.pipeline.base import Context, SttWord
from audioanalizer.schema import output as S

_NO_SPACE = ("zh", "ja", "th", "lo", "my", "km", "yue", "bo")
_UNITS_AT_ONCE = 64  # voice: the pieces of this many segments go to the model together


@dataclass
class _Unit:
    """A stretch of speech the voice model hears: a transcript segment or a diar segment."""

    index: int | None  # stt segment index; None for a diar segment (no transcript)
    speaker_id: str
    start_sec: float
    end_sec: float
    words: list[SttWord] = field(default_factory=list)


class EmotionStage:
    name = "emotion"
    requires = ("audio", "aligned")
    provides = ("emotion",)

    def __init__(self) -> None:
        self._voice: E.VoiceEmotion | None = None
        self._voice_key: tuple[str, str] | None = None
        self._text: E.TextEmotion | None = None
        self._text_key: tuple[str, str] | None = None

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.emotion
        ctx.segment_emotion, ctx.word_emotion, ctx.emotion_by_speaker = {}, {}, {}
        ctx.emotion = None
        units = _units(ctx)
        if not units:
            return
        voice = text = None
        if cfg.voice_backend != "none" and ctx.audio is not None and len(ctx.audio):
            try:
                voice = self._load_voice(ctx, cfg)
            except E.LOAD_ERRORS as exc:
                ctx.warn("BACKEND_FALLBACK", f"emotion: voice model {cfg.voice_model!r} unavailable "
                                             f"({type(exc).__name__}: {exc}); no voice emotion")
        texts = [(k, u) for k, u in enumerate(units)
                 if u.index is not None and ctx.stt_segments[u.index].text.strip()]
        if cfg.text_backend != "none" and texts:
            try:
                text = self._load_text(ctx, cfg)
            except E.LOAD_ERRORS as exc:
                ctx.warn("BACKEND_FALLBACK", f"emotion: text model {cfg.text_model!r} unavailable "
                                             f"({type(exc).__name__}: {exc}); no text emotion")
        if voice is None and text is None:
            return
        words = ctx.config.include_words
        nd = cfg.digits
        seg_voice: dict[int, np.ndarray] = {}
        word_voice: dict[int, list[np.ndarray]] = {}
        normed: dict[str, tuple[str, float]] = {}
        seg_vfine: dict[int, np.ndarray] = {}
        word_vfine: dict[int, list[np.ndarray]] = {}
        if voice is not None:
            vp = voice_probabilities(ctx, cfg, voice, units, words)
            seg_voice, word_voice, normed, seg_vfine, word_vfine = vp.seg, vp.word, vp.centred, vp.seg_fine, vp.word_fine
            ctx.pipeline_info.emotion = S.ModelInfo(name="voice-emotion", model=cfg.voice_model,
                                                    dtype=voice.dtype_name)
        seg_text: dict[int, np.ndarray] = {}
        word_text: dict[int, list[np.ndarray]] = {}
        if text is not None:
            seg_text, word_text = text_probabilities(ctx, cfg, text, texts, words)
            ctx.pipeline_info.text_emotion = S.ModelInfo(name="text-emotion", model=cfg.text_model,
                                                         dtype=text.dtype_name)
        vl = voice.labels if voice is not None else []
        tl = text.labels if text is not None else []
        # the voice model's per-language thresholds for 95 % / 85 % precision (selective_thresholds.json)
        sel = getattr(voice, "selective", None) if voice is not None else None
        rec_lang = ctx.language.primary if ctx.language is not None else None
        unit_lang = {k: _lang(ctx.stt_segments[u.index].language if u.index is not None else rec_lang)
                     for k, u in enumerate(units)}
        plan = (combine_plan(vl, tl, text.multi_label, cfg.combined_voice_weight)
                if voice is not None and text is not None else None)
        vfl = list(getattr(voice, "fine_labels", None) or []) if voice is not None else []
        fp = (fine_plan(plan, tl, cfg.fine_arousal_weight, cfg.fine_laughter_weight, vfl, cfg.fine_voice_weight)
              if cfg.fine_labels else None)
        arousal = SpanArousal(ctx) if fp is not None else None
        laughs = laughter_spans(ctx) if fp is not None else {}
        seg_both: dict[int, np.ndarray] = {}
        seg_fine: dict[int, np.ndarray] = {}
        cl, fl = COMBINED_LABELS, FINE_LABELS
        for k, u in enumerate(units):
            if u.index is None:
                continue
            v, t = seg_voice.get(k), seg_text.get(k)
            spk = u.speaker_id
            if plan is not None and v is not None and t is not None:
                seg_both[k] = combined(plan, v, t)
                if fp is not None and arousal is not None:
                    seg_fine[k] = fine(fp, seg_both[k], t, arousal(spk, u.start_sec, u.end_sec),
                                       laughter_at(laughs, spk, u.start_sec, u.end_sec), seg_vfine.get(k))
            if v is not None or t is not None:
                ctx.segment_emotion[u.index] = S.Emotion(voice=_dist(vl, v, nd), text=_dist(tl, t, nd),
                                                         combined=_dist(cl, seg_both.get(k), nd),
                                                         fine=_dist(fl, seg_fine.get(k), nd),
                                                         voice_confident_at=confident_at(sel, unit_lang[k], v))
            wv, wt = word_voice.get(k), word_text.get(k)
            if words and u.words and (wv is not None or wt is not None):
                wc = (combined(plan, np.asarray(wv), np.asarray(wt))
                      if plan is not None and wv is not None and wt is not None else None)
                wf = None
                if wc is not None and fp is not None and arousal is not None:
                    wf = []
                    wvf = word_vfine.get(k)
                    for j, w in enumerate(u.words):
                        a, b = word_span(w, u, cfg.word_window_sec)
                        wf.append(fine(fp, wc[j], wt[j], arousal(spk, a, b), laughter_at(laughs, spk, a, b),
                                       wvf[j] if wvf is not None else None))
                ctx.word_emotion[u.index] = [
                    S.Emotion(voice=_dist(vl, wv[j] if wv is not None else None, nd),
                              text=_dist(tl, wt[j] if wt is not None else None, nd),
                              combined=_dist(cl, wc[j] if wc is not None else None, nd),
                              fine=_dist(fl, wf[j] if wf is not None else None, nd),
                              voice_confident_at=confident_at(sel, unit_lang[k], wv[j] if wv is not None else None))
                    for j in range(len(u.words))
                ]
        by_spk: dict[str, list[int]] = {}
        for k, u in enumerate(units):
            by_spk.setdefault(u.speaker_id, []).append(k)
        can_norm = voice is not None and cfg.speaker_norm == "auto" and bool(getattr(voice, "speaker_norm", False))
        for spk, ks in by_spk.items():
            kind, own = normed.get(spk, (None, None)) if can_norm and any(k in seg_voice for k in ks) else (None, None)
            ctx.emotion_by_speaker[spk] = S.SpeakerEmotion(
                **_summary(units, ks, seg_voice, seg_text, vl, tl, nd, seg_both, seg_fine),
                voice_centre=kind, voice_centre_own=round(own, 3) if own is not None else None)
        min_sec, shrink = shrink_settings(cfg, voice) if can_norm else (0.0, 0.0)
        ctx.emotion = S.EmotionOverview(
            voice_method=("speech emotion classifier on the voice: softmax over its labels; a word's in a "
                          f"{cfg.word_window_sec:g} s window centred on it") if voice is not None else None,
            voice_speaker_norm=(f"each speaker's voice features centred on a mix of their own mean and the whole "
                                f"recording's, their own weighing their seconds of speech and the recording's "
                                f"{shrink:g} s (when the recording has {min_sec:g} s of speech or more), so the "
                                "voice's identity is taken out of the emotion")
                               if can_norm else None,
            text_method=(("an independent sigmoid per label (multi-label)" if text.multi_label
                          else "softmax over its labels")
                         + f" of a text emotion classifier on the transcript; a word's with {cfg.text_context_words}"
                           " words either side") if text is not None else None,
            combined_method=(f"the voice model's probabilities (weight {plan.voice_weight:g}) and the text model's "
                             "labels grouped into Ekman's six emotions and neutral and normalised (weight "
                             f"{1 - plan.voice_weight:g}): their weighted mean log-probability, softmax")
                            if plan is not None else None,
            fine_method=("each combined family's probability split among its finer labels: by the text model's "
                         "labels behind each, tipped toward the family's high- or low-arousal label by the "
                         f"speaker's prosodic arousal there (weight {fp.arousal_weight:g} per z) and toward "
                         f"amusement by laughter heard there (weight {fp.laughter_weight:g})"
                         + (f", and by the voice model's fine heads (their log-probability, weight {fp.voice_weight:g}) "
                            "where the speaker was read against a centre"
                            if fp.voice_index is not None and fp.voice_weight > 0 and seg_vfine else "")
                         + "; summed by family, the combined probabilities") if fp is not None and seg_fine else None,
            voice_labels=list(vl), text_labels=list(tl),
            combined_labels=list(cl) if plan is not None else [],
            fine_labels=list(fl) if seg_fine else [],
            fine_family=dict(FINE_FAMILY) if seg_fine else None,
            text_thresholds=text.thresholds if text is not None else None,
            voice_selective=selective_overview(sel, units, seg_voice, unit_lang),
            voice_selective_method=SELECTIVE_METHOD if sel and seg_voice else None,
            word_window_sec=cfg.word_window_sec if voice is not None else None,
            text_context_words=cfg.text_context_words if text is not None else None,
            **_summary(units, list(range(len(units))), seg_voice, seg_text, vl, tl, nd, seg_both, seg_fine),
        )

    def release_late(self) -> None:
        """Let go of the loaded models (runner._make_room); the next file loads them again."""
        self._voice = self._voice_key = None
        self._text = self._text_key = None

    def _load_voice(self, ctx: Context, cfg: EmotionConfig) -> E.VoiceEmotion:
        key = (cfg.voice_model, ctx.device)
        if self._voice is None or self._voice_key != key:
            self._voice = E.VoiceEmotion.load(cfg.voice_model, device=ctx.device,
                                              cache_dir=ctx.config.models_dir / "hub",
                                              offline=ctx.config.offline)
            self._voice_key = key
        return self._voice

    def _load_text(self, ctx: Context, cfg: EmotionConfig) -> E.TextEmotion:
        key = (cfg.text_model, ctx.device)
        if self._text is None or self._text_key != key:
            self._text = E.TextEmotion.load(cfg.text_model, device=ctx.device,
                                            cache_dir=ctx.config.models_dir / "hub",
                                            offline=ctx.config.offline)
            self._text_key = key
        return self._text


def _units(ctx: Context) -> list[_Unit]:
    """The transcript's segments (with a speaker, of some length), else the diar segments."""
    if ctx.stt_segments:
        return [_Unit(i, s.speaker_id or "SPK_UNK", s.start_sec, s.end_sec, list(s.words))
                for i, s in enumerate(ctx.stt_segments) if s.end_sec > s.start_sec]
    return [_Unit(None, d.speaker_id, d.start_sec, d.end_sec)
            for d in ctx.diar_segments if d.end_sec > d.start_sec]


def _dist(labels: Sequence[str], probs: np.ndarray | None, digits: int) -> dict[str, float] | None:
    if probs is None:
        return None
    return {lab: round(float(p), digits) for lab, p in zip(labels, probs, strict=True)}


# ---------------------------------------------------------------------------- selective labels

SELECTIVE_METHOD = ("on the voice model's own tests, human-labelled clips per language (mostly acted or elicited "
                    "speech): the top probability at which its labels were 95 % (85 %) right; a stretch whose top "
                    "probability reaches its language's threshold has voice_confident_at 0.95 (0.85). coverage / "
                    "precision: the threshold fitted on half the test speakers, applied to the other half. "
                    "Conversation is harder than those tests, so read them as upper bounds")


def _lang(code: str | None) -> str | None:
    """A language code as the thresholds file keys it: its first part, lower case (en-US -> en)."""
    return code.replace("_", "-").split("-")[0].lower() if code else None


def confident_at(sel: dict | None, language: str | None, probs) -> float | None:
    """The highest of the model's precision targets whose threshold for `language` the top of
    `probs` reaches; None when none does, the language has no threshold, or there are no probs."""
    if not sel or probs is None or language is None:
        return None
    t = sel["languages"].get(language)
    if not t:
        return None
    top = float(np.max(probs))
    for target in sorted((float(x) for x in sel["targets"]), reverse=True):
        th = t.get(f"threshold_{target:g}")
        if th is not None and top >= float(th):
            return target
    return None


def selective_overview(sel: dict | None, units: Sequence[_Unit], seg_voice: dict[int, np.ndarray],
                       unit_lang: dict[int, str | None]) -> list[S.SelectiveLanguage]:
    """Each language the voice model heard (most seconds first) with the model's test figures for it."""
    if not sel or not seg_voice:
        return []
    secs: dict[str, float] = {}
    for k in seg_voice:
        lg = unit_lang.get(k)
        if lg:
            secs[lg] = secs.get(lg, 0.0) + units[k].end_sec - units[k].start_sec
    unmeasured_a = set(sel.get("tier_a_not_measurable") or [])
    out = []
    for lg, s in sorted(secs.items(), key=lambda kv: -kv[1]):
        t = sel["languages"].get(lg)
        if t is None:
            out.append(S.SelectiveLanguage(language=lg, seconds=round(s, 3), tier="A" if lg in unmeasured_a else None))
            continue
        tier = t.get("tier")
        out.append(S.SelectiveLanguage(
            language=lg, seconds=round(s, 3), tier=tier if tier in ("A", "B") else None, measured=True,
            test_clips=t.get("test_clips"), test_speakers=t.get("test_speakers"), test_top1=t.get("top1"),
            **{f"{m}_{p}": t.get(f"{m}_0.{p}") for m in ("threshold", "coverage", "precision") for p in ("95", "85")}))
    return out


# ---------------------------------------------------------------------------- combined

# Ekman's six emotions and neutral. The voice model's labels must be these seven (as
# emo-voice-v1's; "joy" read as happiness); the text model's group into them by GoEmotions'
# ekman_mapping.json, with neutral (each group's own name is in it, so a text model of these
# seven labels groups too).
COMBINED_LABELS = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
_GROUPS = {
    "anger": ("anger", "annoyance", "disapproval"),
    "disgust": ("disgust",),
    "fear": ("fear", "nervousness"),
    "happiness": ("happiness", "joy", "amusement", "approval", "excitement", "gratitude", "love",
                  "optimism", "relief", "pride", "admiration", "desire", "caring"),
    "neutral": ("neutral",),
    "sadness": ("sadness", "disappointment", "embarrassment", "grief", "remorse"),
    "surprise": ("surprise", "realization", "confusion", "curiosity"),
}


@dataclass(frozen=True)
class CombinePlan:
    voice_index: np.ndarray  # per COMBINED_LABELS label, the voice model's label index
    text_groups: tuple[np.ndarray, ...]  # per COMBINED_LABELS label, the text model's label indices
    noisy_or: bool  # a multi-label text model: a group's score is the noisy-OR of its labels', else their sum
    voice_weight: float


def combine_plan(voice_labels: Sequence[str], text_labels: Sequence[str], multi_label: bool,
                 voice_weight: float | None) -> CombinePlan | None:
    """How the two models' probabilities combine, or None: off (no weight), or a model's labels
    do not map onto COMBINED_LABELS."""
    if voice_weight is None:
        return None
    vnames = ["happiness" if v.lower() == "joy" else v.lower() for v in voice_labels]
    if sorted(vnames) != sorted(COMBINED_LABELS):
        return None
    tnames = [t.lower() for t in text_labels]
    groups = tuple(np.array([i for i, t in enumerate(tnames) if t in _GROUPS[g]], dtype=int)
                   for g in COMBINED_LABELS)
    if any(not len(g) for g in groups):
        return None
    return CombinePlan(np.array([vnames.index(g) for g in COMBINED_LABELS]), groups, bool(multi_label),
                       float(voice_weight))


def combined(plan: CombinePlan, voice_p: np.ndarray, text_p: np.ndarray) -> np.ndarray:
    """(..., voice labels) and (..., text labels) -> (..., COMBINED_LABELS): softmax of
    w * log(voice) + (1 - w) * log(text groups normalised to sum to 1), w the voice weight.
    The weight was chosen from 0 to 1 in steps of 0.05 on MELD dev (TV dialogue, with
    emo-text-v1): 0.35 for emo-voice-v1 (the default), 0.55 for emo-voice-v2."""
    v = np.asarray(voice_p, dtype=np.float64)[..., plan.voice_index]
    t = np.asarray(text_p, dtype=np.float64)
    if plan.noisy_or:
        g = np.stack([1 - np.prod(1 - t[..., idx], axis=-1) for idx in plan.text_groups], axis=-1)
    else:
        g = np.stack([t[..., idx].sum(axis=-1) for idx in plan.text_groups], axis=-1)
    g = np.maximum(g, 1e-9)
    g = g / g.sum(axis=-1, keepdims=True)
    w = plan.voice_weight
    lp = w * np.log(np.maximum(v, 1e-9)) + (1 - w) * np.log(g)
    e = np.exp(lp - lp.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------- fine

# Fifteen finer labels, each inside one of COMBINED_LABELS' families (FINE_FAMILY). A stretch's
# fine distribution is its combined one with each family's probability split among the family's
# fine labels (fine): the text model's labels behind each fine label (_FINE_TEXT, GoEmotions'
# names) give the split, the speaker's prosodic arousal there tips it toward the family's high-
# or low-arousal label (_FINE_AROUSAL), and laughter heard there toward amusement. Summed by
# family, it is the combined distribution unchanged.
FINE_LABELS = ("anger", "annoyance", "disgust", "fear", "nervousness", "joy", "excitement", "amusement",
               "relief", "pride", "neutral", "sadness", "disappointment", "surprise", "confusion")
FINE_FAMILY = {"anger": "anger", "annoyance": "anger", "disgust": "disgust", "fear": "fear",
               "nervousness": "fear", "joy": "happiness", "excitement": "happiness", "amusement": "happiness",
               "relief": "happiness", "pride": "happiness", "neutral": "neutral", "sadness": "sadness",
               "disappointment": "sadness", "surprise": "surprise", "confusion": "surprise"}
_FINE_TEXT = {
    "anger": ("anger",), "annoyance": ("annoyance", "disapproval"), "disgust": ("disgust",), "fear": ("fear",),
    "nervousness": ("nervousness",),
    "joy": ("joy", "happiness", "love", "caring", "admiration", "approval", "optimism", "desire", "gratitude"),
    "excitement": ("excitement",), "amusement": ("amusement",), "relief": ("relief",), "pride": ("pride",),
    "neutral": ("neutral",), "sadness": ("sadness", "grief", "remorse", "embarrassment"),
    "disappointment": ("disappointment",), "surprise": ("surprise", "realization", "curiosity"),
    "confusion": ("confusion",),
}
# +1: the family's high-arousal label, -1 its low one (Russell's circumplex: rage and fright over
# irritation and worry, excitement over contentment and relief, startle over puzzlement)
_FINE_AROUSAL = {"anger": 1.0, "annoyance": -1.0, "fear": 1.0, "nervousness": -1.0, "excitement": 1.0,
                 "relief": -1.0, "surprise": 0.5, "confusion": -0.5}
_FINE_MEMBERS = tuple(np.array([j for j, f in enumerate(FINE_LABELS) if FINE_FAMILY[f] == g], dtype=int)
                      for g in COMBINED_LABELS)
_FINE_LEAN = np.array([_FINE_AROUSAL.get(f, 0.0) for f in FINE_LABELS])
_AMUSEMENT = FINE_LABELS.index("amusement")


@dataclass(frozen=True)
class FinePlan:
    text_index: tuple[np.ndarray, ...]  # per FINE_LABELS label, the text model's label indices behind it
    noisy_or: bool  # a multi-label text model: a fine label's score is the noisy-OR of its labels', else their sum
    arousal_weight: float
    laughter_weight: float
    voice_index: np.ndarray | None = None  # per FINE_LABELS label, its index in the voice's fine labels
    voice_weight: float = 0.0


def fine_plan(plan: CombinePlan | None, text_labels: Sequence[str], arousal_weight: float,
              laughter_weight: float, voice_fine_labels: Sequence[str] = (),
              voice_weight: float = 0.0) -> FinePlan | None:
    """How fine probabilities are made, or None where there are no combined ones; the voice's
    fine heads count only when their labels are FINE_LABELS (in any order)."""
    if plan is None:
        return None
    tnames = [t.lower() for t in text_labels]
    index = tuple(np.array([i for i, t in enumerate(tnames) if t in _FINE_TEXT[f]], dtype=int)
                  for f in FINE_LABELS)
    vnames = [v.lower() for v in voice_fine_labels]
    vindex = (np.array([vnames.index(f) for f in FINE_LABELS], dtype=int)
              if sorted(vnames) == sorted(FINE_LABELS) else None)
    return FinePlan(index, plan.noisy_or, float(arousal_weight), float(laughter_weight), vindex, float(voice_weight))


def fine(fp: FinePlan, family_p: np.ndarray, text_p: np.ndarray, arousal: float | None,
         laughter: float = 0.0, voice_fine: np.ndarray | None = None) -> np.ndarray:
    """(COMBINED_LABELS,) and (text labels,) -> (FINE_LABELS,): each family's probability split
    among its fine labels by the softmax, within the family, of log(the fine label's text score)
    + arousal_weight * arousal (clipped to +-2) * its lean (+1 high, -1 low), + laughter_weight *
    laughter on amusement, + voice_weight * log(the voice's fine heads' probability) when they
    are given. A fine label with no text label behind it takes the mean text score
    of its family's others, so the words do not choose it or against it: a text model of seven
    labels splits a family by arousal and laughter (and the voice's fine heads) alone."""
    t = np.asarray(text_p, dtype=np.float64)
    has = np.array([len(idx) > 0 for idx in fp.text_index])
    if fp.noisy_or:
        s = np.array([1 - np.prod(1 - t[idx]) if len(idx) else 0.0 for idx in fp.text_index])
    else:
        s = np.array([t[idx].sum() if len(idx) else 0.0 for idx in fp.text_index])
    for m in _FINE_MEMBERS:
        known = m[has[m]]
        s[m[~has[m]]] = s[known].mean() if len(known) else 1.0
    score = np.log(np.maximum(s, 1e-6))
    if arousal is not None and math.isfinite(arousal):
        score = score + fp.arousal_weight * min(2.0, max(-2.0, arousal)) * _FINE_LEAN
    score[_AMUSEMENT] += fp.laughter_weight * float(laughter)
    if voice_fine is not None and fp.voice_index is not None and fp.voice_weight > 0:
        v = np.asarray(voice_fine, dtype=np.float64)[fp.voice_index]
        score = score + fp.voice_weight * np.log(np.maximum(v, 1e-6))
    fam = np.asarray(family_p, dtype=np.float64)
    out = np.zeros(len(FINE_LABELS))
    for g, m in enumerate(_FINE_MEMBERS):
        e = np.exp(score[m] - score[m].max())
        out[m] = fam[g] * e / e.sum()
    return out


def fine_top(fine_p: np.ndarray) -> str:
    """The fine label a stretch shows: its most probable family's most probable fine label (not
    the fine argmax: a family split five ways can lose to a smaller one split in two)."""
    p = np.asarray(fine_p, dtype=np.float64)
    m = _FINE_MEMBERS[int(np.argmax([p[m].sum() for m in _FINE_MEMBERS]))]
    return FINE_LABELS[int(m[np.argmax(p[m])])]


class SpanArousal:
    """The speakers' prosodic arousal over any stretch, as the affect arousal index
    (speakers[].affect): the mean of three robust z-scores against the speaker's own baseline,
    their f0 in semitones and their syllable-peak level over the stretch's voiced frames, and
    their syllable rate over it. Cumulative sums over the whole-file tracks, so a stretch costs
    a few lookups."""

    def __init__(self, ctx: Context) -> None:
        from audioanalizer import dsp
        from audioanalizer.pipeline.stages import prosody as P

        self.P, self.dsp = P, dsp
        self.hop = float(ctx.frame_sec)
        self.base = {spk: a.baseline for spk, a in ctx.affect_by_speaker.items()
                     if a.baseline.f0_median_semitones is not None}
        f0 = np.array([np.nan if v is None else v for v in ctx.f0_track_hz], dtype=np.float64)
        self.n = len(f0)
        voiced = np.isfinite(f0)
        st = np.where(voiced, np.asarray(dsp.hz_to_semitones(np.where(voiced, f0, 1.0))), 0.0)
        self.cs_n = np.concatenate([[0], np.cumsum(voiced)])
        self.cs_st = np.concatenate([[0.0], np.cumsum(st)])
        inten = np.asarray(ctx.intensity_track_db, dtype=np.float64)
        if len(inten) == self.n and self.n:
            peak = P.Prosody._peak_envelope(inten, voiced, self.hop)
            self.cs_pk = np.concatenate([[0.0], np.cumsum(np.where(voiced, peak, 0.0))])
        else:
            self.cs_pk = None
        self.nuclei = np.asarray(ctx.syllable_nuclei_sec, dtype=np.float64)

    def __call__(self, spk: str, start: float, end: float) -> float | None:
        """None: no baseline for the speaker (no prosody, too little voice) or under
        MIN_AFFECT_FRAMES voiced frames in the stretch."""
        b = self.base.get(spk)
        if b is None or not self.n or end <= start:
            return None
        P, dsp = self.P, self.dsp
        i0, i1 = max(0, int(start / self.hop)), min(self.n, math.ceil(end / self.hop))
        if i1 <= i0:
            return None
        nv = int(self.cs_n[i1] - self.cs_n[i0])
        if nv < P.MIN_AFFECT_FRAMES:
            return None
        zs = [float(dsp.robust_z((self.cs_st[i1] - self.cs_st[i0]) / nv, b.f0_median_semitones,
                                 b.f0_mad_semitones or 0.0, P.MAD_FLOOR_F0_ST))]
        if self.cs_pk is not None and b.intensity_median_db is not None:
            zs.append(float(dsp.robust_z((self.cs_pk[i1] - self.cs_pk[i0]) / nv, b.intensity_median_db,
                                         b.intensity_mad_db or 0.0, P.MAD_FLOOR_INTENSITY_DB)))
        if len(self.nuclei) and b.rate_median_syl_per_sec is not None:
            k = int(np.searchsorted(self.nuclei, end, "left") - np.searchsorted(self.nuclei, start, "left"))
            zs.append(float(dsp.robust_z(k / max(end - start, P.RATE_MIN_ACTIVE_SEC), b.rate_median_syl_per_sec,
                                         b.rate_mad_syl_per_sec or 0.0, P.MAD_FLOOR_RATE)))
        zs = [z for z in zs if math.isfinite(z)]
        return sum(zs) / len(zs) if zs else None


def laughter_spans(ctx: Context) -> dict[str | None, list[tuple[float, float, float]]]:
    """The laughter events (audio_events), (start, end, confidence) under each speaker active
    in them, and under None those with no speaker active."""
    out: dict[str | None, list[tuple[float, float, float]]] = {}
    if ctx.audio_events is None:
        return out
    for e in ctx.audio_events.events:
        if e.type == "laughter":
            for spk in (e.speakers_active or [None]):
                out.setdefault(spk, []).append((e.start_sec, e.end_sec, float(e.confidence)))
    return out


def laughter_at(spans: dict[str | None, list[tuple[float, float, float]]], spk: str, start: float,
                end: float) -> float:
    """The highest confidence of a laughter event over [start, end] with the speaker active in
    it (or no one); 0 when none."""
    best = 0.0
    for a, b, c in spans.get(spk, []) + spans.get(None, []):
        if a < end and b > start:
            best = max(best, c)
    return best


# ---------------------------------------------------------------------------- voice


def pieces(start: float, end: float, duration: float, cfg: EmotionConfig) -> list[tuple[float, float]]:
    """The clips the voice model hears for a stretch [start, end]: one window of voice_min_sec
    around its middle when it is shorter (within the file), else equal pieces of at most
    voice_max_sec."""
    if end - start < cfg.voice_min_sec:
        mid, half = (start + end) / 2, cfg.voice_min_sec / 2
        lo, hi = max(0.0, mid - half), min(duration, mid + half)
        if hi - lo < cfg.voice_min_sec:  # at an edge of the file: the window slides inward
            lo, hi = max(0.0, hi - cfg.voice_min_sec), min(duration, lo + cfg.voice_min_sec)
        return [(lo, hi)]
    n = max(1, math.ceil((end - start) / cfg.voice_max_sec - 1e-9))
    step = (end - start) / n
    return [(start + i * step, start + (i + 1) * step) for i in range(n)]


def word_windows(words: Sequence[SttWord], parts: Sequence[tuple[float, float]],
                 window_sec: float) -> list[tuple[int, float, float]]:
    """(piece, start, end) per word: a window_sec window centred on the word (the word
    itself when longer), within the piece its middle falls in (the nearest piece)."""
    out = []
    for w in words:
        mid = (w.start_sec + w.end_sec) / 2
        half = max(window_sec, w.end_sec - w.start_sec) / 2
        p = min(range(len(parts)), key=lambda i: (0.0 if parts[i][0] <= mid <= parts[i][1]
                                                   else min(abs(mid - parts[i][0]), abs(mid - parts[i][1]))))
        lo, hi = parts[p]
        a, b = max(lo, mid - half), min(hi, mid + half)
        if b <= a:  # the word lies outside its piece (timing at an edge): the piece's nearest end
            a, b = (lo, min(hi, lo + window_sec)) if mid < lo else (max(lo, hi - window_sec), hi)
        out.append((p, a, b))
    return out


def word_span(w: SttWord, u: _Unit, window_sec: float) -> tuple[float, float]:
    """A word's stretch for its fine labels' arousal and laughter: window_sec centred on the word
    (the word itself when longer), within its segment, as its voice window."""
    mid = (w.start_sec + w.end_sec) / 2
    half = max(window_sec, w.end_sec - w.start_sec) / 2
    return max(u.start_sec, mid - half), min(u.end_sec, mid + half)


def shrink_settings(cfg: EmotionConfig, model) -> tuple[float, float]:
    """(min_sec, shrink_sec): the speech a recording needs before anyone is read against a
    centre, and the seconds the recording's mean weighs in each speaker's centre (the config's,
    else the model's own figures)."""
    min_sec = cfg.speaker_norm_min_sec if cfg.speaker_norm_min_sec is not None else getattr(
        model, "speaker_min_sec", 10.0)
    shrink = cfg.speaker_norm_shrink_sec if cfg.speaker_norm_shrink_sec is not None else getattr(
        model, "speaker_shrink_sec", 10.0)
    return float(min_sec), float(shrink)


@dataclass
class VoiceProbs:
    seg: dict[int, np.ndarray]  # per unit (its index in `units`), the voice probabilities
    word: dict[int, list[np.ndarray]]  # per unit with words, each word's
    centred: dict[str, tuple[str, float]]  # per speaker centred: the centre's kind and their own mean's weight
    seg_fine: dict[int, np.ndarray]  # the model's fine heads' probabilities (centred units only)
    word_fine: dict[int, list[np.ndarray]]


def voice_probabilities(ctx: Context, cfg: EmotionConfig, model, units: Sequence[_Unit], with_words: bool
                        ) -> VoiceProbs:
    """Per unit (its index in `units`): the voice probabilities of the unit, and of each of
    its words when `with_words` (and the same of the model's fine heads, for a speaker read
    against a centre, when it has them); and per speaker heard, the centre their pooled vectors were
    read against by the model's speaker-normalised head, with the weight of their own mean in
    it. A speaker's centre is (s * own + k * whole) / (s + k): `own` the mean pooled vector of
    their units, s the seconds of those, `whole` the mean of every unit heard and k the
    model's `speaker_shrink_sec`, so a speaker who says little is read mostly against the
    recording and one who says a lot against their own voice. The kind is "speaker" when their
    own weighs half or more, else "recording". Only when the recording has `speaker_min_sec`
    heard or more; a speaker missing from it got the plain head."""
    import torch

    seg_pool, word_pool = voice_pooled(ctx, cfg, model, units, with_words)
    centres: dict[str, object] = {}
    kinds: dict[str, tuple[str, float]] = {}
    if cfg.speaker_norm == "auto" and getattr(model, "speaker_norm", False) and seg_pool:
        min_sec, shrink = shrink_settings(cfg, model)
        by_spk: dict[str, list[int]] = {}
        for k in seg_pool:
            by_spk.setdefault(units[k].speaker_id, []).append(k)
        heard = sum(units[k].end_sec - units[k].start_sec for k in seg_pool)
        if heard >= min_sec and heard > 0:
            whole = torch.cat(list(seg_pool.values())).mean(dim=0, keepdim=True)
            for spk, ks in by_spk.items():
                s = sum(units[k].end_sec - units[k].start_sec for k in ks)
                own = torch.cat([seg_pool[k] for k in ks]).mean(dim=0, keepdim=True)
                w = s / (s + shrink) if s + shrink > 0 else 1.0
                centres[spk] = w * own + (1 - w) * whole
                kinds[spk] = ("speaker" if w >= 0.5 else "recording", w)

    def probs(p, spk: str):
        c = centres.get(spk)
        return model.probabilities(p) if c is None else model.probabilities(p, c)

    seg = {k: probs(p, units[k].speaker_id)[0] for k, p in seg_pool.items()}
    per_word = {k: list(probs(p, units[k].speaker_id)) for k, p in word_pool.items()}
    seg_fine: dict[int, np.ndarray] = {}
    word_fine: dict[int, list[np.ndarray]] = {}
    fine_of = getattr(model, "fine_probabilities", None) if getattr(model, "fine_labels", None) else None
    if fine_of is not None:
        for k, p in seg_pool.items():
            c = centres.get(units[k].speaker_id)
            f = fine_of(p, c) if c is not None else None
            if f is not None:
                seg_fine[k] = f[0]
        for k, p in word_pool.items():
            c = centres.get(units[k].speaker_id)
            f = fine_of(p, c) if c is not None else None
            if f is not None:
                word_fine[k] = list(f)
    return VoiceProbs(seg, per_word, kinds, seg_fine, word_fine)


def voice_pooled(ctx: Context, cfg: EmotionConfig, model, units: Sequence[_Unit],
                 with_words: bool) -> tuple[dict, dict]:
    """Per unit heard: its pooled vector (1, hidden), the mean of all its pieces' frames; and
    per unit with words when `with_words`: each word's window's (n_words, hidden), the unit's
    own for a word whose piece was not heard. The pieces of `_UNITS_AT_ONCE` units at a time go
    to the model together (its frames_many, batched where the encoder allows), their frames
    let go once those units are pooled."""
    import torch

    assert ctx.audio is not None
    sr, dur = ctx.sample_rate, ctx.duration_sec
    seg: dict[int, object] = {}
    per_word: dict[int, object] = {}
    many = getattr(model, "frames_many", None)
    for c0 in range(0, len(units), _UNITS_AT_ONCE):
        clips: list[np.ndarray] = []
        chunk = []  # (k, its pieces, each piece's index in clips or None)
        for k in range(c0, min(len(units), c0 + _UNITS_AT_ONCE)):
            parts = pieces(units[k].start_sec, units[k].end_sec, dur, cfg)
            idx: list[int | None] = []
            for lo, hi in parts:
                clip = ctx.audio[round(lo * sr):round(hi * sr)]
                if len(clip) < sr // 10:  # under 0.1 s: nothing to hear
                    idx.append(None)
                    continue
                idx.append(len(clips))
                clips.append(clip)
            chunk.append((k, parts, idx))
        got = many(clips, sr) if many is not None else [model.frames(c, sr) for c in clips]
        for k, parts, idx in chunk:
            u = units[k]
            frames = [got[i] if i is not None else None for i in idx]
            heard = [f for f in frames if f is not None]
            if not heard:
                continue
            seg[k] = torch.cat(heard).mean(dim=0, keepdim=True)
            if not (with_words and u.words):
                continue
            wins = word_windows(u.words, parts, cfg.word_window_sec)
            rows = seg[k].repeat(len(wins), 1)
            for p, (lo, hi) in enumerate(parts):
                if frames[p] is None:
                    continue
                mine = [j for j, w in enumerate(wins) if w[0] == p]
                if not mine:
                    continue
                ranges = E.frame_ranges(frames[p].shape[0], lo, hi, [(wins[j][1], wins[j][2]) for j in mine])
                rows[mine] = E.pooled_windows(frames[p], ranges)
            per_word[k] = rows
    return seg, per_word


# ---------------------------------------------------------------------------- text


def _join(words: Sequence[SttWord], language: str) -> str:
    if words and all(w.raw is not None for w in words):
        return "".join(w.raw or "" for w in words).strip()
    sep = "" if language.split("-")[0] in _NO_SPACE else " "
    return sep.join(w.text for w in words).strip()


def context_window(words: Sequence[SttWord], j: int, language: str, k: int, min_chars: int) -> str:
    """Word j with k words either side, widened a word a side at a time while the window has
    under min_chars letters (not counting spaces) and there are words left."""
    lo, hi = max(0, j - k), min(len(words), j + k + 1)
    while True:
        text = _join(words[lo:hi], language)
        if len(text.replace(" ", "")) >= min_chars or (lo == 0 and hi == len(words)):
            return text
        lo, hi = max(0, lo - 1), min(len(words), hi + 1)


def text_probabilities(ctx: Context, cfg: EmotionConfig, model, units: Sequence[tuple[int, _Unit]],
                       with_words: bool) -> tuple[dict[int, np.ndarray], dict[int, list[np.ndarray]]]:
    """Per (key, unit) given: the text probabilities of the unit's segment text, and of each
    word's window when `with_words`, under the key. Each distinct text is classified once."""
    texts: dict[str, int] = {}
    seg_key: dict[int, int] = {}
    word_keys: dict[int, list[int]] = {}

    def key(t: str) -> int:
        return texts.setdefault(t, len(texts))

    for k, u in units:
        s = ctx.stt_segments[u.index]  # type: ignore[index]
        whole = s.text.strip()
        seg_key[k] = key(whole)
        if with_words and u.words:
            word_keys[k] = [key(context_window(u.words, j, s.language, cfg.text_context_words,
                                               cfg.text_context_min_chars) or whole)
                            for j in range(len(u.words))]
    probs = model.probabilities(list(texts), batch_size=cfg.text_batch_size, max_tokens=cfg.text_max_tokens)
    seg = {k: probs[i] for k, i in seg_key.items()}
    per_word = {k: [probs[i] for i in ids] for k, ids in word_keys.items()}
    return seg, per_word


# ---------------------------------------------------------------------------- summaries


def _mean(rows: Sequence[tuple[np.ndarray, float]]) -> np.ndarray | None:
    total = sum(w for _, w in rows)
    if not rows or total <= 0:
        return None
    return sum(r * w for r, w in rows) / total


def _summary(units: Sequence[_Unit], ks: Sequence[int], seg_voice: dict[int, np.ndarray],
             seg_text: dict[int, np.ndarray], vl: Sequence[str], tl: Sequence[str], nd: int,
             seg_both: dict[int, np.ndarray] | None = None, seg_fine: dict[int, np.ndarray] | None = None) -> dict:
    """SpeakerEmotion's fields over the units `ks`."""
    out: dict = {}
    both = _mean([(seg_both[k], units[k].end_sec - units[k].start_sec) for k in ks if k in (seg_both or {})])
    if both is not None:
        out.update(combined_mix=_dist(COMBINED_LABELS, both, nd),
                   combined_top=COMBINED_LABELS[int(np.argmax(both))])
    fmix = _mean([(seg_fine[k], units[k].end_sec - units[k].start_sec) for k in ks if k in (seg_fine or {})])
    if fmix is not None:
        out.update(fine_mix=_dist(FINE_LABELS, fmix, nd), fine_top=fine_top(fmix))
    vrows = [(seg_voice[k], units[k].end_sec - units[k].start_sec) for k in ks if k in seg_voice]
    mix = _mean(vrows)
    if mix is not None:
        total = sum(w for _, w in vrows)
        tops = np.zeros(len(vl))
        for r, w in vrows:
            tops[int(np.argmax(r))] += w
        out.update(voice_mix=_dist(vl, mix, nd), voice_top=vl[int(np.argmax(mix))],
                   voice_sec=round(total, 3), voice_top_share=_dist(vl, tops / total, nd))
    trows = [(seg_text[k], float(max(1, len(units[k].words)))) for k in ks if k in seg_text]
    mean = _mean(trows)
    if mean is not None:
        s = float(mean.sum())
        out.update(text_mean=_dist(tl, mean, nd), text_mix=_dist(tl, mean / s if s > 0 else mean, nd),
                   text_top=tl[int(np.argmax(mean))], text_words=int(sum(w for _, w in trows)))
    return out
