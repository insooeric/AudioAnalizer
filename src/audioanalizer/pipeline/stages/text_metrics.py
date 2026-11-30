"""Transcript-derived metrics per speaker: delivery (rate, pauses, fillers,
disfluencies, clarity), content (lexical stats, keywords, sentiment), per-speaker
language and accent, plus the per-language `language_support` coverage report.

Everything runs with pure Python + regex. Optional backends:
- sentiment: Laya (cfg.text.sentiment_backend == "laya"), see audioanalizer.text.sentiment
- accent:    CommonAccent ECAPA-TDNN classifier on audioanalizer.ecapa, needs torch but not
             the SpeechBrain package (cfg.text.accent_backend == "ecapa")
Missing backends / lexicons never raise: the metric is None (never a placeholder zero) and
its dotted path is listed in `language_support[].skipped_metrics` with a note.

Definitions (kept in sync with schema/SCHEMA.md):
- utterance        = one of the speaker's transcript segments that interaction did not flag
                     as a backchannel (ctx.segment_flags[i]["is_backchannel"]). Backchannels
                     and their time are left out of delivery and content.
- utterance language = the segment's own language, else the speaker's primary language. It
                     picks the tokenizer, the syllable counter and the lexicons.
- token            = tokenize_tagged() over the segment text (rebuilt from the word tokens
                     when the segment has word timings); the surface form keeps its trailing
                     punctuation and a timed token takes the span of the words it covers.
- other floor speech = another speaker's turn (ctx.turns; one without any transcript only
                     when longer than backchannel_max_sec) or non-backchannel segment.
- run (turn)       = the speaker's utterance words in time order; a new run starts when other
                     floor speech overlaps the gap before a word, or when the gap lasts at
                     least thresholds.turn_lapse_sec (a lapse, not a pause). Without word timings the same
                     rule runs over whole utterances.
- floor time       = sum over runs of (last word end - first word start). Without word
                     timings: per run, the extent of the speaker's diarized speech inside its
                     utterances, minus other floor speech.
- pause            = gap >= pause_min_sec between consecutive words of one run.
- mixed timings    = when only some utterances have word timings (text the aligner could
                     not time), the timed ones build runs word by word and the others are
                     runs of whole utterances; the pause fields, false starts, prolongations
                     and the articulation rate then cover the timed utterances only (the
                     others are left out with their time and listed under their language),
                     and a gap holding untimed speech is no pause.
- articulation time = floor time - pause time.
- rates            = speaking_rate_wpm = words / floor time; speaking_rate_syl_per_sec =
                     syllables / floor time; articulation_rate_syl_per_sec = syllables /
                     articulation time; pauses.pause_time_ratio = pause time / floor time.
                     Without word timings the pause fields, false starts, prolongations and
                     the articulation rate are None.
- coverage         = an utterance whose language cannot support a metric (no lexicon, no word
                     segmenter, no syllable counter) is left out of that metric together with
                     its time, and the metric is listed under that language. Tokens without a
                     syllable count (digits, symbols) in a language with a counter are left
                     out of the syllable rates with their time (without word timings each
                     token's time is an equal share of its utterance). Without a text
                     counter the syllables are the acoustic nuclei inside the speaker's own
                     speech; nuclei inside overlap are left out with that time, and a piece
                     of speech without any nucleus is left out (a detection miss, not zero).
- words            = zh / ja / th without a word segmenter cannot delimit words: word-based
                     fields cover the other utterances only (None when there are none) and
                     content.character_count counts the letters of these utterances.
- rate curve       = words per minute of floor time in fixed 60 s windows that hold at least
                     5 s of floor time (the same unit as speaking_rate_wpm).
- filler / self-correction = Lexicons.find_fillers / find_corrections per utterance part
                     inside one run (the context rules live there). Self-correction hits at
                     most 2 tokens or 1 s apart inside one run are one repair.
- repetition       = immediately repeated token ("the the") or repeated bigram, inside one run,
                     between tokens at most _REPEAT_MAX_GAP_SEC apart (without word timings:
                     inside one utterance).
- false start      = raw word ending in '-' OR (confidence < low_word_confidence AND
                     duration < 0.15 s AND followed by a pause)
- prolongation     = word duration > 3x the speaker's median duration for words of the
                     same character length (needs >= 3 such words, else overall median);
                     None with fewer than 3 words
- sentence         = tokens up to a sentence end (tokenize.sentence_ends: . ! ? 。！？ । ؟ ...,
                     never after an abbreviation, initial or decimal; … only before an
                     upper-case word) or the end of a run; complete when its last token ends
                     with terminal punctuation (a final ellipsis is unfinished). Completion
                     and sentence length use only the runs that hold a sentence end (an
                     unpunctuated run says nothing about completion); None when no run does.
- keywords         = tf-idf of the speaker's words; a document is what one speaker said
                     in one window of the conversation (_keyword_window_sec): score =
                     (1 + ln tf) * ln((1 + N) / (1 + df)), so a term found in every document
                     scores 0 and is dropped. Function words (stopwords.json) and
                     single-token filler / backchannel entries are excluded; a keyword is
                     shown in its most frequent transcribed form.
- accent           = up to text.accent_max_windows windows of text.accent_window_sec spread
                     over the speaker's non-overlapped speech, classified in small batches by
                     the language's model (text.accent_models, else text.accent_model for
                     text.accent_languages); a cosine head's similarities are turned into
                     probabilities with softmax(_ACCENT_AAM_SCALE * cosine / T), an x-vector
                     head's log-posteriors with softmax(log p / T), and averaged over the
                     windows (weighted by length). T is the model's calibration.json
                     temperature (held-out speakers), else 1 (uncalibrated). Below the
                     abstain threshold the label is "und".
- group_relative   = speakers[].affect.group_relative: the speaker's f0 spread, syllable-peak
                     intensity spread (affect.baseline MADs) and median syllable rate as
                     robust z-scores against the norm of their accent group (data/norms/prosody_by_accent.json, Common
                     Voice read speech) when the accent label is calibrated and reaches
                     text.group_relative_min_confidence, and against text.listener_groups'
                     group of their language.
"""

from __future__ import annotations

import bisect
import functools
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, SttSegment, SttWord, subtract_spans, union_spans
from audioanalizer.schema import output as S
from audioanalizer.text import sentiment as sentiment_mod
from audioanalizer.text.lexicons import Lexicons, Tok
from audioanalizer.text.syllables import count_syllables, has_text_counter, syllable_count_note
from audioanalizer.text.tokenize import (
    SCRIPTIO_CONTINUA,
    ends_with_terminal,
    norm_lang,
    normalize,
    script_of,
    segmenter_available,
    sentence_ends,
    strip_punct,
    tokenize,
    tokenize_tagged,
)

__all__ = ["Lexicons", "TextMetrics"]

Span = tuple[float, float]

_RATE_WINDOW_SEC = 60.0
_RATE_WINDOW_MIN_SPEECH_SEC = 5.0
_REPEAT_MAX_GAP_SEC = 1.0  # tokens further apart are never a repetition
_REPAIR_MERGE_MAX_TOKENS = 2  # self-correction hits this close (tokens between) are one repair
_REPAIR_MERGE_MAX_SEC = 1.0  # ... or this close in time
_FALSE_START_MAX_SEC = 0.15
_PROLONGATION_FACTOR = 3.0
_PROLONGATION_MIN_WORDS = 3
_MATTR_WINDOW = 100
_NUMERIC_RE = re.compile(r"\d+(?:[.,:]\d+)*")

_ACCENT_SAMPLE_RATE_HZ = 16000  # the ECAPA accent model expects 16 kHz
_ACCENT_MIN_WINDOW_SEC = 1.0  # shorter pieces of speech are not classified
_ACCENT_BATCH_SIZE = 4  # windows per classify_batch call
# The CommonAccent ECAPA classifier outputs cosine similarities; its recipe trains them with
# AdditiveAngularMargin(margin=0.2, scale=30), so softmax(30 * cosine) is the posterior
# the training loss saw.
_ACCENT_AAM_SCALE = 30.0
_ACCENT_TOP_K = 3
_ERROR_DETAIL_MAX_CHARS = 120

_ACCENT = "speakers[].accent"
_GROUP_RELATIVE = "speakers[].affect.group_relative"
_ACCENT_NORMS_FILE = Path("norms") / "prosody_by_accent.json"
# norms table feature -> (speaker field holder, field): the z-score is keyed by the field name
# Spreads around the speaker's own median rather than p5-p95 ranges: a range moves with how
# much quiet material sits at the utterance edges (scripts/accent_norms.py, TABLE_FEATURES).
_NORM_FEATURES = {
    "f0_mad_st": ("baseline", "f0_mad_semitones"),
    "intensity_mad_db": ("baseline", "intensity_mad_db"),
    "rate_syl_per_sec": ("baseline", "rate_median_syl_per_sec"),
}
_WPM = "speakers[].delivery.speaking_rate_wpm"
_CURVE = "speakers[].delivery.rate_curve_wpm"
_RATE_CV = "speakers[].delivery.rate_variability_cv"
_SYL = "speakers[].delivery.speaking_rate_syl_per_sec"
_ART = "speakers[].delivery.articulation_rate_syl_per_sec"
_PAUSES = "speakers[].delivery.pauses"
_FILLERS = "speakers[].delivery.fillers"
_REPS = "speakers[].delivery.disfluencies.repetitions"
_FALSE_STARTS = "speakers[].delivery.disfluencies.false_starts"
_CORRECTIONS = "speakers[].delivery.disfluencies.self_corrections"
_PROLONG = "speakers[].delivery.disfluencies.prolongations"
_COMPLETION = "speakers[].delivery.sentence_completion_ratio"
_CLARITY = "speakers[].delivery.clarity"
_WORD_CONTENT = tuple(
    f"speakers[].content.{k}"
    for k in (
        "word_count", "unique_word_count", "type_token_ratio", "mattr_window_100",
        "mean_sentence_length_words", "sentence_length_std", "long_word_ratio", "top_keywords",
    )
)
_SENT_LEN = (
    "speakers[].content.mean_sentence_length_words",
    "speakers[].content.sentence_length_std",
)
_KEYWORDS = "speakers[].content.top_keywords"
_KEYWORD_WINDOW_MIN_SEC = 15.0  # keyword documents: windows of the conversation
_KEYWORD_WINDOW_MAX_SEC = 60.0
_SENTIMENT = "speakers[].content.sentiment"
_NO_TIMINGS = "no word timestamps"


# ============================================================================ data


@dataclass
class _Support:
    """What was skipped or used per language while speakers are processed."""

    skipped: dict[str, dict[str, str]] = field(default_factory=dict)  # lang -> path -> note
    # lang -> path -> note for metrics that have a value, computed another way
    noted: dict[str, dict[str, str]] = field(default_factory=dict)
    lexicons_used: dict[str, set[str]] = field(default_factory=dict)  # lang -> lexicon names
    sentiment_langs: set[str] = field(default_factory=set)

    def skip(self, lang: str, path: str, note: str) -> None:
        self.skipped.setdefault(lang, {}).setdefault(path, note)

    def skip_all(self, langs: Iterable[str], paths: Iterable[str], note: str) -> None:
        paths = list(paths)
        for lang in langs:
            for path in paths:
                self.skip(lang, path, note)

    def note_all(self, langs: Iterable[str], paths: Iterable[str], note: str) -> None:
        paths = list(paths)
        for lang in langs:
            for path in paths:
                self.noted.setdefault(lang, {}).setdefault(path, note)

    def used(self, lang: str, lexicon: str) -> None:
        self.lexicons_used.setdefault(lang, set()).add(lexicon)


@dataclass
class _Unit:
    """One token of an utterance."""

    surface: str  # as transcribed, trailing punctuation kept ("like,")
    pos: str | None  # segmenter part-of-speech tag, else None
    span: Span  # its words' span; without timings an equal share of the utterance
    timed: bool  # span comes from word timings
    word_idx: int | None = None  # first word it covers (index into the segment's words)

    @property
    def bare(self) -> str:
        return strip_punct(self.surface)

    @property
    def norm(self) -> str:
        return normalize(self.bare)

    def tok(self) -> Tok:
        start, end = self.span if self.timed else (None, None)
        return Tok(text=self.surface, start_sec=start, end_sec=end, pos=self.pos)


@dataclass
class _Piece:
    """The part of one utterance that lies inside one run."""

    seg_idx: int
    lang: str
    is_question: bool
    units: list[_Unit] = field(default_factory=list)
    words: list[SttWord] = field(default_factory=list)  # timed words (empty without timings)
    turn_initial: bool = False  # units[0] opens the run
    after_other_question: bool = False  # the run opens right after another speaker's question

    @property
    def extent(self) -> Span:
        return min(u.span[0] for u in self.units), max(u.span[1] for u in self.units)

    @property
    def delimits_words(self) -> bool:
        return _delimits_words(self.lang)


@dataclass
class _Run:
    """A stretch in which the speaker holds the floor (see the module docstring)."""

    span: Span
    pieces: list[_Piece] = field(default_factory=list)
    words: list[SttWord] = field(default_factory=list)  # timed words in time order


@dataclass
class _Speech:
    """One speaker's floor speech and its time base."""

    runs: list[_Run]
    timed: bool  # word timings exist (for every utterance unless `untimed` holds time)
    floor: list[Span]  # floor time, merged spans
    pauses: list[Span]  # within-run pauses (timed only)
    pause_after: set[int]  # id() of the words followed by a pause
    diar: list[Span]  # the speaker's diarized time
    untimed: list[Span] = field(default_factory=list)  # floor time of untimed utterances

    @property
    def pieces(self) -> list[_Piece]:
        return [p for r in self.runs for p in r.pieces]

    @property
    def words(self) -> list[SttWord]:
        return [w for r in self.runs for w in r.words]

    def langs(self, keep: Callable[[_Piece], bool] = lambda p: True) -> list[str]:
        return list(dict.fromkeys(p.lang for p in self.pieces if keep(p)))

    def minutes(self, excluded: list[Span] | None = None) -> float:
        """Floor minutes, without the `excluded` time."""
        return _length(subtract_spans(self.floor, excluded or [])) / 60.0


@dataclass
class _Sentence:
    length: int  # tokens
    complete: bool  # ends with terminal punctuation
    countable: bool  # every token is a word (no character units)


class _SpanIndex:
    """Merged spans with a fast "does (a, b) overlap any of them" test, and subtract_spans /
    _intersect against them that read only the spans near the other list (2026-11-19, review
    LXS-03: every window of the rate curve and every utterance or piece of the untimed and
    acoustic-syllable paths sorted and walked the whole list). subtract_spans skips the holes
    ending by a span's start and stops at the first one starting at or after its end, so the
    spans left out are ones it never cuts with: the results are its results, bit for bit."""

    def __init__(self, spans: list[Span]):
        self.spans = union_spans(spans)
        self._ends = [e for _, e in self.spans]
        self._starts = [s for s, _ in self.spans]

    def overlaps(self, a: float, b: float) -> bool:
        k = bisect.bisect_right(self._ends, a)
        return k < len(self.spans) and self.spans[k][0] < b

    def near(self, a: float, b: float) -> list[Span]:
        """The spans that end after `a` and start before `b` (all of them for a NaN bound)."""
        if not a <= b:
            return self.spans
        lo = bisect.bisect_right(self._ends, a)
        return self.spans[lo:bisect.bisect_left(self._starts, b, lo)]

    def cut(self, x: list[Span]) -> list[Span]:
        """subtract_spans(x, self.spans)."""
        x = union_spans(x)
        return subtract_spans(x, self.near(x[0][0], x[-1][1])) if x else []

    def meet(self, x: list[Span]) -> list[Span]:
        """_intersect(x, self.spans)."""
        x = union_spans(x)
        return subtract_spans(x, self.cut(x)) if x else []


# ============================================================================ stage


class TextMetrics:
    name = "text_metrics"
    requires = ("aligned", "language", "turns", "segment_flags", "syllable_nuclei_sec")
    provides = (
        "delivery_by_speaker",
        "content_by_speaker",
        "accent_by_speaker",
        "speaker_language",
        "language_support",
    )

    def __init__(self) -> None:
        # accent classifiers, loaded once per run: (model id, device) -> (classifier, None)
        # or (None, why it failed)
        self._accent_cache: dict[tuple[str, str], tuple[Any, str | None]] = {}
        self._accent_calibrated: dict[str, bool] = {}  # speaker -> their label came calibrated

    def preload(self, ctx: Context) -> None:
        """Start the sentiment model's load on a thread when this run's text will need it (the
        laya backend and some transcript text): the runner calls it from prosody's start
        (runner._LOAD_AT), and this stage's own load then waits for it (opt-tail, 2026-11-17)."""
        tcfg = ctx.config.text
        if tcfg.sentiment_backend == "laya" and any(s.text.strip() for s in ctx.stt_segments):
            sentiment_mod.preload(tcfg)

    def release_late(self) -> None:
        """Let go of the sentiment model and the accent classifiers (runner._make_room); the next
        use loads them again."""
        sentiment_mod.release()
        for key in [k for k, (clf, _why) in self._accent_cache.items() if clf is not None]:
            del self._accent_cache[key]

    def __call__(self, ctx: Context) -> None:
        try:
            self._run(ctx)
        finally:
            sentiment_mod.settle()  # no preload left running past this stage

    def _run(self, ctx: Context) -> None:
        # this run's speakers only: the ids repeat from file to file (review LCP-14)
        self._accent_calibrated.clear()
        cfg = ctx.config
        lex = Lexicons(cfg.data_dir)
        support = _Support()
        primary = norm_lang(ctx.language.primary) if ctx.language else "und"

        # G. per-speaker language (time-weighted over that speaker's segments)
        for spk in ctx.speaker_ids:
            ctx.speaker_language[spk] = _speaker_language(ctx, spk, primary)

        # F. accent (model-backed for configured languages only), then the delivery against
        # the accent group's norm
        for spk in ctx.speaker_ids:
            lang = ctx.speaker_language[spk].primary
            ctx.accent_by_speaker[spk] = self._accent(ctx, spk, lang, support)
            affect = ctx.affect_by_speaker.get(spk)
            if affect is not None:
                affect.group_relative = _group_relative(
                    ctx, spk, lang, support, self._accent_calibrated.get(spk, False)
                )

        # D/E. delivery + content, only when there is a transcript
        if ctx.has_transcript:
            langs = [_segment_lang(ctx, s, primary) for s in ctx.stt_segments]
            units = [_units(s, lang) for s, lang in zip(ctx.stt_segments, langs, strict=True)]
            keyword_idf = _keyword_idf(ctx, [{u.norm for u in us} for us in units])
            for spk in ctx.speaker_ids:
                if not ctx.speaker_segments(spk):
                    continue
                sp = _speech(ctx, spk, units, langs)
                sents = _sentences(sp)
                ctx.delivery_by_speaker[spk] = _delivery(ctx, sp, sents, lex, support)
                ctx.content_by_speaker[spk] = _content(
                    ctx, sp, sents, keyword_idf, lex, support
                )

        # H. coverage report
        ctx.language_support = _language_support(ctx, lex, support, primary)

    # ------------------------------------------------------------------------ F. accent

    def _accent(self, ctx: Context, spk: str, lang: str, support: _Support) -> S.Accent:
        tcfg = ctx.config.text
        if tcfg.accent_backend != "ecapa":
            support.skip(lang, _ACCENT, f"accent backend is '{tcfg.accent_backend}'")
            return S.Accent(language=lang, note=f"no accent classifier for {lang} (backend off)")
        model = accent_model_for(tcfg, lang)
        if model is None:
            support.skip(lang, _ACCENT, f"no accent classifier for {lang}")
            return S.Accent(language=lang, note=f"no accent classifier for {lang}")
        if ctx.audio is None:
            support.skip(lang, _ACCENT, "no audio loaded")
            return S.Accent(language=lang, note="no audio loaded")
        windows = _accent_windows(
            ctx.speaker_pieces(spk, exclude_overlap=True), ctx.sample_rate,
            tcfg.accent_window_sec, tcfg.accent_max_windows,
        )
        if not windows:
            return S.Accent(
                language=lang,
                note=f"no non-overlapped speech piece of {_ACCENT_MIN_WINDOW_SEC:g} s or more "
                "for the accent classifier",
            )
        clf, error = self._accent_classifier(ctx, model)
        if clf is None:
            note = error or "accent classifier unavailable"
            support.skip(lang, _ACCENT, note)
            return S.Accent(language=lang, note=note)
        cal = getattr(clf, "calibration", None) or {}
        self._accent_calibrated[spk] = bool(cal)
        temperature = float(cal.get("temperature", 1.0))
        probs = _accent_posteriors(clf, windows, temperature)
        order = [int(i) for i in np.argsort(-probs)[:_ACCENT_TOP_K]]
        labels = [str(x) for x in clf.hparams.label_encoder.decode_ndim(order)]
        _note_accent_model(ctx, model, lang)
        abstain = tcfg.accent_min_confidence
        if abstain is None:
            abstain = float(cal.get("abstain_below", 0.0))
        top = float(probs[order[0]])
        kind = getattr(clf, "output_kind", "cosine")
        how = (f"softmax({_ACCENT_AAM_SCALE:g} x cosine" if kind == "cosine" else "softmax(log p")
        how += f" / {temperature:g})" if cal else ")"
        note = (
            f"{how} averaged over {len(windows)} window(s) of up to "
            f"{tcfg.accent_window_sec:g} s; "
            + (f"temperature calibrated on held-out speakers ({cal.get('source', 'calibration.json')})"
               if cal else "uncalibrated probabilities")
        )
        if top < abstain:
            note += f"; abstained: top probability {top:.2f} below {abstain:g}"
        return S.Accent(
            language=lang,
            label=labels[0] if top >= abstain else "und",
            confidence=round(top, 4),
            alternatives=[
                {"label": label, "confidence": round(float(probs[i]), 4)}
                for label, i in zip(labels, order, strict=True)
            ],
            note=note,
        )

    def _accent_classifier(self, ctx: Context, model: str) -> tuple[Any, str | None]:
        """(classifier, None), loaded once per (model, device), or (None, why it failed)."""
        key = (model, ctx.device)
        if key not in self._accent_cache:
            try:
                self._accent_cache[key] = (_load_accent_classifier(ctx.config, model, ctx.device), None)
            # torch missing, model not cached / files partial, broken checkpoint or
            # unsupported hparams (ecapa.EcapaLoadError is a RuntimeError)
            except (ImportError, OSError, RuntimeError) as e:
                self._accent_cache[key] = (None, f"accent classifier unavailable: {_brief(e)}")
        return self._accent_cache[key]


# ============================================================================ helpers


def _brief(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    text = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
    return text[:_ERROR_DETAIL_MAX_CHARS]


def _length(spans: list[Span]) -> float:
    return sum(e - s for s, e in union_spans(spans))


def _intersect(a: list[Span], b: list[Span]) -> list[Span]:
    return subtract_spans(a, subtract_spans(a, b))


def _total_duration(ctx: Context) -> float:
    d = ctx.duration_sec
    if d > 0:
        return d
    ends = [s.end_sec for s in ctx.stt_segments] + [d_.end_sec for d_ in ctx.diar_segments]
    return max(ends) if ends else 0.0


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _pstd(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def _flag(ctx: Context, idx: int, key: str) -> bool:
    return bool(ctx.segment_flags.get(idx, {}).get(key, False))


def _segment_lang(ctx: Context, seg: SttSegment, primary: str) -> str:
    """The segment's own language, else its speaker's primary language."""
    lang = norm_lang(seg.language)
    if lang != "und":
        return lang
    sl = ctx.speaker_language.get(seg.speaker_id or "")
    return sl.primary if sl else primary


def _delimits_words(lang: str) -> bool:
    """False for scriptio-continua languages without an installed word segmenter."""
    return lang not in SCRIPTIO_CONTINUA or segmenter_available(lang)


def _excluded(pieces: list[_Piece], keep: Callable[[_Piece], bool]) -> list[Span]:
    """Time of the pieces a metric leaves out, minus the time of the pieces it keeps."""
    out = union_spans([p.extent for p in pieces if not keep(p)])
    return subtract_spans(out, [p.extent for p in pieces if keep(p)]) if out else []


# ============================================================================ tokens


def _word_text(words: list[SttWord], lang: str) -> tuple[str, list[int]]:
    """The segment text rebuilt from its words and, per character, the index of the word
    it comes from (-1 for an inserted separator). Raw backend tokens carry their own
    spacing; without them words are joined by a space (nothing in scriptio continua)."""
    if all(w.raw is not None for w in words):
        parts, sep = [w.raw or "" for w in words], ""
    else:
        parts, sep = [w.text.strip() for w in words], "" if lang in SCRIPTIO_CONTINUA else " "
    chars: list[str] = []
    owner: list[int] = []
    for i, part in enumerate(parts):
        if i and sep:
            chars.append(sep)
            owner.append(-1)
        chars.append(part)
        owner.extend([i] * len(part))
    return "".join(chars), owner


def _closing_punct(ch: str) -> bool:
    """Punctuation that ends the token before it: anything but an opening bracket or
    quote (Ps, Pi), which belongs to the next token ("言った。「明日" keeps its 。)."""
    cat = unicodedata.category(ch)
    return cat.startswith("P") and cat not in ("Ps", "Pi")


def _free_punct_end(text: str, k: int) -> int:
    """End of a free-standing run of closing punctuation starting at k (French "va ?",
    "bien !", "Bonjour »"), else k. Straight quotes are left alone: after a space they
    usually open a quotation."""
    j = k
    while j < len(text) and _closing_punct(text[j]) and text[j] not in "\"'":
        j += 1
    return j if j > k and (j == len(text) or text[j].isspace()) else k


def _units(seg: SttSegment, lang: str) -> list[_Unit]:
    """The segment's tokens. With word timings each token spans the words it covers;
    without, every token holds the whole segment span until _spread() shares it out.
    A token's surface keeps the closing punctuation after it, also across a space."""
    words = seg.words
    text, owner = _word_text(words, lang) if words else (seg.text, [])
    out: list[_Unit] = []
    cursor = 0
    for tok, pos in tokenize_tagged(text, lang):
        at = text.find(tok, cursor)
        idx: list[int] = []
        surface = tok
        if at >= 0:
            end = at + len(tok)
            while end < len(text) and _closing_punct(text[end]):
                end += 1
            surface = text[at:end]
            k = end
            while k < len(text) and text[k].isspace():
                k += 1
            if k > end and (free := _free_punct_end(text, k)) > k:
                surface, end = surface + text[k:free], free
            cursor = end
            idx = [owner[j] for j in range(at, at + len(tok)) if owner and owner[j] >= 0]
        if not words:
            out.append(_Unit(surface, pos, (seg.start_sec, seg.end_sec), timed=False))
            continue
        first = idx[0] if idx else ((out[-1].word_idx or 0) if out else 0)
        last = idx[-1] if idx else first
        span = (words[first].start_sec, max(w.end_sec for w in words[first : last + 1]))
        out.append(_Unit(surface, pos, span, timed=True, word_idx=first))
    return out


def _spread(units: list[_Unit], extent: Span) -> list[_Unit]:
    """Untimed tokens with an equal share of `extent` each (time accounting only)."""
    start, end = extent
    step = (end - start) / len(units)
    return [
        replace(u, span=(start + k * step, start + (k + 1) * step)) for k, u in enumerate(units)
    ]


# ============================================================================ floor


def _other_floor(ctx: Context, spk: str) -> list[Span]:
    """Other speakers' floor speech: their turns (all-backchannel turns and short turns
    without any transcript are not floor) and their non-backchannel segments."""
    bc_max = ctx.config.thresholds.backchannel_max_sec
    spans: list[Span] = []
    for t in ctx.turns:
        if t.speaker_id == spk:
            continue
        if t.segment_ids:
            if all(_flag(ctx, i, "is_backchannel") for i in t.segment_ids):
                continue
        elif t.duration_sec <= bc_max:
            continue
        spans.append((t.start_sec, t.end_sec))
    for i, s in enumerate(ctx.stt_segments):
        if s.speaker_id not in (None, spk) and not _flag(ctx, i, "is_backchannel"):
            spans.append((s.start_sec, s.end_sec))
    return union_spans(spans)


def _floor_breaks(prev_end: float, next_start: float, other: _SpanIndex, lapse_sec: float) -> bool:
    """True when the gap between two stretches of the speaker's speech ends their run."""
    if next_start - prev_end >= lapse_sec:
        return True
    return next_start > prev_end and other.overlaps(prev_end, next_start)


def _speech(ctx: Context, spk: str, units: list[list[_Unit]], langs: list[str]) -> _Speech:
    utts = [
        i for i, s in enumerate(ctx.stt_segments)
        if s.speaker_id == spk and units[i] and not _flag(ctx, i, "is_backchannel")
    ]
    other = _SpanIndex(_other_floor(ctx, spk))
    diar = ctx.speaker_spans(spk)
    with_words = [i for i in utts if ctx.stt_segments[i].words]
    without = [i for i in utts if not ctx.stt_segments[i].words]
    timed = bool(with_words)
    untimed: list[Span] = []
    if timed:
        runs = _timed_runs(ctx, with_words, units, langs, other)
        loose = _untimed_runs(ctx, without, units, langs, other, _SpanIndex(diar)) if without else []
        untimed = union_spans(subtract_spans([r.span for r in loose], other.spans))
        floor = union_spans([r.span for r in runs] + untimed)
        pauses, pause_after, masked = _pauses(runs, ctx.config.thresholds.pause_min_sec,
                                              _SpanIndex(untimed))
        untimed = union_spans(untimed + masked)  # what pauses there were is unknown
        runs = sorted(runs + loose, key=lambda r: r.span)
    else:
        runs = _untimed_runs(ctx, utts, units, langs, other, _SpanIndex(diar))
        floor = subtract_spans([r.span for r in runs], other.spans)
        pauses, pause_after = [], set()
    _mark_turn_context(ctx, spk, runs)
    return _Speech(runs, timed, floor, pauses, pause_after, diar, untimed)


def _timed_runs(
    ctx: Context, utts: list[int], units: list[list[_Unit]], langs: list[str], other: _SpanIndex
) -> list[_Run]:
    """Runs built word by word, then each utterance cut into one piece per run."""
    segs = ctx.stt_segments
    lapse = ctx.config.thresholds.turn_lapse_sec
    items = sorted(
        ((w, i, wi) for i in utts for wi, w in enumerate(segs[i].words)),
        key=lambda t: (t[0].start_sec, t[0].end_sec),
    )
    run_of: dict[tuple[int, int], int] = {}
    runs: list[_Run] = []
    max_end = 0.0
    for w, i, wi in items:
        if not runs or _floor_breaks(max_end, w.start_sec, other, lapse):
            runs.append(_Run(span=(w.start_sec, w.end_sec)))
            max_end = w.end_sec
        run = runs[-1]
        run.words.append(w)
        max_end = max(max_end, w.end_sec)
        run.span = (run.span[0], max_end)
        run_of[(i, wi)] = len(runs) - 1

    pieces: dict[tuple[int, int], _Piece] = {}

    def piece(rid: int, i: int) -> _Piece:
        if (rid, i) not in pieces:
            pieces[(rid, i)] = _Piece(i, langs[i], _flag(ctx, i, "is_question"))
        return pieces[(rid, i)]

    for i in utts:
        for wi, w in enumerate(segs[i].words):
            piece(run_of[(i, wi)], i).words.append(w)
        for u in units[i]:
            piece(run_of[(i, u.word_idx or 0)], i).units.append(u)
    for (rid, _i), p in pieces.items():
        if p.units:
            runs[rid].pieces.append(p)
    for run in runs:
        run.pieces.sort(key=lambda p: p.extent)
    return runs


def _untimed_runs(
    ctx: Context,
    utts: list[int],
    units: list[list[_Unit]],
    langs: list[str],
    other: _SpanIndex,
    diar: _SpanIndex,
) -> list[_Run]:
    """Runs of whole utterances; each utterance spans the speaker's diarized speech in it."""
    segs = ctx.stt_segments
    lapse = ctx.config.thresholds.turn_lapse_sec
    runs: list[_Run] = []
    max_end = 0.0
    for i in sorted(utts, key=lambda i: (segs[i].start_sec, segs[i].end_sec)):
        seg = segs[i]
        cover = diar.meet([(seg.start_sec, seg.end_sec)])
        extent = (cover[0][0], cover[-1][1]) if cover else (seg.start_sec, seg.end_sec)
        p = _Piece(i, langs[i], _flag(ctx, i, "is_question"), units=_spread(units[i], extent))
        if not runs or _floor_breaks(max_end, extent[0], other, lapse):
            runs.append(_Run(span=extent))
            max_end = extent[1]
        run = runs[-1]
        run.pieces.append(p)
        max_end = max(max_end, extent[1])
        run.span = (run.span[0], max_end)
    return runs


def _mark_turn_context(ctx: Context, spk: str, runs: list[_Run]) -> None:
    """Set turn_initial / after_other_question on the first piece of every run: the run
    opens within answer_window_sec after the end of the latest-ending other speaker's
    non-backchannel utterance that started before it, and that utterance is a question."""
    window = ctx.config.thresholds.answer_window_sec
    others = sorted(
        (s.start_sec, s.end_sec, _flag(ctx, i, "is_question"))
        for i, s in enumerate(ctx.stt_segments)
        if s.speaker_id not in (None, spk) and not _flag(ctx, i, "is_backchannel")
    )
    starts = [o[0] for o in others]
    latest: list[int] = []  # latest[k]: index of the latest-ending of others[0..k]
    for k, o in enumerate(others):
        latest.append(k if not latest or o[1] >= others[latest[-1]][1] else latest[-1])
    reach = float("-inf")  # an untimed utterance's run can lie inside a timed run
    for run in runs:
        inside, reach = run.span[0] < reach, max(reach, run.span[1])
        if not run.pieces or inside:
            continue
        first = run.pieces[0]
        first.turn_initial = True
        k = bisect.bisect_left(starts, run.span[0]) - 1
        if k >= 0:
            _s, end, is_q = others[latest[k]]
            first.after_other_question = is_q and run.span[0] - end <= window


def _pauses(
    runs: list[_Run], min_sec: float, speech: _SpanIndex
) -> tuple[list[Span], set[int], list[Span]]:
    """Within-run gaps >= min_sec, the ids of the words right before them, and the gaps
    left out because they hold `speech` (the speaker's untimed utterances: how much of
    such a gap is pause is unknown)."""
    spans: list[Span] = []
    after: set[int] = set()
    masked: list[Span] = []
    for run in runs:
        if not run.words:
            continue
        last = run.words[0]
        for w in run.words[1:]:
            if w.start_sec > last.end_sec and speech.overlaps(last.end_sec, w.start_sec):
                masked.append((last.end_sec, w.start_sec))
            elif w.start_sec - last.end_sec >= min_sec:
                spans.append((last.end_sec, w.start_sec))
                after.add(id(last))
            if w.end_sec > last.end_sec:
                last = w
    return spans, after, masked


# ============================================================================ G. language


def _speaker_language(ctx: Context, spk: str, primary: str) -> S.SpeakerLanguage:
    weights: dict[str, float] = {}
    for s in ctx.speaker_segments(spk):
        lang = norm_lang(s.language)
        if lang == "und":
            continue
        weights[lang] = weights.get(lang, 0.0) + max(0.0, s.end_sec - s.start_sec)
    total = sum(weights.values())
    if total <= 0:
        return S.SpeakerLanguage(primary=primary, distribution={primary: 1.0})
    dist = {k: round(v / total, 4) for k, v in sorted(weights.items(), key=lambda kv: -kv[1])}
    return S.SpeakerLanguage(primary=max(dist.items(), key=lambda kv: kv[1])[0], distribution=dist)


# ============================================================================ F. accent


def accent_model_for(tcfg: Any, lang: str) -> str | None:
    """The accent model of a language: text.accent_models, else text.accent_model when the
    language is in text.accent_languages, else None."""
    for key, model in tcfg.accent_models.items():
        if norm_lang(key) == lang:
            return model
    if lang in {norm_lang(a) for a in tcfg.accent_languages}:
        return tcfg.accent_model
    return None


def _note_accent_model(ctx: Context, model: str, lang: str) -> None:
    """pipeline_info.accent_models (each model once, with the languages it classified) and
    accent_id (the first one)."""
    info = ctx.pipeline_info
    for m in info.accent_models:
        if m.model == model:
            if lang not in (m.languages or []):
                m.languages = [*(m.languages or []), lang]
            break
    else:
        info.accent_models.append(S.ModelInfo(name="ecapa", model=model, languages=[lang]))
    if info.accent_id is None:
        info.accent_id = info.accent_models[0]


def _load_accent_classifier(cfg: Config, model: str, device: str) -> Any:
    """An accent classifier, read in place from the HF cache (models_dir/hub) or a folder."""
    from audioanalizer import ecapa  # no torch import until a model is loaded

    return ecapa.load_classifier(model, cfg.models_dir, device, offline=cfg.offline)


def _accent_windows(
    pieces: list[np.ndarray], sr: int, window_sec: float, max_windows: int
) -> list[np.ndarray]:
    """Up to `max_windows` windows of the speaker's own audio at 16 kHz, spread evenly over
    the time-ordered candidates: each piece cut into `window_sec` windows, its remainder
    (and a shorter piece) kept when at least _ACCENT_MIN_WINDOW_SEC long. Windows never
    cross pieces, so there are no junctions."""
    win = max(1, round(window_sec * sr))
    min_len = round(_ACCENT_MIN_WINDOW_SEC * sr)
    cands = [
        piece[a : a + win]
        for piece in pieces
        for a in range(0, len(piece), win)
        if len(piece[a : a + win]) >= min_len
    ]
    if len(cands) > max_windows:
        step = (len(cands) - 1) / (max_windows - 1) if max_windows > 1 else 0.0
        mid = (len(cands) - 1) // 2
        picks = [round(k * step) for k in range(max_windows)] if max_windows > 1 else [mid]
        cands = [cands[k] for k in picks]
    return [_resample_16k(x, sr) for x in cands]


def _resample_16k(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if sr == _ACCENT_SAMPLE_RATE_HZ:
        return x
    from scipy.signal import resample_poly

    g = math.gcd(_ACCENT_SAMPLE_RATE_HZ, sr)
    return resample_poly(x, _ACCENT_SAMPLE_RATE_HZ // g, sr // g).astype(np.float32)


def _accent_posteriors(clf: Any, windows: list[np.ndarray], temperature: float = 1.0) -> np.ndarray:
    """Length-weighted mean over the windows of softmax(_ACCENT_AAM_SCALE * cosine / T) (a
    cosine head) or softmax(log p / T) (an x-vector head's log-posteriors)."""
    import torch  # type: ignore[import-not-found]

    cosine = getattr(clf, "output_kind", "cosine") == "cosine"

    total: np.ndarray | None = None
    weight = 0.0
    for b in range(0, len(windows), _ACCENT_BATCH_SIZE):
        batch = windows[b : b + _ACCENT_BATCH_SIZE]
        longest = max(len(x) for x in batch)
        wavs = np.zeros((len(batch), longest), dtype=np.float32)
        for k, x in enumerate(batch):
            wavs[k, : len(x)] = x
        rel_lens = np.array([len(x) / longest for x in batch], dtype=np.float32)
        with torch.no_grad():
            out_prob, _score, _index, _labels = clf.classify_batch(
                torch.from_numpy(wavs), torch.from_numpy(rel_lens)
            )
        out = _to_numpy(out_prob).astype(np.float64).reshape(len(batch), -1)
        z = (_ACCENT_AAM_SCALE * out if cosine else out) / temperature
        probs = np.exp(z - z.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        lens = np.array([len(x) for x in batch], dtype=np.float64)
        part = (probs * lens[:, None]).sum(axis=0)
        total = part if total is None else total + part
        weight += float(lens.sum())
    assert total is not None
    return total / weight


def _to_numpy(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


# ============================================================================ D. delivery


def _delivery(
    ctx: Context, sp: _Speech, sents: list[_Sentence] | None, lex: Lexicons, support: _Support
) -> S.Delivery:
    th = ctx.config.thresholds
    if not sp.runs:  # the speaker only gave backchannels: nothing to measure
        return S.Delivery(
            pauses=S.Pauses(
                count=None, per_minute=None, long_pause_count=None,
                long_pause_threshold_sec=th.long_pause_sec, pause_time_ratio=None,
            ),
            disfluencies=S.Disfluencies(
                repetitions=None, false_starts=None, prolongations=None, total_per_minute=None
            ),
        )
    langs = sp.langs()
    floor_min = sp.minutes()
    if not sp.timed:
        support.skip_all(langs, (_PAUSES, _ART), f"{_NO_TIMINGS}; pauses unknown")
        support.skip_all(langs, (_FALSE_STARTS, _PROLONG), f"{_NO_TIMINGS}/confidences")
    elif sp.untimed:
        support.skip_all(
            sp.langs(lambda p: not p.words), (_PAUSES, _ART, _FALSE_STARTS, _PROLONG),
            f"some utterances have {_NO_TIMINGS}; left out of these with their time",
        )

    # --- rate --------------------------------------------------------------------------
    char_langs = sp.langs(lambda p: not p.delimits_words)
    support.skip_all(
        char_langs, (_WPM, _CURVE, _RATE_CV), "no word segmenter; words cannot be delimited"
    )
    word_pieces = [p for p in sp.pieces if p.delimits_words]
    wpm, curve, cv = None, [], None
    if word_pieces:
        no_words = _excluded(sp.pieces, lambda p: p.delimits_words)
        word_min = sp.minutes(no_words)
        n_words = sum(len(p.units) for p in word_pieces)
        wpm = round(n_words / word_min, 1) if word_min > 0 else None
        curve = _rate_curve(ctx, sp, word_pieces, no_words)
        if len(curve) >= 2:
            vals = [p.wpm for p in curve]
            m = _mean(vals)
            cv = round(_pstd(vals) / m, 4) if m > 0 else None
    syl_rate, art_rate = _syllable_rates(ctx, sp, support)

    # --- fillers / disfluencies --------------------------------------------------------
    fillers = _fillers(ctx, sp, lex, support)
    support.skip_all(char_langs, (_REPS,), "no word segmenter; words cannot be delimited")
    repetitions = _repetitions(sp) if word_pieces else None
    false_starts = _false_starts(sp, th.low_word_confidence) if sp.timed else None
    self_corrections = _self_corrections(ctx, sp, lex, support)
    prolongations = _prolongations(sp.words) if sp.timed else None
    parts = [x for x in (repetitions, false_starts, self_corrections, prolongations) if x is not None]
    disfl = S.Disfluencies(
        repetitions=repetitions,
        false_starts=false_starts,
        self_corrections=self_corrections,
        prolongations=prolongations,
        total_per_minute=round(sum(parts) / floor_min, 3) if parts and floor_min > 0 else None,
    )

    # --- sentence completion -----------------------------------------------------------
    completion = None
    if sents:
        completion = round(sum(1 for s in sents if s.complete) / len(sents), 4)
    else:
        support.skip_all(langs, (_COMPLETION,), "STT wrote no terminal punctuation in these turns")

    return S.Delivery(
        speaking_rate_wpm=wpm,
        speaking_rate_syl_per_sec=syl_rate,
        articulation_rate_syl_per_sec=art_rate,
        rate_variability_cv=cv,
        rate_curve_wpm=curve,
        pauses=_pause_stats(sp, th.long_pause_sec, sp.minutes(sp.untimed)),
        fillers=fillers,
        disfluencies=disfl,
        sentence_completion_ratio=completion,
        clarity=_clarity(ctx, sp, support),
    )


def _pause_stats(sp: _Speech, long_pause_sec: float, floor_min: float) -> S.Pauses:
    if not sp.timed:
        return S.Pauses(
            count=None, per_minute=None, long_pause_count=None,
            long_pause_threshold_sec=long_pause_sec, pause_time_ratio=None,
        )
    lens = [e - s for s, e in sp.pauses]
    return S.Pauses(
        count=len(lens),
        per_minute=round(len(lens) / floor_min, 3) if floor_min > 0 else None,
        mean_sec=round(_mean(lens), 3) if lens else None,
        median_sec=round(statistics.median(lens), 3) if lens else None,
        max_sec=round(max(lens), 3) if lens else None,
        long_pause_count=sum(1 for p in lens if p >= long_pause_sec),
        long_pause_threshold_sec=long_pause_sec,
        pause_time_ratio=round(sum(lens) / (floor_min * 60.0), 4) if floor_min > 0 else None,
    )


def _count_in(sorted_times: list[float], spans: list[Span]) -> int:
    return sum(
        bisect.bisect_right(sorted_times, e) - bisect.bisect_left(sorted_times, s)
        for s, e in union_spans(spans)
    )


def _syllable_rates(
    ctx: Context, sp: _Speech, support: _Support
) -> tuple[float | None, float | None]:
    """(speaking rate, articulation rate) in syllables per second. Text counts where the
    utterance language has a counter, else acoustic nuclei inside the speaker's speech.
    Nuclei inside overlap (a mix of voices) are not the speaker's, and that time is left
    out; a piece of speech with no nucleus is a detection miss, not zero syllables, so it
    is left out too (all None when nothing is left)."""
    nuclei = sorted(ctx.syllable_nuclei_sec)
    overlaps = _SpanIndex(ctx.overlap_spans())
    diar = _SpanIndex(sp.diar)
    syllables = 0
    timed_syllables = 0  # of the utterances with word timings (the articulation rate)
    counted: list[Span] = []
    excluded: list[Span] = []
    for p in sp.pieces:
        if has_text_counter(p.lang):
            for u in p.units:
                n = count_syllables(u.bare, p.lang)
                if n is None:
                    excluded.append(u.span)
                else:
                    syllables += n
                    timed_syllables += n if p.words else 0
                    counted.append(u.span)
        elif nuclei:
            own = [u.span for u in p.units] if p.words else diar.meet([p.extent])
            n = _count_in(nuclei, overlaps.cut(own))
            excluded.append(p.extent)
            if n:
                syllables += n
                timed_syllables += n if p.words else 0
                counted.extend(overlaps.cut([p.extent]))
        else:
            excluded.append(p.extent)
            note = f"no text syllable counter for {p.lang} and no acoustic syllable nuclei"
            support.skip(p.lang, _SYL, note)
    if not counted:
        support.skip_all(sp.langs(), (_SYL, _ART), "no countable syllables")
        return None, None
    out = subtract_spans(union_spans(excluded), counted)
    floor_sec = _length(subtract_spans(sp.floor, out))
    syl_rate = round(syllables / floor_sec, 3) if floor_sec > 0 else None
    art_rate = None
    if sp.timed:
        art_sec = _length(subtract_spans(subtract_spans(sp.floor, sp.pauses + sp.untimed), out))
        art_rate = round(timed_syllables / art_sec, 3) if art_sec > 0 and timed_syllables else None
    return syl_rate, art_rate


def _rate_curve(
    ctx: Context, sp: _Speech, word_pieces: list[_Piece], excluded: list[Span]
) -> list[S.RatePoint]:
    """Words per minute of floor time in fixed windows (the unit of speaking_rate_wpm)."""
    events = sorted(u.span[0] for p in word_pieces for u in p.units)
    if not events:
        return []
    base = _SpanIndex(subtract_spans(sp.floor, excluded))
    total = max(_total_duration(ctx), events[-1] + 1e-3)
    curve: list[S.RatePoint] = []
    for i in range(math.ceil(total / _RATE_WINDOW_SEC)):
        w0, w1 = i * _RATE_WINDOW_SEC, (i + 1) * _RATE_WINDOW_SEC
        floor_sec = _length(_intersect(base.near(w0, w1), [(w0, w1)]))  # the window's spans
        if floor_sec < _RATE_WINDOW_MIN_SPEECH_SEC:
            continue
        count = bisect.bisect_left(events, w1) - bisect.bisect_left(events, w0)
        curve.append(
            S.RatePoint(start_sec=w0, end_sec=min(w1, total), wpm=round(count / (floor_sec / 60.0), 1))
        )
    return curve


def _median_one_syllable_sec(sp: _Speech) -> float | None:
    """Median duration of the speaker's one-syllable words (None without timings)."""
    durs = [
        w.end_sec - w.start_sec
        for p in sp.pieces
        for w in p.words
        if count_syllables(strip_punct(w.text), p.lang) == 1
    ]
    return statistics.median(durs) if durs else None


def _lexicon_usable(
    p: _Piece, entries: list[str], support: _Support, path: str, name: str
) -> bool:
    """A lexicon can be applied to the piece: words can be delimited and the lexicon exists."""
    if not p.delimits_words:
        note = f"no word segmenter for {p.lang}; the {name} lexicon is matched on words only"
        support.skip(p.lang, path, note)
        return False
    if not entries:
        support.skip(p.lang, path, f"no {name} lexicon for {p.lang}")
        return False
    return True


def _fillers(ctx: Context, sp: _Speech, lex: Lexicons, support: _Support) -> S.Fillers | None:
    th = ctx.config.thresholds
    usable = [
        p for p in sp.pieces
        if _lexicon_usable(p, lex.fillers(p.lang), support, _FILLERS, "filler")
    ]
    if not usable:
        return None  # not computed; zero would read as "no fillers"
    usable_ids = {id(p) for p in usable}
    minutes = sp.minutes(_excluded(sp.pieces, lambda p: id(p) in usable_ids))
    if minutes <= 0:
        return None
    median_syl = _median_one_syllable_sec(sp)
    by_entry: Counter[str] = Counter()
    for p in usable:
        support.used(p.lang, "fillers")
        hits = lex.find_fillers(
            [u.tok() for u in p.units],
            p.lang,
            turn_initial=p.turn_initial,
            after_other_question=p.after_other_question,
            is_question=p.is_question,
            pause_min_sec=th.pause_min_sec,
            median_syllable_sec=median_syl,
        )
        by_entry.update(entry for _s, _e, entry in hits)
    count = sum(by_entry.values())
    n_words = sum(len(p.units) for p in usable)
    return S.Fillers(
        count=count,
        per_minute=round(count / minutes, 3),
        ratio_of_words=round(count / n_words, 4) if n_words else None,
        by_token=dict(by_entry.most_common()),
    )


def _self_corrections(ctx: Context, sp: _Speech, lex: Lexicons, support: _Support) -> int | None:
    """Repairs: correction-marker hits per piece, merged inside a run when they are at most
    _REPAIR_MERGE_MAX_TOKENS tokens or _REPAIR_MERGE_MAX_SEC apart."""
    pause_min = ctx.config.thresholds.pause_min_sec
    applied = False
    total = 0
    for run in sp.runs:
        hits: list[tuple[int, int, Span | None]] = []  # run token start, end, time span
        offset = 0
        for p in run.pieces:
            entries = lex.correction_markers(p.lang)
            if _lexicon_usable(p, entries, support, _CORRECTIONS, "correction marker"):
                applied = True
                support.used(p.lang, "correction_markers")
                found = lex.find_corrections(
                    [u.tok() for u in p.units],
                    p.lang,
                    turn_initial=p.turn_initial,
                    after_other_question=p.after_other_question,
                    pause_min_sec=pause_min,
                )
                for s, e, _entry in found:
                    first, last = p.units[s], p.units[e - 1]
                    span = (first.span[0], last.span[1]) if first.timed else None
                    hits.append((offset + s, offset + e, span))
            offset += len(p.units)
        total += _merged_repairs(hits)
    return total if applied else None


def _merged_repairs(hits: list[tuple[int, int, Span | None]]) -> int:
    count = 0
    prev: tuple[int, int, Span | None] | None = None
    for start, end, span in sorted(hits, key=lambda h: h[0]):
        if prev is not None:
            near_tokens = start - prev[1] <= _REPAIR_MERGE_MAX_TOKENS
            near_time = (
                span is not None and prev[2] is not None
                and span[0] - prev[2][1] <= _REPAIR_MERGE_MAX_SEC
            )
            if near_tokens or near_time:
                merged = (prev[2][0], max(prev[2][1], span[1])) if span and prev[2] else None
                prev = (prev[0], max(prev[1], end), merged)
                continue
        count += 1
        prev = (start, end, span)
    return count


def _chains(run: _Run) -> Iterator[list[str]]:
    """Normalised word tokens of a run, cut where words cannot be compared: at a piece whose
    words cannot be delimited, at a gap over _REPEAT_MAX_GAP_SEC, or (untimed) a piece edge."""
    chain: list[_Unit] = []
    for p in run.pieces:
        if not p.delimits_words:
            yield [u.norm for u in chain]
            chain = []
            continue
        for k, u in enumerate(p.units):
            if chain and (
                (not u.timed and k == 0)
                or (u.timed and u.span[0] - chain[-1].span[1] > _REPEAT_MAX_GAP_SEC)
            ):
                yield [c.norm for c in chain]
                chain = []
            chain.append(u)
    yield [u.norm for u in chain]


def _repetitions(sp: _Speech) -> int:
    n = 0
    for run in sp.runs:
        for tokens in _chains(run):
            n += _repeats(tokens)
    return n


def _repeats(tokens: list[str]) -> int:
    n = 0
    for i in range(len(tokens) - 1):
        if tokens[i] == tokens[i + 1]:
            n += 1
    for i in range(len(tokens) - 3):
        if tokens[i] != tokens[i + 1] and tokens[i : i + 2] == tokens[i + 2 : i + 4]:
            n += 1
    return n


def _false_starts(sp: _Speech, low_conf: float) -> int:
    n = 0
    for w in sp.words:
        raw = w.text.strip()
        if raw.endswith(("-", "‐", "–")) and len(strip_punct(raw)) > 0:
            n += 1
            continue
        dur = w.end_sec - w.start_sec
        if (
            w.confidence is not None
            and w.confidence < low_conf
            and dur < _FALSE_START_MAX_SEC
            and id(w) in sp.pause_after
        ):
            n += 1
    return n


def _prolongations(words: list[SttWord]) -> int | None:
    durs = [
        (len(b), max(0.0, w.end_sec - w.start_sec))
        for w in words
        if (b := strip_punct(w.text))
    ]
    if len(durs) < _PROLONGATION_MIN_WORDS:
        return None  # no reliable reference duration
    by_len: dict[int, list[float]] = {}
    for ln, d in durs:
        by_len.setdefault(ln, []).append(d)
    overall = statistics.median(d for _, d in durs)
    # each length's median once (2026-11-19, review TXM-01: it was sorted again for every
    # word, quadratic in a speaker's words); the same lists, so the same values
    refs = {ln: statistics.median(g) if len(g) >= _PROLONGATION_MIN_WORDS else overall
            for ln, g in by_len.items()}
    n = 0
    for ln, d in durs:
        ref = refs[ln]
        if ref > 0 and d > _PROLONGATION_FACTOR * ref:
            n += 1
    return n


def _sentences(sp: _Speech) -> list[_Sentence] | None:
    """Sentences of the runs that hold sentence-ending punctuation; None when no run does.
    Ends follow tokenize.sentence_ends (no end after an abbreviation, initial or decimal);
    a sentence is complete when its last token ends with terminal punctuation (not after a
    final ellipsis). The run's most common utterance language picks the terminal set."""
    out: list[_Sentence] = []
    scored = False
    for run in sp.runs:
        toks = [(u, p.delimits_words) for p in run.pieces for u in p.units]
        if not toks:
            continue
        langs = [p.lang for p in run.pieces for _ in p.units]
        lang = Counter(langs).most_common(1)[0][0]  # ties: the first one seen, not the hash order
        ends = sentence_ends([u.surface for u, _ in toks], lang=lang)
        if not any(ends):
            continue
        scored = True
        length, countable = 0, True
        for (u, is_word), end in zip(toks, ends, strict=True):
            length += 1
            countable = countable and is_word
            if end:
                out.append(_Sentence(length, ends_with_terminal(u.surface, lang=lang), countable))
                length, countable = 0, True
        if length:
            out.append(_Sentence(length, False, countable))
    return out if scored else None


def _clarity(ctx: Context, sp: _Speech, support: _Support) -> S.Clarity | None:
    th = ctx.config.thresholds
    # Word scores only when every word has one: words timed by the forced aligner (Granite,
    # Qwen3-ASR) have none, and mixing scored and unscored speech would measure a subset.
    if sp.timed and not sp.untimed and all(w.confidence is not None for w in sp.words):
        confs = [float(w.confidence) for w in sp.words]
    else:
        confs = [
            math.exp(min(0.0, lp))
            for p in sp.pieces
            if (lp := ctx.stt_segments[p.seg_idx].avg_logprob) is not None
            for _ in p.units
        ]
        if confs:  # a value, from another source: a note, not a skip
            support.note_all(
                sp.langs(), (_CLARITY,),
                "no word confidences; clarity derived from segment exp(avg_logprob)",
            )
        else:
            support.skip_all(
                sp.langs(), (_CLARITY,),
                "STT exposes no word or segment confidences; clarity not computed",
            )
    if not confs:
        return None
    return S.Clarity(
        mean_word_confidence=round(_mean(confs), 4),
        low_confidence_word_ratio=round(
            sum(1 for c in confs if c < th.low_word_confidence) / len(confs), 4
        ),
        low_confidence_threshold=th.low_word_confidence,
    )


# ============================================================================ E. content


def _content(
    ctx: Context,
    sp: _Speech,
    sents: list[_Sentence] | None,
    keyword_idf: tuple[Callable[[str], float], int],
    lex: Lexicons,
    support: _Support,
) -> S.Content:
    cfg = ctx.config
    word_pieces = [p for p in sp.pieces if p.delimits_words]
    char_pieces = [p for p in sp.pieces if not p.delimits_words]
    support.skip_all(
        sp.langs(lambda p: not p.delimits_words),
        _WORD_CONTENT,
        "no word segmenter; words cannot be delimited (see content.character_count)",
    )
    tokens = [u.norm for p in word_pieces for u in p.units]
    n = len(tokens)
    words_known = bool(word_pieces)
    uniq = len(set(tokens))
    mattr = None
    if n >= _MATTR_WINDOW:
        vals = [
            len(set(tokens[i : i + _MATTR_WINDOW])) / _MATTR_WINDOW for i in range(n - _MATTR_WINDOW + 1)
        ]
        mattr = round(_mean(vals), 4)

    lens = [s.length for s in sents or [] if s.countable]
    if sents is None and sp.runs:
        support.skip_all(sp.langs(), _SENT_LEN, "STT wrote no terminal punctuation in these turns")

    long_ratio = _long_word_ratio(tokens)
    if long_ratio is None and tokens:
        support.skip_all(
            sp.langs(lambda p: p.delimits_words),
            ("speakers[].content.long_word_ratio",),
            "no long-word rule for this script",
        )

    utt_ids = list(dict.fromkeys(p.seg_idx for p in sp.pieces))
    numeric = sum(len(_NUMERIC_RE.findall(ctx.stt_segments[i].text)) for i in utt_ids)

    keywords: list[S.Keyword] = []
    if word_pieces:
        idf, n_docs = keyword_idf
        if n_docs < 2:
            support.skip_all(
                sp.langs(lambda p: p.delimits_words), (_KEYWORDS,),
                "fewer than 2 keyword documents; document frequency says nothing",
            )
        keywords = _keywords(word_pieces, idf, lex, cfg.text.keywords_top_k)

    sentiment = None
    if utt_ids:
        n_units = Counter(p.seg_idx for p in sp.pieces for _ in p.units)
        utterances = [(ctx.stt_segments[i].text, n_units[i]) for i in utt_ids]
        sentiment, reason = sentiment_mod.analyze(utterances, cfg.text)
        if sentiment is None:
            support.skip_all(sp.langs(), (_SENTIMENT,), reason or "sentiment unavailable")
        else:
            support.sentiment_langs.update(sp.langs())

    return S.Content(
        word_count=n if words_known else None,
        unique_word_count=uniq if words_known else None,
        type_token_ratio=round(uniq / n, 4) if n else None,
        character_count=(
            sum(1 for p in char_pieces for u in p.units for ch in u.bare if ch.isalpha())
            if char_pieces
            else None
        ),
        mattr_window_100=mattr,
        mean_sentence_length_words=round(_mean(lens), 3) if lens else None,
        sentence_length_std=round(_pstd(lens), 3) if len(lens) > 1 else None,
        long_word_ratio=long_ratio,
        numeric_mention_count=numeric,
        top_keywords=keywords,
        sentiment=sentiment,
    )


def _long_word_ratio(tokens: list[str]) -> float | None:
    if not tokens:
        return None
    scripts = Counter(script_of(t) for t in tokens if any(ch.isalpha() for ch in t))
    if not scripts:
        return None
    major = scripts.most_common(1)[0][0]
    if major == "Latin":
        return round(sum(1 for t in tokens if len(t) >= 7) / len(tokens), 4)
    if major == "Hangul":
        return round(
            sum(1 for t in tokens if (count_syllables(t, "ko") or 0) >= 3) / len(tokens), 4
        )
    return None


def _keyword_excluded(lex: Lexicons, lang: str) -> set[str]:
    """Function words (stopwords.json) and the filler / backchannel entries that are one
    token ("um", "yeah"); phrases such as "you know" or "kind of" do not exclude their
    words."""
    out: set[str] = set()
    for entry in lex.stopwords(lang) + lex.fillers(lang) + lex.backchannels(lang):
        toks = tokenize(entry, lang)
        if len(toks) == 1:
            out.add(normalize(strip_punct(toks[0])))
    return out


def _keyword_idf(
    ctx: Context, segment_terms: list[set[str]]
) -> tuple[Callable[[str], float], int]:
    """(idf, number of documents). A document is what one speaker said in one window of
    the conversation (_keyword_window_sec, by segment midpoint); idf = ln((1 + N) /
    (1 + df)) over the non-empty ones. A word said all through the conversation scores
    near 0, a word of one speaker or one stretch high. (Single segments as documents
    fail on real talk: listener turns are one or two words, so even "the" looks rare.)"""
    win = _keyword_window_sec(ctx)
    windows: dict[tuple[str | None, int], set[str]] = {}
    for seg, terms in zip(ctx.stt_segments, segment_terms, strict=True):
        if terms:
            k = int(((seg.start_sec + seg.end_sec) / 2) // win)
            windows.setdefault((seg.speaker_id, k), set()).update(terms)
    df: Counter[str] = Counter()
    for terms in windows.values():
        df.update(terms)
    n = len(windows)
    return (lambda t: math.log((1 + n) / (1 + df[t]))), n


def _keyword_window_sec(ctx: Context) -> float:
    """An eighth of the file, between _KEYWORD_WINDOW_MIN_SEC and _KEYWORD_WINDOW_MAX_SEC
    (a 14-minute meeting: 60 s windows; a 2-minute clip: 15 s)."""
    return min(_KEYWORD_WINDOW_MAX_SEC, max(_KEYWORD_WINDOW_MIN_SEC, ctx.duration_sec / 8))


def _keywords(
    pieces: list[_Piece], idf: Callable[[str], float], lex: Lexicons, top_k: int
) -> list[S.Keyword]:
    """tf-idf over the speaker's words, score = (1 + ln tf) * idf (see _keyword_idf); each
    keyword is shown in its most frequent transcribed form."""
    if top_k <= 0:
        return []
    excluded: dict[str, set[str]] = {}
    tf: Counter[str] = Counter()
    forms: dict[str, Counter[str]] = {}
    for p in pieces:
        if p.lang not in excluded:
            excluded[p.lang] = _keyword_excluded(lex, p.lang)
        for u in p.units:
            term = u.norm
            if term in excluded[p.lang] or not _keyword_shape(term):
                continue
            tf[term] += 1
            forms.setdefault(term, Counter())[u.bare] += 1
    scored = []
    for term, c in tf.items():
        score = (1.0 + math.log(c)) * idf(term)
        if score > 0:
            scored.append((term, score))
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return [
        S.Keyword(term=forms[t].most_common(1)[0][0], tfidf=round(v, 5)) for t, v in scored[:top_k]
    ]


def _keyword_shape(term: str) -> bool:
    if not any(ch.isalpha() for ch in term):
        return False
    return len(term) >= 2 or script_of(term) == "Han"


# ============================================================================ H. coverage


def _lexicons_applied(lex: Lexicons, support: _Support, lang: str) -> set[str]:
    """Tier-C resources the pipeline applied to this language's transcript."""
    used = set(support.lexicons_used.get(lang, set()))
    if lex.backchannels(lang):
        used.add("backchannels")  # interaction flags backchannels with it
    markers = lex.question_markers(lang)
    if markers["final"] or markers["initial"]:
        used.add("question_markers")  # interaction flags questions with it
    if lang in support.sentiment_langs:
        used.add("sentiment")
    if lang in SCRIPTIO_CONTINUA and segmenter_available(lang):
        used.add("word_segmenter")
    return used


def _missing_lexicons(lex: Lexicons, lang: str) -> list[str]:
    markers = lex.question_markers(lang)
    have = {
        "fillers": bool(lex.fillers(lang)),
        "backchannels": bool(lex.backchannels(lang)),
        "correction_markers": bool(lex.correction_markers(lang)),
        "question_markers": bool(markers["final"] or markers["initial"]),
    }
    return [name for name, ok in have.items() if not ok]


def _language_support(
    ctx: Context, lex: Lexicons, support: _Support, primary: str
) -> list[S.LanguageSupport]:
    langs: list[str] = []
    if ctx.language and ctx.language.distribution:
        langs.extend(norm_lang(k) for k in ctx.language.distribution)
    elif primary != "und":
        langs.append(primary)
    transcript_langs = {norm_lang(s.language) for s in ctx.stt_segments} - {"und"}
    for lang in sorted(transcript_langs) + [sl.primary for sl in ctx.speaker_language.values()]:
        if lang not in langs:
            langs.append(lang)
    langs = [lang for lang in langs if lang != "und"] or ["und"]

    out: list[S.LanguageSupport] = []
    for lang in langs:
        has_tx = ctx.has_transcript and (lang in transcript_langs or not transcript_langs)
        notes: list[str] = []
        skipped = dict(support.skipped.get(lang, {}))
        if not has_tx:
            tier: S.Tier = "acoustic"
            why = "no transcript" if not ctx.has_transcript else f"no transcript segments in {lang}"
            skipped.setdefault("speakers[].delivery", why)
            skipped.setdefault("speakers[].content", why)
            notes.append(f"{why}; acoustic metrics only")
        else:
            applied = _lexicons_applied(lex, support, lang)
            missing = _missing_lexicons(lex, lang)
            tier = "lexical" if applied else "transcript"
            if not applied:
                notes.append(f"no lexicons for {lang}; lexicon-based metrics not computed")
            elif missing:
                notes.append(f"no {', '.join(missing)} lexicon for {lang}")
            if not has_text_counter(lang):
                notes.append(f"no text syllable counter for {lang}; syllable rate is acoustic")
            elif (syl_note := syllable_count_note(lang)) is not None:
                notes.append(syl_note)
            if not _delimits_words(lang):
                notes.append(
                    f"no word segmenter installed for {lang}; word-based metrics not computed, "
                    "content.character_count given instead"
                )
            if lang in support.sentiment_langs:
                notes.append(sentiment_mod.CALIBRATION_NOTE)
        for path, note in sorted(skipped.items()):
            notes.append(f"{path}: {note}")
        for path, note in sorted(support.noted.get(lang, {}).items()):
            if path not in skipped:
                notes.append(f"{path}: {note}")
        out.append(
            S.LanguageSupport(
                language=lang,
                tier_reached=tier,
                stt_model=ctx.stt_model_used.get(lang),
                skipped_metrics=sorted(skipped),
                notes=notes,
            )
        )
    return out


# ============================================================================ F2. group norms


@functools.lru_cache(maxsize=4)
def _read_accent_norms(path: str) -> dict[str, Any] | None:
    """data/norms/prosody_by_accent.json (scripts/accent_norms.py --export), or None when
    there is none."""
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _group_norm(group: str, entry: dict[str, Any], voice: Any, baseline: Any) -> S.GroupNorm:
    src = {"voice": voice, "baseline": baseline}
    z: dict[str, float | None] = {}
    for feat, (holder, fld) in _NORM_FEATURES.items():
        stats = (entry.get("features") or {}).get(feat)
        if not stats:
            continue
        x = getattr(src[holder], fld, None) if src[holder] is not None else None
        med, spread = stats.get("median"), stats.get("spread")
        z[fld] = (round((float(x) - med) / spread, 2)
                  if x is not None and med is not None and spread else None)
    return S.GroupNorm(group=group, speakers=int(entry.get("speakers", 0)), z=z)


def _group_relative(
    ctx: Context, spk: str, lang: str, support: _Support, calibrated: bool
) -> S.GroupRelative | None:
    """The speaker's delivery against their accent group's norm and the listener group's of
    their language; None without norms for the language (or text.accent_norms off). The own
    group needs a calibrated accent label (an uncalibrated softmax is overconfident, so its
    probability gates nothing)."""
    tcfg = ctx.config.text
    if not tcfg.accent_norms:
        return None
    norms = _read_accent_norms(str(ctx.config.data_dir / _ACCENT_NORMS_FILE))
    groups = (norms or {}).get("groups", {})
    if not any(k.split(":", 1)[0] == lang for k in groups):
        support.skip(lang, _GROUP_RELATIVE, f"no accent-group norms for {lang}")
        return None
    voice = ctx.voice_by_speaker.get(spk)
    affect = ctx.affect_by_speaker.get(spk)
    baseline = affect.baseline if affect is not None else None
    acc = ctx.accent_by_speaker.get(spk)
    out = S.GroupRelative(note=(norms or {}).get("note"))
    notes = []
    if acc is not None and acc.label and acc.label != "und" and acc.confidence is not None:
        group = f"{lang}:{acc.label}"
        if not calibrated:
            notes.append(f"accent {group} from an uncalibrated model: no own-group comparison")
        elif acc.confidence < tcfg.group_relative_min_confidence:
            notes.append(f"accent {group} at {acc.confidence:.2f}, below "
                         f"{tcfg.group_relative_min_confidence:g}: no own-group comparison")
        elif group not in groups:
            notes.append(f"no norm for the accent group {group}")
        else:
            out.accent, out.accent_confidence = group, acc.confidence
            out.own_group = _group_norm(group, groups[group], voice, baseline)
    else:
        notes.append("no accent label: no own-group comparison")
    listener = None
    for key, label in tcfg.listener_groups.items():
        if norm_lang(key) == lang:
            listener = f"{lang}:{label}"
    if listener is not None:
        if listener in groups:
            out.listener_group = _group_norm(listener, groups[listener], voice, baseline)
        else:
            notes.append(f"no norm for the listener group {listener}")
    if out.own_group is None and out.listener_group is None:
        support.skip(lang, _GROUP_RELATIVE, notes[0] if notes else "no accent group")
    if notes:
        out.note = "; ".join([n for n in (out.note, *notes) if n])
    return out
