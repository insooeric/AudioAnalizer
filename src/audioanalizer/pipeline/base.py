"""Stage interface and the shared context stages read from / write to.

A stage is a callable `(Context) -> None`. It declares what it `requires`
(context attributes that must be populated) and what it `provides`, so the
runner can validate ordering before any model is loaded.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np

from audioanalizer.config import Config
from audioanalizer.schema import output as S

# Background imports and loads at the front of a run go one at a time: Diarization.prefetch holds
# this from the start of its pyannote load (taken on the main thread, before its thread starts) to
# the load's end, and Stt.prefetch's imports wait for it, so that they run beside pyannote's run on
# the GPU, not beside its import (two threads importing at once split the GIL that the import the
# main thread waits for needs, and take each other's module locks).
FRONT_LOADS = threading.Lock()


@dataclass
class SpeechRegion:
    start_sec: float
    end_sec: float


@dataclass
class DiarSegment:
    start_sec: float
    end_sec: float
    speaker_id: str


@dataclass
class LanguageWindow:
    """One language-ID window: its time and the classifier's posterior over languages
    (canonical codes; entries under 0.001 dropped, so the values may sum to a bit less
    than 1). The STT router reads these per piece of speech."""

    start_sec: float
    end_sec: float
    posterior: dict[str, float]


@dataclass
class SttWord:
    text: str
    start_sec: float
    end_sec: float
    # Whisper: mean probability of the word's tokens. None: the backend has no per-word
    # score (speech-LLM text timed by the forced aligner).
    confidence: float | None
    speaker_id: str | None = None  # filled by `align`
    # The word's text as the backend produced it: Whisper keeps the leading space of
    # space-delimited languages and none for zh / ja / th; aligned words own the text up to
    # the next word. "".join(raw) rebuilds the segment text in any script.
    raw: str | None = None


@dataclass
class SttSegment:
    start_sec: float
    end_sec: float
    text: str
    language: str
    avg_logprob: float | None  # None when the backend does not expose it
    no_speech_prob: float | None
    words: list[SttWord] = field(default_factory=list)
    speaker_id: str | None = None  # filled by `align`
    model: str | None = None  # the STT model that transcribed it (router label)


@dataclass
class Turn:
    """A conversation turn (interaction.build_turns), from diarization alone: one
    speaker's diar runs merged across gaps < turn_lapse_sec in which no other speaker
    takes a turn. Listener contributions (short runs inside or bridging another speaker's
    turn) are not turns."""

    speaker_id: str
    start_sec: float
    end_sec: float
    segment_ids: list[int] = field(default_factory=list)  # indices into stt_segments

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class Context:
    """Mutable bag passed through the pipeline. Stages fill it in order."""

    config: Config
    input_path: Path

    # ingest
    audio: np.ndarray | None = None  # float32 mono, shape (n,)
    sample_rate: int = 16000
    input_info: S.InputInfo | None = None

    # audio_quality
    audio_quality: S.AudioQuality | None = None

    # vad
    speech_regions: list[SpeechRegion] = field(default_factory=list)

    # diarization
    diar_segments: list[DiarSegment] = field(default_factory=list)
    speaker_count_confidence: float | None = None
    # False when the diarization backend cannot output overlapping speech (the "simple"
    # backend labels each window with one speaker): overlap metrics are then unknown.
    overlap_measurable: bool = True

    # language_id
    language: S.LanguageInfo | None = None
    language_windows: list[LanguageWindow] = field(default_factory=list)  # in time order

    # stt (+ align sets speaker_id on each segment/word)
    stt_segments: list[SttSegment] = field(default_factory=list)
    stt_model_used: dict[str, str] = field(default_factory=dict)  # lang -> model id

    # prosody
    frame_sec: float = 0.01
    f0_track_hz: list[float | None] = field(default_factory=list)  # whole file, per frame
    intensity_track_db: list[float] = field(default_factory=list)  # whole file, per frame
    syllable_nuclei_sec: list[float] = field(default_factory=list)  # acoustic, whole file
    voice_by_speaker: dict[str, S.Voice] = field(default_factory=dict)
    affect_by_speaker: dict[str, S.Affect] = field(default_factory=dict)
    f0_tracks: dict[str, list[float | None]] = field(default_factory=dict)  # per speaker, timeline res
    loudness_short_term: list[float | None] = field(default_factory=list)  # timeline res

    # text_metrics
    delivery_by_speaker: dict[str, S.Delivery] = field(default_factory=dict)
    content_by_speaker: dict[str, S.Content] = field(default_factory=dict)
    accent_by_speaker: dict[str, S.Accent] = field(default_factory=dict)
    speaker_language: dict[str, S.SpeakerLanguage] = field(default_factory=dict)
    language_support: list[S.LanguageSupport] = field(default_factory=list)

    # word_delivery: stt idx -> each word's delivery (None: no speaker for the word)
    word_delivery: dict[int, list[S.WordDelivery | None]] = field(default_factory=dict)

    # interaction
    turns: list[Turn] = field(default_factory=list)
    interaction_by_speaker: dict[str, S.Interaction] = field(default_factory=dict)
    conversation: S.Conversation | None = None
    segment_flags: dict[int, dict[str, Any]] = field(default_factory=dict)  # stt idx -> flags

    # audio_events (None: not computed)
    audio_events: S.AudioEvents | None = None

    # emotion (trained models on the voice and the words)
    segment_emotion: dict[int, S.Emotion] = field(default_factory=dict)  # stt idx -> emotion
    word_emotion: dict[int, list[S.Emotion | None]] = field(default_factory=dict)  # stt idx -> per word
    emotion_by_speaker: dict[str, S.SpeakerEmotion] = field(default_factory=dict)
    emotion: S.EmotionOverview | None = None

    # main_speaker
    main_speaker_candidates: list[S.MainSpeakerCandidate] = field(default_factory=list)

    # bookkeeping
    pipeline_info: S.PipelineInfo = field(default_factory=S.PipelineInfo)
    warnings: list[S.Warning] = field(default_factory=list)
    device: str = "cpu"
    extras: dict[str, Any] = field(default_factory=dict)
    # set by the runner while ingest runs: ingest calls it once the probe has found the audio
    # stream it will decode, and the later stages' loads start there, beside the decoding
    on_audio_stream: Callable[[], None] | None = None

    def warn(self, code: str, message: str, start: float | None = None, end: float | None = None):
        self.warnings.append(S.Warning(code=code, message=message, start_sec=start, end_sec=end))

    @property
    def speaker_ids(self) -> list[str]:
        return sorted({d.speaker_id for d in self.diar_segments})

    @property
    def duration_sec(self) -> float:
        if self.audio is None:
            return 0.0
        return len(self.audio) / self.sample_rate

    @property
    def has_transcript(self) -> bool:
        return bool(self.stt_segments)

    def overlap_spans(self) -> list[tuple[float, float]]:
        """Merged, sorted times where two or more different speakers are active."""
        per_spk: dict[str, list[tuple[float, float]]] = {}
        for d in self.diar_segments:
            if d.end_sec > d.start_sec:
                per_spk.setdefault(d.speaker_id, []).append((d.start_sec, d.end_sec))
        events: list[tuple[float, int]] = []
        for spans in per_spk.values():
            for s, e in union_spans(spans):
                events += [(s, 1), (e, -1)]
        events.sort()  # at equal times ends (-1) come first: touching is not overlapping
        out: list[tuple[float, float]] = []
        active, start = 0, 0.0
        for t, delta in events:
            if delta > 0:
                active += 1
                if active == 2:
                    start = t
            else:
                if active == 2 and t > start:
                    out.append((start, t))
                active -= 1
        return union_spans(out)

    def speaker_spans(self, speaker_id: str, *, exclude_overlap: bool = False) -> list[tuple[float, float]]:
        """This speaker's diarized time, merged and sorted. exclude_overlap removes the
        stretches where another speaker is active too (mixed audio is not theirs alone)."""
        spans = union_spans(
            [(d.start_sec, d.end_sec) for d in self.diar_segments if d.speaker_id == speaker_id]
        )
        return subtract_spans(spans, self.overlap_spans()) if exclude_overlap else spans

    def speaker_pieces(self, speaker_id: str, *, exclude_overlap: bool = False) -> list[np.ndarray]:
        """This speaker's audio, one array per span (not concatenated, so no junctions)."""
        assert self.audio is not None
        sr = self.sample_rate
        out = []
        for s, e in self.speaker_spans(speaker_id, exclude_overlap=exclude_overlap):
            a, b = round(s * sr), round(e * sr)
            if b > a:
                out.append(self.audio[a:b])
        return out

    def speaker_audio(self, speaker_id: str, *, exclude_overlap: bool = False) -> np.ndarray:
        """Concatenate this speaker's diarized regions."""
        parts = self.speaker_pieces(speaker_id, exclude_overlap=exclude_overlap)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def speaker_segments(self, speaker_id: str) -> list[SttSegment]:
        return [s for s in self.stt_segments if s.speaker_id == speaker_id]

    def speaker_words(self, speaker_id: str) -> list[SttWord]:
        return [w for s in self.stt_segments for w in s.words if (w.speaker_id or s.speaker_id) == speaker_id]


def union_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort and merge overlapping or touching (start, end) spans; empty spans are dropped."""
    out: list[tuple[float, float]] = []
    for s, e in sorted((s, e) for s, e in spans if e > s):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


class DiarIndex:
    """`diar` (diar segments, or anything with start_sec and end_sec) looked up by time
    (2026-11-19, review W1: align's rule 1 scanned every diar segment for every word, words x
    segments on a long file): its items sorted by start, with the running maximum of their
    ends, so the ones a span can overlap, or lie within a gap of, are found by bisection. They
    come back in `diar`'s own order, and the ones left out are ones the scan finds no overlap
    with (or a gap above the limit): every caller adds and compares the same values in the
    same order, so its result is the scan's, bit for bit. Made on the first query; with few
    items, a time that is not finite (NaN breaks the sort) or an inverted span, a query gets
    `diar` whole."""

    MIN_SEGMENTS = 16
    _PAD = 1e-6  # seconds added to a gap bound: far above the rounding of `end + gap`

    def __init__(self, diar):
        self.diar = diar
        self._starts: list[float] | None = None
        self._ends: list[float] = []
        self._order: list[int] | None = None  # None: diar is sorted by start already
        self._made = False

    def _make(self) -> None:
        self._made = True
        diar = self.diar
        if len(diar) < self.MIN_SEGMENTS or not all(
                math.isfinite(d.start_sec) and math.isfinite(d.end_sec) for d in diar):
            return
        order = sorted(range(len(diar)), key=lambda i: diar[i].start_sec)
        self._order = None if all(i == k for k, i in enumerate(order)) else order
        self._starts = [diar[i].start_sec for i in order]
        top = -math.inf
        for i in order:
            top = max(top, diar[i].end_sec)
            self._ends.append(top)

    def _plain(self, start: float, end: float) -> bool:
        if not self._made:
            self._make()
        return (self._starts is None or not (math.isfinite(start) and math.isfinite(end))
                or end < start)

    def _bounds(self, start: float, end: float) -> tuple[int, int] | None:
        if self._plain(start, end):
            return None
        hi = bisect.bisect_left(self._starts, end)
        return bisect.bisect_right(self._ends, start, 0, hi), hi

    def overlapping(self, start: float, end: float):
        """The items that may overlap [start, end]: all but ones starting at or after `end`
        or ending at or before `start`."""
        got = self._bounds(start, end)
        if got is None:
            return self.diar
        if self._order is None:
            return self.diar[got[0]:got[1]]
        return [self.diar[i] for i in sorted(self._order[got[0]:got[1]])]

    def overlapping_indices(self, start: float, end: float):
        """`overlapping` as the items' indices in `diar`, ascending."""
        got = self._bounds(start, end)
        if got is None:
            return range(len(self.diar))
        if self._order is None:
            return range(*got)
        return sorted(self._order[got[0]:got[1]])

    def within(self, start: float, end: float, gap: float):
        """The items that may lie within `gap` of [start, end] (overlapping included)."""
        if self._plain(start, end) or not math.isfinite(gap):
            return self.diar
        pad = gap + self._PAD
        hi = bisect.bisect_right(self._starts, end + pad)
        lo = bisect.bisect_left(self._ends, start - pad, 0, hi)
        if self._order is None:
            return self.diar[lo:hi]
        return [self.diar[i] for i in sorted(self._order[lo:hi])]


def subtract_spans(
    spans: list[tuple[float, float]], holes: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """`spans` minus `holes` (both lists of (start, end)); the result is merged and sorted.

    Both lists are merged and sorted first, so one pass over each suffices: a hole that ends
    by a span's start ends before every later span too, and the first hole starting at or
    after a span's end is past it (2026-11-16: the old scan of every hole for every span made
    text_metrics' rate curve quadratic in a speaker's turns)."""
    holes = union_spans(holes)
    out: list[tuple[float, float]] = []
    j, n = 0, len(holes)
    for s, e in union_spans(spans):
        while j < n and holes[j][1] <= s:
            j += 1
        cur = s
        k = j
        while k < n:
            hs, he = holes[k]
            if hs >= e:
                break
            if he > cur:
                if hs > cur:
                    out.append((cur, hs))
                cur = he
                if cur >= e:
                    break
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


class Stage(Protocol):
    name: ClassVar[str]
    requires: ClassVar[tuple[str, ...]]
    provides: ClassVar[tuple[str, ...]]

    def __call__(self, ctx: Context) -> None: ...
