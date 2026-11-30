"""Attach a speaker to every STT segment/word using the diarization timeline.

Pure function over the context, no models:

0. A segment that already has a speaker (stage ``speaker_stt``: its model wrote it for that
   speaker) keeps it, and its words take it.
1. Each word takes the speaker whose diar segments overlap it most. A tie (the word lies
   in overlapped speech, e.g. under another speaker's backchannel; speakers whose overlap
   is within ``_TIE_SHARE`` of the word's duration of the best one, since word and
   diarization edges never agree to the millisecond) goes to the speaker of
   the neighbouring words: the previous word's, else the next word's that has one. A tie
   with no such neighbour (an utterance that lies inside the overlap on its own) goes to
   the diar segment whose extent matches the utterance's STT segment best (largest
   intersection over union), e.g. the backchannel, not the long turn around it. A word
   with no overlap takes the nearest diar segment if it is within
   ``_NO_OVERLAP_MAX_GAP_SEC``, else its parent segment's majority speaker.
2. A run of words with fewer than ``_MIN_SPLIT_WORDS`` words or a span shorter than
   ``_MIN_SPLIT_SEC`` that lies inside an overlap (a neighbouring run's speaker is
   diarized over at least ``_INSIDE_OVERLAP_MIN_RATIO`` of its span) joins that
   neighbouring run, so a short overlapping diar segment does not split a sentence.
3. An SttSegment whose words still carry 2+ speakers is split into one SttSegment per
   contiguous same-speaker word run (times from the words, logprobs copied). The text is
   the words' raw backend tokens joined as they are, ``"".join(raw).strip()``, which keeps
   the spacing of every script (none in zh / ja / th); when a word has no raw token, the
   word texts joined by spaces.
4. A segment without words (speech-LLM text the forced aligner could not time, or Whisper
   with word timestamps off) cannot be split by time.
   It takes the speaker holding at least ``_WORDLESS_MIN_SHARE`` of the diarized speech
   inside its span (several within ``_TIE_SHARE`` of the top share: the best-matching diar
   segment's speaker, as in rule 1); when no speaker does, it stays unassigned (None, written SPK_UNK) and
   the stage warns ALIGN_SPEAKER_AMBIGUOUS. With no speech inside its span, it takes the
   nearest diar segment within ``_NO_OVERLAP_MAX_GAP_SEC``.
"""

from __future__ import annotations

from collections import Counter

from audioanalizer.pipeline.base import (
    Context,
    DiarIndex,
    DiarSegment,
    SttSegment,
    SttWord,
    union_spans,
)

_NO_OVERLAP_MAX_GAP_SEC = 0.5
_TIE_TOLERANCE = 1e-9  # overlap seconds or shares closer than this are equal
# Speakers whose overlap with a word (share of a wordless segment) is within this share of
# its duration (of 1) of the best one's are tied: a backchannel timed 50 ms off its diar
# segment is still covered a little less by the long turn around it than by its own.
_TIE_SHARE = 0.3
# Rule 2: a run with fewer words or a shorter span than this is not split off inside an overlap.
_MIN_SPLIT_WORDS = 2
_MIN_SPLIT_SEC = 0.5
# Rule 2: a run lies inside an overlap when the neighbouring run's speaker is diarized over
# at least this share of the run's span.
_INSIDE_OVERLAP_MIN_RATIO = 0.5
# Rule 4: the share of a wordless segment's diarized speech one speaker must hold to own it.
_WORDLESS_MIN_SHARE = 0.8


class Align:
    name = "align"
    requires = ("stt_segments", "diar_segments")
    provides = ("aligned",)

    def __call__(self, ctx: Context) -> None:
        diar = ctx.diar_segments
        ctx.stt_segments = align_segments(ctx.stt_segments, diar)
        unassigned = [s for s in ctx.stt_segments if s.speaker_id is None]
        # rule 4 leaves a wordless segment with speech inside it unassigned only when shared
        ambiguous = [
            s for s in unassigned if not s.words and _speech_shares(s.start_sec, s.end_sec, diar)
        ]
        no_overlap = len(unassigned) - len(ambiguous)
        if no_overlap:
            ctx.warn(
                "ALIGN_UNASSIGNED",
                f"align: {no_overlap} transcript segment(s) have no speaker "
                "(no diarization overlap)",
            )
        if ambiguous:
            seconds = sum(s.end_sec - s.start_sec for s in ambiguous)
            ctx.warn(
                "ALIGN_SPEAKER_AMBIGUOUS",
                f"align: {len(ambiguous)} transcript segment(s) without word timings "
                f"({seconds:.1f} s) span several speakers and none holds "
                f"{_WORDLESS_MIN_SHARE:.0%} of their speech; their speaker is left "
                "unassigned (SPK_UNK)",
            )


# ---------------------------------------------------------------------- helpers


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _gap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Distance between two intervals (0 if they touch or overlap)."""
    if a1 < b0:
        return b0 - a1
    if b1 < a0:
        return a0 - b1
    return 0.0


def _covered_sec(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    """Seconds of [start, end] inside the union of `spans`."""
    return sum(_overlap(start, end, s, e) for s, e in union_spans(spans))


def _overlap_by_speaker(start: float, end: float, diar: list[DiarSegment],
                        index: DiarIndex | None = None) -> dict[str, float]:
    """Seconds of [start, end] overlapped by each speaker's diar segments (overlapping only)."""
    totals: dict[str, float] = {}
    for d in diar if index is None else index.overlapping(start, end):
        ov = _overlap(start, end, d.start_sec, d.end_sec)
        if ov > 0.0:
            totals[d.speaker_id] = totals.get(d.speaker_id, 0.0) + ov
    return totals


def _top_speakers(scores: dict[str, float], tolerance: float = _TIE_TOLERANCE) -> list[str]:
    """The speakers whose score is within `tolerance` of the highest, sorted (more than one
    on a tie)."""
    top = max(scores.values())
    tol = max(tolerance, _TIE_TOLERANCE)
    return sorted(s for s, v in scores.items() if top - v < tol)


def _best_match(start: float, end: float, candidates: list[str], diar: list[DiarSegment]) -> str:
    """Among `candidates`, the speaker of the diar segment whose extent matches [start, end]
    best (largest intersection over union): an utterance that sits inside an overlap on its
    own belongs to the segment it coincides with, not to the long one around it."""
    best, best_iou = candidates[0], -1.0
    for d in diar:
        if d.speaker_id not in candidates:
            continue
        union = max(end, d.end_sec) - min(start, d.start_sec)
        iou = _overlap(start, end, d.start_sec, d.end_sec) / union if union > 0.0 else 0.0
        if iou > best_iou:
            best, best_iou = d.speaker_id, iou
    return best


def speaker_by_overlap(
    start: float, end: float, diar: list[DiarSegment], index: DiarIndex | None = None
) -> tuple[str | None, float]:
    """(speaker with the most overlap, overlap seconds); (None, 0.0) without any overlap.
    A tie goes to the best-matching diar segment (see `_best_match`)."""
    totals = _overlap_by_speaker(start, end, diar, index)
    if not totals:
        return None, 0.0
    top = _top_speakers(totals, _TIE_SHARE * (end - start))
    spk = top[0] if len(top) == 1 else _best_match(start, end, top, diar)
    return spk, totals[spk]


def nearest_speaker(
    start: float, end: float, diar: list[DiarSegment], max_gap: float,
    index: DiarIndex | None = None,
) -> str | None:
    """Speaker of the diar segment closest to [start, end], if at most `max_gap` away."""
    best: str | None = None
    best_gap = float("inf")
    for d in diar if index is None else index.within(start, end, max_gap):
        g = _gap(start, end, d.start_sec, d.end_sec)
        if g < best_gap:
            best, best_gap = d.speaker_id, g
    return best if best_gap <= max_gap else None


def _speech_shares(start: float, end: float, diar: list[DiarSegment],
                   index: DiarIndex | None = None) -> dict[str, float]:
    """Each speaker's share of the diarized speech inside [start, end]: their seconds there
    over the seconds in which anyone speaks there. Overlapped speech counts for every
    speaker in it, so the shares can sum above 1. Empty when nobody speaks in the span."""
    by_spk: dict[str, list[tuple[float, float]]] = {}
    for d in diar if index is None else index.overlapping(start, end):
        s, e = max(start, d.start_sec), min(end, d.end_sec)
        if e > s:
            by_spk.setdefault(d.speaker_id, []).append((s, e))
    speech = _covered_sec(start, end, [span for spans in by_spk.values() for span in spans])
    if speech <= 0.0:
        return {}
    return {spk: _covered_sec(start, end, spans) / speech for spk, spans in by_spk.items()}


def _cover_ratio(start: float, end: float, speaker_id: str, diar: list[DiarSegment],
                 index: DiarIndex | None = None) -> float:
    """Share of [start, end] during which `speaker_id` is diarized (an instant: 1.0 or 0.0).
    With `index`, the speaker's segments that may overlap the span: the union of the others
    adds no second inside it, nor changes the clipped ends of the merged spans that do."""
    near = diar if index is None or end <= start else index.overlapping(start, end)
    spans = [(d.start_sec, d.end_sec) for d in near if d.speaker_id == speaker_id]
    if end <= start:
        return float(any(s <= start <= e for s, e in spans))
    return _covered_sec(start, end, spans) / (end - start)


# ------------------------------------------------------------------ rule 1: words


def _assign_words(seg: SttSegment, diar: list[DiarSegment],
                  index: DiarIndex | None = None) -> None:
    """Rule 1: set speaker_id on every word of `seg`."""
    words = seg.words
    ties: dict[int, list[str]] = {}
    for i, w in enumerate(words):
        totals = _overlap_by_speaker(w.start_sec, w.end_sec, diar, index)
        if not totals:
            w.speaker_id = nearest_speaker(w.start_sec, w.end_sec, diar, _NO_OVERLAP_MAX_GAP_SEC,
                                           index)
            continue
        top = _top_speakers(totals, _TIE_SHARE * (w.end_sec - w.start_sec))
        if len(top) == 1:
            w.speaker_id = top[0]
        else:
            w.speaker_id = None  # resolved below, once the untied neighbours are known
            ties[i] = top
    for i, candidates in ties.items():  # left to right: a resolved tie is the next one's neighbour
        words[i].speaker_id = _break_tie(seg, i, candidates, diar)
    pending = [w for w in words if w.speaker_id is None]
    if pending:
        majority = _majority_speaker(seg, diar, index)
        for w in pending:
            w.speaker_id = majority


def _break_tie(seg: SttSegment, i: int, candidates: list[str], diar: list[DiarSegment]) -> str:
    """Speaker for seg.words[i], which every one of `candidates` overlaps equally: the
    previous word's speaker, else the next word's (skipping words without one), when it is
    a candidate; else the diar segment that best matches the whole STT segment."""
    words = seg.words
    before = next((w.speaker_id for w in reversed(words[:i]) if w.speaker_id), None)
    after = next((w.speaker_id for w in words[i + 1 :] if w.speaker_id), None)
    for neighbour in (before, after):
        if neighbour is not None and neighbour in candidates:
            return neighbour
    return _best_match(seg.start_sec, seg.end_sec, candidates, diar)


def _majority_speaker(seg: SttSegment, diar: list[DiarSegment],
                      index: DiarIndex | None = None) -> str | None:
    """Majority (by duration) among the segment's already-assigned words, else by
    overlap of the whole segment span, else nearest segment at any distance."""
    weights: Counter[str] = Counter()
    for w in seg.words:
        if w.speaker_id is not None:
            weights[w.speaker_id] += max(w.end_sec - w.start_sec, 1e-3)
    if weights:
        return weights.most_common(1)[0][0]
    spk, _ = speaker_by_overlap(seg.start_sec, seg.end_sec, diar, index)
    if spk is not None:
        return spk
    return nearest_speaker(seg.start_sec, seg.end_sec, diar, float("inf"))


# ----------------------------------------------------------- rule 2: short runs


def _runs(words: list[SttWord]) -> list[list[SttWord]]:
    """Maximal runs of consecutive words with the same speaker."""
    runs: list[list[SttWord]] = []
    for w in words:
        if runs and runs[-1][-1].speaker_id == w.speaker_id:
            runs[-1].append(w)
        else:
            runs.append([w])
    return runs


def _absorb_short_runs(words: list[SttWord], diar: list[DiarSegment],
                       index: DiarIndex | None = None) -> None:
    """Rule 2: a short run inside an overlap takes a neighbouring run's speaker. Repeats
    until no run changes; every change merges at least two runs, so it terminates."""
    changed = True
    while changed:
        changed = False
        runs = _runs(words)
        for k, run in enumerate(runs):
            neighbours = [runs[j][0].speaker_id for j in (k - 1, k + 1) if 0 <= j < len(runs)]
            target = _absorbing_speaker(run, neighbours, diar, index)
            if target is not None:
                for w in run:
                    w.speaker_id = target
                changed = True
                break


def _absorbing_speaker(
    run: list[SttWord], neighbours: list[str | None], diar: list[DiarSegment],
    index: DiarIndex | None = None,
) -> str | None:
    """The neighbouring speaker a short run inside an overlap joins: the one diarized over
    more of the run (the previous run's on a tie). None keeps the run as it is."""
    start, end = run[0].start_sec, run[-1].end_sec
    if len(run) >= _MIN_SPLIT_WORDS and end - start >= _MIN_SPLIT_SEC:
        return None
    best: str | None = None
    best_ratio = 0.0
    for spk in neighbours:
        if spk is None:
            continue
        ratio = _cover_ratio(start, end, spk, diar, index)
        if ratio >= _INSIDE_OVERLAP_MIN_RATIO and ratio > best_ratio:
            best, best_ratio = spk, ratio
    return best


# ---------------------------------------------------------------- rule 3: split


def _run_text(run: list[SttWord]) -> str:
    """Rule 3: the run's raw backend tokens joined as they are (they carry their own
    spacing); the word texts joined by spaces when a raw token is missing."""
    raws = [w.raw for w in run if w.raw is not None]
    if len(raws) == len(run):
        return "".join(raws).strip()
    return " ".join(w.text for w in run).strip()


def _split_by_speaker(seg: SttSegment) -> list[SttSegment]:
    """Rule 3: one segment per run of same-speaker words; a single run keeps `seg` whole."""
    runs = _runs(seg.words)
    if len(runs) == 1:
        seg.speaker_id = runs[0][0].speaker_id
        return [seg]
    last = len(runs) - 1
    return [
        SttSegment(
            start_sec=seg.start_sec if i == 0 else run[0].start_sec,
            end_sec=seg.end_sec if i == last else run[-1].end_sec,
            text=_run_text(run),
            language=seg.language,
            avg_logprob=seg.avg_logprob,
            no_speech_prob=seg.no_speech_prob,
            words=run,
            speaker_id=run[0].speaker_id,
            model=seg.model,
        )
        for i, run in enumerate(runs)
    ]


# --------------------------------------------------------- rule 4: no word timings


def _wordless_speaker(seg: SttSegment, diar: list[DiarSegment],
                      index: DiarIndex | None = None) -> str | None:
    """Rule 4: the speaker of a segment without words; None when its speech is shared."""
    shares = _speech_shares(seg.start_sec, seg.end_sec, diar, index)
    if not shares:
        return nearest_speaker(seg.start_sec, seg.end_sec, diar, _NO_OVERLAP_MAX_GAP_SEC, index)
    top = _top_speakers(shares, _TIE_SHARE)
    spk = top[0] if len(top) == 1 else _best_match(seg.start_sec, seg.end_sec, top, diar)
    return spk if shares[spk] >= _WORDLESS_MIN_SHARE else None


def align_segments(stt: list[SttSegment], diar: list[DiarSegment]) -> list[SttSegment]:
    """Return a new, time-ordered list with speaker ids on every word and segment."""
    result: list[SttSegment] = []
    index = DiarIndex(diar)  # made on its first query: not on a file speaker_stt wrote
    for seg in stt:
        if seg.speaker_id is not None:  # attributed already (speaker_stt): kept as it is
            for w in seg.words:
                w.speaker_id = seg.speaker_id
            result.append(seg)
        elif seg.words:
            _assign_words(seg, diar, index)
            _absorb_short_runs(seg.words, diar, index)
            result.extend(_split_by_speaker(seg))
        else:
            seg.speaker_id = _wordless_speaker(seg, diar, index)
            result.append(seg)
    result.sort(key=lambda s: (s.start_sec, s.end_sec))
    return result
