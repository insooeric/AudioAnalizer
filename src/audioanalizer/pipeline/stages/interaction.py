"""Turn-taking dynamics: turns, overlaps, interruptions, backchannels, questions,
response latency. Produces per-speaker Interaction and the Conversation block.

Definitions (kept in sync with SCHEMA.md). Two layers:

Turn layer: diarization alone, so it is identical with or without a transcript.
  run          = one speaker's diar segments merged across gaps < turn_gap_merge_sec in
                 which no other speaker is active.
  listener contribution = a run of at most backchannel_max_sec that lies inside or bridges
                 another speaker's turn. That turn is, of the other speakers' runs that
                 started before it and are not listener contributions themselves, the one
                 that ends last, unless the run's own speaker held the floor after it (their
                 own latest such run ends later: then the run is theirs to hold). The run
                 lies inside it when it ends at or after the run, and bridges it when its
                 speaker is active again within backchannel_resume_within_sec after the run.
                 It is not a turn.
  turn         = a speaker's remaining runs, merged across gaps < turn_lapse_sec in which
                 no other speaker takes a turn (listener contributions in the gap do not
                 split the turn).
  floor        = held by the latest turn that is not nested inside the holder's turn. A
                 nested turn (starts and ends inside the holder's turn) takes no floor.
  transition   = the floor passes from A's turn to B's turn (B != A).
  latency      = B's turn start - A's turn end for a transition, when >= 0 (an overlapping
                 hand-over has no latency) and < turn_lapse_sec (a lapse, a music break,
                 is no response time). Without measurable overlap a gap of exactly 0 (the
                 cut the simple backend puts in an overlapped hand-over) is not counted.
  overlap      = time when two or more speakers are active (ctx.overlap_spans(), over every
                 diar segment, listener contributions included); per speaker, the time this
                 speaker and at least one other are active.
  interruption = B's turn starts inside A's turn, A and B speak together for at least
                 interruption_overlap_min_sec, B is still speaking when A's turn ends, and
                 A's turn ends within interruption_yield_within_sec after B started (A
                 yielded). Any other such overlap is a "held turn through overlap" for A.
  Overlap, interruption, yielded and held fields and the interruption matrix are None when
  the diarization backend cannot represent overlap (ctx.overlap_measurable is False).

Transcript layer: per transcript segment; the per-speaker counts are None for a speaker
with no transcript segment.
  question     = Lexicons.is_question(segment text, segment language).
  reply        = a segment of another speaker that starts after a question starts, at most
                 answer_window_sec after it ends, and ends after it ends (segment flag
                 is_answer). The speaker of the earliest reply receives the question.
  backchannel  = a segment that is neither a question nor a reply, lasts at most
                 backchannel_max_sec, has at most backchannel_max_words tokens, lies inside
                 or bridges another speaker's turn (as above; that speaker receives it) and,
                 when the language has a backchannel lexicon, consists of lexicon entries.
  topic bounds = TextTiling-lite over the time-ordered transcript segments (lexical cohesion
                 dips). Computed only with >= TOPIC_MIN_SEGMENTS non-empty segments;
                 otherwise the list is [] and the method None.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np

from audioanalizer.config import ThresholdsConfig
from audioanalizer.pipeline.base import (
    Context,
    DiarIndex,
    DiarSegment,
    SttSegment,
    Turn,
    union_spans,
)
from audioanalizer.schema import output as S
from audioanalizer.text.lexicons import Lexicons
from audioanalizer.text.tokenize import tokenize

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)

TOPIC_WINDOW_SEGMENTS = 3
# Two blocks of TOPIC_WINDOW_SEGMENTS give the first similarity point; a depth peak needs
# at least three points, hence 2 * window + 2 segments.
TOPIC_MIN_SEGMENTS = 2 * TOPIC_WINDOW_SEGMENTS + 2
TOPIC_METHOD = "texttiling-lite"


class InteractionStage:
    name = "interaction"
    requires = ("aligned", "diar_segments", "language")
    provides = ("interaction_by_speaker", "conversation", "turns", "segment_flags")

    def __call__(self, ctx: Context) -> None:
        th = ctx.config.thresholds
        speakers = ctx.speaker_ids
        if not speakers:
            ctx.turns = []
            ctx.conversation = _empty_conversation(ctx)
            return

        speech = _speech_by_speaker(ctx.diar_segments)
        ctx.turns = build_turns(
            ctx.diar_segments,
            merge_gap_sec=th.turn_gap_merge_sec,
            backchannel_max_sec=th.backchannel_max_sec,
            resume_within_sec=th.backchannel_resume_within_sec,
            lapse_sec=th.turn_lapse_sec,
        )
        _attach_segment_ids(ctx.turns, ctx.stt_segments)
        tx = _transcript_counts(ctx, speech)

        measurable = ctx.overlap_measurable
        overlap_spans = ctx.overlap_spans()
        interruptions, yielded, held = _interruptions(ctx.turns, speech, th)
        transitions, latencies = _transitions(
            ctx.turns, lapse_sec=th.turn_lapse_sec, zero_is_unknown=not measurable
        )

        latency_by_spk: dict[str, list[float]] = defaultdict(list)
        for spk, gap in latencies:
            latency_by_spk[spk].append(gap)
        for spk in speakers:
            own_sec = _length(speech[spk].spans)
            ov = _intersection_sec(speech[spk].spans, overlap_spans) if measurable else None
            lat = latency_by_spk.get(spk)
            ctx.interaction_by_speaker[spk] = S.Interaction(
                interruptions_made=sum(interruptions[spk].values()) if measurable else None,
                interruptions_received=(
                    sum(interruptions[o][spk] for o in speakers if o != spk) if measurable else None
                ),
                overlap_sec=round(ov, 3) if ov is not None else None,
                overlap_ratio_of_own_speech=(
                    round(ov / own_sec, 4) if ov is not None and own_sec > 0 else None
                ),
                backchannels_given=tx.get(spk, "bc_given"),
                backchannels_received=tx.get(spk, "bc_received"),
                questions_asked=tx.get(spk, "q_asked"),
                questions_received=tx.get(spk, "q_received"),
                mean_response_latency_sec=round(float(np.mean(lat)), 3) if lat else None,
                yielded_turn_count=yielded[spk] if measurable else None,
                held_turn_through_overlap_count=held[spk] if measurable else None,
            )

        dur = ctx.duration_sec or 1.0
        total_speech = _length(union_spans([(d.start_sec, d.end_sec) for d in ctx.diar_segments]))
        speech_sec = {
            spk: sum(d.end_sec - d.start_sec for d in ctx.diar_segments if d.speaker_id == spk)
            for spk in speakers
        }
        total_overlap = _length(overlap_spans) if measurable else None
        turn_durs = [t.duration_sec for t in ctx.turns]
        bounds = topic_boundaries(ctx.stt_segments)
        ctx.conversation = S.Conversation(
            speaker_count=len(speakers),
            speaker_count_confidence=(
                round(ctx.speaker_count_confidence, 3)
                if ctx.speaker_count_confidence is not None
                else None
            ),
            total_speech_sec=round(total_speech, 3),
            speech_ratio=round(total_speech / dur, 4),
            silence_ratio=round(max(0.0, 1.0 - total_speech / dur), 4),
            overlap_sec=round(total_overlap, 3) if total_overlap is not None else None,
            overlap_ratio=round(total_overlap / dur, 4) if total_overlap is not None else None,
            turn_count=len(ctx.turns),
            mean_turn_sec=round(float(np.mean(turn_durs)), 3) if turn_durs else None,
            turn_transitions=[
                S.TurnTransition.model_validate({"from": a, "to": b, "count": c})
                for (a, b), c in sorted(transitions.items())
            ],
            response_latency=latency_stats([gap for _, gap in latencies]),
            interruption_matrix=(
                {a: dict(m) for a, m in interruptions.items()} if measurable else None
            ),
            speech_share={spk: round(speech_sec[spk] / dur, 4) for spk in speakers},
            gini_speech_share=round(gini(list(speech_sec.values())), 4),
            topic_boundaries_sec=bounds or [],
            topic_boundary_method=TOPIC_METHOD if bounds is not None else None,
        )


# ----------------------------------------------------------------------------- turn layer


class _Speech:
    """One speaker's (or a group's) speech as merged, sorted spans, with interval queries."""

    def __init__(self, spans: list[tuple[float, float]]):
        self.spans = union_spans(spans)
        self._ends = [e for _, e in self.spans]

    def intersects(self, a: float, b: float) -> bool:
        """Some speech lies inside the open interval (a, b)."""
        i = bisect_right(self._ends, a)
        return i < len(self.spans) and self.spans[i][0] < b

    def resumes(self, t: float, within_sec: float) -> bool:
        """Speech is going on just after t: a span ends after t and starts by t + within_sec."""
        i = bisect_right(self._ends, t)
        return i < len(self.spans) and self.spans[i][0] <= t + within_sec

    def clip(self, a: float, b: float) -> list[tuple[float, float]]:
        """The speech inside [a, b]."""
        out = []
        i = bisect_right(self._ends, a)
        while i < len(self.spans) and self.spans[i][0] < b:
            s, e = self.spans[i]
            out.append((max(s, a), min(e, b)))
            i += 1
        return out


def build_turns(
    diar: list[DiarSegment],
    *,
    merge_gap_sec: float,
    backchannel_max_sec: float,
    resume_within_sec: float,
    lapse_sec: float = 10.0,
) -> list[Turn]:
    """Conversation turns from diarization alone, time-ordered (see the module docstring):
    runs, minus listener contributions, merged across gaps shorter than `lapse_sec` that
    nobody else takes a turn in."""
    speech = _speech_by_speaker(diar)
    runs = sorted(
        (r for spk in speech for r in _merge_runs(spk, speech, merge_gap_sec)),
        key=lambda r: (r.start_sec, -r.duration_sec),
    )
    floor_runs: list[Turn] = []
    latest: dict[str, Turn] = {}  # per speaker, their last floor run so far
    for r in runs:
        host = (
            _host(r.start_sec, r.end_sec, r.speaker_id, latest, speech, resume_within_sec)
            if r.duration_sec <= backchannel_max_sec
            else None
        )
        if host is None:
            floor_runs.append(r)
            latest[r.speaker_id] = r
    floor = {
        spk: _Speech([(r.start_sec, r.end_sec) for r in floor_runs if r.speaker_id == spk])
        for spk in speech
    }
    turns = [t for spk in floor for t in _merge_runs(spk, floor, lapse_sec)]
    return sorted(turns, key=lambda t: (t.start_sec, t.end_sec))


def _speech_by_speaker(diar: list[DiarSegment]) -> dict[str, _Speech]:
    by_spk: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for d in diar:
        by_spk[d.speaker_id].append((d.start_sec, d.end_sec))
    return {spk: _Speech(by_spk[spk]) for spk in sorted(by_spk)}


def _merge_runs(spk: str, speech: dict[str, _Speech], merge_gap_sec: float) -> list[Turn]:
    """spk's spans merged across gaps < merge_gap_sec in which no other speaker's span lies."""
    others = _Speech([sp for o, sp_o in speech.items() if o != spk for sp in sp_o.spans])
    out: list[Turn] = []
    for s, e in speech[spk].spans:
        if out and s - out[-1].end_sec < merge_gap_sec and not others.intersects(out[-1].end_sec, s):
            out[-1].end_sec = max(out[-1].end_sec, e)
        else:
            out.append(Turn(spk, s, e))
    return out


def _host(
    start: float,
    end: float,
    spk: str | None,
    latest: dict[str, Turn],
    speech: dict[str, _Speech],
    resume_within_sec: float,
) -> str | None:
    """The other speaker whose turn the stretch [start, end] of `spk` lies inside or
    bridges, else None. latest: per speaker, their last turn starting at or before `start`.
    Of the other speakers' turns, the one that ends last is the floor before the stretch,
    unless spk's own ends later (spk spoke after it: the stretch continues spk's floor, an
    "Okay." after a long answer is no feedback to the question asked a minute ago). The
    stretch lies inside it when it ends at or after `end`, and bridges it when its speaker
    is active again within resume_within_sec after `end`."""
    prev = max(
        (t for s, t in latest.items() if s != spk), key=lambda t: t.end_sec, default=None
    )
    if prev is None:
        return None
    own = latest.get(spk) if spk is not None else None
    if own is not None and own.end_sec > prev.end_sec and prev.end_sec < end:
        return None
    if prev.end_sec >= end or speech[prev.speaker_id].resumes(end, resume_within_sec):
        return prev.speaker_id
    return None


def _attach_segment_ids(turns: list[Turn], segments: list[SttSegment]) -> None:
    """Turn.segment_ids: the turn speaker's transcript segments that overlap the turn."""
    by_spk: dict[str | None, list[int]] = defaultdict(list)
    for i, s in enumerate(segments):
        by_spk[s.speaker_id].append(i)
    for t in turns:
        t.segment_ids = [
            i
            for i in by_spk.get(t.speaker_id, [])
            if _overlap(segments[i].start_sec, segments[i].end_sec, t.start_sec, t.end_sec) > 0
        ]


def _transitions(
    turns: list[Turn], *, lapse_sec: float = float("inf"), zero_is_unknown: bool = False,
) -> tuple[dict[tuple[str, str], int], list[tuple[str, float]]]:
    """Floor transitions (from, to) -> count, and (to-speaker, latency) per transition with
    a gap >= 0 and < lapse_sec (a longer silence is a lapse, not a response time). The
    floor follows the latest turn not nested inside the holder's turn. zero_is_unknown: a
    backend that gives every moment one speaker cuts overlapped hand-overs at a shared
    edge, so a gap of exactly 0 there is no measurement."""
    transitions: dict[tuple[str, str], int] = defaultdict(int)
    latencies: list[tuple[str, float]] = []
    holder: Turn | None = None
    for t in turns:  # sorted by (start, end)
        if holder is not None and t.speaker_id != holder.speaker_id:
            if t.end_sec <= holder.end_sec:
                continue  # nested inside the holder's turn: the holder keeps the floor
            transitions[(holder.speaker_id, t.speaker_id)] += 1
            gap = t.start_sec - holder.end_sec
            if 0 <= gap < lapse_sec and not (zero_is_unknown and gap == 0):
                latencies.append((t.speaker_id, gap))
        holder = t
    return transitions, latencies


def _interruptions(
    turns: list[Turn], speech: dict[str, _Speech], th: ThresholdsConfig
) -> tuple[dict[str, dict[str, int]], Counter, Counter]:
    """interrupter -> interrupted -> count, and per speaker the yielded / held turn counts."""
    speakers = list(speech)
    matrix = {a: {b: 0 for b in speakers if b != a} for a in speakers}
    yielded: Counter = Counter()
    held: Counter = Counter()
    for i, a in enumerate(turns):
        for k in range(i + 1, len(turns)):
            b = turns[k]
            if b.start_sec >= a.end_sec:
                break
            if b.speaker_id == a.speaker_id or b.start_sec <= a.start_sec:
                continue
            together = _intersection_sec(
                speech[a.speaker_id].clip(a.start_sec, a.end_sec),
                speech[b.speaker_id].clip(b.start_sec, b.end_sec),
            )
            if together <= 0 or together < th.interruption_overlap_min_sec:
                continue
            b_outlasts_a = b.end_sec > a.end_sec
            if b_outlasts_a and a.end_sec - b.start_sec <= th.interruption_yield_within_sec:
                matrix[b.speaker_id][a.speaker_id] += 1
                yielded[a.speaker_id] += 1
            else:
                held[a.speaker_id] += 1
    return matrix, yielded, held


def latency_stats(gaps: list[float]) -> S.LatencyStats:
    """Mean / median / p90 of the transition gaps; None fields when there is none."""
    if not gaps:
        return S.LatencyStats()
    return S.LatencyStats(
        mean_sec=round(float(np.mean(gaps)), 3),
        median_sec=round(float(np.median(gaps)), 3),
        p90_sec=round(float(np.percentile(gaps, 90)), 3),
        count=len(gaps),
    )


# ----------------------------------------------------------------------- transcript layer


class _TranscriptCounts:
    """Per-speaker question / backchannel counts; None for a speaker without a transcript."""

    def __init__(self, speakers_with_transcript: set[str]):
        self.has_transcript = speakers_with_transcript
        self.counts: dict[str, Counter] = defaultdict(Counter)

    def add(self, spk: str | None, key: str) -> None:
        if spk is not None:
            self.counts[spk][key] += 1

    def get(self, spk: str, key: str) -> int | None:
        return self.counts[spk][key] if spk in self.has_transcript else None


def _transcript_counts(ctx: Context, speech: dict[str, _Speech]) -> _TranscriptCounts:
    """Flag every transcript segment (ctx.segment_flags) and count per speaker."""
    th = ctx.config.thresholds
    lex = Lexicons(ctx.config.data_dir)
    segs = ctx.stt_segments
    primary = ctx.language.primary if ctx.language else "und"
    langs = [s.language if s.language and s.language != "und" else primary for s in segs]
    is_q = [lex.is_question(s.text, lang) for s, lang in zip(segs, langs, strict=True)]
    is_reply, first_reply = _replies(segs, is_q, th.answer_window_sec)

    by_spk: dict[str, list[Turn]] = defaultdict(list)
    for t in ctx.turns:
        by_spk[t.speaker_id].append(t)
    starts = {spk: [t.start_sec for t in ts] for spk, ts in by_spk.items()}

    out = _TranscriptCounts({s.speaker_id for s in segs if s.speaker_id is not None})
    near = DiarIndex(segs)  # overlaps_with's candidates (review EVI-04: all pairs were scanned)
    for i, s in enumerate(segs):
        latest = {}
        for spk, ts in by_spk.items():
            k = bisect_right(starts[spk], s.start_sec) - 1
            if k >= 0:
                latest[spk] = ts[k]
        host = _host(s.start_sec, s.end_sec, s.speaker_id, latest, speech,
                     th.backchannel_resume_within_sec)
        backchannel = (
            not is_q[i]
            and not is_reply[i]
            and host is not None
            and _is_short_backchannel_text(s, langs[i], lex, th)
        )
        flags = ctx.segment_flags.setdefault(i, {})
        flags["is_question"] = is_q[i]
        flags["is_answer"] = is_reply[i]
        flags["is_backchannel"] = backchannel
        flags["overlaps_with"] = [
            j
            for j in near.overlapping_indices(s.start_sec, s.end_sec)
            if j != i
            and (o := segs[j]).speaker_id != s.speaker_id
            and _overlap(s.start_sec, s.end_sec, o.start_sec, o.end_sec) > 0
        ]
        if is_q[i]:
            out.add(s.speaker_id, "q_asked")
            if i in first_reply:
                out.add(segs[first_reply[i]].speaker_id, "q_received")
        if backchannel:
            out.add(s.speaker_id, "bc_given")
            out.add(host, "bc_received")
    return out


def _replies(
    segs: list[SttSegment], is_q: list[bool], window_sec: float
) -> tuple[list[bool], dict[int, int]]:
    """Which segments reply to another speaker's question, and question -> earliest reply.

    A segment replies to question q when its speaker is known and differs from q's, it
    starts after q starts and at most window_sec after q ends, and it ends after q ends
    (a short sound fully inside a long question is not a reply)."""
    order = sorted(range(len(segs)), key=lambda i: segs[i].start_sec)
    starts = [segs[i].start_sec for i in order]
    is_reply = [False] * len(segs)
    first: dict[int, int] = {}
    for qi, q in enumerate(segs):
        if not is_q[qi]:
            continue
        lo = bisect_right(starts, q.start_sec)
        hi = bisect_right(starts, q.end_sec + window_sec)
        for j in order[lo:hi]:
            r = segs[j]
            if r.speaker_id is None or r.speaker_id == q.speaker_id or r.end_sec <= q.end_sec:
                continue
            is_reply[j] = True
            first.setdefault(qi, j)
    return is_reply, first


def _is_short_backchannel_text(
    seg: SttSegment, lang: str, lex: Lexicons, th: ThresholdsConfig
) -> bool:
    """Short enough for a backchannel and, when the language has a backchannel lexicon,
    made of lexicon entries only."""
    if seg.end_sec - seg.start_sec > th.backchannel_max_sec:
        return False
    n_tokens = len(tokenize(seg.text, lang))
    if n_tokens == 0 or n_tokens > th.backchannel_max_words:
        return False
    return lex.is_backchannel_text(seg.text, lang) if lex.backchannels(lang) else True


# --------------------------------------------------------------------------- shared helpers


def gini(values: list[float]) -> float:
    x = np.sort(np.asarray(values, dtype=float))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * x.sum())) - (n + 1) / n)


def topic_boundaries(
    segments: list[SttSegment], window: int = TOPIC_WINDOW_SEGMENTS, z: float = 1.0
) -> list[float] | None:
    """TextTiling-lite: cosine similarity between adjacent blocks of `window` segments;
    boundaries at depth-score peaks > mean + z*std. Returns start times incl. 0.0, or None
    (not computed) with fewer than 2 * window + 2 non-empty segments."""
    sents = [(s.start_sec, _bag(s.text)) for s in segments if s.text.strip()]
    if len(sents) < 2 * window + 2:
        return None
    sims = []
    for i in range(window, len(sents) - window + 1):
        left = _merge([b for _, b in sents[i - window : i]])
        right = _merge([b for _, b in sents[i : i + window]])
        sims.append(_cos(left, right))
    sims_arr = np.asarray(sims)
    depth = np.zeros_like(sims_arr)
    for i in range(len(sims_arr)):
        l_peak = sims_arr[: i + 1].max()
        r_peak = sims_arr[i:].max()
        depth[i] = (l_peak - sims_arr[i]) + (r_peak - sims_arr[i])
    cut = depth.mean() + z * depth.std()
    bounds = [0.0]
    for i, d in enumerate(depth):
        if d > cut and d > 0:
            bounds.append(round(sents[i + window][0], 3))
    return bounds


def _bag(text: str) -> dict[str, int]:
    bag: dict[str, int] = defaultdict(int)
    for w in _PUNCT.sub(" ", text.lower()).split():
        if len(w) >= 2:
            bag[w] += 1
    return bag


def _merge(bags: list[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for b in bags:
        for k, v in b.items():
            out[k] += v
    return out


def _cos(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    num = sum(v * b.get(k, 0) for k, v in a.items())
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _length(spans: list[tuple[float, float]]) -> float:
    """Total length of merged (disjoint) spans."""
    return sum(e - s for s, e in spans)


def _intersection_sec(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Length of the intersection of two merged, sorted span lists."""
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        total += _overlap(a[i][0], a[i][1], b[j][0], b[j][1])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _empty_conversation(ctx: Context) -> S.Conversation:
    """No speaker was diarized: nothing spoke, so speech and overlap are a measured 0."""
    measurable = ctx.overlap_measurable
    return S.Conversation(
        speaker_count=0, speaker_count_confidence=None, total_speech_sec=0.0, speech_ratio=0.0,
        silence_ratio=1.0,
        overlap_sec=0.0 if measurable else None,
        overlap_ratio=0.0 if measurable else None,
        turn_count=0, mean_turn_sec=None, response_latency=S.LatencyStats(),
        interruption_matrix={} if measurable else None,
        speech_share={}, gini_speech_share=0.0,
    )
