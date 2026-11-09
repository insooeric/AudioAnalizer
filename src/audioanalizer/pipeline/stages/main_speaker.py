"""Rank speakers by 'main speaker' likelihood from deterministic signals.

Signals are emitted alongside the score so Stage 2 can re-rank or threshold differently.

question_ratio / answer_ratio / backchannel_ratio: the speaker's questions asked /
  questions received / backchannels given per contribution. A contribution is one of the
  speaker's turns (ctx.turns) or one of their transcript segments that lies outside those
  turns (a backchannel, or a short answer or question that the diarization-only turn layer
  counts as listener feedback). Questions and answers can exceed one per contribution.
  None when the speaker has no transcript.

transition_centrality: eigenvector centrality of the (symmetrised) turn-transition
  graph, normalised so the max speaker is 1.0. "Everyone speaks before/after this
  person" scores high; a side conversation between two others scores low.

raw_score: weighted sum (weights in Config.main_speaker_weights) of the signals scaled to
  [0, 1]: longest_monologue_sec / MONOLOGUE_FULL_SEC and the three ratios capped at 1. A
  signal that was not computed (None) is listed in signals_missing and left out; its
  weight is shared out over the computed signals of the same sign, in proportion to their
  weights, so the positive and the negative weight totals stay as configured. Candidates
  are ranked by raw_score (ties: speaker id); score is raw_score clipped to [0, 1].
"""

from __future__ import annotations

import numpy as np

from audioanalizer.config import MainSpeakerWeights
from audioanalizer.pipeline.base import Context, Turn
from audioanalizer.schema import output as S

MONOLOGUE_FULL_SEC = 180.0  # a turn this long earns the whole longest_monologue weight

# weight name (MainSpeakerWeights) -> signal name (MainSpeakerSignals)
_SIGNAL_OF_WEIGHT = {
    "speech_share": "speech_share",
    "turn_share": "turn_share",
    "longest_monologue": "longest_monologue_sec",
    "answer_ratio": "answer_ratio",
    "question_ratio": "question_ratio",
    "transition_centrality": "transition_centrality",
    "backchannel_ratio": "backchannel_ratio",
    "spoke_first": "spoke_first",
    "spoke_last": "spoke_last",
}


class MainSpeaker:
    name = "main_speaker"
    requires = ("conversation", "interaction_by_speaker", "turns")
    provides = ("main_speaker_candidates",)

    def __call__(self, ctx: Context) -> None:
        conv = ctx.conversation
        speakers = ctx.speaker_ids
        if conv is None or not speakers:
            return
        turns = ctx.turns
        total_turns = len(turns) or 1
        total_speech = sum(conv.speech_share.values()) or 1.0
        centrality = _centrality(speakers, conv.turn_transitions)
        first = turns[0].speaker_id if turns else None
        last = max(turns, key=lambda t: t.end_sec).speaker_id if turns else None
        weights = ctx.config.main_speaker_weights

        cands = []
        for spk in speakers:
            inter = ctx.interaction_by_speaker.get(spk)
            own_turns = [t for t in turns if t.speaker_id == spk]
            units = _contributions(ctx, spk, own_turns)
            sig = S.MainSpeakerSignals(
                speech_share=round(conv.speech_share.get(spk, 0.0) / total_speech, 4),
                turn_share=round(len(own_turns) / total_turns, 4),
                longest_monologue_sec=round(max((t.duration_sec for t in own_turns), default=0.0), 3),
                question_ratio=_per(inter.questions_asked if inter else None, units),
                answer_ratio=_per(inter.questions_received if inter else None, units),
                transition_centrality=round(centrality.get(spk, 0.0), 4),
                spoke_first=spk == first,
                spoke_last=spk == last,
                backchannel_ratio=_per(inter.backchannels_given if inter else None, units),
            )
            raw, missing = raw_score(sig, weights)
            cands.append((spk, sig, raw, missing))

        cands.sort(key=lambda c: c[2], reverse=True)  # stable: ties keep speaker-id order
        ctx.main_speaker_candidates = [
            S.MainSpeakerCandidate(
                speaker_id=spk,
                rank=i + 1,
                score=round(min(1.0, max(0.0, raw)), 4),
                raw_score=round(raw, 4),
                signals=sig,
                signals_missing=missing,
            )
            for i, (spk, sig, raw, missing) in enumerate(cands)
        ]


def _contributions(ctx: Context, spk: str, own_turns: list[Turn]) -> int:
    """The speaker's turns plus their transcript segments outside those turns."""
    in_turns = {i for t in own_turns for i in t.segment_ids}
    outside = sum(
        1 for i, s in enumerate(ctx.stt_segments) if s.speaker_id == spk and i not in in_turns
    )
    return len(own_turns) + outside


def _per(count: int | None, units: int) -> float | None:
    """count per contribution; None when the count was not computed or there is no unit."""
    return round(count / units, 4) if count is not None and units else None


def _score_inputs(sig: S.MainSpeakerSignals) -> dict[str, float | None]:
    """Each signal on the [0, 1] scale the score uses, keyed by weight name."""

    def cap(x: float | None) -> float | None:
        return min(x, 1.0) if x is not None else None

    return {
        "speech_share": sig.speech_share,
        "turn_share": sig.turn_share,
        "longest_monologue": min(sig.longest_monologue_sec / MONOLOGUE_FULL_SEC, 1.0),
        "answer_ratio": cap(sig.answer_ratio),
        "question_ratio": cap(sig.question_ratio),
        "transition_centrality": sig.transition_centrality,
        "backchannel_ratio": cap(sig.backchannel_ratio),
        "spoke_first": float(sig.spoke_first),
        "spoke_last": float(sig.spoke_last),
    }


def raw_score(sig: S.MainSpeakerSignals, w: MainSpeakerWeights) -> tuple[float, list[str]]:
    """Unclipped weighted sum over the computed signals, and the names of the missing ones
    (see the module docstring for the renormalisation)."""
    values = _score_inputs(sig)
    weights = w.model_dump()
    missing = [k for k, v in values.items() if v is None]
    scale = {}
    for sign in (1.0, -1.0):
        total = sum(x for x in weights.values() if x * sign > 0)
        kept = sum(x for k, x in weights.items() if x * sign > 0 and k not in missing)
        scale[sign] = total / kept if kept else 0.0
    raw = sum(
        weights[k] * v * scale[1.0 if weights[k] > 0 else -1.0]
        for k, v in values.items()
        if v is not None and weights[k] != 0
    )
    return float(raw), [_SIGNAL_OF_WEIGHT[k] for k in missing]


def _centrality(speakers: list[str], transitions: list[S.TurnTransition]) -> dict[str, float]:
    idx = {s: i for i, s in enumerate(speakers)}
    n = len(speakers)
    if n == 1:
        return {speakers[0]: 1.0}
    A = np.zeros((n, n))
    for tr in transitions:
        if tr.from_ in idx and tr.to in idx:
            A[idx[tr.from_], idx[tr.to]] += tr.count
    A = A + A.T
    if A.sum() == 0:
        return {s: 0.0 for s in speakers}
    vals, vecs = np.linalg.eigh(A)
    v = np.abs(vecs[:, np.argmax(vals)])
    v = v / (v.max() or 1.0)
    return {s: float(v[idx[s]]) for s in speakers}
