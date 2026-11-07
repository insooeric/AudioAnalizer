"""Rank speakers by 'main speaker' likelihood from deterministic signals.

The score is a weighted sum (weights in Config.main_speaker_weights). Raw signals
are emitted alongside so Stage 2 can re-rank or threshold differently.
"""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class MainSpeaker:
    name = "main_speaker"
    requires = ("conversation", "interaction_by_speaker")
    provides = ("main_speaker_candidates",)

    def __call__(self, ctx: Context) -> None:
        # TODO: compute signals from ctx.conversation / ctx.interaction_by_speaker,
        # then score() and rank.
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")


def score(sig: S.MainSpeakerSignals, w) -> float:
    """Weighted sum, clipped to [0, 1]. Monologue is normalised by 180 s."""
    raw = (
        w.speech_share * sig.speech_share
        + w.turn_share * sig.turn_share
        + w.longest_monologue * min(sig.longest_monologue_sec / 180.0, 1.0)
        + w.answer_ratio * sig.answer_ratio
        + w.question_ratio * sig.question_ratio
        + w.transition_centrality * sig.transition_centrality
        + w.backchannel_ratio * sig.backchannel_ratio
        + w.spoke_first * float(sig.spoke_first)
        + w.spoke_last * float(sig.spoke_last)
    )
    return max(0.0, min(1.0, raw))
