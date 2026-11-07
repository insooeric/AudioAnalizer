"""Turn-taking dynamics: overlaps, interruptions, backchannels, questions,
response latency. Produces per-speaker Interaction and the Conversation block."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context


class InteractionStage:
    name = "interaction"
    requires = ("aligned", "diar_segments")
    provides = ("interaction_by_speaker", "conversation")

    def __call__(self, ctx: Context) -> None:
        # Definitions (keep in sync with SCHEMA.md):
        #   turn        = maximal run of diar segments by one speaker with gaps < 1 s
        #   overlap     = two speakers active at once
        #   interruption= B starts while A active, overlap >= thresholds.interruption_overlap_min_sec,
        #                 and A stops within 2 s after B starts (A yielded)
        #   backchannel = utterance <= backchannel_max_sec and <= backchannel_max_words,
        #                 token in lexicon, fully inside another speaker's turn
        #   question    = segment text ends with '?' or matches language question pattern
        #   latency     = gap between end of A's turn and start of B's turn (B != A), >= 0
        # TODO: implement
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")
