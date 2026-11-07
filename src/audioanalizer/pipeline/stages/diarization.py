"""Who spoke when. Backend-swappable (pyannote default, NeMo alternative)."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class Diarization:
    name = "diarization"
    requires = ("audio", "speech_regions")
    provides = ("diar_segments",)

    def __call__(self, ctx: Context) -> None:
        # TODO: run backend, map to DiarSegment list with stable SPK_xx ids ordered by
        # first appearance; estimate speaker_count_confidence from clustering margin.
        ctx.pipeline_info.diarization = S.ModelInfo(name=ctx.config.diarization.model)
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")
