"""Voice activity detection -> speech regions."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class Vad:
    name = "vad"
    requires = ("audio",)
    provides = ("speech_regions",)

    def __call__(self, ctx: Context) -> None:
        # TODO: silero-vad over ctx.audio at 16 kHz using ctx.config.vad thresholds.
        ctx.pipeline_info.vad = S.ModelInfo(name=ctx.config.vad.model)
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")
