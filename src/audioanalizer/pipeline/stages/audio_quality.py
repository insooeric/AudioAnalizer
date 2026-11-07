"""Recording-quality metrics: loudness, noise floor, SNR, clipping, bandwidth."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class AudioQualityStage:
    name = "audio_quality"
    requires = ("audio",)
    provides = ("audio_quality",)

    def __call__(self, ctx: Context) -> None:
        # TODO: pyloudnorm for LUFS/LRA/true-peak; percentile-based noise floor;
        # SNR from speech vs non-speech frames (needs VAD -> may move after vad);
        # clipping = |x| >= 0.99 run-length; bandwidth from long-term spectrum rolloff.
        ctx.audio_quality = S.AudioQuality()
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")
