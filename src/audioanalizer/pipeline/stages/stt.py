"""Speech-to-text with word timestamps. Routes to per-language models if configured."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class Stt:
    name = "stt"
    requires = ("audio", "speech_regions", "language")
    provides = ("stt_segments",)

    def __call__(self, ctx: Context) -> None:
        # TODO: faster-whisper. For each language segment pick
        # config.stt.per_language_models.get(lang, config.stt.model); transcribe with
        # word_timestamps=True; keep avg_logprob / no_speech_prob per segment.
        c = ctx.config.stt
        ctx.pipeline_info.stt = S.ModelInfo(
            name="faster-whisper", model=c.model, compute_type=c.compute_type
        )
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")
