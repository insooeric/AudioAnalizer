"""Per-region language identification; detects code-switching."""

from __future__ import annotations

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class LanguageId:
    name = "language_id"
    requires = ("audio", "speech_regions")
    provides = ("language",)

    def __call__(self, ctx: Context) -> None:
        # TODO: speechbrain VoxLingua107 over windows of each speech region; merge
        # adjacent same-language windows; primary = time-weighted argmax.
        ctx.pipeline_info.language_id = S.ModelInfo(name="speechbrain/lang-id-voxlingua107-ecapa")
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")
