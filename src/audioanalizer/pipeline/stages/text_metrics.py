"""Transcript-derived metrics per speaker: delivery (rate, pauses, fillers,
disfluencies, clarity), content (lexical stats, keywords, sentiment/emotion),
per-speaker language and accent."""

from __future__ import annotations

import json
from pathlib import Path

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class TextMetrics:
    name = "text_metrics"
    requires = ("aligned", "language")
    provides = ("delivery_by_speaker", "content_by_speaker", "accent_by_speaker", "speaker_language")

    def __call__(self, ctx: Context) -> None:
        lex = Lexicons(ctx.config.data_dir)
        # TODO: per speaker ->
        #   rate: words & syllables (lexicons.syllable_counter(lang)) over speaking time
        #   pauses: gaps between consecutive words of the same speaker within a turn
        #   fillers: token match against lex.fillers(lang)
        #   disfluencies: repeated n-grams, truncated words, correction markers
        #   clarity: word confidence stats
        #   content: TTR / MATTR, sentence stats, TF-IDF vs other speakers, SER model
        #   accent: only if an accent model exists for the language, else null + note
        for spk in ctx.speaker_ids:
            ctx.accent_by_speaker[spk] = S.Accent(
                language=ctx.language.primary if ctx.language else "und",
                note="not implemented",
            )
        _ = lex
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")


class Lexicons:
    """Per-language word lists and norms loaded from data/lexicons."""

    def __init__(self, data_dir: Path):
        self.dir = data_dir / "lexicons"
        self._cache: dict[str, dict] = {}

    def _load(self, name: str) -> dict:
        if name not in self._cache:
            p = self.dir / f"{name}.json"
            self._cache[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return self._cache[name]

    def fillers(self, lang: str) -> list[str]:
        return self._load("fillers").get(lang, [])

    def backchannels(self, lang: str) -> list[str]:
        return self._load("backchannels").get(lang, [])

    def rate_norms(self, lang: str) -> dict:
        return self._load("speaking_rate_norms").get(lang, {})
