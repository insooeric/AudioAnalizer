"""Scoring a transcript or a diarization against a reference (benchmarks, `bench/`).

Not used by the analysis itself. Pure numpy / scipy; the English normaliser needs
transformers (the `ml` extra).
"""

from audioanalizer.evaluation.metrics import (
    DiarizationErrors,
    Errors,
    align,
    bootstrap_rate_ci,
    cp_word_errors,
    diarization_errors,
    merge_word_segments,
    paired_rate_difference_ci,
    word_errors,
)
from audioanalizer.evaluation.text import (
    CHARACTER_LANGUAGES,
    basic_normalize,
    english_normalizer,
    scoring_units,
)

__all__ = [
    "CHARACTER_LANGUAGES",
    "DiarizationErrors",
    "Errors",
    "align",
    "basic_normalize",
    "bootstrap_rate_ci",
    "cp_word_errors",
    "diarization_errors",
    "english_normalizer",
    "merge_word_segments",
    "paired_rate_difference_ci",
    "scoring_units",
    "word_errors",
]
