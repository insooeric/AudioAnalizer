"""Stage interface and the shared context stages read from / write to.

A stage is a callable `(Context) -> None`. It declares what it `requires`
(context attributes that must be populated) and what it `provides`, so the
runner can validate ordering before any model is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np

from audioanalizer.config import Config
from audioanalizer.schema import output as S


@dataclass
class SpeechRegion:
    start_sec: float
    end_sec: float


@dataclass
class DiarSegment:
    start_sec: float
    end_sec: float
    speaker_id: str


@dataclass
class SttWord:
    text: str
    start_sec: float
    end_sec: float
    confidence: float


@dataclass
class SttSegment:
    start_sec: float
    end_sec: float
    text: str
    language: str
    avg_logprob: float
    no_speech_prob: float
    words: list[SttWord] = field(default_factory=list)
    speaker_id: str | None = None  # filled by `align`


@dataclass
class Context:
    """Mutable bag passed through the pipeline. Stages fill it in order."""

    config: Config
    input_path: Path

    # ingest
    audio: np.ndarray | None = None  # float32 mono, shape (n,)
    sample_rate: int = 16000
    input_info: S.InputInfo | None = None

    # audio_quality
    audio_quality: S.AudioQuality | None = None

    # vad
    speech_regions: list[SpeechRegion] = field(default_factory=list)

    # diarization
    diar_segments: list[DiarSegment] = field(default_factory=list)
    speaker_count_confidence: float | None = None

    # language_id
    language: S.LanguageInfo | None = None

    # stt (+ align sets speaker_id on each segment)
    stt_segments: list[SttSegment] = field(default_factory=list)

    # prosody: speaker_id -> Voice, plus per-second f0 tracks
    voice_by_speaker: dict[str, S.Voice] = field(default_factory=dict)
    affect_by_speaker: dict[str, S.Affect] = field(default_factory=dict)
    f0_tracks: dict[str, list[float | None]] = field(default_factory=dict)
    loudness_short_term: list[float | None] = field(default_factory=list)

    # text_metrics
    delivery_by_speaker: dict[str, S.Delivery] = field(default_factory=dict)
    content_by_speaker: dict[str, S.Content] = field(default_factory=dict)
    accent_by_speaker: dict[str, S.Accent] = field(default_factory=dict)
    speaker_language: dict[str, S.SpeakerLanguage] = field(default_factory=dict)

    # interaction
    interaction_by_speaker: dict[str, S.Interaction] = field(default_factory=dict)
    conversation: S.Conversation | None = None

    # main_speaker
    main_speaker_candidates: list[S.MainSpeakerCandidate] = field(default_factory=list)

    # bookkeeping
    pipeline_info: S.PipelineInfo = field(default_factory=S.PipelineInfo)
    warnings: list[S.Warning] = field(default_factory=list)
    device: str = "cpu"
    extras: dict[str, Any] = field(default_factory=dict)

    def warn(self, code: str, message: str, start: float | None = None, end: float | None = None):
        self.warnings.append(S.Warning(code=code, message=message, start_sec=start, end_sec=end))

    @property
    def speaker_ids(self) -> list[str]:
        return sorted({d.speaker_id for d in self.diar_segments})

    @property
    def duration_sec(self) -> float:
        if self.audio is None:
            return 0.0
        return len(self.audio) / self.sample_rate


class Stage(Protocol):
    name: ClassVar[str]
    requires: ClassVar[tuple[str, ...]]
    provides: ClassVar[tuple[str, ...]]

    def __call__(self, ctx: Context) -> None: ...
