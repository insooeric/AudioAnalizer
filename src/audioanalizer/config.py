"""Runtime configuration. Everything tunable lives here, not in stage code."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class SttConfig(BaseModel):
    model: str = "large-v3"
    compute_type: str = "int8_float16"  # fits 8 GB VRAM next to pyannote
    beam_size: int = 5
    word_timestamps: bool = True
    # language code -> HF repo of a fine-tuned Whisper to prefer for that language
    per_language_models: dict[str, str] = Field(default_factory=dict)


class DiarizationConfig(BaseModel):
    backend: Literal["pyannote", "nemo"] = "pyannote"
    model: str = "pyannote/speaker-diarization-3.1"
    min_speakers: int | None = None
    max_speakers: int | None = None


class VadConfig(BaseModel):
    model: str = "silero-vad"
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 100


class ThresholdsConfig(BaseModel):
    long_pause_sec: float = 2.0
    low_word_confidence: float = 0.5
    backchannel_max_sec: float = 1.5
    backchannel_max_words: int = 3
    interruption_overlap_min_sec: float = 0.5
    timeline_resolution_sec: float = 1.0


class MainSpeakerWeights(BaseModel):
    speech_share: float = 0.30
    turn_share: float = 0.10
    longest_monologue: float = 0.20
    answer_ratio: float = 0.15
    question_ratio: float = -0.10
    transition_centrality: float = 0.15
    backchannel_ratio: float = -0.10
    spoke_first: float = 0.05
    spoke_last: float = 0.05


class Config(BaseModel):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    stt: SttConfig = Field(default_factory=SttConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    main_speaker_weights: MainSpeakerWeights = Field(default_factory=MainSpeakerWeights)
    data_dir: Path = DATA_DIR
    include_timeline: bool = True
    include_words: bool = True

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        if path is None:
            return cls()
        import yaml

        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})
