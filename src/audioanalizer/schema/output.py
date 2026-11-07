"""Stage-1 output contract.

Mirrors schema/analysis_output.example.json. Rules:
- measurements and model probabilities only, no judgements
- units in field names (_sec, _hz, _db, _lufs, _wpm, _ratio)
- None means "not computed / not applicable", never zero
- every model output carries a confidence or probability
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.1.0"

SpeakerId = str  # opaque, e.g. "SPK_00"
LangCode = str  # ISO 639-1, e.g. "ko"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------- common


class TimeSpan(_Model):
    start_sec: float
    end_sec: float


class LabeledSpan(TimeSpan):
    label: str
    confidence: float | None = None


class LanguageSpan(TimeSpan):
    language: LangCode
    confidence: float


class RatePoint(TimeSpan):
    wpm: float


class Warning(_Model):
    code: str
    message: str
    start_sec: float | None = None
    end_sec: float | None = None


# --------------------------------------------------------------------------- analysis


class ModelInfo(_Model):
    name: str
    version: str | None = None
    model: str | None = None
    compute_type: str | None = None
    languages: list[LangCode] | None = None


class PipelineInfo(_Model):
    vad: ModelInfo | None = None
    diarization: ModelInfo | None = None
    stt: ModelInfo | None = None
    language_id: ModelInfo | None = None
    accent_id: ModelInfo | None = None
    prosody: ModelInfo | None = None
    emotion: ModelInfo | None = None


class AnalysisInfo(_Model):
    analyzer_version: str
    created_at: datetime
    processing_time_sec: float
    device: Literal["cpu", "cuda", "mps"]
    pipeline: PipelineInfo
    warnings: list[Warning] = Field(default_factory=list)


# --------------------------------------------------------------------------- input


class Tags(_Model):
    title: str | None = None
    artist: str | None = None
    date: str | None = None


class InputInfo(_Model):
    file_name: str
    sha256: str
    format: str
    duration_sec: float
    sample_rate_hz: int
    channels: int
    bitrate_kbps: int | None = None
    tags: Tags = Field(default_factory=Tags)


# --------------------------------------------------------------------------- audio quality


class AudioQuality(_Model):
    integrated_loudness_lufs: float | None = None
    loudness_range_lu: float | None = None
    true_peak_dbtp: float | None = None
    noise_floor_dbfs: float | None = None
    snr_db: float | None = None
    clipping_ratio: float | None = None
    clipping_segments: list[TimeSpan] = Field(default_factory=list)
    effective_bandwidth_hz: float | None = None
    reverb_rt60_estimate_sec: float | None = None
    dropout_segments: list[TimeSpan] = Field(default_factory=list)
    hum_detected_hz: float | None = None
    stereo_correlation: float | None = None
    is_effectively_mono: bool | None = None


# --------------------------------------------------------------------------- language


class LanguageInfo(_Model):
    primary: LangCode
    primary_confidence: float
    code_switching_detected: bool
    distribution: dict[LangCode, float]
    segments: list[LanguageSpan] = Field(default_factory=list)


class SpeakerLanguage(_Model):
    primary: LangCode
    distribution: dict[LangCode, float]


# --------------------------------------------------------------------------- conversation


class TurnTransition(_Model):
    from_: SpeakerId = Field(alias="from")
    to: SpeakerId
    count: int


class LatencyStats(_Model):
    mean_sec: float
    median_sec: float
    p90_sec: float


class Conversation(_Model):
    speaker_count: int
    speaker_count_confidence: float
    total_speech_sec: float
    speech_ratio: float
    silence_ratio: float
    overlap_sec: float
    overlap_ratio: float
    turn_count: int
    mean_turn_sec: float
    turn_transitions: list[TurnTransition] = Field(default_factory=list)
    response_latency: LatencyStats
    interruption_matrix: dict[SpeakerId, dict[SpeakerId, int]] = Field(default_factory=dict)
    speech_share: dict[SpeakerId, float]
    gini_speech_share: float
    topic_boundaries_sec: list[float] = Field(default_factory=list)
    topic_boundary_method: str | None = None


# --------------------------------------------------------------------------- main speaker


class MainSpeakerSignals(_Model):
    speech_share: float
    turn_share: float
    longest_monologue_sec: float
    question_ratio: float
    answer_ratio: float
    transition_centrality: float
    spoke_first: bool
    spoke_last: bool
    backchannel_ratio: float


class MainSpeakerCandidate(_Model):
    speaker_id: SpeakerId
    rank: int
    score: float
    signals: MainSpeakerSignals


# --------------------------------------------------------------------------- per speaker


class Accent(_Model):
    language: LangCode
    label: str | None = None
    confidence: float | None = None
    alternatives: list[LabeledSpan | dict] = Field(default_factory=list)
    note: str | None = None


class Formants(_Model):
    f1_mean: float | None = None
    f2_mean: float | None = None
    f3_mean: float | None = None


class Voice(_Model):
    f0_mean_hz: float | None = None
    f0_median_hz: float | None = None
    f0_std_hz: float | None = None
    f0_range_semitones: float | None = None
    f0_p5_hz: float | None = None
    f0_p95_hz: float | None = None
    monotony_index: float | None = None
    intensity_mean_db: float | None = None
    intensity_std_db: float | None = None
    intensity_range_db: float | None = None
    jitter_local: float | None = None
    shimmer_local: float | None = None
    hnr_db: float | None = None
    voiced_ratio: float | None = None
    spectral_tilt_db: float | None = None
    formants_hz: Formants = Field(default_factory=Formants)


class Pauses(_Model):
    count: int
    per_minute: float
    mean_sec: float
    median_sec: float
    max_sec: float
    long_pause_count: int
    long_pause_threshold_sec: float
    pause_time_ratio: float


class Fillers(_Model):
    count: int
    per_minute: float
    ratio_of_words: float
    by_token: dict[str, int] = Field(default_factory=dict)


class Disfluencies(_Model):
    repetitions: int
    false_starts: int
    self_corrections: int
    prolongations: int
    total_per_minute: float


class Clarity(_Model):
    mean_word_confidence: float
    low_confidence_word_ratio: float
    low_confidence_threshold: float


class Delivery(_Model):
    speaking_rate_wpm: float | None = None
    speaking_rate_syl_per_sec: float | None = None
    articulation_rate_syl_per_sec: float | None = None
    rate_variability_cv: float | None = None
    rate_curve_wpm: list[RatePoint] = Field(default_factory=list)
    pauses: Pauses
    fillers: Fillers
    disfluencies: Disfluencies
    sentence_completion_ratio: float | None = None
    clarity: Clarity


class Interaction(_Model):
    interruptions_made: int
    interruptions_received: int
    overlap_sec: float
    overlap_ratio_of_own_speech: float
    backchannels_given: int
    backchannels_received: int
    questions_asked: int
    questions_received: int
    mean_response_latency_sec: float | None = None
    yielded_turn_count: int
    held_turn_through_overlap_count: int


class Keyword(_Model):
    term: str
    tfidf: float


class Content(_Model):
    word_count: int
    unique_word_count: int
    type_token_ratio: float
    mattr_window_100: float | None = None
    mean_sentence_length_words: float | None = None
    sentence_length_std: float | None = None
    long_word_ratio: float | None = None
    numeric_mention_count: int = 0
    top_keywords: list[Keyword] = Field(default_factory=list)
    sentiment: dict[str, float] | None = None


# --- affect: speaker-relative prosodic arousal, no trained emotion model ---------------
#
# Each speaker is their own reference. F0 is converted to semitones (log scale) so
# deviations are comparable across low and high voices. Two baselines:
#   global : median / MAD over the speaker's whole session  -> "unusual for this person"
#   ema    : exponential moving average, ~ema_window_sec    -> "changed vs. a minute ago"
# arousal_index = mean of available global z-scores (f0, intensity, rate). It measures
# activation only. Angry vs. excited (valence) is not separable from prosody alone and
# is deliberately not claimed here.


class AffectBaseline(_Model):
    f0_median_semitones: float | None = None
    f0_mad_semitones: float | None = None
    intensity_median_db: float | None = None
    intensity_mad_db: float | None = None
    rate_median_syl_per_sec: float | None = None
    rate_mad_syl_per_sec: float | None = None


class ArousalFrame(_Model):
    t_sec: float
    f0_z_global: float | None = None
    f0_z_ema: float | None = None
    intensity_z_global: float | None = None
    rate_z_global: float | None = None
    arousal_index: float | None = None


class HighArousalSegment(TimeSpan):
    peak_index: float
    f0_z_global: float | None = None
    intensity_z_global: float | None = None
    rate_z_global: float | None = None


class Affect(_Model):
    method: str = "speaker-relative prosodic arousal (no trained emotion model)"
    baseline: AffectBaseline = Field(default_factory=AffectBaseline)
    ema_window_sec: float = 60.0
    arousal_index_mean: float | None = None
    arousal_index_std: float | None = None
    high_arousal_threshold: float = 1.5
    high_arousal_ratio: float | None = None
    high_arousal_segments: list[HighArousalSegment] = Field(default_factory=list)
    arousal_timeline: list[ArousalFrame] = Field(default_factory=list)
    # Optional output of a trained SER model if one is enabled in config. Off by default.
    model_emotion: dict[str, float] | None = None


class Speaker(_Model):
    id: SpeakerId
    label: str | None = None
    total_speech_sec: float
    speech_share: float
    turn_count: int
    mean_turn_sec: float
    longest_turn_sec: float
    first_speech_sec: float
    last_speech_sec: float
    active_segments: list[TimeSpan] = Field(default_factory=list)
    language: SpeakerLanguage
    accent: Accent
    voice: Voice
    delivery: Delivery
    interaction: Interaction
    content: Content
    affect: Affect


# --------------------------------------------------------------------------- transcript


class Word(_Model):
    text: str
    start_sec: float
    end_sec: float
    confidence: float


class Segment(_Model):
    id: int
    speaker_id: SpeakerId
    start_sec: float
    end_sec: float
    language: LangCode
    text: str
    avg_logprob: float
    no_speech_prob: float
    is_backchannel: bool = False
    is_question: bool = False
    overlaps_with: list[int] = Field(default_factory=list)
    words: list[Word] = Field(default_factory=list)


class Transcript(_Model):
    full_text: str
    segments: list[Segment] = Field(default_factory=list)


# --------------------------------------------------------------------------- timeline


class ActivityFrame(_Model):
    t_sec: float
    active: list[SpeakerId] = Field(default_factory=list)


class Timeline(_Model):
    resolution_sec: float = 1.0
    speaker_activity: list[ActivityFrame] = Field(default_factory=list)
    loudness_lufs_short_term: list[float | None] = Field(default_factory=list)
    f0_hz_by_speaker: dict[SpeakerId, list[float | None]] = Field(default_factory=dict)


# --------------------------------------------------------------------------- root


class AnalysisOutput(_Model):
    schema_version: str = SCHEMA_VERSION
    analysis: AnalysisInfo
    input: InputInfo
    audio_quality: AudioQuality
    language: LanguageInfo
    conversation: Conversation
    main_speaker_candidates: list[MainSpeakerCandidate]
    speakers: list[Speaker]
    transcript: Transcript
    timeline: Timeline
