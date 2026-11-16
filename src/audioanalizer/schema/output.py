"""Stage-1 output contract.

Mirrors schema/analysis_output.example.json. Rules:
- measurements and model probabilities only, no judgements
- units in field names (_sec, _hz, _db, _lufs, _wpm, _ratio)
- None means "not computed / not applicable", never zero (a 0 is always a measured 0)
- every model output carries a confidence or probability
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.5.0"

SpeakerId = str  # opaque, e.g. "SPK_00"
LangCode = str  # ISO 639-1, e.g. "ko"


class _Model(BaseModel):
    # serialize_by_alias: model_dump()/model_dump_json() emit "from" (the published name)
    # without callers having to remember by_alias=True.
    model_config = ConfigDict(extra="forbid", populate_by_name=True, serialize_by_alias=True)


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
    # torch dtype of the weights as run ("float16", "bfloat16", "float32"); None when unknown
    dtype: str | None = None
    languages: list[LangCode] | None = None


class PipelineInfo(_Model):
    vad: ModelInfo | None = None
    diarization: ModelInfo | None = None
    stt: ModelInfo | None = None  # the model that transcribed the most speech
    # Every STT model that transcribed something, in router order, each with the languages
    # it transcribed (the tiered router may use several in one file).
    stt_models: list[ModelInfo] = Field(default_factory=list)
    language_id: ModelInfo | None = None
    accent_id: ModelInfo | None = None  # the first accent model used
    accent_models: list[ModelInfo] = Field(default_factory=list)  # every one, with its languages
    prosody: ModelInfo | None = None
    emotion: ModelInfo | None = None
    audio_events: ModelInfo | None = None  # the AudioSet tagger (AST)
    laughter: ModelInfo | None = None  # the conversational-laughter detector of audio_events


class AnalysisInfo(_Model):
    analyzer_version: str
    created_at: datetime
    processing_time_sec: float
    # Wall-clock seconds per pipeline stage, in run order (where the processing time went).
    stage_times_sec: dict[str, float] = Field(default_factory=dict)
    device: Literal["cpu", "cuda", "mps"]
    pipeline: PipelineInfo
    warnings: list[Warning] = Field(default_factory=list)
    # Effective settings that shaped the numbers, echoed so a JSON file is self-describing.
    thresholds: dict[str, float | int] = Field(default_factory=dict)
    main_speaker_weights: dict[str, float] = Field(default_factory=dict)
    # Blocks left out on request (--no-timeline / --no-words): an empty `timeline` or empty
    # `words` lists then mean "not written", not "not measurable".
    omitted: list[Literal["timeline", "words"]] = Field(default_factory=list)


# --------------------------------------------------------------------------- input


class Tags(_Model):
    title: str | None = None
    artist: str | None = None
    date: str | None = None


class AudioExtraction(_Model):
    """How the audio of a video input was turned into the mp3 that was analyzed."""

    source_stream_index: int  # container stream index of the audio track used
    audio_stream_count: int  # audio tracks in the source; > 1 means one was chosen
    codec: str = "mp3"
    bitrate_kbps: int | None = None  # as read back from the written mp3
    sample_rate_hz: int | None = None
    channels: int | None = None
    kept_path: str | None = None  # where the mp3 was saved; None means it was deleted


class InputInfo(_Model):
    """Facts about the file the user gave. For a video file these describe its audio
    track; `audio_extraction` then says how that track became the analyzed mp3."""

    file_name: str
    sha256: str  # of the file as given, before any conversion
    format: str
    duration_sec: float  # of the decoded audio that every timestamp refers to
    sample_rate_hz: int
    channels: int
    bitrate_kbps: int | None = None
    audio_codec: str | None = None
    has_video: bool = False  # cover art does not count as video
    video_codec: str | None = None
    audio_extraction: AudioExtraction | None = None  # None: the audio was decoded directly
    tags: Tags = Field(default_factory=Tags)


# --------------------------------------------------------------------------- audio quality


class AudioQuality(_Model):
    integrated_loudness_lufs: float | None = None
    loudness_range_lu: float | None = None
    true_peak_dbtp: float | None = None
    noise_floor_dbfs: float | None = None
    snr_db: float | None = None
    # True when the gaps between speech held too little real background (noise gate,
    # edited / padded audio); the floor then comes from the quietest frames inside speech
    # and is an upper bound (so snr_db is a lower bound).
    noise_floor_is_upper_bound: bool | None = None
    digital_silence_ratio: float | None = None  # share of non-speech frames at digital silence
    clipping_ratio: float | None = None
    clipping_segments: list[TimeSpan] = Field(default_factory=list)
    effective_bandwidth_hz: float | None = None  # highest frequency the speech clearly carries
    spectral_rolloff_99_hz: float | None = None  # 99 % of the speech energy lies below; not a bandwidth
    reverb_rt60_estimate_sec: float | None = None
    dropout_segments: list[TimeSpan] = Field(default_factory=list)
    hum_detected_hz: float | None = None
    stereo_correlation: float | None = None
    is_effectively_mono: bool | None = None


# --------------------------------------------------------------------------- language


class LanguageInfo(_Model):
    primary: LangCode
    primary_confidence: float | None = None  # None when language ID did not run
    code_switching_detected: bool
    distribution: dict[LangCode, float]
    segments: list[LanguageSpan] = Field(default_factory=list)


class SpeakerLanguage(_Model):
    primary: LangCode
    distribution: dict[LangCode, float]


Tier = Literal["acoustic", "transcript", "lexical"]


class LanguageSupport(_Model):
    """Per detected language: how far the pipeline could go and what it skipped."""

    language: LangCode
    tier_reached: Tier
    stt_model: str | None = None
    skipped_metrics: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- conversation


class TurnTransition(_Model):
    from_: SpeakerId = Field(alias="from")
    to: SpeakerId
    count: int


class LatencyStats(_Model):
    """Gaps between one speaker's turn end and the next speaker's turn start.
    None when no transition could be measured."""

    mean_sec: float | None = None
    median_sec: float | None = None
    p90_sec: float | None = None
    count: int = 0  # transitions measured


class Conversation(_Model):
    speaker_count: int
    speaker_count_confidence: float | None = None  # None when the backend does not expose one
    total_speech_sec: float
    speech_ratio: float
    silence_ratio: float
    # None when the diarization backend cannot represent overlapping speech
    overlap_sec: float | None
    overlap_ratio: float | None
    turn_count: int | None  # None when the turns were not built (no interaction stage)
    mean_turn_sec: float | None  # None when there are no turns
    turn_transitions: list[TurnTransition] = Field(default_factory=list)
    response_latency: LatencyStats = Field(default_factory=LatencyStats)
    # interrupter -> interrupted -> count; None when overlap cannot be measured
    interruption_matrix: dict[SpeakerId, dict[SpeakerId, int]] | None = Field(default_factory=dict)
    speech_share: dict[SpeakerId, float]
    gini_speech_share: float
    topic_boundaries_sec: list[float] = Field(default_factory=list)
    topic_boundary_method: str | None = None


# --------------------------------------------------------------------------- main speaker


class MainSpeakerSignals(_Model):
    speech_share: float
    turn_share: float
    longest_monologue_sec: float
    question_ratio: float | None  # None without a transcript for this speaker
    answer_ratio: float | None
    transition_centrality: float
    spoke_first: bool
    spoke_last: bool
    backchannel_ratio: float | None


class MainSpeakerCandidate(_Model):
    speaker_id: SpeakerId
    rank: int
    score: float  # raw_score clipped to [0, 1] for display
    raw_score: float | None = None  # unclipped weighted sum; rank follows it
    signals: MainSpeakerSignals
    # signals that were not computed; their weights were left out and the rest renormalised
    signals_missing: list[str] = Field(default_factory=list)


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
    # 30 ms frame level in dBFS (relative to digital full scale, not dB SPL: the
    # recording gain is unknown); the std and the p5-p95 range are in dB.
    intensity_mean_db: float | None = None
    intensity_std_db: float | None = None
    intensity_range_db: float | None = None
    jitter_local: float | None = None
    shimmer_local: float | None = None
    hnr_db: float | None = None
    voiced_ratio: float | None = None
    # Slope of the long-term spectrum, 100-4000 Hz, in dB per octave (negative: the
    # energy falls with frequency; flatter = brighter / more pressed voice).
    spectral_tilt_db: float | None = None
    formants_hz: Formants = Field(default_factory=Formants)


class Pauses(_Model):
    """Silent gaps inside the speaker's own turns. Counts are None without word timings."""

    count: int | None
    per_minute: float | None
    mean_sec: float | None = None  # None when count == 0 (undefined, not zero)
    median_sec: float | None = None
    max_sec: float | None = None
    long_pause_count: int | None
    long_pause_threshold_sec: float
    pause_time_ratio: float | None


class Fillers(_Model):
    count: int
    per_minute: float
    ratio_of_words: float | None  # None when the speaker has no countable words
    by_token: dict[str, int] = Field(default_factory=dict)


class Disfluencies(_Model):
    """Each component is None when it could not be computed (no word timings for
    false_starts / prolongations, no correction-marker lexicon for self_corrections)."""

    repetitions: int | None
    false_starts: int | None
    self_corrections: int | None = None
    prolongations: int | None
    total_per_minute: float | None  # over the components that were computed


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
    fillers: Fillers | None = None  # None when no filler lexicon for the language
    disfluencies: Disfluencies
    sentence_completion_ratio: float | None = None
    clarity: Clarity | None = None  # None when the STT gives no word or segment confidences


class Interaction(_Model):
    """Overlap / interruption fields are None when the diarization backend cannot
    represent overlapping speech; question / backchannel fields are None when the
    speaker has no transcript."""

    interruptions_made: int | None
    interruptions_received: int | None
    overlap_sec: float | None
    overlap_ratio_of_own_speech: float | None
    backchannels_given: int | None
    backchannels_received: int | None
    questions_asked: int | None
    questions_received: int | None
    mean_response_latency_sec: float | None = None
    yielded_turn_count: int | None
    held_turn_through_overlap_count: int | None
    # audio_events per type (laughter, applause ...) that fell in one of this speaker's turns
    # or started within audio_events.response_window_sec after it, whoever made the sound;
    # None when audio events or turns were not computed
    events_in_turns: dict[str, int] | None = None


class Keyword(_Model):
    term: str
    tfidf: float


class Content(_Model):
    """Word-based fields are None when words cannot be delimited (zh / ja / th ... with
    no word segmenter installed); character_count is given instead."""

    word_count: int | None
    unique_word_count: int | None
    type_token_ratio: float | None
    character_count: int | None = None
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


class GroupNorm(_Model):
    """The speaker's delivery against one accent group's norm (data/norms/prosody_by_accent.json)."""

    group: str  # "<language>:<accent label>", e.g. "fr:canada"
    speakers: int  # speakers behind the norm
    # robust z-scores, (speaker value - group median) / group spread (1.4826 x MAD across
    # the group's speakers), keyed by the field they compare: f0_mad_semitones,
    # intensity_mad_db, rate_median_syl_per_sec (speakers[].affect.baseline); None where
    # either side has no value
    z: dict[str, float | None] = Field(default_factory=dict)


class GroupRelative(_Model):
    """Delivery read against accent-group norms (docs/ACCENT_AFFECT_PLAN.md part C): a
    distance in acoustic features from read speech, not a model of how listeners hear it."""

    method: str = (
        "robust z-scores of the speaker's delivery against accent-group norms "
        "(Common Voice read speech, one speaker per recording)"
    )
    accent: str | None = None  # the speaker's group, "<language>:<label>"; None: not confident
    accent_confidence: float | None = None
    own_group: GroupNorm | None = None
    # text.listener_groups: the same features against another group of the speaker's language
    listener_group: GroupNorm | None = None
    note: str | None = None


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
    # None: no accent norms for the speaker's language, or text.accent_norms off
    group_relative: GroupRelative | None = None


class Speaker(_Model):
    id: SpeakerId
    label: str | None = None
    total_speech_sec: float
    speech_share: float
    # conversation turns (listener contributions are not turns); None when not built
    turn_count: int | None
    mean_turn_sec: float | None  # None when the speaker holds no turn
    longest_turn_sec: float | None
    first_speech_sec: float
    last_speech_sec: float
    active_segments: list[TimeSpan] = Field(default_factory=list)
    language: SpeakerLanguage
    accent: Accent
    voice: Voice
    delivery: Delivery | None = None  # None without a transcript (acoustic tier)
    interaction: Interaction
    content: Content | None = None  # None without a transcript (acoustic tier)
    affect: Affect


# --------------------------------------------------------------------------- transcript


class Word(_Model):
    text: str
    start_sec: float
    end_sec: float
    # null: the STT model gives no per-word score (Granite / Qwen3-ASR words timed by the
    # forced aligner; Whisper words keep Whisper's probability whoever timed them)
    confidence: float | None


class Segment(_Model):
    id: int
    speaker_id: SpeakerId
    start_sec: float
    end_sec: float
    language: LangCode
    text: str
    avg_logprob: float | None = None  # None for STT backends that do not expose it
    no_speech_prob: float | None = None
    # The STT model that transcribed this segment ("granite:<repo>", "qwen3-asr:<repo>", or
    # a Whisper repo id / folder such as "openai/whisper-large-v3"): shows where the router
    # switched models.
    stt_model: str | None = None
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


# --------------------------------------------------------------------------- audio events


class AudioEvent(TimeSpan):
    """A sound other than speech. Times are on the detector's grid (audio_events.hop_sec)."""

    type: str  # laughter, applause, cheering, music, cough, crying, phone (audio_events.types)
    confidence: float  # the event's highest score (a moment's score: the lowest of the windows around it)
    # diarized speakers active during it, most overlap first (a laugh is often diarized as
    # its laugher's speech; a listener's laugh may not be diarized at all)
    speakers_active: list[SpeakerId] = Field(default_factory=list)
    # whose conversation turn it fell in, or who ended a turn within response_window_sec before it
    turn_speaker_id: SpeakerId | None = None


class AudioEvents(_Model):
    window_sec: float
    hop_sec: float
    events: list[AudioEvent] = Field(default_factory=list)
    # every configured type the model has a class for, 0 included
    count_by_type: dict[str, int] = Field(default_factory=dict)
    total_sec_by_type: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- root


class AnalysisOutput(_Model):
    schema_version: str = SCHEMA_VERSION
    analysis: AnalysisInfo
    input: InputInfo
    audio_quality: AudioQuality
    language: LanguageInfo
    language_support: list[LanguageSupport] = Field(default_factory=list)
    conversation: Conversation
    main_speaker_candidates: list[MainSpeakerCandidate]
    speakers: list[Speaker]
    transcript: Transcript
    timeline: Timeline
    audio_events: AudioEvents | None = None  # None when not computed (backend none or no model)
