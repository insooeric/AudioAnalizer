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

SCHEMA_VERSION = "0.9.0"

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
    emotion: ModelInfo | None = None  # the voice emotion model
    text_emotion: ModelInfo | None = None  # the text emotion model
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


# --- affect: speaker-relative prosodic arousal (prosody alone) --------------------------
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
    # prosody alone; the trained emotion models' probabilities are speakers[].emotion
    method: str = "speaker-relative prosodic arousal"
    baseline: AffectBaseline = Field(default_factory=AffectBaseline)
    ema_window_sec: float = 60.0
    arousal_index_mean: float | None = None
    arousal_index_std: float | None = None
    high_arousal_threshold: float = 1.5
    high_arousal_ratio: float | None = None
    high_arousal_segments: list[HighArousalSegment] = Field(default_factory=list)
    arousal_timeline: list[ArousalFrame] = Field(default_factory=list)
    # None: no accent norms for the speaker's language, or text.accent_norms off
    group_relative: GroupRelative | None = None


# --- emotion: trained models on the voice and on the words -----------------------------
#
# voice: a speech emotion model on the audio (any language; its labels, softmax: they sum
#        to 1). A segment's are the model on the segment; a word's are the model's frames
#        in a window of emotion.word_window_sec centred on the word (a word alone is too
#        short to hear an emotion in), within its segment.
# text:  a multilingual text emotion model on the transcript (its labels, an independent
#        sigmoid each: a text can have several emotions, they need not sum to 1). A
#        segment's are the model on the segment's text; a word's are the model on the word
#        with emotion.text_context_words words either side, within its segment.
# combined: the two in one distribution over Ekman's six emotions and neutral (softmax:
#        they sum to 1), where the stretch has both and both models' labels map onto those
#        seven (EmotionOverview.combined_method).
# Model probabilities, not judgements; the models were trained on acted or written
# emotion and are not calibrated on this recording's speakers.


class Emotion(_Model):
    """One stretch's emotion probabilities, every label of each model; None: that model did
    not run on it (no model, no words, too little audio)."""

    voice: dict[str, float] | None = None
    text: dict[str, float] | None = None
    combined: dict[str, float] | None = None  # None: not both, or labels that do not map
    # fifteen finer labels inside combined's seven families (EmotionOverview.fine_family), summing
    # by family to combined; the label shown is the top family's top fine label. None: no
    # combined, or emotion.fine_labels off (without prosody the split is the text's and laughter's)
    fine: dict[str, float] | None = None
    # the highest precision target (0.95 or 0.85) whose threshold for this stretch's language the
    # voice's top probability reaches (EmotionOverview.voice_selective): on the model's human-labelled
    # test clips of that language, labels this sure were right that often. None: under both, no
    # threshold for the language (not measured, or the target never reached), or no voice
    voice_confident_at: float | None = None


class SelectiveLanguage(_Model):
    """How far the voice model's labels can be trusted in one language of the recording, from the
    model's own tests on human-labelled clips of that language (its selective_thresholds.json)."""

    language: str
    seconds: float = 0.0  # the recording's speech in this language the voice model heard
    tier: Literal["A", "B"] | None = None  # the project's language tiers (A: 28 core, B: others tested)
    measured: bool = False  # False: no human-labelled test in this language ("not measurable")
    test_clips: int | None = None
    test_speakers: int | None = None  # the speakers behind them (few: a rough figure)
    test_top1: float | None = Field(None, ge=0, le=1)  # share of test clips whose top label was right
    # the top probability at which the labels were 95 % (85 %) right on all the test clips; None:
    # never reached
    threshold_95: float | None = None
    threshold_85: float | None = None
    # the honest estimate: the threshold fitted on one half of the test speakers, applied to the
    # other half: the share of clips labelled (coverage) and the share of those right (precision)
    coverage_95: float | None = Field(None, ge=0, le=1)
    precision_95: float | None = Field(None, ge=0, le=1)
    coverage_85: float | None = Field(None, ge=0, le=1)
    precision_85: float | None = Field(None, ge=0, le=1)


class SpeakerEmotion(_Model):
    """A speaker's emotion over their segments."""

    # mean of the segments' voice probabilities weighted by segment seconds (sums to 1)
    voice_mix: dict[str, float] | None = None
    voice_top: str | None = None
    voice_sec: float = 0.0  # the seconds behind voice_mix
    # share of voice_sec whose segment's most probable voice label is each label
    voice_top_share: dict[str, float] | None = None
    # mean of the segments' text probabilities weighted by their words (independent
    # sigmoids, as each segment's); text_mix: the same normalised to sum to 1
    text_mean: dict[str, float] | None = None
    text_mix: dict[str, float] | None = None
    text_top: str | None = None
    text_words: int = 0  # the words behind text_mean
    # mean of the segments' combined probabilities weighted by segment seconds (sums to 1)
    combined_mix: dict[str, float] | None = None
    combined_top: str | None = None
    # mean of the segments' fine probabilities weighted by segment seconds (sums to 1); fine_top:
    # the top family's top fine label of it
    fine_mix: dict[str, float] | None = None
    fine_top: str | None = None
    # what this speaker's voice features were centred on for the voice model's speaker-normalised
    # head: a mix of their own mean and the whole recording's, "speaker" when their own weighs half
    # or more, "recording" when it weighs less (little speech of their own); None: the plain head
    # (the model has no such head, it is off, too little speech in the whole recording, or no
    # voice of theirs was heard)
    voice_centre: Literal["speaker", "recording"] | None = None
    # the weight of their own mean in that centre, s / (s + k): s their seconds of speech, k the
    # model's shrink seconds (EmotionOverview.voice_speaker_norm)
    voice_centre_own: float | None = Field(None, ge=0, le=1)


class EmotionOverview(_Model):
    """The whole recording: the models, their labels and the mixes over every speaker."""

    voice_method: str | None = None
    # how the voice probabilities were made independent of who speaks (None: they were not)
    voice_speaker_norm: str | None = None
    text_method: str | None = None
    combined_method: str | None = None  # None: no combined probabilities
    fine_method: str | None = None  # None: no fine probabilities
    voice_labels: list[str] = Field(default_factory=list)
    text_labels: list[str] = Field(default_factory=list)
    combined_labels: list[str] = Field(default_factory=list)
    fine_labels: list[str] = Field(default_factory=list)
    # each fine label's family, one of combined_labels
    fine_family: dict[str, str] | None = None
    # the text model's own per-label decision thresholds (its thresholds.json), where it
    # ships them: a label at or over its threshold is "present" by the model's own tuning
    text_thresholds: dict[str, float] | None = None
    # the languages the voice model heard here, most speech first, with how its labels did on
    # human-labelled test clips of each (Emotion.voice_confident_at uses their thresholds); empty:
    # the model ships no thresholds
    voice_selective: list[SelectiveLanguage] = Field(default_factory=list)
    voice_selective_method: str | None = None
    word_window_sec: float | None = None
    text_context_words: int | None = None
    # as SpeakerEmotion's, over all segments
    voice_mix: dict[str, float] | None = None
    voice_top: str | None = None
    voice_sec: float = 0.0
    voice_top_share: dict[str, float] | None = None
    text_mean: dict[str, float] | None = None
    text_mix: dict[str, float] | None = None
    text_top: str | None = None
    text_words: int = 0
    combined_mix: dict[str, float] | None = None
    combined_top: str | None = None
    fine_mix: dict[str, float] | None = None
    fine_top: str | None = None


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
    emotion: SpeakerEmotion | None = None  # None when no emotion model ran


# --------------------------------------------------------------------------- transcript


class WordGroupNorm(_Model):
    """A word's rise against one accent group's norm (data/norms/prosody_by_accent.json)."""

    group: str  # "<language>:<accent label>", as speakers[].affect.group_relative
    # the word's rise over the speaker's typical level (intensity_rel_db, f0_peak_rel_semitones)
    # over 1.4826 x the group's median within-speaker MAD: how far the same rise is for a
    # typical speaker of the group; None where the word or the norm has no value
    intensity_z: float | None = None
    f0_z: float | None = None


class WordDelivery(_Model):
    """How the word itself was said, from prosody alone (no trained model); see "Word
    delivery". z-scores are robust z against the speaker's own words. None where the word has
    too little of the speaker's own (non-overlapped, voiced) audio or the speaker too few words."""

    intensity_peak_db: float | None = None  # dBFS, the word's loudest 30 ms of voice
    intensity_rel_db: float | None = None  # minus the speaker's typical syllable peak
    f0_peak_rel_semitones: float | None = None  # the word's high pitch minus the speaker's median
    f0_movement_semitones: float | None = None  # pitch rise or fall inside the word
    # dB per octave, 100-4000 Hz; closer to 0 = brighter, more pressed than a lower value
    spectral_tilt_db: float | None = None
    duration_ratio: float | None = None  # over the speaker's median for words this long
    intensity_contrast_db: float | None = None  # peak minus the words either side
    f0_contrast_semitones: float | None = None
    intensity_z: float | None = None
    f0_z: float | None = None
    tilt_z: float | None = None  # positive: brighter, more pressed than their other words
    duration_z: float | None = None  # on log2(duration_ratio)
    # mean of the available intensity_z, f0_z, tilt_z; is_emphasized: at or over
    # prosody.word_emphasis_threshold
    emphasis_index: float | None = None
    is_emphasized: bool | None = None
    own_group: WordGroupNorm | None = None  # the speaker's accent group (affect.group_relative)
    listener_group: WordGroupNorm | None = None  # text.listener_groups' group of the language


class Word(_Model):
    text: str
    start_sec: float
    end_sec: float
    # null: the STT model gives no per-word score (Granite / Qwen3-ASR words timed by the
    # forced aligner; Whisper words keep Whisper's probability whoever timed them)
    confidence: float | None
    emotion: Emotion | None = None  # the window around the word (see Emotion); None: not run
    delivery: WordDelivery | None = None  # how the word itself was said; None: not computed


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
    emotion: Emotion | None = None  # None when no emotion model ran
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
    emotion: EmotionOverview | None = None  # None when no emotion model ran
