"""Runtime configuration. Everything tunable lives here, not in stage code.

Backends: every model-backed stage has a model-free fallback so the pipeline runs
end-to-end before any weights are downloaded (and in tests).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR_ENV = "AUDIOANALIZER_MODELS_DIR"


def default_models_dir() -> Path:
    """``$AUDIOANALIZER_MODELS_DIR``, else ``~/.cache/audioanalizer/models``.

    Not inside the project: a checkout in a synced folder (OneDrive, Dropbox) would upload
    gigabytes of weights and may evict them to the cloud ("files on demand")."""
    env = os.environ.get(MODELS_DIR_ENV)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "audioanalizer" / "models"


class _Cfg(BaseModel):
    """Base for every config block: a misspelt YAML key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


SttBackendName = Literal["granite", "qwen3-asr", "whisper"]


class SttTier(_Cfg):
    """One model of the tiered STT router (``stt.backend: tiered``).

    Each piece of speech goes to the first tier that may take its language (see
    ``SttConfig.max_unsupported_mass``); a tier that cannot be loaded hands its pieces to
    the next tier that may take them."""

    backend: SttBackendName
    # None: the backend's default (granite / qwen3-asr: their HF repo id; whisper: stt.model)
    model: str | None = None
    # Canonical ISO 639 codes this tier transcribes. None: the backend's own list
    # (whisper: any language). Narrow it to keep a tier off languages it handles badly.
    languages: list[str] | None = None
    # Pass the language-ID language to the model. Off by default for the speech-LLM tiers:
    # a forced language on mixed speech (Korean with English terms) can transliterate or
    # translate the other language, and both detect the language themselves.
    force_language: bool | None = None  # None: True for whisper, else False


def _default_tiers() -> list[SttTier]:
    return [
        SttTier(backend="granite"),
        SttTier(backend="qwen3-asr"),
        SttTier(backend="whisper"),
    ]


class SttConfig(_Cfg):
    # tiered: IBM Granite Speech -> Qwen3-ASR -> Whisper, chosen per piece of speech by its
    # language (see `tiers`); whisper: one model for everything.
    backend: Literal["tiered", "whisper", "none"] = "tiered"
    tiers: list[SttTier] = Field(default_factory=_default_tiers, min_length=1)
    # A tier may take a piece of speech when at most this share of the piece's language-ID
    # posterior lies on languages the tier lacks. The error is asymmetric: Korean sent to a
    # model without Korean is lost, English sent to the next tier costs a little accuracy.
    max_unsupported_mass: float = Field(0.2, ge=0, le=1)
    # How the language-ID windows over a piece of speech are pooled into its posterior:
    # mean, or geometric (normalised geometric mean: a language only one window gives is
    # damped, so the classifier's scattered guesses on English do not add up).
    window_pooling: Literal["mean", "geometric"] = "mean"
    # Each piece's posterior times the file's mean language-ID posterior to this power
    # (0: off): languages the file speaks keep their weight, a stray guess on one piece
    # loses it. Measured with bench/route_sim.py.
    file_language_prior: float = Field(0.0, ge=0, le=2)
    # A chunk only the catch-all Whisper route takes gets a second opinion first: Whisper's
    # language detection on it, multiplied with the classifier's posterior, routes it again
    # (the classifier hears much far-field and accented English as Welsh, Latin, Swahili).
    whisper_route_check: bool = True
    # Unload a tier's model before the next tier loads (8 GB VRAM holds one at a time).
    unload_between_tiers: bool = True
    # Word timings for tiers that return plain text (granite, qwen3-asr): forced alignment.
    aligner: Literal["qwen3-forced-aligner", "none"] = "qwen3-forced-aligner"
    aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    # Names and terms to bias recognition towards (people, products, jargon); passed to every
    # tier that supports biasing (granite keyword list, qwen3-asr context, Whisper prompt).
    keywords: list[str] = Field(default_factory=list)
    granite_model: str = "ibm-granite/granite-speech-5.0-2b"
    # the transformers-native checkpoint (the plain repo is for the qwen-asr package)
    qwen_asr_model: str = "Qwen/Qwen3-ASR-1.7B-hf"
    # speech-LLM decoding cap per chunk (a 30 s chunk is a few hundred tokens)
    llm_max_new_tokens: int = Field(448, ge=16)
    # Whisper on transformers (HF repo id or local folder; openai/whisper-large-v3 is
    # Apache-2.0): its tier, language detection when language ID has no answer, last resort.
    # float16 on CUDA, float32 on CPU.
    model: str = "openai/whisper-large-v3"
    beam_size: int = Field(5, ge=1)
    # A language that language ID trusts is forced on Whisper only when Whisper's own
    # detection on the chunk gives it at least this probability; otherwise the chunk is
    # decoded in the language Whisper detects (STT_LANGUAGE_OVERRIDDEN). A wrongly forced
    # language makes Whisper translate: English that the classifier heard as Welsh comes
    # out in Welsh. 0 forces the language-ID language always.
    min_forced_language_prob: float = Field(0.1, ge=0, le=1)
    # A Whisper chunk whose language posterior (or Whisper's own detection on it) gives a
    # second language at least this share is decoded in that language too, and the decoding Whisper finds more probable (mean
    # token log-probability) is kept (STT_LANGUAGE_OVERRIDDEN when it is the second). Both
    # the classifier and Whisper's detection can hear Welsh-accented English as Welsh, and
    # Whisper decoding English in Welsh translates it. 0: off.
    rescore_language_mass: float = Field(0.1, ge=0, le=1)
    word_timestamps: bool = True
    # Whisper text in a language the aligner covers is retimed by it, keeping Whisper's
    # word probabilities: Whisper's own (DTW) word starts run ~0.1 s early. False keeps DTW.
    align_whisper: bool = True
    # Speech regions are merged into chunks up to this long and every chunk is transcribed
    # in one call (Whisper decodes 30 s windows).
    max_chunk_sec: float = Field(30.0, gt=0, le=30.0)
    # language code -> Whisper model (HF repo id or local folder, e.g. a fine-tune) preferred
    # for that language. Tried before the tiers for a piece in that language.
    per_language_models: dict[str, str] = Field(default_factory=dict)


class DiarizationConfig(_Cfg):
    backend: Literal["pyannote", "nemo", "simple"] = "pyannote"
    # pyannote.audio 4.x pipeline (gated on HF, CC-BY-4.0); 3.1 needs pyannote.audio 3.x
    model: str = "pyannote/speaker-diarization-community-1"
    min_speakers: int | None = Field(None, ge=1)
    max_speakers: int | None = Field(None, ge=1)
    # "simple" backend: MFCC + agglomerative clustering over VAD regions. Used as the
    # upper bound of its speaker-count search when max_speakers is not set.
    simple_max_speakers: int = Field(6, ge=1)

    @model_validator(mode="after")
    def _speaker_bounds(self) -> DiarizationConfig:
        if self.min_speakers and self.max_speakers and self.min_speakers > self.max_speakers:
            raise ValueError("diarization.min_speakers must be <= max_speakers")
        return self


class VadConfig(_Cfg):
    backend: Literal["silero", "energy"] = "silero"
    threshold: float = Field(0.5, gt=0, lt=1)
    min_speech_ms: int = Field(250, ge=0)
    min_silence_ms: int = Field(100, ge=0)
    speech_pad_ms: int = Field(30, ge=0)
    # Silero only: stretches the first pass calls silence, at least this long, are run
    # through the model again on their own (fresh recurrent state). After loud speech it
    # can miss a voice 40 dB quieter, such as a participant far from the microphone
    # (bench/RESULTS.md: FLEURS Japanese CER 14.4 -> 9.7). 0 turns the second pass off.
    rescan_gap_sec: float = Field(2.0, ge=0)


class LanguageIdConfig(_Cfg):
    # ecapa: the VoxLingua107 ECAPA-TDNN classifier run by audioanalizer.ecapa (no
    # SpeechBrain package); whisper: leave it to the STT's language detection.
    backend: Literal["ecapa", "whisper", "none"] = "ecapa"
    model: str = "speechbrain/lang-id-voxlingua107-ecapa"  # Apache-2.0 weights
    # Short windows let the STT router follow a switch within a few seconds (en -> ko -> en).
    window_sec: float = Field(3.0, gt=0)
    min_segment_sec: float = Field(1.0, ge=0)
    # Window labels below this posterior are not trusted: the span is left to the STT's
    # own language detection instead of forcing a guess on it.
    min_confidence: float = Field(0.8, ge=0, le=1)
    # A switch in the reported language segments must last this long (more than one window,
    # so one misheard window is flicker). The STT router does not use this smoothing: it
    # reads each piece's own window posteriors.
    min_dwell_sec: float = Field(4.0, ge=0)


class TextConfig(_Cfg):
    sentiment_backend: Literal["laya", "none"] = "laya"
    laya_model: str = "convaiinnovations/laya-multilingual"
    laya_max_len: int = Field(1024, ge=1)
    # Each utterance is asked with this many rotations of the answer-option order and the
    # probabilities are averaged per label (cancels the position bias of the options).
    laya_option_rotations: int = Field(3, ge=1, le=6)
    accent_backend: Literal["ecapa", "none"] = "ecapa"  # audioanalizer.ecapa, no SpeechBrain
    accent_model: str = "Jzuluaga/accent-id-commonaccent_ecapa"  # MIT weights
    accent_languages: list[str] = Field(default_factory=lambda: ["en"])
    # Accent ID classifies fixed windows of a speaker's speech and averages them
    # (bounded memory however long the speaker talks).
    accent_window_sec: float = Field(10.0, gt=0)
    accent_max_windows: int = Field(12, ge=1)
    keywords_top_k: int = Field(15, ge=0)


class ProsodyConfig(_Cfg):
    frame_sec: float = Field(0.01, gt=0)
    f0_min_hz: float = Field(60.0, gt=0)
    # speech f0 stays far below 2 kHz; the voice analysis needs f0_max < sr / 2 (8 kHz)
    f0_max_hz: float = Field(500.0, gt=0, le=2000.0)
    ema_window_sec: float = Field(60.0, gt=0)
    high_arousal_threshold: float = 1.5
    affect_timeline_sec: float = Field(5.0, gt=0)

    @model_validator(mode="after")
    def _f0_bounds(self) -> ProsodyConfig:
        if self.f0_max_hz <= self.f0_min_hz:
            raise ValueError("prosody.f0_max_hz must be > f0_min_hz")
        return self


class ThresholdsConfig(_Cfg):
    long_pause_sec: float = Field(2.0, gt=0)
    pause_min_sec: float = Field(0.25, gt=0)
    low_word_confidence: float = Field(0.5, ge=0, le=1)
    backchannel_max_sec: float = Field(1.5, gt=0)
    backchannel_max_words: int = Field(3, ge=1)
    # A short utterance "bridges" another speaker's turn when that speaker resumes
    # within this long after it (listener feedback, not a bid for the floor).
    backchannel_resume_within_sec: float = Field(1.0, ge=0)
    # A reply starting within this long after another speaker's question is an answer,
    # never a backchannel ("Yes." / "네." after a question).
    answer_window_sec: float = Field(2.0, ge=0)
    interruption_overlap_min_sec: float = Field(0.5, ge=0)
    interruption_yield_within_sec: float = Field(2.0, ge=0)
    turn_gap_merge_sec: float = Field(1.0, ge=0)
    # A silence this long ends a turn (and a run of the delivery metrics) even when nobody
    # else speaks in it: a lapse, not a pause.
    turn_lapse_sec: float = Field(10.0, gt=0)
    timeline_resolution_sec: float = Field(1.0, gt=0)


class MainSpeakerWeights(_Cfg):
    speech_share: float = 0.30
    turn_share: float = 0.10
    longest_monologue: float = 0.20
    answer_ratio: float = 0.15
    question_ratio: float = -0.10
    transition_centrality: float = 0.15
    backchannel_ratio: float = -0.10
    spoke_first: float = 0.05
    spoke_last: float = 0.05


class Config(_Cfg):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    offline: bool = True  # sets HF_HUB_OFFLINE=1 so nothing is fetched at runtime
    models_dir: Path = Field(default_factory=default_models_dir)  # cache root for all weights
    data_dir: Path = DATA_DIR
    hf_token_env: str = "HF_TOKEN"

    stt: SttConfig = Field(default_factory=SttConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    language_id: LanguageIdConfig = Field(default_factory=LanguageIdConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    prosody: ProsodyConfig = Field(default_factory=ProsodyConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    main_speaker_weights: MainSpeakerWeights = Field(default_factory=MainSpeakerWeights)

    include_timeline: bool = True
    include_words: bool = True
    # Video inputs are converted to a temporary mp3 that is deleted after decoding.
    # Set a path to keep that mp3 (ignored for audio inputs, which are not converted).
    keep_mp3: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        if path is None:
            return cls()
        import yaml

        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})

    @classmethod
    def model_free(cls) -> Config:
        """Everything that runs without any downloaded weights (acoustic tier)."""
        cfg = cls()
        cfg.vad.backend = "energy"
        cfg.diarization.backend = "simple"
        cfg.language_id.backend = "none"
        cfg.stt.backend = "none"
        cfg.text.sentiment_backend = "none"
        cfg.text.accent_backend = "none"
        return cfg

    def apply_env(self) -> None:
        """Point every model cache at our models dir and enforce offline mode.

        The cache dirs are assigned, not defaulted: a pre-set HF_HUB_CACHE would send
        runtime lookups somewhere scripts/download_models.py never wrote to. HF_HOME is
        only defaulted, and when we default it the token path keeps pointing at the
        huggingface_hub default home, where `hf auth login` saved the user's token.
        """
        if "HF_HOME" not in os.environ:
            default_home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
            os.environ.setdefault("HF_TOKEN_PATH", str(default_home / "huggingface" / "token"))
            os.environ["HF_HOME"] = str(self.models_dir)
        # our own lookups without a Config at hand (the Thai word list) follow it too
        os.environ[MODELS_DIR_ENV] = str(self.models_dir)
        os.environ["HF_HUB_CACHE"] = str(self.models_dir / "hub")
        # pyannote.audio 3.x loads sub-models from here (default ~/.cache/torch/pyannote)
        os.environ["PYANNOTE_CACHE"] = str(self.models_dir / "hub")
        # pyannote.audio 4.x sends usage telemetry by default; nothing leaves this machine.
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("USE_TF", "0")
