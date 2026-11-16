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
    # Per language, the model measured best (bench/RESULTS.md, FLEURS, VoxPopuli and the
    # language mixes, 150 utterances per language, moved only where the paired 95 % interval
    # excludes no difference and no set says the opposite): Whisper for Spanish, German and
    # Italian, Qwen3-ASR for Portuguese. Italian went to Whisper once sparse chunks were
    # decoded again (stt.sparse_redecode_ratio): before, Whisper skipped whole sentences of
    # parliament speech (VoxPopuli) and was clearly worse there. German followed once short
    # pieces the classifier misplaces took their span's language (stt.span_language_share)
    # and sentences skipped beside well-decoded speech were decoded again
    # (stt.sparse_hole_ratio): Whisper clearly better on FLEURS, level on VoxPopuli.
    # Japanese followed on 650 FLEURS utterances (2026-11-12): sentences read twice in a row,
    # which the speech LLMs write once, and Whisper clearly ahead of Granite even with their
    # chunks decoded again (stt.sparse_redecode_llm), read once too; the Japanese mixes
    # level or better. On Portuguese Whisper is level with Qwen3-ASR on FLEURS and dropped
    # whole utterances in a session mixed with English. The narrowed tiers come first and
    # take a piece only when 80 % of its posterior is on their languages, so mixed Spanish,
    # Portuguese or Japanese with English still reaches Granite, and mixed Italian and
    # English Qwen3-ASR.
    return [
        SttTier(backend="whisper", languages=["es", "de", "it", "ja"]),
        SttTier(backend="qwen3-asr", languages=["pt"]),
        SttTier(backend="granite"),  # English, French, and the mixes with English
        SttTier(backend="qwen3-asr"),  # Korean, Chinese and its other languages
        SttTier(backend="whisper"),
    ]


class TargetSpeakerConfig(_Cfg):
    # Speaker-attributed transcription of multi-speaker speech (stage speaker_stt, after stt):
    # DiCoW (BUT-FIT/DiCoW_v3_3, CC-BY-4.0 weights: Whisper large-v3-turbo conditioned on the
    # diarization) writes each diarized speaker's words, overlapped speech included, in place
    # of the first-pass transcript, which lends them its casing and punctuation. With the gate
    # below, on four AMI test meetings speaker-attributed WER (cpWER) 30.9 -> 20.9 % and WER
    # 24.9 -> 24.6 %; on four ICSI meetings (held out) cpWER 24.9 -> 20.1 %, WER 19.9 -> 19.2 %;
    # speeches (VoxPopuli) gated out, unchanged (bench/RESULTS.md, "Speaker-attributed STT").
    # On by default since 2026-11-16. none: the first-pass transcript, each word given the
    # speaker diarized under it (stage align).
    backend: Literal["dicow", "none"] = "dicow"
    model: str = "BUT-FIT/DiCoW_v3_3"  # HF repo id or local folder
    # It runs when the first pass wrote at least `min_language_share` of its words in these
    # languages and diarization found at least `min_speakers` speakers. DiCoW was trained
    # on English only (AMI, NOTSOFAR-1, LibriMix).
    languages: list[str] = Field(default_factory=lambda: ["en"])
    min_language_share: float = Field(0.95, ge=0, le=1)
    min_speakers: int = Field(2, ge=1)
    # ... and the diarized speaker changes per minute of speech (a turn: one speaker's
    # segments less than 0.5 s apart) reach this: conversation, not speeches. The four AMI
    # meetings change speaker 14-24 times a minute (median turn 0.6-0.9 s), where DiCoW was
    # better on every meeting; synthetic sessions of VoxPopuli speeches 3-7 times (median
    # turn 3-16 s), where its words were worse than the first pass's (WER 6.1 -> 10.2 % on
    # the clean ones). Set before ICSI was run and kept: ICSI's Bro021 (7.9) and Bns001 (4.7)
    # fall under it, though DiCoW's cpWER was better there too (its WER on Bns001 0.1 worse).
    # 0: whenever the other conditions hold.
    min_changes_per_min: float = Field(10.0, ge=0)
    # Per speaker, its diarized speech is decoded in windows of at most `max_window_sec`
    # (Whisper's 30 s): segments less than `merge_gap_sec` apart share a window, `pad_sec`
    # of audio is kept on each side, a longer stretch is cut at its quietest frame.
    max_window_sec: float = Field(30.0, gt=1, le=30.0)
    merge_gap_sec: float = Field(2.0, ge=0)
    pad_sec: float = Field(0.3, ge=0, le=2.0)
    beam_size: int = Field(1, ge=1)  # greedy, as in the trial
    # A DiCoW word takes the cased, punctuated text of the first-pass word with the same
    # letters closest in time, within this many seconds; 0: DiCoW's lower-case text.
    format_max_shift_sec: float = Field(1.0, ge=0)


class SttConfig(_Cfg):
    # tiered: Whisper / Qwen3-ASR / IBM Granite Speech, chosen per piece of speech by its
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
    # A chunk in a language span, with no more speech than language_id.min_dwell_sec (too
    # short for a span of its own), whose language-ID posterior gives the languages of the
    # file's spans less than half (a language the file shows nowhere else) is checked by
    # Whisper's detection too (with whisper_route_check), whatever route it was planned
    # for; it takes the span language when Whisper gives that language at least this share
    # of what it gives its own top language, and more than the classifier's language,
    # failing that the file's span language Whisper hears most, on the same terms (a
    # longer chunk left to the catch-all Whisper is forced to that language rather than
    # its span's; 0: off). German cut into 1-2 s pieces the classifier is sure are Luxembourgish, Yiddish
    # or Czech, which Whisper hears as German, is then decoded as German, with the speech
    # around it.
    span_language_share: float = Field(0.8, ge=0, le=1)
    # Such a chunk that takes a language a speech LLM transcribes joins that LLM's chunks
    # around it (False), or is decoded by Whisper alone, forced to it (True: Granite left
    # out the start of German chunks a piece merged into, when German went to Granite; on
    # French, cut out of Granite's sentences, 1-3 s pieces lost words: FLEURS French 9.23
    # with it, 8.63 without).
    span_piece_alone: bool = False
    # Such a chunk that takes no language there, and on which the two detectors' top
    # languages differ (the classifier Tatar, Whisper Russian, on 1.3 s of "Denken Sie
    # daran"), is decoded by Whisper alone, forced to its span language; when Whisper's
    # detection vetoes that language (min_forced_language_prob) it is decoded in both and
    # the more probable decoding is kept (as rescore_language_mass does). A short switch
    # both detectors hear stays as it was. False: off.
    span_doubt_rescore: bool = True
    # A segment's language label is checked against its words: when, among English,
    # Spanish, French, German, Portuguese and Italian, another language's own function
    # words (data/lexicons/stopwords.json, those no other of the six lists) clearly
    # dominate it, the label moves to that language; the text stays as it is. Whisper forced
    # to a German span writes the English it hears in English, labelled German. False: off.
    text_language_check: bool = True
    # A language with under 10 % of the transcribed speech (no code switch, as in
    # language.code_switching_detected) in a file one language holds 80 % of is decoded
    # again in that language, run of segments by run, when Whisper's detection on it still
    # gives that language min_forced_language_prob (STT_MINORITY_REDECODED). Forced to the
    # classifier's Dutch or Welsh, Whisper translates accented English ("First I will
    # introduce myself" -> "bestel introduceer mezelf"); all 36 such segments of three AMI
    # meetings were English. A short switch Whisper hears clearly stays. False: off.
    redecode_minority: bool = True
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
    # Whisper can skip whole sentences inside its 30 s window (parliament speech: a 22-word
    # sentence came out as "Grazie a tutti."). A Whisper chunk with fewer words (characters
    # in languages written without spaces) per second of speech than this share of the
    # median of its route's chunks in that language is decoded again in parts of at most
    # `sparse_part_sec` (and half the chunk), and the parts are kept when they hold clearly
    # more (STT_SPARSE_REDECODED). A chunk spanning less than 10 s is not cut: in parts of
    # 3 s or less Whisper writes its filler phrases ("Vielen Dank."). 0: off.
    sparse_redecode_ratio: float = Field(0.75, ge=0, lt=1)
    sparse_part_sec: float = Field(12.0, gt=0, le=30.0)
    # A sentence skipped beside well-decoded speech leaves the chunk's rate near the median
    # (three short utterances after a long one: only the last was written). So a chunk is
    # decoded again in parts too when one of its stretches of speech of 1 s or more holds
    # fewer words (by Whisper's word times) per second than this share of that median;
    # the parts are then cut before and after such a stretch. 0: off.
    sparse_hole_ratio: float = Field(0.25, ge=0, lt=1)
    # The speech LLMs (Granite, Qwen3-ASR) can write a sentence said twice in a row once:
    # their chunks are held to the same rate (`sparse_redecode_ratio`) and decoded again in
    # parts by the same model (no hole check: their text has no word times until aligned).
    # A route with fewer than five chunks of its own in a language (the catch-all) is held
    # against the rates of the chunks the routes before it decoded in that language.
    # False: Whisper chunks only, each route against its own.
    sparse_redecode_llm: bool = True
    # Whisper writes subtitle credits it learned from videos over a pause or speech it does
    # not make out ("ご視聴ありがとうございました", "Thanks for watching!", "Amara.org"),
    # inside real text too: they are removed from its output (STT_FILLER_REMOVED; the list
    # is stt_models.WHISPER_FILLERS). False keeps them.
    whisper_drop_fillers: bool = True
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
    # Whisper fine-tuned on Common Voice writes numbers as words ("centocinquanta" for
    # "150": Common Voice's sentences hold no digits). Spelled numbers are turned into
    # digits (audioanalizer.text.numbers, text2num: en fr es pt de nl it da) on the routes of
    # `per_language_models` ("per_language_models"), on every Whisper route ("all") or on
    # none ("off"). Without text2num nothing is converted (STT_NUMBERS_NOT_CONVERTED).
    spelled_numbers: Literal["per_language_models", "all", "off"] = "per_language_models"
    # A chunk a `per_language_models` model writes with letters outside its language's
    # script (the French fine-tune once wrote "deux милли-cinq") goes to the chunk's next
    # route (BACKEND_FALLBACK). False keeps it.
    per_language_script_check: bool = True
    target_speaker: TargetSpeakerConfig = Field(default_factory=TargetSpeakerConfig)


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
    # language -> accent model (HF id or a local folder) for that language, ahead of
    # accent_model / accent_languages; e.g. {"fr": "D:/aa-models/finetuned/accent-fr-n1"}
    # (scripts/finetune/ecapa_finetune.py --locale, docs/ACCENT_AFFECT_PLAN.md part A)
    accent_models: dict[str, str] = Field(default_factory=dict)
    # Below this top probability the accent label is "und" (abstained). None: the model's
    # own calibration.json (abstain_below; 0 for a model without one).
    accent_min_confidence: float | None = Field(None, ge=0, le=1)
    # Accent ID classifies fixed windows of a speaker's speech and averages them
    # (bounded memory however long the speaker talks).
    accent_window_sec: float = Field(10.0, gt=0)
    accent_max_windows: int = Field(12, ge=1)
    # speakers[].affect.group_relative: delivery against the accent group's norm
    # (data/norms/prosody_by_accent.json), for an accent label at least this probable
    accent_norms: bool = True
    group_relative_min_confidence: float = Field(0.5, ge=0, le=1)
    # language -> accent label of a listener group, e.g. {"en": "us"}: the same z-scores
    # against that group's norm as well (empty: none)
    listener_groups: dict[str, str] = Field(default_factory=dict)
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


def _default_event_types() -> dict[str, list[str]]:
    # AudioSet class names (the AST model's id2label) per reported event type
    return {
        "laughter": ["Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"],
        "applause": ["Applause", "Clapping"],
        "cheering": ["Cheering"],
        "music": ["Music"],
        "cough": ["Cough", "Throat clearing", "Sneeze"],
        "crying": ["Crying, sobbing"],
        "phone": ["Telephone bell ringing", "Ringtone"],
    }


class AudioEventsConfig(_Cfg):
    # Sounds other than speech (stage audio_events): laughter, applause, cheering, music,
    # coughs, crying, phone rings, with their times. ast: the Audio Spectrogram Transformer
    # fine-tuned on AudioSet (527 classes, BSD-3-Clause weights), run on windows of
    # `window_sec` every `hop_sec`; a moment is an event when every window around it scores
    # the type's threshold (a window says whether a sound is in it, not where).
    backend: Literal["ast", "none"] = "ast"
    model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    window_sec: float = Field(10.24, gt=0, le=10.24)  # the model's input is 10.24 s
    # one window costs about 1.3 s on a desktop CPU (the second PC): an hour of audio at a 2 s
    # hop is some 40 min there; a GPU takes a small share of that
    hop_sec: float = Field(2.0, gt=0)
    batch_size: int = Field(8, ge=1)
    types: dict[str, list[str]] = Field(default_factory=_default_event_types)
    # event type -> threshold on its score (the highest sigmoid of its classes); a type
    # missing here uses `threshold`
    thresholds: dict[str, float] = Field(default_factory=dict)
    threshold: float = Field(0.3, gt=0, lt=1)
    # positive moments less than this far apart are one event
    merge_gap_sec: float = Field(2.0, ge=0)
    # speakers[].interaction.events_in_turns: an event in a speaker's turn or starting
    # within this long after it ends
    response_window_sec: float = Field(2.0, ge=0)
    # Laughter also from a conversational-laughter detector (audioanalizer.laughter:
    # jrgillick/laughter-detection, MIT, trained on Switchboard), its events joined with
    # AST's laughter: AST misses a person's short chuckle among others' speech. On AMI's
    # four test meetings (274 laughs) at threshold 0.3: precision 0.64, recall 0.52 (AST
    # at its best 0.93 / 0.20). Off by default: on parliament speeches (VoxPopuli) it
    # reports 232 laughs an hour where there are none (AST: 0), on podcasts (GigaSpeech)
    # 208 and on earnings calls 216, and on ICSI's meetings (held out) its F1 is 0.21.
    # none: AST alone.
    laughter_backend: Literal["jrgillick", "none"] = "none"
    laughter_threshold: float = Field(0.3, gt=0, lt=1)
    laughter_min_sec: float = Field(0.2, ge=0)
    # its 1 s windows every `laughter_stride` frames of 23 ms: 8 (186 ms) scores as 1 does
    # on AMI at an eighth of the cost
    laughter_stride: int = Field(8, ge=1, le=44)
    # its dB reference: None, the file's loudest mel bin (the original: speech in normalised
    # audio then sits close to it and reads as laughter); a number, that many dB over the
    # 99th percentile of the mel power (audioanalizer.laughter.features). Tried against
    # those false laughs, it does not remove them: at 35-60 dB VoxPopuli still gets 238-289
    # an hour and AMI's F1 drops to 0.51-0.55 (laugh-cal-0116a, 2026-11-16)
    laughter_speech_ref_db: float | None = None

    @model_validator(mode="after")
    def _hop_in_window(self) -> AudioEventsConfig:
        if self.hop_sec > self.window_sec:
            raise ValueError("audio_events.hop_sec must be <= window_sec")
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
    audio_events: AudioEventsConfig = Field(default_factory=AudioEventsConfig)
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
        cfg.audio_events.backend = "none"
        cfg.audio_events.laughter_backend = "none"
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
