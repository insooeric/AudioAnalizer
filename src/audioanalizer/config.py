"""Runtime configuration. Everything tunable lives here, not in stage code.

Backends: every model-backed stage has a model-free fallback so the pipeline runs
end-to-end before any weights are downloaded (and in tests).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR_ENV = "AUDIOANALIZER_MODELS_DIR"


def _hub_follows_env(offline: bool) -> None:
    """huggingface_hub reads its cache folder and offline switch from the environment once,
    when it is imported. In a program that imported it before ``Config.apply_env``, a loader
    that takes no cache_dir (the sentiment model's) looked in the default cache and, online,
    fetched what was not there. Its constants are set to what the environment now says."""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:
        return  # imported later, it reads the environment as set
    constants.HF_HUB_CACHE = os.environ["HF_HUB_CACHE"]
    if hasattr(constants, "HUGGINGFACE_HUB_CACHE"):  # the older name, still read in places
        constants.HUGGINGFACE_HUB_CACHE = os.environ["HF_HUB_CACHE"]
    if offline:
        constants.HF_HUB_OFFLINE = True


def default_models_dir() -> Path:
    """``$AUDIOANALIZER_MODELS_DIR``, else ``~/.cache/audioanalizer/models``.

    Not inside the project: a checkout in a synced folder (OneDrive, Dropbox) would upload
    gigabytes of weights and may evict them to the cloud ("files on demand")."""
    env = os.environ.get(MODELS_DIR_ENV)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "audioanalizer" / "models"


class _Cfg(BaseModel):
    """Base for every config block: a misspelt YAML key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


SttBackendName = Literal["granite", "qwen3-asr", "whisper", "parakeet"]


class SttTier(_Cfg):
    """One model of the tiered STT router (``stt.backend: tiered``).

    Each piece of speech goes to the first tier that may take its language (see
    ``SttConfig.max_unsupported_mass``); a tier that cannot be loaded hands its pieces to
    the next tier that may take them."""

    backend: SttBackendName
    # None: the backend's default (granite / qwen3-asr / parakeet: their HF repo id, below;
    # whisper: stt.model)
    model: str | None = None
    # Canonical ISO 639 codes this tier transcribes. None: the backend's own list
    # (whisper: any language). Narrow it to keep a tier off languages it handles badly.
    languages: list[str] | None = None
    # Pass the language-ID language to the model. Off by default for the speech-LLM tiers:
    # a forced language on mixed speech (Korean with English terms) can transliterate or
    # translate the other language, and both detect the language themselves. Parakeet cannot
    # be told one.
    force_language: bool | None = None  # None: True for whisper, else False
    # The tier is used only in files language ID gives its languages this share of: a model of one
    # language's own, in a file that speaks it and not for a second elsewhere a classifier misheard.
    file_share: float = Field(0.0, ge=0.0, le=1.0)
    # The beams of a Whisper in this tier (1: greedy). None: stt.beam_size.
    beam_size: int | None = Field(None, ge=1)


class SttReader(_Cfg):
    """A model that reads a Parakeet's clips too (``stt.second_readers``)."""

    backend: Literal["turboctc", "canary"]
    model: str  # HF repo id or local folder
    languages: list[str] = Field(min_length=1)  # canonical ISO 639 codes of the speech it reads


def _default_readers() -> list[SttReader]:
    # IBM's Granite Speech TurboCTC reads an hour of audio in ten seconds (pk-ctx3, 2026-11-24:
    # English 5.72 -> 4.99 %, German, Spanish, French and Italian 8.64 -> 8.30 %; it also hears
    # more of the hesitations). Portuguese, which it reads too, gets no better by it.
    # NVIDIA's Canary is told the language (cn-read, 2026-11-24, 100 FLEURS utterances a language,
    # each alone; Parakeet, Canary, both as one): bg 10.77 10.04 9.11 %, cs 11.15 9.20 7.86, da 19.19
    # 14.02 13.60, et 18.03 16.10 15.34, fi 10.85 7.90 7.96, hr 12.82 9.30 8.68, hu 16.09 15.13
    # 13.89, lt 18.97 14.59 12.88, lv 20.24 11.89 11.56, mt 16.53 19.79 15.24, nl 7.17 7.12 6.49, ro
    # 11.24 7.85 7.37 (Whisper 9.99), sk 11.16 10.18 9.10, sl 22.25 14.16 13.59, sv 16.38 12.68 12.27
    # (Whisper 11.97, at many times the time). Not for Polish (7.81 8.64 7.55), German (5.56 5.33
    # 4.96; 5.14 with TurboCTC) or Portuguese (5.63 5.73 5.35), too little for a third model's load,
    # nor English, Spanish, French, Italian, Russian and Ukrainian, which get worse or no better.
    return [
        SttReader(backend="turboctc", model="ibm-granite/granite-speech-5.0-470m-turboctc",
                  languages=["de", "en", "es", "fr", "it"]),
        SttReader(backend="canary", model="nvidia/canary-1b-v2",
                  languages=["bg", "bs", "cs", "da", "et", "fi", "hr", "hu", "lt", "lv", "mt", "nl",
                             "ro", "sk", "sl", "sv"]),
    ]


# parakeet.LANGUAGES (not imported here: it needs numpy) without Greek
_PARAKEET_LANGUAGES = frozenset({
    "bg", "bs", "cs", "da", "de", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl",
    "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
})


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
    # Greek followed on 400 FLEURS el_gr utterances through the whole STT path (2026-11-21,
    # bench/RESULTS.md): it had reached Qwen3-ASR as one of its other languages, never
    # measured; Whisper 35.46 -> 15.53 % per utterance (-19.93, CI -21.83 to -18.08), each
    # edit charged where it falls in the session's reference 28.16 -> 14.99 % (-13.17, CI
    # -14.74 to -11.75), and 1.3x faster. Dutch, Swedish, Romanian, Turkish and Macedonian
    # followed the same way (400 FLEURS utterances each, 2026-11-21), assignment-blind against
    # Qwen3-ASR: nl -2.69 points (CI -3.83 to -1.70), sv -11.24 (-12.72 to -9.81), ro -10.99
    # (-12.48 to -9.59), tr -2.78 (-3.81 to -1.63), mk -3.85 (-5.03 to -2.72); Indonesian
    # stays (-0.13, CI -0.87 to +0.62). finetuned.yaml sends them to their fine-tunes.
    # Dutch went back to Qwen3-ASR after the whole A/B suite (arm new55, 2026-11-21): language
    # ID hears Dutch-accented English as Dutch (AMI TS3003a, 16-710 s at 0.94); forced to
    # Dutch, Whisper sent 25 chunks back to English, decoded 8 both ways and kept Dutch, left a
    # Dutch sentence in an English meeting, made its STT 168 -> 197 s, and wrote "Hezbollah
    # en Hamas" in VoxPopuli English. Romanian stays on Qwen3-ASR too: with sv ro tr mk (arm
    # new56) FLEURS Italian was +0.21 (CI -0.08 to +0.50), the same 13 changed utterances as
    # new55 (Italian pieces with part of their posterior on Romanian went to Whisper instead of
    # Qwen3-ASR and lost words at session joins), and VoxPopuli English +0.04 ("legislations");
    # with sv tr mk alone (arm new57, 2026-11-22) every utterance set and meeting is level but
    # AMI EN2002a, 29.08 -> 29.06 (a chunk heard as Swedish loses an inserted "Yes.").
    # Romanian then got a Whisper tier of its own (arm new70, 2026-11-23): a tier takes a
    # piece when 80 % of its posterior is on that tier's languages, so an Italian piece with
    # part of its posterior on Romanian (it 0.7, ro 0.15) clears neither Whisper tier and
    # stays on Qwen3-ASR as before; only speech heard as Romanian (ro 0.8 or more) moves.
    # Both tiers use the one loaded Whisper.
    # Parakeet (moondream/parakeet-ultra) came before them for its languages but Greek, whose
    # final sigma its vocabulary does not have (arm new90, 2026-11-24; its trial, English
    # included): utterance by utterance, without sessions, against the whole pipeline on 100 each,
    # FLEURS de 6.20 -> 5.56, es 5.09 -> 4.34, fr 8.31 -> 5.95, it 5.75 -> 4.68, pt 5.73 -> 5.63 %,
    # VoxPopuli de 11.63 -> 9.65, es 7.81 -> 6.07, fr 12.72 -> 12.28, it 19.43 -> 17.13 %, about
    # 400 times faster than real time, every word timed; nl 10.20 -> 7.17, da 29.02 -> 18.96, fi
    # 26.10 -> 10.97, uk 10.50 -> 7.68, et 21.41 -> 18.14, lv 21.40 -> 20.02 %. Swedish and
    # Romanian, better read by Whisper than by it alone (sv 11.97, 16.28 %; ro 9.99, 11.20), came
    # to it with Canary as its second reader (`_default_readers`; arm new96). With stt.keywords,
    # and for what Parakeet may not take, the tiers after it are as before.
    # Georgian and Uzbek have a model of their own each, NVIDIA's FastConformer hybrids (module
    # fastconformer; fc-read-b, 2026-11-24, FLEURS 400 each, utterance by utterance): ka 17.15 %,
    # 780 times faster than real time (through the pipeline: Whisper 72.75, its fine-tune 26.94),
    # uz 15.55 %. So has Japanese, third-intelligence's Haas (ha-probe, the same day, FLEURS 100,
    # each alone: 5.45 %, 570 times faster than real time; the pipeline's Whisper 6.27).
    # Reson8's Rumble-2-Flash, a Qwen3-ASR of 0.8 B, reads what Whisper read badly or a token at a
    # time, many clips together, and times its words (module ctc; qw-read, 2026-11-24, FLEURS 100
    # each, alone; the pipeline before): el 12.37 (Whisper 14.36), mk 12.82 (20.11), tr 9.04 (9.92),
    # ms 9.41 (Qwen3-ASR 10.42), gl 12.02 (Whisper 15.54), ta 36.79 (52.77), bn 25.42 %. It is told
    # the first four; the others it knows without being told. Galician has a tier of its own: what
    # language ID hears as Galician, Whisper's detection is asked about (VoxPopuli Spanish).
    # A Danish, a Swedish and a Norwegian file have a Parakeet of their own (pkf-read, 2026-11-25,
    # each utterance alone): KlangAI's pianissimo-da, FLEURS 400 9.65 % (Parakeet 18.62; with Canary
    # 13.12), Common Voice 400 6.35 (15.15); pianissimo-sv 7.86 and 3.97 (14.43 and 14.23; KBLab's
    # Whisper, the tier before, through the pipeline 7.75 and 5.11 at four times the time);
    # norwegian-parakeet, which writes Bokmål, FLEURS 357 9.38 (Parakeet, which does not know the
    # language, 65.71). No second reader makes them better. The language in another file stays
    # Parakeet's and Whisper's.
    # Armenian, Belarusian and Kazakh too (fc-conv2, 2026-11-25, FLEURS 100, their numbers as digits; the
    # pipeline by Whisper before): hy 12.61 % (41.49), be 14.07 (54.83), kk 10.63 (38.81), and Arabic, ar
    # 9.20 (Qwen3-ASR 11.70, at twenty times the time).
    # Thai: NECTEC's Pathumma, a transducer (nemo-a, 2026-11-25, FLEURS 400, each alone, its numbers as
    # digits): 6.84 % in 9 s (Qwen3-ASR with Rumble, through the pipeline: 8.17 in 159).
    # Thirteen languages of India go to AI4Bharat's IndicConformer 600M, each as a model of its own
    # (module fastconformer; ic-read, 2026-11-25, FLEURS 100 each, alone, 5.4-7.7 s for a hundred):
    # te 27.93 % (through the pipeline 78.18 in 555 s, by Whisper), as 20.51, gu 17.53, kn 23.26,
    # ml 29.38, mr 18.41, ne 26.49, or 23.29, pa 17.43, ur 15.42; with its numbers as digits hi 11.32
    # (Qwen3-ASR with Rumble 13.00), bn 16.2 and ta 23.6 (Rumble 25.42 and 36.79, its second best).
    # Told the language, Rumble reads better what Whisper read before (qw-told2 and qw-read3,
    # 2026-11-25, FLEURS 100 each, alone; through the pipeline before): af 22.60 (38.08), is 22.72 (36.01),
    # sr 12.39 (16.17, both in Cyrillic), mt 14.15 (Parakeet with Canary 18.18), and Qwen3-ASR and Rumble
    # together worse: fa 17.00 (21.93), fil 14.34 (22.48); Maltese in a Maltese file. Where the model before is level or better, it
    # stays: ca 8.11 (7.24), lt 16.64 (14.19), lv 12.39 (12.56), hr 10.27 (9.14). Bosnian is read as the
    # Croatian Parakeet and Canary know: bs 12.84 and 10.71 alone (Rumble 11.10, Whisper 14.63).
    # What no other of these models knows goes to Meta's omniASR CTC 1B v2 in a file of it (module
    # omniasr; om-mask, 2026-11-25, FLEURS 100 each, alone, kept to the language's letters, 9-13 s a
    # hundred): am 29.0 %, ha 23.2, jv 22.1, km 15.4 (characters), lb 39.0, ln 18.3, lo 25.0
    # (characters), mi 30.1, mn 45.9, my 11.4 (characters), ps 39.7, sd 27.6, sn 22.3, so 38.4, tg 14.6,
    # yo 55.5; in a file of another language such a piece stays Whisper's.
    # A Turkish file goes to Bitig, a Whisper large-v3 trained further on Turkish (held400,
    # 2026-11-25, FLEURS 400 through the pipeline): 8.37 % in 567 s, Rumble 10.80 in 75,
    # Whisper large-v3 9.92; greedy 8.66 in 483 s (+0.29, -0.02 to +0.61; 9 better, 24 worse), so with
    # stt.beam_size's beams. Turkish in another file stays Rumble's. A Hebrew file goes to ivrit.ai's
    # Whisper large-v3 trained further on Hebrew (nb-read-ivr, 2026-11-25, FLEURS he 100, alone,
    # greedy): 16.71 %, Whisper large-v3 through the pipeline 31.16 (-14.46, -18.74 to -10.49; 71
    # better, 4 worse), BuzzASR/hebrew 26.84; through the pipeline 25.23 (held-zg-100), 21.37 with it as
    # the language's own model (stt._own_model, new99zh: -3.86, -6.95 to -1.46; Turkish 400 8.37 ->
    # 8.15, -0.78 to +0.35). BuzzASR's Welsh, Mongolian, Luxembourgish and Maori
    # come with tokenizers of their own (no language tokens Whisper's wrapper knows): not taken.
    return [
        SttTier(backend="parakeet", model="KlangAI/pianissimo-sv", languages=["sv"], file_share=0.5),
        SttTier(backend="parakeet", model="KlangAI/pianissimo-da", languages=["da"], file_share=0.5),
        SttTier(backend="parakeet", model="ahdrage/norwegian-parakeet", languages=["nn", "no"],
                file_share=0.5),
        SttTier(backend="whisper", model="turkish-sa-asr/bitig-large-v1.0", languages=["tr"], file_share=0.5),
        SttTier(backend="whisper", model="ivrit-ai/whisper-large-v3", languages=["he"], file_share=0.5),
        SttTier(backend="qwen3-asr", model="Reson8/Rumble-2-Flash", languages=["mt"], file_share=0.5,
                force_language=True),
        *(SttTier(backend="parakeet", model=f"hf-audio/omniasr-ctc-1b-v2#{lang}", languages=[lang],
                  file_share=0.5)
          for lang in ("am", "ha", "jv", "km", "lb", "ln", "lo", "mi", "mn", "my", "ps", "sd", "sn", "so",
                       "tg", "yo")),
        SttTier(backend="parakeet", languages=sorted(_PARAKEET_LANGUAGES)),
        SttTier(backend="parakeet", model="nvidia/stt_ka_fastconformer_hybrid_large_pc", languages=["ka"]),
        SttTier(backend="parakeet", model="nvidia/stt_uz_fastconformer_hybrid_large_pc", languages=["uz"]),
        SttTier(backend="parakeet", model="nvidia/stt_hy_fastconformer_hybrid_large_pc", languages=["hy"]),
        SttTier(backend="parakeet", model="nvidia/stt_be_fastconformer_hybrid_large_pc", languages=["be"]),
        SttTier(backend="parakeet", model="nvidia/stt_kk_ru_fastconformer_hybrid_large", languages=["kk"]),
        SttTier(backend="parakeet", model="nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0",
                languages=["ar"]),
        *(SttTier(backend="parakeet", model=f"ai4bharat/indic-conformer-600m-multilingual#{lang}",
                  languages=[lang])
          for lang in ("as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "ta", "te", "ur")),
        SttTier(backend="parakeet", model="third-intelligence/Haas-ja-v1.0", languages=["ja"]),
        SttTier(backend="parakeet", model="nectec/Pathumma-parakeet-rnnt-th-0.6b", languages=["th"]),
        SttTier(backend="qwen3-asr", model="Reson8/Rumble-2-Flash",
                languages=["el", "fa", "mk", "ms", "tl", "tr"], force_language=True),
        *(SttTier(backend="qwen3-asr", model="Reson8/Rumble-2-Flash", languages=[lang],
                  force_language=True) for lang in ("af", "is", "sr")),
        SttTier(backend="qwen3-asr", model="Reson8/Rumble-2-Flash", languages=["gl"]),
        SttTier(backend="qwen3-asr", model="Reson8/Rumble-2-Flash", languages=["bn", "ta"]),
        SttTier(backend="whisper", languages=["ro", "sv"]),
        SttTier(
            backend="whisper",
            languages=["es", "de", "it", "ja", "el", "tr", "mk"],
        ),
        SttTier(backend="qwen3-asr", languages=["pt"]),
        SttTier(backend="granite"),  # English, French, and the mixes with English
        SttTier(backend="qwen3-asr"),  # Korean, Chinese and its other languages
        SttTier(backend="whisper"),
    ]


class TargetSpeakerConfig(_Cfg):
    # Speaker-attributed transcription of multi-speaker speech (stage speaker_stt, after stt): a
    # model told by the diarization who speaks when writes each speaker's words, overlapped
    # speech included, in place of the first-pass transcript, which lends them its casing and
    # punctuation.
    # pandemonium: BUT-FIT/Pandemonium (CC-BY-4.0 weights: Parakeet's encoder with a CTC head, the
    # whole recording at once). dicow: BUT-FIT/DiCoW_v3_3 (CC-BY-4.0 weights: Whisper
    # large-v3-turbo conditioned on the diarization, window by window), on by default from
    # 2026-11-16 to 2026-11-24. none: the first-pass transcript, each word given the speaker
    # diarized under it (stage align). The stage on recorded words, first pass by
    # parakeet-ultra, WER / speaker-attributed WER (cpWER), %: five AMI meetings 23.16 / 31.92
    # none, 25.21 / 21.14 dicow, 19.85 / 20.15 pandemonium; four ICSI meetings (held out) 16.41 /
    # 22.06, 18.46 / 17.78, 14.97 / 15.76 (bench/RESULTS.md, "Speaker-attributed STT").
    backend: Literal["pandemonium", "dicow", "none"] = "pandemonium"
    # HF repo id or local folder (pandemonium: a local safetensors file); None: the backend's,
    # BUT-FIT/Pandemonium or BUT-FIT/DiCoW_v3_3
    model: str | None = None
    # It runs when the first pass wrote at least `min_language_share` of its words in these
    # languages and diarization found at least `min_speakers` speakers. Both models were trained
    # on English only (DiCoW on AMI, NOTSOFAR-1 and LibriMix).
    languages: list[str] = Field(default_factory=lambda: ["en"])
    min_language_share: float = Field(0.95, ge=0, le=1)
    min_speakers: int = Field(2, ge=1)
    # ... and they talk with each other instead of giving speeches: the diarized speaker changes
    # per minute of speech (a turn: one speaker's segments less than 0.5 s apart) reach
    # `min_changes_per_min`, or the share of the speech that two or more are diarized in reaches
    # `min_overlap` (2026-11-24). Pandemonium against the first pass, each word given the speaker
    # diarized under it: five AMI meetings (14-24 changes a minute, 2.4-21 % overlapped) and four of
    # ICSI's (4.7-14, 2.8-12 %), cpWER better on every one (by 2.7 to 15 points), WER on all but
    # Bns001 (4.7 changes, 2.8 %: 14.09 -> 14.40, cpWER 17.68 -> 14.31); without `min_overlap` Bns001 and
    # Bro021 (7.9 changes, 3.6 %: 14.91 -> 13.15, cpWER 20.30 -> 14.35) kept the first pass. Twelve
    # synthetic sessions of VoxPopuli speeches (2.8-7.0 changes): six without overlap WER 5.81 -> 8.23,
    # cpWER 5.68 -> 8.14; six with 0.8-2.0 % overlapped WER 9.21 -> 9.97, cpWER 11.93 -> 7.93.
    # A 0: whenever the other conditions hold. `min_overlap` 1: the changes alone decide.
    min_changes_per_min: float = Field(10.0, ge=0)
    min_overlap: float = Field(0.025, ge=0, le=1)
    # Per speaker, its diarized speech is taken in windows of at most `max_window_sec` (Whisper's
    # 30 s): segments less than `merge_gap_sec` apart share a window, `pad_sec` of audio is kept
    # on each side, a longer stretch is cut at its quietest frame. DiCoW decodes each window;
    # Pandemonium's words go to the window around them.
    max_window_sec: float = Field(30.0, gt=1, le=30.0)
    merge_gap_sec: float = Field(2.0, ge=0)
    pad_sec: float = Field(0.3, ge=0, le=2.0)
    # dicow only, down to loop_stop
    beam_size: int = Field(1, ge=1)  # greedy, as in the trial
    # Windows decoded together on the GPU (the encoder and the first decode batched, longest
    # windows first); 1: one window at a time. A batch the GPU has no memory for is halved.
    batch_windows: int = Field(8, ge=1)
    # sdpa attention for the encoder and scoring, eager in the word-timing pass and inside the
    # graph's decode steps (as stt.whisper_sdpa describes). Unlike Whisper's, worth it here:
    # eight windows' encoder attention at once (opt-gfix2, 71 AMI windows at batch 8: eager
    # 28.9 s and 3107 MB, sdpa 21.8 s and 1912 MB).
    sdpa: bool = True
    # Whisper's CUDA-graph decoding steps (stt.graph_decode) for DiCoW's decodes too
    # (opt-gfix2: sdpa + graph 21.0 s, 2303 MB; texts 70/71 and WER 14.55 % as eager's).
    graph_decode: bool = True
    # stt.loop_stop for DiCoW's decodes (with timestamp tokens: the text of a hypothesis's
    # segments is read, the text the fallback's repetition test reads). On in arm new44 for
    # its A/B (2026-11-20).
    loop_stop: bool = True
    # A word takes the cased, punctuated text of the first-pass word with the same letters
    # closest in time, within this many seconds; 0: the model's lower-case text.
    format_max_shift_sec: float = Field(1.0, ge=0)
    # A word left without a mark ends its sentence where its speaker then says nothing for
    # `end_pause_sec`, or for `turn_end_pause_sec` while another speaker's word starts: the
    # first pass, which hears one stream of speech, writes no mark where somebody else goes on.
    # Pandemonium's words with parakeet-ultra's marks, sentence-end F1 and words with mark and
    # case both right: five AMI meetings 71.6 -> 76.7 %, 86.1 -> 86.5 %; four ICSI meetings (held
    # out) 68.9 -> 73.0 %, 85.1 -> 85.2 %. None: never.
    end_pause_sec: float | None = Field(5.0, gt=0)
    turn_end_pause_sec: float | None = Field(1.5, gt=0)
    # The first pass (stage stt) of a file this stage will take as far as can be told before
    # it (speakers, turns, language ID's share of the languages above, at least
    # `first_pass_min_share`): its words in those languages are written over, so all it lends is
    # case and punctuation, the words no diarized speech holds, and which speech is in another
    # language. `first_pass_model` decodes it in place of the tiers' model (None: the tiers, as
    # everywhere else): a Parakeet, or (`first_pass_backend` whisper) a Whisper decoded greedily,
    # `first_pass_batch` chunks at a time. On six AMI meetings the words DiCoW's took their case
    # and mark from both right 78.4 % from Granite, 80.8 % from whisper-large-v3-turbo, 84.2 %
    # from parakeet-ultra (sentence ends F1 40.5, 58.3, 68.4 %). Only when both models' weights
    # are on this computer (no download is tried for it). Speech language ID does not place in
    # these languages takes them all the same when the default Whisper's detection gives them at
    # least `first_pass_min_heard`; the rest is routed as everywhere else. Of what the two readings
    # leave the 16 longest pieces and those of 2 s or more are asked first, the others ("yeah")
    # only when one of those is in another language. A file language ID's
    # share of which lies between `first_pass_try_share` and `first_pass_min_share` (far-field
    # and accented English it hears as Welsh or Dutch: AMI EN2002a 0.69, TS3003a 0.13) is taken
    # when the two readings of `language_by_reading`, then that check, leave at least
    # `first_pass_min_share` of its speech with the model; else it goes to the tiers
    # before anything is decoded (after the readings alone where they leave more than half of
    # what they read). If what is written then
    # falls short of `min_language_share` after all, the file is transcribed again by the tiers.
    first_pass_backend: Literal["parakeet", "whisper"] = "parakeet"
    first_pass_model: str | None = "moondream/parakeet-ultra"
    first_pass_batch: int = Field(8, ge=1)
    first_pass_min_share: float = Field(0.7, ge=0, le=1)
    first_pass_try_share: float = Field(0.1, ge=0, le=1)
    first_pass_min_heard: float = Field(0.1, gt=0, le=1)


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
    # to a German span writes the English it hears in English, labelled German. Words usual
    # in the label's language (data/lexicons/usual_words.json) are none of theirs. False: off.
    text_language_check: bool = True
    # A language with under 10 % of the transcribed speech (no code switch, as in
    # language.code_switching_detected) in a file one language holds 80 % of is decoded
    # again in that language, run of segments by run, when Whisper's detection on it still
    # gives that language min_forced_language_prob (STT_MINORITY_REDECODED). Forced to the
    # classifier's Dutch or Welsh, Whisper translates accented English ("First I will
    # introduce myself" -> "bestel introduceer mezelf"); all 36 such segments of three AMI
    # meetings were English. A short switch Whisper hears clearly stays. The run's clip takes
    # in the speech that goes on from it, up to 1.5 s (no farther than the segments around
    # it): a speech LLM's words timed by Whisper can end short of the speech. Its detection
    # is on the run, then on it with the 1.5 s when the run's says too little
    # (stt._MINORITY_REACH_SEC). Whisper decodes it, or the model of the main language alone that
    # read the file (Belarusian, Kazakh, Turkish ...), which Whisper is worse in. False: off.
    redecode_minority: bool = True
    # In a file one language holds 80 % of (language ID's distribution; half of it and 80 % with the
    # languages the detectors take for it: stt._SIBLING_GROUPS, the Indic and the Turkic ones) and
    # Qwen3-ASR, Rumble or a model of the language's own writes, a chunk of at most minority_max_sec
    # of speech the classifier cannot place, and so left to Whisper, goes to that model too, with the
    # speech around it, unless both detectors hear the same other language (none of those) or, for
    # Qwen3-ASR's own languages, which it is not told, Whisper hears another (0.5 or more) and not it.
    # The model also takes the pieces the classifier gives half to its language and the rest to those
    # (Malay 0.5, Indonesian 0.4, which Qwen3-ASR has both; Indonesian 0.55, Javanese 0.44): Rumble's
    # of Galician, which is not told it and has siblings, alone does not. Parakeet takes such a piece
    # of up to minority_max_sec in a file of one of its languages, whatever the rest (Romanian 0.53,
    # Persian 0.39: 2 to 6 s of it had Qwen3-ASR loaded for them), and any that is 0.7 its language's,
    # but no model one that is 0.2 or more another language's the file speaks. In a file nearly all
    # (0.9) in its language the model takes those languages' longer pieces too (11 s of Tamil heard as
    # Malayalam, which Whisper wrote, and then wrote again in Tamil), and in one nearly all in those any
    # piece of 2 s, any of 4 s that is not surely another model's language and any in which no other has
    # 0.6 (_STRAY_SEC; English a speech LLM would read aside). One the classifier hears as one
    # of those languages, or as the file's own with a share of theirs, and
    # Whisper, asked about it, as the file's own (0.5 or more) is that model's whatever its length:
    # Spanish heard as Galician went to Rumble (VoxPopuli es, 26 of 100 utterances: 64 errors before,
    # 73 there; new99b, 2026-11-24). Whisper wrote
    # such pieces in the main language in the end (its own second decoding, or redecode_minority),
    # worse than that model: FLEURS bn (n98-pipe, 2026-11-24), the 30 utterances holding some: 300
    # errors, 179 read alone by Rumble; the others 276, 282. With the pieces half heard in it
    # (n98-pipe3): ms 9.10 % for 11.16, mk 12.63 for 13.66, bn 24.60 for 25.92, ta 38.48 for 38.89,
    # el 13.21 for 13.55, tr 9.67 for 9.72; bn in 37 s for 73, mk 26 for 49. False: off.
    short_in_main: bool = True
    # The longest run of such segments decoded again as one clip (a longer one is cut there;
    # one segment that long is left as it is).
    minority_max_sec: float = Field(10.0, gt=0, le=30.0)
    # When the file's main language and the run's are both written in an Indic script (Hindi,
    # Marathi, Nepali, Bengali, Assamese, Punjabi, Gujarati, Odia, Tamil, Telugu, Kannada,
    # Malayalam, Sinhala ...), the run is decoded again whatever Whisper's detection gives the
    # main language: it takes those languages for one another. FLEURS ta (arm new63): language
    # ID said Tamil, Whisper heard Kannada at 0.70 (Tamil 0.025) and wrote Kannada letters;
    # runs labelled kn, te and ml stayed, nearly every word of them wrong. False: the
    # detection decides as for any other language.
    minority_indic_siblings: bool = True
    # In a file whose main language (language ID's primary, 80 % of its distribution) is
    # written in an Indic script, Whisper is not moved off a chunk's language onto another
    # Indic-script language: the veto of its detection (min_forced_language_prob) and the
    # second decoding (rescore_language_mass) go toward the main language only. FLEURS ta
    # (probe-dec-ta, arm new63): 26 decodings in Malayalam, Telugu and Kannada took 94 s of
    # the run's 539; the Malayalam ones never won, and the Telugu and Kannada text that did
    # is wrong there (minority_indic_siblings decodes such runs again when they are short).
    # A main-language chunk whose veto was set aside so gets no second decoding, and the
    # second decoding is skipped only after a first in the main language (probe-im, arm
    # new76: Bengali heard as Hindi decoded in Maori, Swahili kept over Assamese in Hindi).
    # False: as for any other language.
    whisper_indic_main: bool = True
    # The same for a main language of stt._SIBLING_GROUPS (Slavic; Iberian Romance;
    # Scandinavian; Malay, Indonesian, Javanese and Sundanese), onto another of its group. FLEURS mk 200
    # (probe-tb, arm new73): 26 vetoes onto Bulgarian, Russian, Slovak, Croatian, Slovenian,
    # Bosnian, Czech (67 s) and 4 Bulgarian second decodings kept (55 s), 66 % of those
    # paths' words wrong. Off for a file whose main language Whisper's detection does not bear
    # out: VoxPopuli Spanish heard as Galician by language ID at 0.92-0.95 (Whisper: Spanish
    # 0.85-0.99, Galician under 0.1) was written in Galician for 292 of 510 s (full suite,
    # 2026-11-23; stt._doubted_main, STT_MAIN_LANGUAGE_DOUBTED). False: as for any other language.
    whisper_main_siblings: bool = True
    # A speech LLM that names the language itself (Qwen3-ASR) and names another language of
    # the main language's stt._SIBLING_GROUPS group (Malay in an Indonesian file) decodes the
    # chunk again told the main language, and that decoding is kept, when language ID gives
    # the main language this share of the file's speech or more (under 0.8 of it, only a
    # chunk language ID hears more as the main language than as the named one: a file of
    # Portuguese and Spanish keeps both). FLEURS id 100 (probe-sg, arm new78): 149 s of its
    # 911 in Qwen3-ASR segments it named Malay, written with Malay words ('wang' for 'uang',
    # 'automatik', 'perkhidmatan'), 10.1 % of their words wrong against 6.5 % in the rest;
    # probe-lm (arm new81): 141 -> 138 errors at 0.8, 132 at 0.5, no utterance worse (two of
    # its three sessions hold Indonesian at 0.5-0.8). FLEURS ms 100 (probe-ms0, arm new80): no
    # segment named Indonesian. None: the model's language stands.
    llm_main_siblings: float | None = Field(0.5, ge=0, le=1)
    # Unload a tier's model before the next tier loads (8 GB VRAM holds one at a time).
    unload_between_tiers: bool = True
    # Word timings for tiers that return plain text (granite, qwen3-asr): forced alignment.
    # (Whisper times its words by DTW, Parakeet writes them timed.)
    aligner: Literal["qwen3-forced-aligner", "none"] = "qwen3-forced-aligner"
    aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    # Names and terms to bias recognition towards (people, products, jargon); passed to every
    # tier that supports biasing (granite keyword list, qwen3-asr context, Whisper prompt).
    # Parakeet does not: with keywords, its tiers are left out.
    keywords: list[str] = Field(default_factory=list)
    granite_model: str = "ibm-granite/granite-speech-5.0-2b"
    # the transformers-native checkpoint (the plain repo is for the qwen-asr package)
    qwen_asr_model: str = "Qwen/Qwen3-ASR-1.7B-hf"
    parakeet_model: str = "moondream/parakeet-ultra"
    # Parakeet reads the speech of its chunks in clips of its own (stt.speech_clips): neighbouring
    # chunks together, whatever language each was given, up to a pause this long (pk-ctx,
    # 2026-11-24: English in eight sets 6.59 % with each chunk alone, 5.83 % so, 6.03 % up to 0.5 s).
    # 0: each chunk alone, as the router cut it.
    parakeet_pause_sec: float = Field(1.0, ge=0)
    # ... and that much of the recording more at either end of a clip, at most halfway to the
    # speech beside it and up to its digital silence (10 ms of it; pk-ctx3, the second reader:
    # 5.10 % in English, 5.50 % past it; Parakeet 0.1 points better with 0.5 s than 0.25, as with 1).
    parakeet_margin_sec: float = Field(0.5, ge=0, le=1)
    # The same for the clips of NVIDIA's FastConformers, IndicConformer and omniASR (stt._own_clips),
    # models of one language that heard whole utterances in their training. omniASR writes their numbers in
    # digits and the words at its clips' ends where it hears more of the recording around them. Its sixteen languages, FLEURS 100 each through the pipeline
    # (held-om-*, held-zi-*, 2026-11-25), against 0.5 s and 1.0 s: 26.37 % -> 25.45 with 1 s more at
    # the ends (Sindhi 44.90 -> 37.67, Javanese 26.52 -> 24.31; none worse), 26.01 with pauses of
    # 1.9 s, 25.05 with both, 24.66 with 2 s more (Sindhi 31.51, Somali 42.63 -> 39.09; the digits of
    # Javanese 0 -> 69; 12 better than with 1 s, 4 a little worse, none by its CI), 24.61 with 3 s;
    # 462 -> 480 s. Each utterance alone, the whole of its recording, 23.13 (it writes a sentence read
    # twice once, as FLEURS's transcripts do). The FastConformers' and IndicConformer's nineteen (held-fc-mp,
    # FLEURS 100 each), pauses of 1.9 s and 1 s more: 15 better, none worse by its CI (Malayalam 30.20 ->
    # 28.83, Punjabi 16.85 -> 15.85, Georgian 18.08 -> 17.12; Uzbek +0.53, -0.36 to +1.47), 276 -> 273 s.
    own_pause_sec: float = Field(1.9, ge=0)
    own_margin_sec: float = Field(2.0, ge=0, le=5)
    # Other models read Parakeet's clips too, where their speech is in their languages, and the two
    # readings are made one (readings.merged): by TurboCTC, whose words stand in the place of
    # Parakeet's other ones where it is the surer of them; by Canary, in whose text Parakeet's
    # stand so. Not in a meeting's first pass, which stage speaker_stt writes over. []: Parakeet's
    # words as they are.
    second_readers: list[SttReader] = Field(default_factory=_default_readers)
    # Parakeet and TurboCTC read a chunk whose language is in doubt before Whisper's detection
    # would hear it: when they write the same, sure of it, with function words of one of their
    # languages, it is in that language (stt.reading_language): a file's own one, or in a
    # meeting's first pass its English. Only the rest is asked of Whisper (det-short, 2026-11-24,
    # the numbers at stt._READ_SAME: 0.06 of the seconds of a meeting's doubted speech, for a
    # tenth of its detection's time), whose weights many files then do without. In a file sure of
    # one of those languages they also read what language ID hears as one only Qwen3-ASR or Rumble
    # has, which is the file's where both write the same: 21 utterances of the full suite's
    # English and German sets (new99d) had such a piece, all of them English or German, and each a
    # load of the LLM of 5 to 8 s. In a file it is less sure of, a tenth of the speech or less of
    # such pieces is read for the function words. Off: Whisper hears them all.
    language_by_reading: bool = True
    # speech-LLM decoding cap per chunk (a 30 s chunk is a few hundred tokens)
    llm_max_new_tokens: int = Field(448, ge=16)
    # A small speech LLM of Qwen3-ASR's kind that writes a Qwen3-ASR route's chunks first
    # (module drafts): the route's own model then checks many of its tokens a pass. With a CTC head
    # it times the words too, in the languages the forced aligner lacks. Used on CUDA with
    # graph_decode when the route has `draft_min_sec` seconds of speech to read or more (it has to
    # be loaded); None: off.
    draft_model: str | None = "Reson8/Rumble-2-Flash"
    draft_min_sec: float = Field(60.0, ge=0)
    # What the small model's opinion counts where the two would write another token (its
    # log-probabilities times this; 0: the text is the route's own model's, whatever the draft
    # says). Of 0.25 to 1.5 (joint-a2 and -a3, 2026-11-25; 400 FLEURS utterances each, errors of 100
    # words or, ko and zh, characters): 0.5 takes id 6.49 -> 5.70, hi 14.62 -> 13.36, ms 11.63 ->
    # 10.58, vi 7.96 -> 7.55 and leaves ko 2.52 -> 2.49 and zh 4.65 -> 4.48 within noise; with more
    # than that ko and zh are worse in more utterances than better. It makes the read no slower:
    # more of the draft stands, so there are fewer passes.
    draft_weight: float = Field(0.5, ge=0)
    # Speech-LLM chunks (Granite, Qwen3-ASR) decoded together on the GPU: each chunk's audio
    # encoded and its prompt prefilled alone, the steps after the first token batched over the
    # next chunks of the route. None (default): Granite with the CUDA graph decoder the next 12,
    # as many at a time as its step cache budget allows (_GraphGreedy.ROW_BUDGET: 3 at 30 s
    # chunks, 1.5x faster decoding, the same texts as one at a time up to the rounding of
    # batched kernels); Qwen3-ASR, and anything without the graph decoder, one at a time
    # (QwenAsr.BATCH_AHEAD: its batched rows cost a real error on FLEURS Korean). A number: that
    # many for both (without the graph decoder padded into one generate batch); 1: one at a time.
    # A batch that fails is decoded chunk by chunk, as before.
    llm_batch: int | None = Field(None, ge=1)
    # The chunks a batch of those decodes together go longest first (by prompt length, which
    # holds the clip's audio): a group steps until its longest row ends, so rows of about the
    # same length share their steps (opt-loop-probe-n43, EN2002a: Granite's groups of 3 ran 3,371
    # steps; each 12 sorted by the tokens they wrote, 2,601). Each row's text as before up to the rounding of
    # the attention kernel (its group's prompt alignment). False: in the order of the audio. Off
    # (2026-11-20): new47's A/B against new44 changed 17 of about 3,100 utterances' texts, all Granite
    # rows of the same route (rounding: gigaspeech +0.11 points, ls_other +0.08, fleurs_fr_fr -0.07),
    # 6,650 errors on the sets against 6,647, so it fails the A/B rule (a set at most +0.10, the
    # sets' errors not more). With llm_align_rows 128 (arm new49, every row's place in the cache
    # its own) it failed too: 6,653 errors against new48's 6,647, gigaspeech and ls_other +0.11,
    # ICSI WER 18.12 -> 18.21, for 1.01x (2026-11-20).
    llm_sort_rows: bool = False
    # Decoding steps replayed from a CUDA graph (the step's Python and kernel launches
    # skipped; the same tokens up to the attention kernels' rounding): Granite and Qwen3-ASR
    # greedy steps, Whisper's beam search and sampling steps inside generate. Off, or where
    # it cannot run (CPU; for the LLMs no sdpa or adapters loaded): transformers' generate.
    graph_decode: bool = True
    # Whisper's and DiCoW's beam search read their stop condition one step late (the GPU no
    # longer waits while each step's Python runs; the decode ends one step later, which
    # changes no token: stt_models._LaggedStop). False: read after every step, as generate does.
    lagged_stop: bool = True
    # A Whisper decode of a clip (beam search, or a sampling attempt of the fallback; in a
    # batch, each clip on its own) ends once every running hypothesis of it has repeated
    # itself into a loop (gzip ratio over stt_models.LOOP_STOP_RATIO after at least
    # LOOP_STOP_MIN_TOKENS tokens, no hypothesis ended so far): such an attempt fails as the
    # loop run to the token limit fails, so the fallback goes on as before; where the loop's
    # own mean log-probability could decide the result (every attempt a loop, or it may be
    # silence) it is decoded whole (stt_models.decode_with_fallback). Not exact where a loop
    # would have ended in text that passes. DiCoW's: stt.target_speaker.loop_stop. False:
    # every decode runs to <|endoftext|> or the token limit. On in arms new43 (one clip's
    # decodes) and new44 (batches too) for their A/B against new42 (2026-11-20).
    loop_stop: bool = True
    # Under loop_stop, a beam decode is also cut after one of its hypotheses ended (an <|endoftext|>
    # among its best candidates at some step) once every running one loops; where that ended one
    # then scores above the cut loop, the decode runs again whole, since the loop could have
    # overtaken it. opt-loop-probe-n44: Whisper beam decodes of one clip ran to the token limit
    # uncut, loops by their ratio (EN2002a seven of about 7.9 s each, 6.9-31.9; EN2002b six, ES2004a
    # and meet one each). Not with timestamp tokens (DiCoW). False: such a decode runs on as before,
    # to the limit. On in arm new46 for its A/B (2026-11-20).
    loop_stop_ended: bool = True
    # Whisper on transformers (HF repo id or local folder; openai/whisper-large-v3 is
    # Apache-2.0): its tier, language detection when language ID has no answer, last resort.
    # float16 on CUDA, float32 on CPU.
    model: str = "openai/whisper-large-v3"
    beam_size: int = Field(5, ge=1)
    # Whisper's attention kernels. True: sdpa for the encoder, language detection and the
    # scoring pass (the graph's decode steps stay eager), eager only for the pass that reads
    # the alignment heads' cross-attention for the word timings (sdpa gives no weights).
    # False: eager throughout. Off: with the graph decode on, sdpa added only 3 % (opt-gfix2,
    # 39 clips: 65.0 -> 62.8 s) and changed a text, where eager with the graph gives
    # generate's texts, word times and log-probabilities exactly (2.04x).
    whisper_sdpa: bool = False
    # Language detection of the chunks without evidence (and of those the checks doubt) in
    # detect_batch clips per encoder call and decoder step, in sdpa attention when detect_sdpa,
    # whatever whisper_sdpa is (Whisper.detect_languages). Its encodings are not kept for the
    # decodes, which encode as before, so their texts are what they were; a probability moves
    # by batched and sdpa kernels' rounding. opt-det-batch (2026-11-20, 48 ICSI clips of
    # 0.8-9 s): 264.5 -> 182.5 ms a clip at 4 with sdpa (1.45x; sdpa alone 1.31x, eager in
    # fours 1.06x, sdpa in eights 1.47x), peak CUDA 3,151 -> 3,214 MB, no clip's top language
    # nor its ranking of the languages at 0.01 or more changed, every probability within
    # 0.0041. ICSI Bns001's STT ran 1,195 detections (352 s of 982). 1 and False: one clip at a
    # time in eager, as before. On in arm new47 for its A/B (2026-11-20).
    detect_batch: int = Field(4, ge=1)
    detect_sdpa: bool = True
    # In a file of one language family (80 % of language ID's distribution in one stt._SIBLING_GROUPS
    # group) with at least twice as many doubted chunks of it, Whisper's detection hears this many of
    # them first (an eighth of them when that is more), the longest of each part of the file; where all
    # of them are one language (7 of 8 the one language ID hears too), what it hears in them stands for
    # the others language ID places alike and for any of two seconds (stt._alike). Spanish that language
    # ID hears as Galician (VoxPopuli es 200: 317 chunks asked about, 52 s of 74 before the first word is
    # read) and Galician itself (FLEURS gl 200: 168, 28 s of 40); what Whisper hears otherwise in the
    # others is in pieces of a second or two, and Spanish in Galician (detect-dump, 2026-11-25). In a
    # file of a language Whisper often mistakes for its sisters' (Belarusian, Serbian:
    # stt._TAKEN_FOR_SISTERS; 90 % of the file to language ID), what it hears in all the first ones
    # together is what it hears in the file (FLEURS be 100: 60 asked about, 12 of them read by others).
    # 0: all are asked about.
    detect_few: int = Field(8, ge=0)
    # Odia, which neither language ID nor Whisper knows, is heard as Assamese or as several languages
    # of India at once (FLEURS or_in 400: ten sessions, as 0.55-1.0, and one ne 0.36 as 0.31 bn 0.27).
    # In a file heard so, and in nothing else, IndicConformer reads eight clips of the speech with its
    # output layers of those languages and of Odia: the one whose layer is the surest is the language
    # (ic-lid, FLEURS 100 each of its thirteen: eight utterances together never wrong but for Hindi
    # and Urdu, one speech). Where it is Odia, the file is. False: off.
    hear_odia: bool = True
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
    # The second decoding of such a chunk is kept only when it is the more probable, so a
    # sampling attempt of its fallback (temperature above 0) stops as soon as the sum of
    # its tokens' log-probabilities shows that its mean is below both the first decoding's
    # and Whisper's -1 (an attempt that fails and that the comparison could never keep), and
    # that decoding is scored only when it could be kept (review STA-01: the texts the same;
    # stt_models.decode_against). False (default): every attempt runs to its end. Off since
    # 2026-11-19 (opt-floor-n34, fresh processes, the outputs the same both ways): EN2002a's
    # STT 439.5 s off, 453.9 s on (7 attempts stopped, but 2 decodings then needed in full
    # ran again), the quick meeting 50.3 / 51.2 s, mix_de and mix_fr within 0.3 s.
    alt_sample_floor: bool = False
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
    # Base Whisper writes words of an Indic language in another Indic script now and then
    # (FLEURS bn: Devanagari or Kannada words in 9 of 100 utterances; ta: Telugu, Kannada or
    # Devanagari in 7). True: a Whisper decode forced to an Indic language (Hindi, Marathi,
    # Nepali, Sanskrit, Bengali, Punjabi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam)
    # leaves out the tokens that start a letter of another Indic script (generate's
    # suppress_tokens, applied after its log-softmax). Off (arm new69, 2026-11-23): FLEURS ta
    # 913 -> 918 word errors, bn 1321 -> 1324. Held to its language's script, Whisper wrote
    # those words in Latin letters ("Thavarangal Manitharkal ...") or Hiragana instead, and
    # the others sit in segments labelled with another language (Malayalam, Telugu where it
    # showed), which the switch does not reach.
    whisper_script_suppress: bool = False
    word_timestamps: bool = True
    # Whisper text in a language the aligner covers is retimed by it, keeping Whisper's
    # word probabilities: Whisper's own (DTW) word starts run ~0.1 s early. False keeps DTW.
    align_whisper: bool = True
    # Text the aligner does not cover (Qwen3-ASR's other languages: Hindi, Indonesian, Dutch,
    # Finnish, Vietnamese, Danish ...) is timed by the default Whisper model's alignment heads,
    # one teacher-forced pass over that text (Whisper.align; the words stay Qwen3-ASR's).
    # Untimed, a chunk's text was one segment over up to 30 s: on 400 FLEURS utterances in
    # ~10-minute sessions (2026-11-20 to 11-23) the default's per-utterance WER ran 7-15 points
    # above its words scored assignment-blind (hi 28.87 / 20.36 %, id 16.15 / 7.93, nl 25.11 /
    # 10.13, fi 37.37 / 28.19). False: they stay untimed (STT_NO_WORD_TIMINGS).
    whisper_align_untimed: bool = True
    # That alignment's encoder passes: whisper_align_batch clips per call, in sdpa attention
    # when whisper_align_sdpa (the teacher-forced pass that reads the alignment heads stays
    # eager); the text is fixed, so only a word boundary may move by a frame of rounding.
    # 1 and False: each clip encoded alone in the model's attention, as before.
    whisper_align_batch: int = Field(4, ge=1)
    whisper_align_sdpa: bool = True
    # Speech regions are merged into chunks up to this long and every chunk is transcribed
    # in one call (Whisper decodes 30 s windows).
    max_chunk_sec: float = Field(30.0, gt=0, le=30.0)
    # language code -> a shorter limit for chunks in that language (and for the parts of
    # `sparse_part_sec`): languages Whisper writes in so many tokens per second that a longer
    # chunk runs out of the decoder's 448 (444 after the prompt) and stops early, to be
    # decoded again in parts (STT_SPARSE_REDECODED) or left short. FLEURS Georgian, arm
    # new61: about 36 tokens per second of speech, 47 at the 99th percentile; in 30 s chunks
    # 45 of its 167 decodes ran out (377 of its 956 s), and 12 of 100 utterances kept the
    # shortened text. 12 s (2026-11-23, probe-ka-ft, FLEURS ka 100): base Whisper 74.80 ->
    # 72.75 % (-2.05, CI -4.49 to +0.24), 969 -> 781 s; the Georgian fine-tune
    # (configs/finetuned.yaml) 33.63 -> 26.94 % (-6.69, CI -10.67 to -3.20), 954 -> 876 s.
    # 9 s (444 over the 99th percentile) cut every utterance over 9 s, and Georgian's long
    # words broke at the cuts: base +0.72 (CI -1.68 to +3.00), 2.77 worse than 12 s (CI
    # -4.80 to -0.62); on the fine-tune 0.96 better than 12 s (CI -2.80 to +0.97), slower.
    # Bengali writes fewer (Common Voice test clips 19.2 per second against Georgian's 26.9)
    # and gets no limit: FLEURS bn 100 (2026-11-23, probe-chunk-bn, base Whisper 72.23 %)
    # 13 s +3.06 (CI +0.93 to +5.32), 17 s +1.59 (CI -0.53 to +3.64), 4 % faster; the
    # shorter chunks recovered a few cut-off tails but looped more (one word written 11
    # times). Amharic (18.4) has no FLEURS set here; the next (Hindi 9.0, Tamil 8.8, Nepali
    # 8.5, the rest under 8) fill a 30 s chunk only near their 99th percentile. A chunk whose
    # language the STT detects (none from language ID) keeps `max_chunk_sec`.
    max_chunk_sec_by_language: dict[str, float] = Field(default_factory=lambda: {"ka": 12.0})
    # Chunks for Qwen3-ASR and Rumble-2-Flash begin at pauses: what one of them is to
    # read is taken whole, whatever its length, and cut where it pauses for at least
    # `llm_cut_pause_sec` with `llm_cut_speech_sec` of speech on both sides; a part still over
    # `max_chunk_sec`, at its longest pause. None: merged up to `max_chunk_sec` one after the
    # other, as for the other models, which cut where the 30 s were full, within a sentence
    # more often than not. Cut and with 0.5 s beside them, against merged (n98-var, 2026-11-24,
    # FLEURS 100 through the pipeline): tr 9.72 % for 11.87, el 13.55 for 15.12, gl 12.53 for 12.02,
    # ko 2.88 for 2.55, zh 6.98 for 6.55 (numbers in words, which the margin below took back).
    # 2 s of speech against 4 s and 1 s (n98-var2): 1,391 errors of ko zh id ms tr el gl, 1,402 and
    # 1,399; with 4 s three seconds before a pause of 4.4 s stayed with the sentence after it, and
    # the 1.7B wrote that sentence only.
    llm_cut_pause_sec: float | None = Field(1.0, gt=0)
    llm_cut_speech_sec: float = Field(2.0, ge=0)
    # ... and hold that much of the recording more at either end, at most halfway to the speech
    # beside it and up to its digital silence. chunk-probe (2026-11-24, Rumble on 100 FLEURS
    # utterances a language, errors of the whole recording, from the first to the last speech, with
    # 0.3 s more): tr 163 191 164, el 297 286 289, ms 181 197 184, mk 275 300 257, gl 283 304 292.
    # The recording around them, not zeros in its place (tr 174, ms 195, mk 289), and 1.7B's Korean:
    # 114 169 136. 1 s against 0.5 s through the pipeline (n98-var): tr 8.93 % for 9.72, el 13.89 for
    # 13.55, gl 11.98 for 12.53, ko 2.66 for 2.88, zh 6.23 for 6.98 (CI -1.96 to -0.03): with 0.5 s
    # the 1.7B wrote numbers in words ("802.11a" as "八零二点一一a") that it writes in digits with 1 s,
    # as with the whole recording.
    llm_margin_sec: float = Field(1.0, ge=0, le=1)
    # language code -> Whisper model (HF repo id or local folder, e.g. a fine-tune) preferred
    # for that language. Tried before the tiers for a piece in that language.
    per_language_models: dict[str, str] = Field(default_factory=dict)
    # Whisper fine-tuned on Common Voice writes numbers as words ("centocinquanta" for
    # "150": Common Voice's sentences hold no digits). Spelled numbers are turned into
    # digits (audioanalizer.text.numbers: text2num for en fr es pt de nl it da, its own rules
    # for ja gl tr) on the routes of `per_language_models` ("per_language_models"), on every
    # Whisper route ("all") or on none ("off"). Without text2num only ja gl tr are converted
    # (STT_NUMBERS_NOT_CONVERTED).
    spelled_numbers: Literal["per_language_models", "all", "off"] = "per_language_models"
    # A Parakeet writes most numbers as digits and some as words, by chance ("deux mille treize"):
    # the large ones become digits (audioanalizer.text.numbers.large_groups; de es fr it pt nl da, with
    # text2num). FLEURS and VoxPopuli, ten sets of 100 utterances (num-probe2, 2026-11-24): 12
    # utterances better, none worse (VoxPopuli fr 12.69 -> 12.0 %); every number from 4 up, 34 and
    # 27. The FastConformers and IndicConformer write every number as words: theirs too (modules
    # said_numbers: ar be hy ka kk uz, and indic_numbers). So does Qwen3-ASR in Korean ("천구백육십년대",
    # numbers.ko_digit_spans) and in Chinese ("二零一一年", numbers.zh_digit_spans), and what reads Thai
    # ("สามหมื่น", module thai_numbers: FLEURS 400, 34 utterances better, 2 worse). False: as the model writes
    # them.
    large_numbers: bool = True
    # A chunk a `per_language_models` model writes with letters outside its language's
    # script (the French fine-tune once wrote "deux милли-cinq") goes to the chunk's next
    # route (BACKEND_FALLBACK). False keeps it.
    per_language_script_check: bool = True
    # Segments in a language whose models may write legacy look-alike letters get the
    # standard ones (audioanalizer.text.orthography): Romanian s and t with a comma below
    # (ș ț), not the cedilla (ş ţ) that the Romanian fine-tune writes in most places; in an
    # Indic language (whisper_script_suppress's), letters of another Indic script still
    # written become the language's own (Unicode lays the blocks out alike: क ক க).
    # A file in Serbian is written in Cyrillic throughout (models write Latin or Cyrillic, by chance).
    # In the segment text and its words. False: as the model writes them.
    standard_letters: bool = True
    # What writes the sentence marks (and the sentences' ends) into the text of a model that writes
    # none, IndicConformer's and the Kazakh one's (module marks); None: none. Horizon-Labs' punctuation-restoration-base
    # (Apache-2.0, 88 languages): a third of a second for a hundred utterances (pm-read, 2026-11-25).
    marks_model: str | None = "Horizon-Labs/punctuation-restoration-base"
    target_speaker: TargetSpeakerConfig = Field(default_factory=TargetSpeakerConfig)

    @model_validator(mode="after")
    def _chunk_limits(self) -> SttConfig:
        bad = {k: v for k, v in self.max_chunk_sec_by_language.items() if not 0 < v <= 30.0}
        if bad:
            raise ValueError(f"stt.max_chunk_sec_by_language: limits must lie in (0, 30], got {bad}")
        return self


class DiarizationConfig(_Cfg):
    backend: Literal["pyannote", "nemo", "simple"] = "pyannote"
    # pyannote.audio 4.x pipeline (gated on HF, CC-BY-4.0); 3.1 needs pyannote.audio 3.x
    model: str = "pyannote/speaker-diarization-community-1"
    min_speakers: int | None = Field(None, ge=1)
    max_speakers: int | None = Field(None, ge=1)
    # "simple" backend: MFCC + agglomerative clustering over VAD regions. Used as the
    # upper bound of its speaker-count search when max_speakers is not set.
    simple_max_speakers: int = Field(6, ge=1)
    # pyannote 4.x: run each 10-s chunk through the embedding ResNet once and pool it per
    # local speaker (pyannote runs the same chunk once per speaker, three times), in full
    # batches (a short last batch cost about 38 s on most files: a new batch size for cuDNN).
    # False keeps pyannote's own loop. 2026-11-16 speed work.
    embedding_per_chunk: bool = True
    # With embedding_per_chunk on CUDA: the embedding ResNet's convolution trunk under fp16
    # autocast; the fbank, the statistics pooling and the embedding layer stay fp32, and a
    # batch with a non-finite embedding is run again in fp32. False: all fp32 (TF32 off, as
    # pyannote's fix_reproducibility leaves it). 2026-11-20 speed work (opt-emb-prec, five
    # AMI and four ICSI meetings): the embedding step 1.75-1.8x faster (ICSI Bns001 69 -> 39 s),
    # its peak CUDA 1,629 -> 1,005 MB; embeddings within cosine 0.99993; six meetings' output
    # the same, the other three's DER the same or lower (EN2002a 20.78 -> 20.75, Bmr013
    # 11.01 -> 10.98, EN2002b unchanged; collar 0.25 s).
    embedding_fp16: bool = True
    # With embedding_per_chunk: the ResNet's frames computed once over the recording and shared by
    # the chunks, each pooling its own (a chunk starts each second, so its trunk went over every
    # second ten times); recordings of more than a batch of chunks (41 s). Five AMI and four ICSI
    # meetings (emb-share, 2026-11-24): DER in the mean 15.85 -> 15.87 % (against words 13.62 ->
    # 13.62), none further than 0.2 from what it was, the same numbers of speakers; the embedding
    # step 6 times as fast (ICSI Bns001 36 -> 6 s), the whole diarization 2.3 times (54 -> 24 s).
    embedding_shared: bool = True
    # On CUDA: the segmentation model's LSTM in fp16, over 128 chunks at once instead of 32 (its
    # SincNet stays fp32, over 32). Nine meetings (seg-half, 2026-11-24): 0.19 % of the speaker
    # time changed, DER in the mean 15.87 -> 15.87 % (against words 13.62 -> 13.63; a meeting at
    # most +0.15, EN2002a), the segmentation 1.8 times as fast (34.5 -> 18.7 s).
    segmentation_fp16: bool = True
    # With embedding_per_chunk: run speaker-diarization-community-1 by audioanalizer.community, the same
    # pipeline on the same weights without pyannote.audio's package, whose import takes 3 to 4 s
    # of every run (own-diar2, 2026-11-24: 51 runs on AMI meetings and windows of them, the same
    # turns, its arrays bit for bit; loaded in 0.27 s, STT on EN2002a starts at 12.3 s instead of
    # 20.1). Another model, or files other than the ones it was written for: pyannote.audio's own.
    # False: pyannote.audio's always.
    own_code: bool = True
    # pyannote: load the pipeline on a background thread once ingest has the audio, beside
    # the VAD and the audio-quality checks (Silero's VAD call leaves Python free), so
    # the diarization stage finds it loaded; the same pipeline, warnings and fallbacks as
    # loading it in the stage. False: loaded when the stage runs. 2026-11-17 speed work.
    prefetch: bool = True
    # With prefetch on CUDA: that thread also runs the pipeline on the audio once its load has
    # ended, beside the VAD, the audio-quality checks and language ID, and the stage takes what
    # it found when the audio, the speaker bounds, the three settings above and torch's thread
    # count are what the stage itself would run it with (else, or when that run failed, the
    # stage runs it as before). TensorFloat-32 is off for that run as pyannote leaves it. False:
    # pyannote runs in the stage. 2026-11-21 speed work (RUN-01).
    early_run: bool = True
    # Short recordings (2026-12-01; the user's YouTube clips: two men heard as one, a sketch with 6 people as 3).
    # community-1's VBx count is right on whole meetings (9 AMI / ICSI, off by 0.2) but low on short recordings: 96
    # windows of 75 s of those meetings, count right 51.0 %, too few 46.9 % (no Fa / Fb / threshold fixes that without
    # over-splitting the meetings). Up to short_split_max_sec seconds, each VBx speaker's embeddings are cut in two
    # (k-means) and the speaker counts as two where the halves' mean embeddings are further apart (cosine) than
    # short_split_distance, each half with at least short_split_min_rows embeddings; then the speakers are found again
    # with that count. The 75 s windows: right 57.3 %, too few 38.5 %, too many 2.1 -> 4.2 %, DER 19.17 -> 19.08; the
    # user's clips 2 -> 3 (right) and 3 -> 5 (6 people, 5 told apart by ear). Applied to every recording up to 900 s it
    # over-split 300 s windows (too many 4.5 -> 15-30 %), so the limit is 120 s. Recordings with a given number of
    # speakers are left alone. 0: off. audioanalizer.community's run only (own_code), not pyannote.audio's.
    # (ops/msi/tests/opt/diar_sweep.py, diar_count.py, diar_ecapa.py)
    short_split_max_sec: float = Field(120.0, ge=0)
    short_split_distance: float = Field(0.38, gt=0, lt=2)
    short_split_min_rows: int = Field(6, ge=1)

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
    # On CUDA, this many windows go through the classifier at once, those of nearest length
    # together (ecapa.EcapaClassifier.classify_windows: the numbers of a window alone, up to
    # rounding: 1e-5 of a probability at most, no label changed, nine recordings, lid-batch2,
    # 2026-11-24). EN2002a's 728 windows 11.6 s one at a time, 6.3 s with the CUDA graphs of
    # before, 1.6 s; 16 take 4 % longer and 0.6 GB at most instead of 0.9. 1, and off CUDA:
    # one window at a time.
    batch_windows: int = Field(32, ge=1)
    # Hindi and Urdu are one spoken language written in two scripts (language_id.SAME_SPEECH);
    # the classifier splits a speaker's speech between them a window at a time (FLEURS ur 100,
    # 2026-11-23: 353 s of 855 heard as Hindi, so written in Devanagari against Urdu
    # references). On: a file whose windows name both, together half of its windowed seconds
    # or more (less is accented or noisy English heard as one of them, AMI ES2004a and
    # mix_en, 2026-11-23; merged, its windows would be surer Hindi), takes one of them for
    # all of them (Urdu from a quarter of the pair's windows on: the classifier hears Urdu
    # speech mostly as Hindi; probe-ss), and the STT's Whisper is not moved from the file's
    # one onto the other (its detection veto, its second decoding, its detection of
    # unlabelled chunks).
    same_speech_by_file: bool = True


class TextConfig(_Cfg):
    sentiment_backend: Literal["laya", "none"] = "laya"
    laya_model: str = "convaiinnovations/laya-multilingual"
    laya_max_len: int = Field(1024, ge=1)
    # A speaker with more utterances than this goes through laya in forward passes of this
    # many (laya's own batch_size, sorted by length inside laya; results keep their order);
    # fewer, or 0: all in one pass. Until 2026-11-19 always one pass, whose rows (utterances
    # x rotations, padded to the longest) took 7.4 GB of CUDA on a 100-minute meeting. 64: an
    # utterance's probabilities within 0.0012 of one pass, 16 moved them by up to 0.013. In the
    # pipeline (opt-cmp-full-n40 / -long-n40): ICSI Bns001 the same, 9 speaker sentiment values of
    # four AMI meetings moved in the 4th decimal (at most 0.0002); that meeting's text_metrics
    # 98 -> 8 s, peak CUDA 7,431 -> 4,765 MB.
    laya_batch_size: int = Field(64, ge=0)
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
    # transcript.segments[].words[].delivery: each word's loudness, pitch, sharpness and length
    # against the speaker's own words and the accent-group norms (stages/word_delivery.py)
    word_delivery: bool = True
    # a word's z-scores need at least this many of the speaker's words with the measure
    word_min_words: int = Field(8, ge=2)
    # the contrasts: up to this many of the speaker's words either side, within the segment
    word_context_words: int = Field(3, ge=1)
    # is_emphasized: emphasis_index at or over this (a starting value, not calibrated)
    word_emphasis_threshold: float = 1.5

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


class EmotionConfig(_Cfg):
    # Trained emotion models (stage emotion, audioanalizer.emotion): probabilities of every
    # label per segment, per word and per speaker, from the voice and from the words.
    # voice: a speech emotion classifier of the wav2vec2 family on the audio, its head read
    # from the checkpoint (no repo code is run). Aniemore's cross-lingual model (Apache-2.0
    # weights; XLSR-53 pretrained on 53 languages, fine-tuned on acted and podcast speech of
    # 8 languages): anger, disgust, enthusiasm, fear, happiness, neutral, sadness.
    voice_backend: Literal["transformers", "none"] = "transformers"
    voice_model: str = "Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual"
    # text: a multilingual text emotion classifier on the transcript. Horizon-Labs' (Apache-2.0,
    # mmBERT fine-tuned on GoEmotions and its translations into 35 languages): the 28
    # GoEmotions labels, an independent sigmoid each.
    text_backend: Literal["transformers", "none"] = "transformers"
    text_model: str = "Horizon-Labs/multilingual-emotions-base"
    # a word's voice emotion: the model's frames in a window this long centred on the word
    # (within its segment; a word is too short to hear an emotion in)
    word_window_sec: float = Field(1.5, gt=0)
    # a segment shorter than this is heard in a window this long around its middle
    voice_min_sec: float = Field(1.0, gt=0)
    # a longer segment goes to the voice model in equal pieces at most this long
    voice_max_sec: float = Field(20.0, gt=0)
    # a word's text emotion: the word with this many words either side (within its
    # segment), more where the window has under text_context_min_chars letters (zh, ja, th
    # words are a character or two)
    text_context_words: int = Field(3, ge=0)
    text_context_min_chars: int = Field(12, ge=0)
    text_batch_size: int = Field(64, ge=1)
    text_max_tokens: int = Field(256, ge=8)
    digits: int = Field(4, ge=1, le=8)  # probabilities rounded to this many decimals
    # speaker decoupling: a voice model with a speaker-normalised head (our fine-tuned ones,
    # emotion_head.json's speaker_norm) reads each speaker's segments and words against a centre:
    # (s * their own mean voice features + k * the whole recording's) / (s + k), s their seconds
    # of speech and k speaker_norm_shrink_sec; only when the recording has speaker_norm_min_sec
    # of speech or more (None: the model's own figures, 10 s and 10 s for ours); "off": the
    # plain head for everyone
    speaker_norm: Literal["auto", "off"] = "auto"
    speaker_norm_min_sec: float | None = Field(None, ge=0)
    speaker_norm_shrink_sec: float | None = Field(None, ge=0)
    # combined: a segment's or word's voice and text probabilities as one distribution over
    # Ekman's six emotions and neutral, when both models' labels map onto them (the voice's are
    # those seven, as emo-voice-v1's; the text's group into them, as GoEmotions' 28 do): the
    # softmax of this weight times the voice's log-probabilities plus the rest times the text
    # groups'. 0.35 was best on MELD dev for emo-voice-v1 (TV dialogue; macro-F1 0.33, voice
    # alone 0.27, text alone 0.29; MELD test 0.30, 0.22, 0.27); finetuned.yaml's emo-voice-v2
    # is best at 0.55 (0.33, 0.28, 0.29; test 0.31, 0.25, 0.27). None: off
    combined_voice_weight: float | None = Field(0.35, ge=0, le=1)
    # fine: fifteen finer labels inside the combined seven (stages/emotion.py FINE_LABELS: anger,
    # annoyance; disgust; fear, nervousness; joy, excitement, amusement, relief, pride; neutral;
    # sadness, disappointment; surprise, confusion), where a stretch has combined probabilities:
    # each family's probability split by the text model's labels behind each fine label, tipped
    # toward the family's high- or low-arousal label by the speaker's prosodic arousal there
    # (fine_arousal_weight per z-score, clipped to +-2) and toward amusement by laughter heard
    # there (fine_laughter_weight times the laugh's confidence); and, when the voice model has
    # fine heads (emotion_head.json speaker_norm's fine_heads, trained on a teacher's fifteen
    # labels) and the speaker was centred, by their log-probabilities times fine_voice_weight.
    # False: off
    fine_labels: bool = True
    fine_arousal_weight: float = Field(1.0, ge=0)
    fine_laughter_weight: float = Field(4.0, ge=0)
    fine_voice_weight: float = Field(1.0, ge=0)

    @model_validator(mode="after")
    def _min_in_max(self) -> EmotionConfig:
        if self.voice_min_sec > self.voice_max_sec:
            raise ValueError("emotion.voice_min_sec must be <= voice_max_sec")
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
    emotion: EmotionConfig = Field(default_factory=EmotionConfig)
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
        cfg.emotion.voice_backend = "none"
        cfg.emotion.text_backend = "none"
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
        _hub_follows_env(self.offline)
