# Licenses

AudioAnalizer only uses code, models and data under permissive licenses. This file is the
policy and the inventory; `NOTICE.md` holds the attributions those licenses ask for, and
`scripts/check_licenses.py` enforces the policy on packages and cached model weights.

## Policy

| | Licenses |
|---|---|
| **Allowed** | MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-3-Clause, 0BSD, ISC, PSF-2.0, CNRI-Python, Zlib, BSL-1.0, HPND / MIT-CMU, CC0-1.0, Unlicense, public domain |
| **Allowed for model weights, with attribution** | CC-BY-4.0 (credited in `NOTICE.md`) |
| **Tolerated, used unmodified** | MPL-2.0 files inside transitive dependencies (`certifi`, `tqdm`; `pathspec` for the dev tools only). MPL-2.0 is file-level copyleft: it binds only changes to those files, and none are made. |
| **Tolerated, vendor runtimes** | Binaries that ship inside the PyTorch wheels or that torch pulls in (NVIDIA CUDA / cuDNN on Linux, Intel OpenMP / MKL), under their vendors' redistribution terms. GPU inference is not possible without them; they are used as distributed. |
| **Never** | GPL, LGPL, AGPL (in any version), non-commercial (CC-BY-NC, research-only), share-alike (CC-BY-SA), SSPL, unknown or unclear provenance |

Training data (the owner, 2026-11-15). Weights trained by others are judged by their weights
license. What they were trained on is the trainer's responsibility, but it is noted below where known,
so a legal review sees it. Data this project trains on itself must allow commercial use (Common
Voice: CC0-1.0). A "research only", non-commercial or share-alike set is never used for training
here, whatever license the resulting model would carry: the data's terms bind whoever trains on it.
Known cases:
- pyannote/speaker-diarization-community-1: the card names no training data. Its predecessor's
  segmentation paper (Plaquet & Bredin 2023) used meeting corpora that included CC BY-SA and LDC
  sets.
- BUT-FIT/Pandemonium (CC-BY-4.0 weights; stage speaker_stt, on by default for English conversation):
  trained on synthetic mixtures (LibriSpeech), YODAS2, NOTSOFAR-1 and AMI, from NVIDIA's
  parakeet-tdt-0.6b-v3.
- BUT-FIT/DiCoW_v3_3 (CC-BY-4.0 weights; stage speaker_stt's other backend, not used by default): trained on
  AMI, NOTSOFAR-1, LibriMix and synthetic LibriSpeech mixtures; noisy LibriMix uses WHAM! noise,
  which is CC BY-NC.
- Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual (Apache-2.0 weights; stage emotion, the voice): trained on
  RESD, Dusha, CAMEO (12 acted corpora in 7 languages, each under its own licence), IEMOCAP and ASVP-ESD.
  IEMOCAP is released by USC under its own agreement for research use.

A package also fails when its own metadata is permissive but what it ships or needs is
not (`DENY_CONTENT` in the checker): `soundfile` bundles libsndfile (LGPL-2.1), `av`
bundles an FFmpeg build with x264 / x265 (GPL), the `pythainlp` wheel ships CC-BY-SA
corpora, `nagisa`'s model was trained on BCCWJ without a redistribution grant.

Check:

```
python scripts/check_licenses.py              # this environment
python scripts/check_licenses.py --models     # plus the cached model cards
python -m pip install --dry-run --ignore-installed --quiet --report r.json ".[ml,cjk]"
python scripts/check_licenses.py --report r.json   # a full resolution, nothing installed
```

Last full check (2026-11-09, Windows x64, CPython 3.12 wheels): 114 packages for
core + `ml` + fugashi, none in violation; `certifi` and `tqdm` are the only tolerated ones.

## Python packages (direct dependencies)

| Package | License | Role |
|---|---|---|
| pydantic, typer, rich, pyyaml | MIT | schema, CLI |
| numpy, scipy | BSD-3-Clause | DSP |
| miniaudio | MIT (bindings); miniaudio / dr_libs / stb_vorbis public domain or MIT-0 | mp3 / wav / flac / Ogg Vorbis decoding |
| torch | BSD-3-Clause (+ vendor runtimes, see above) | inference (`ml`) |
| transformers | Apache-2.0 | Granite Speech, Qwen3-ASR, Whisper, Qwen3 forced aligner (`ml`) |
| accelerate | Apache-2.0 | models loaded straight onto the GPU (transformers' `device_map`) (`ml`) |
| psutil | BSD-3-Clause | pulled in by accelerate (`ml`) |
| pyannote.audio | MIT | diarization models other than the default one, which `audioanalizer/community.py` runs without it (`ml`) |
| silero-vad | MIT (code and weights) | voice activity (`ml`) |
| laya | Apache-2.0 | text sentiment (`ml`) |
| text2num | MIT | spelled numbers to digits after the Whisper fine-tunes (`ml`) |
| fugashi | MIT AND BSD-3-Clause (MeCab) | Japanese words (`cjk`) |
| unidic-lite | MIT (UniDic data BSD-3-Clause) | Japanese dictionary (`cjk`) |
| jieba | MIT | Chinese words (`cjk`) |
| pyarrow | Apache-2.0 | benchmark test sets in bench/ (`bench`, not used by the analyzer) |

pyannote.audio 4 also pulls in torchcodec (BSD-3-Clause), pyannoteai-sdk (MIT) and the
OpenTelemetry SDK (Apache-2.0; telemetry is switched off by `Config.apply_env`).

## Operating-system components

| Component | Terms | Role |
|---|---|---|
| Windows Media Foundation (mfplat, mfreadwrite) | part of Windows | mp4 / m4a / mov / wma / mkv decoding, the video → mp3 step, called through `ctypes` (`audioanalizer/winmf.py`). Nothing is bundled; Windows N editions need Microsoft's Media Feature Pack. |

No FFmpeg is used anywhere: a typical FFmpeg build on PATH is GPL (x264 / x265).

## Model weights

All weights are downloaded by the user (`scripts/download_models.py`) into the models
directory; none are redistributed with this project.

| Repo | License | Role |
|---|---|---|
| moondream/parakeet-ultra | CC-BY-4.0 | STT tier 1 (European languages) and the first pass of English conversation (`stt.target_speaker.first_pass_model`); attribution in `NOTICE.md` |
| ibm-granite/granite-speech-5.0-470m-turboctc | Apache-2.0 | reads tier 1's clips a second time (`stt.second_readers`; en de es fr it) |
| nvidia/canary-1b-v2 | CC-BY-4.0 | reads tier 1's clips a second time (`stt.second_readers`; 16 smaller European languages); attribution in `NOTICE.md` |
| nvidia/stt_{ar,be,hy,ka,kk_ru,uz}_fastconformer_hybrid_large(_pc, _pc_v1.0) | CC-BY-4.0 | STT of Arabic, Belarusian, Armenian, Georgian, Kazakh and Uzbek; attribution in `NOTICE.md` |
| AI4Bharat/IndicConformerASR (GitHub) `indicconformer_stt_multi_hybrid_rnnt_600m` | MIT | STT of as bn gu hi kn ml mr ne or pa ta te ur; attribution in `NOTICE.md`. Its card does not name its training data; the weights' licence is what counts here. Its archive at AI4Bharat's own store needs no account (the copy on Hugging Face is gated) |
| hf-audio/omniasr-ctc-1b-v2 | Apache-2.0 | STT of files in am ha jv km lb ln lo mi mn my ps sd sn so tg yo; attribution in `NOTICE.md`. Meta's weights in safetensors; the network is this project's own code (the package omnilingual-asr is not used: below) |
| Horizon-Labs/punctuation-restoration-base | Apache-2.0 | sentence marks in the text of models that write none (`stt.marks_model`); attribution in `NOTICE.md` |
| third-intelligence/Haas-ja-v1.0 | Apache-2.0 | STT of Japanese |
| nectec/Pathumma-parakeet-rnnt-th-0.6b | CC-BY-4.0 | STT of Thai; attribution in `NOTICE.md`. Its card does not name its training data yet; the weights' licence is what counts here |
| Reson8/Rumble-2-Flash | Apache-2.0 | STT of af el fa gl is mk ms mt sr tl tr, and drafts for tier 3 (`stt.draft_model`) |
| ibm-granite/granite-speech-5.0-2b | Apache-2.0 | STT tier 2 (en fr de es pt ja) |
| Qwen/Qwen3-ASR-1.7B-hf | Apache-2.0 | STT tier 3 (30 languages) |
| KlangAI/pianissimo-da, KlangAI/pianissimo-sv | CC-BY-4.0 | STT of Danish and of Swedish files; attribution in `NOTICE.md` |
| ahdrage/norwegian-parakeet | CC-BY-4.0 | STT of Norwegian files; attribution in `NOTICE.md`. Its card leaves two sources of its training data open (a mirror of NST without a licence tag, the terms of Stortinget's recordings); the weights' licence is what counts here |
| turkish-sa-asr/bitig-large-v1.0 | Apache-2.0 | STT of Turkish files; its NOTICE in `NOTICE.md` |
| ivrit-ai/whisper-large-v3 | Apache-2.0 | STT of Hebrew files; attribution in `NOTICE.md` |
| openai/whisper-large-v3 | Apache-2.0 | STT tier 4 (everything else) |
| openai/whisper-large-v3-turbo | MIT | optional first pass of English conversation (`stt.target_speaker.first_pass_backend: whisper`) |
| Qwen/Qwen3-ForcedAligner-0.6B-hf | Apache-2.0 | word timings |
| pyannote/speaker-diarization-community-1 | CC-BY-4.0 | diarization (gated; attribution in `NOTICE.md`) |
| BUT-FIT/Pandemonium | CC-BY-4.0 | speaker-attributed English STT for conversation (`stt.target_speaker`; attribution in `NOTICE.md`) |
| nvidia/parakeet-tdt-0.6b-v3 | CC-BY-4.0 | its tokenizer only, whose pieces Pandemonium writes (attribution in `NOTICE.md`) |
| BUT-FIT/DiCoW_v3_3 | CC-BY-4.0 | speaker-attributed English STT for conversation (`stt.target_speaker.backend: dicow`; attribution in `NOTICE.md`) |
| speechbrain/lang-id-voxlingua107-ecapa | Apache-2.0 | spoken language ID (run by the in-house ECAPA port) |
| Jzuluaga/accent-id-commonaccent_ecapa | MIT | English accent ID |
| convaiinnovations/laya-multilingual | Apache-2.0 | text sentiment |
| Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual | Apache-2.0 | voice emotion, 7 labels, any language (`emotion.voice_model`; attribution in `NOTICE.md`). Loaded without its repo's code: the encoder as transformers' Wav2Vec2Model, the head read from its safetensors |
| Horizon-Labs/multilingual-emotions-base | Apache-2.0 | text emotion, the 28 GoEmotions labels in 36 languages (`emotion.text_model`; attribution in `NOTICE.md`) |
| MIT/ast-finetuned-audioset-10-10-0.4593 | BSD-3-Clause | audio events: laughter, applause, music ... (`audio_events`; attribution in `NOTICE.md`) |
| jrgillick/laughter-detection `resnet_with_augmentation` (GitHub, pinned commit) | MIT | conversational laughter (`audio_events.laughter_backend`; attribution in `NOTICE.md`) |
| Silero VAD (inside the silero-vad package) | MIT | voice activity |

### Fine-tuned here (`scripts/finetune`, trained on the second PC and on Google Cloud)

Made by this project from the weights above and Common Voice 27 (CC0-1.0, downloaded by
the owner from the Mozilla Data Collective, whose terms forbid trying to identify the
speakers; the audio is never redistributed), and the emotion models from the sets in their rows.
Plugged in by `configs/finetuned.yaml`.

| Folder (in the models directory) | Made from | Role |
|---|---|---|
| `finetuned/whisper-large-v3-full-<lang>-r32` | openai/whisper-large-v3 (Apache-2.0) with a LoRA adapter folded in; changed weights, so Apache-2.0 §4(b) applies: the folder's `FINETUNED.md` says how they were changed | `stt.per_language_models` |
| `finetuned/lid-*` | speechbrain/lang-id-voxlingua107-ecapa (Apache-2.0), a retrained classifier head | `language_id.model` |
| `finetuned/accent-en-*` | Jzuluaga/accent-id-commonaccent_ecapa (MIT), the whole model fine-tuned | `text.accent_model` |
| `finetuned/accent-<lang>-n1` (fr, de, es) | the same model (MIT), trained whole with a new classifier head for that language's label set (`ecapa_head.ACCENT_RULES_BY_LOCALE`), plus `calibration.json` | `text.accent_models` |
| `emo-voice-v1` (second PC: `E:\aa-emo\models`) | openai/whisper-large-v3 (Apache-2.0) and facebook/w2v-bert-2.0 (MIT) encoders, unchanged (float16 copies), with heads trained here (`ops/msi/tests/opt/emo_heads.py`) on BERSt, emoUERJ, Hi,KIA, SUBESCO, MESD, Emozionalmente, Oréau (CC-BY-4.0, credited in `NOTICE.md`), CSEMOTIONS (Apache-2.0), Thorsten emotional and EmoDB (CC0-1.0) | `emotion.voice_model` (`finetuned.yaml`'s until `emo-voice-v2`) |
| `emo-voice-v2` (second PC: `E:\aa-emo\models`) | `emo-voice-v1` with a second speaker head per encoder, trained on the same sets and on 6,253 utterances of 58 AMI Meeting Corpus training meetings (CC-BY-4.0, credited in `NOTICE.md`) labelled by `emo-text-v1`; its `SOURCE.txt` says how | `emotion.voice_model` in `finetuned.yaml` |
| `emo-text-v1` (second PC: `E:\aa-emo\models`) | Horizon-Labs/multilingual-emotions-base (Apache-2.0) fine-tuned whole on GoEmotions, GoEmotions-Korean, go-emotions-multilingual (Apache-2.0), KOTE (MIT) and Universal Joy (CC-BY-4.0, credited in `NOTICE.md`); changed weights, so Apache-2.0 §4(b) applies: its `SOURCE.txt` says how | `emotion.text_model` |
| `finetuned/spk-ft1/embedding.bin` | pyannote/speaker-diarization-community-1's speaker-embedding network (WeSpeaker ResNet34, CC-BY-4.0) fine-tuned whole (`ops/msi/tests/opt/spk_train.py`, run 1 of 2026-12-01) on the AMI Meeting Corpus's 58 training meetings (CC-BY-4.0) and the acted emotion sets BERSt, emoUERJ, Hi,KIA, SUBESCO, Emozionalmente, Oréau (CC-BY-4.0), CSEMOTIONS (Apache-2.0) and EmoDB (CC0-1.0), speakers as each set names them; changed weights, so CC-BY-4.0's indication of changes applies (`NOTICE.md`). Common Voice and Basis are not used (their terms forbid identifying speakers). The PLDA and segmentation stay community-1's | `diarization.embedding_weights`, with `diarization.vbx_fb` 0.6 |

## Data

| File | License | Role |
|---|---|---|
| `data/lexicons/*.json` | this project | fillers, backchannels, question / correction markers, keyword stopwords, rate norms |
| PyThaiNLP `words_th.txt` (v5.4.0) | CC0-1.0 | Thai word list for `audioanalizer/text/thai.py`, downloaded into the models directory |

Emotion data (the owner, 2026-11-26): sets that allow commercial use are trained on (the rows of `emo-voice-v1`,
`emo-voice-v2` and `emo-text-v1` above); MELD (audio and transcripts of the TV series Friends), EmoryNLP (Friends transcripts)
and XED (film subtitles) are used only to measure, never trained on and never redistributed, the material being
the shows' rights holders'; sets under non-commercial, research-only, share-alike or gated terms are not used at
all. Dusha is not used: its licence could not be read.

## Removed, and why

| Was | Problem | Now |
|---|---|---|
| ffmpeg / ffprobe on PATH | common builds are GPL (x264 / x265) | miniaudio + Windows Media Foundation |
| mutagen | GPL-2.0-or-later | `audioanalizer/mediainfo.py` (own tag readers) |
| librosa | pulls in soxr (LGPL-2.1) | unused; scipy |
| torchaudio as a direct dependency | unused | still installed by pyannote (BSD-2-Clause) |
| faster-whisper | PyAV bundles FFmpeg (GPL build) | transformers Whisper |
| speechbrain | imports soundfile (libsndfile, LGPL-2.1) | `audioanalizer/ecapa.py`, an inference-only port of its Apache-2.0 code |
| pyannote.audio for the default diarization | 3 to 4 s of imports a run (no license problem) | `audioanalizer/community.py`, an inference-only re-implementation (code under MIT, Apache-2.0 and BSD-2-Clause: `NOTICE.md`) |
| omnilingual-asr | kenlm (LGPL-2.1), no Windows support | `pipeline/stages/omniasr.py`, an inference-only network of this project's own for the Apache-2.0 weights of its CTC model |
| nagisa | model trained on BCCWJ (no redistribution grant) | fugashi + unidic-lite pre-segmentation |
| pythainlp | wheel ships CC-BY-SA corpora | `audioanalizer/text/thai.py` + the CC0 word list |
| qwen-asr | pins transformers 4.57, pulls soynlp (LGPL / GPL) | transformers `-hf` checkpoints |
