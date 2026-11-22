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
- BUT-FIT/DiCoW_v3_3 (CC-BY-4.0 weights; stage speaker_stt, on by default for English conversation): trained on
  AMI, NOTSOFAR-1, LibriMix and synthetic LibriSpeech mixtures; noisy LibriMix uses WHAM! noise,
  which is CC BY-NC.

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
| pyannote.audio | MIT | diarization (`ml`) |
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
| ibm-granite/granite-speech-5.0-2b | Apache-2.0 | STT tier 1 (en fr de es pt ja) |
| Qwen/Qwen3-ASR-1.7B-hf | Apache-2.0 | STT tier 2 (30 languages) |
| openai/whisper-large-v3 | Apache-2.0 | STT tier 3 (everything else) |
| Qwen/Qwen3-ForcedAligner-0.6B-hf | Apache-2.0 | word timings |
| pyannote/speaker-diarization-community-1 | CC-BY-4.0 | diarization (gated; attribution in `NOTICE.md`) |
| BUT-FIT/DiCoW_v3_3 | CC-BY-4.0 | speaker-attributed English STT for conversation (`stt.target_speaker`; attribution in `NOTICE.md`) |
| speechbrain/lang-id-voxlingua107-ecapa | Apache-2.0 | spoken language ID (run by the in-house ECAPA port) |
| Jzuluaga/accent-id-commonaccent_ecapa | MIT | English accent ID |
| convaiinnovations/laya-multilingual | Apache-2.0 | text sentiment |
| MIT/ast-finetuned-audioset-10-10-0.4593 | BSD-3-Clause | audio events: laughter, applause, music ... (`audio_events`; attribution in `NOTICE.md`) |
| jrgillick/laughter-detection `resnet_with_augmentation` (GitHub, pinned commit) | MIT | conversational laughter (`audio_events.laughter_backend`; attribution in `NOTICE.md`) |
| Silero VAD (inside the silero-vad package) | MIT | voice activity |

### Fine-tuned here (`scripts/finetune`, trained on the second PC and on Google Cloud)

Made by this project from the weights above and Common Voice 27 (CC0-1.0, downloaded by
the owner from the Mozilla Data Collective, whose terms forbid trying to identify the
speakers; the audio is never redistributed). Plugged in by `configs/finetuned.yaml`.

| Folder (in the models directory) | Made from | Role |
|---|---|---|
| `finetuned/whisper-large-v3-full-<lang>-r32` | openai/whisper-large-v3 (Apache-2.0) with a LoRA adapter folded in; changed weights, so Apache-2.0 §4(b) applies: the folder's `FINETUNED.md` says how they were changed | `stt.per_language_models` |
| `finetuned/lid-*` | speechbrain/lang-id-voxlingua107-ecapa (Apache-2.0), a retrained classifier head | `language_id.model` |
| `finetuned/accent-en-*` | Jzuluaga/accent-id-commonaccent_ecapa (MIT), the whole model fine-tuned | `text.accent_model` |
| `finetuned/accent-<lang>-n1` (fr, de, es) | the same model (MIT), trained whole with a new classifier head for that language's label set (`ecapa_head.ACCENT_RULES_BY_LOCALE`), plus `calibration.json` | `text.accent_models` |

## Data

| File | License | Role |
|---|---|---|
| `data/lexicons/*.json` | this project | fillers, backchannels, question / correction markers, keyword stopwords, rate norms |
| PyThaiNLP `words_th.txt` (v5.4.0) | CC0-1.0 | Thai word list for `audioanalizer/text/thai.py`, downloaded into the models directory |

## Removed, and why

| Was | Problem | Now |
|---|---|---|
| ffmpeg / ffprobe on PATH | common builds are GPL (x264 / x265) | miniaudio + Windows Media Foundation |
| mutagen | GPL-2.0-or-later | `audioanalizer/mediainfo.py` (own tag readers) |
| librosa | pulls in soxr (LGPL-2.1) | unused; scipy |
| torchaudio as a direct dependency | unused | still installed by pyannote (BSD-2-Clause) |
| faster-whisper | PyAV bundles FFmpeg (GPL build) | transformers Whisper |
| speechbrain | imports soundfile (libsndfile, LGPL-2.1) | `audioanalizer/ecapa.py`, an inference-only port of its Apache-2.0 code |
| omnilingual-asr | kenlm (LGPL-2.1), no Windows support | Whisper tier |
| nagisa | model trained on BCCWJ (no redistribution grant) | fugashi + unidic-lite pre-segmentation |
| pythainlp | wheel ships CC-BY-SA corpora | `audioanalizer/text/thai.py` + the CC0 word list |
| qwen-asr | pins transformers 4.57, pulls soynlp (LGPL / GPL) | transformers `-hf` checkpoints |
