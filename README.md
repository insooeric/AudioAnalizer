# AudioAnalizer

One mp3 of a multi-speaker conversation in. One JSON with every measurement we can
compute locally out. No cloud calls, no LLM in this stage.

Stage 2 (criteria-based judgement of the main speaker(s)) consumes the JSON and is
out of scope for this package. The output contract is `schema/SCHEMA.md` (v0.3.0).

## Layout

```
schema/                 JSON example, JSON Schema, human-readable schema notes
configs/                default.yaml (all models), model_free.yaml (no models)
scripts/download_models.py  fetch / check the models (run once, on Wi-Fi)
scripts/second_pc/      run the analysis on the MSI over SSH (analyze_on_msi.ps1)
src/audioanalizer/
  schema/output.py      Pydantic models (the contract)
  config.py             Runtime config (models, device, thresholds)
  media.py              decoding (miniaudio; Media Foundation for mp4 etc.), video -> mp3
  mediainfo.py          container sniffing, tags, mp3 bitrate (no mutagen)
  winmf.py              Windows Media Foundation through ctypes (no FFmpeg)
  ecapa.py              ECAPA-TDNN inference (language / accent ID) on torch alone
  dsp.py                numpy / scipy signal processing (levels, f0, loudness, spectra)
  voice_quality.py      jitter, shimmer, HNR, formants (Praat definitions, no Praat)
  text/                 tokenizer, syllable counters, lexicons, Laya sentiment
  pipeline/base.py      Stage interface + shared context
  pipeline/runner.py    Runs stages in order, assembles the result
  pipeline/stages/      One module per stage
  evaluation/           WER / CER / cpWER / DER and text normalisers (used by bench/)
  separation.py         overlapped-speech separation, NMF + pitch, numpy / scipy only (bench/ only, not in the pipeline)
  cli.py                `audioanalizer analyze file.mp3 -o out.json`
bench/                  benchmarks against public test sets and published systems (RESULTS.md)
data/lexicons/          Per-language fillers, backchannels, corrections, questions, stopwords
tests/                  offline tests on synthetic audio (no model, no network)
```

## Pipeline (Stage 1)

```
ingest -> vad -> audio_quality -> diarization -> language_id -> stt -> align
       -> prosody -> interaction -> text_metrics -> main_speaker -> assemble
```

Every stage reads from and writes to a shared `Context` and declares what it reads
and provides; the runner checks the order.

STT is routed per piece of speech by language, with no file-level language: IBM Granite
Speech 5.0 2B (en fr de es pt ja) -> Qwen3-ASR 1.7B (30 languages incl. ko zh) -> Whisper
large-v3 (anything else). English -> Korean -> English runs Granite -> Qwen3-ASR ->
Granite; mixed Korean / English speech goes to Qwen3-ASR. Words from Granite / Qwen3-ASR
are timed by the Qwen3 forced aligner, and so are Whisper's in the aligner's 11 languages
(Whisper's own word starts run early). Details: "STT routing" in `schema/SCHEMA.md`. `assemble` turns the context into
`AnalysisOutput` (see `schema/output.py`). Every model backend is loaded lazily and
has a model-free fallback, so a missing model degrades a metric to `null` (with a
warning) instead of failing the run.

## Setup

Schema, CLI and the model-free pipeline run on any Python >= 3.11. For the `ml` extra
use Python 3.11-3.13: laya supports 3.10-3.13, and torch / pyannote wheels lag behind
new Python releases (check before using 3.14). No FFmpeg: mp3 / wav / flac / Ogg Vorbis
are decoded by miniaudio everywhere; mp4 / m4a / mov / wma / mkv and video files go
through Windows Media Foundation, so they need Windows (N editions: install the Media
Feature Pack). Elsewhere, convert those to mp3 / wav / flac first.

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"            # schema + CLI + model-free pipeline
pip install -e ".[dev,ml]"         # full inference stack
pip install -e ".[dev,ml,cjk]"     # + word segmenters for ja / zh
```

Extras:

- `ml`: torch, transformers >= 5.13 (Granite Speech, Qwen3-ASR, Whisper, forced
  aligner), pyannote.audio 4.x, silero-vad, laya (text sentiment). Language
  and accent ID run SpeechBrain's ECAPA models through an in-house port
  (`audioanalizer/ecapa.py`); the speechbrain package is not installed.
- `cjk` (optional): fugashi + unidic-lite (Japanese words, POS and exact morae; also the
  word units the forced aligner gets for Japanese), jieba (Chinese). Without them these
  languages are counted per character, word-based metrics are `null`, and Japanese
  kanji are estimated at 2 morae each.
- Thai needs no package: `audioanalizer/text/thai.py` segments over PyThaiNLP's CC0
  word list (1.5 MB), which `scripts/download_models.py` fetches. Without it Thai is
  counted per character.

Voice quality (jitter, shimmer, HNR, formants) is computed in-house: praat-parselmouth
(GPL) is not used.

## Models (download once, on Wi-Fi)

```
.venv\Scripts\python scripts\download_models.py --list      # ids and sizes, nothing downloaded
.venv\Scripts\python scripts\download_models.py --only required
.venv\Scripts\python scripts\download_models.py --check     # what is cached and importable
```

- The model ids and the models dir come from the analyzer's config (`--config`, else
  the defaults; `--models-dir` overrides the folder), so the script fetches exactly what
  `analyze` loads, where it loads it from.
- The models dir defaults to `~/.cache/audioanalizer/models` (or
  `$AUDIOANALIZER_MODELS_DIR`), not the project folder: this checkout sits in OneDrive,
  which would upload ~15 GB of weights.
- `--check` also reports which packages are importable and exits 1 when a required
  one is missing. A download that is skipped or fails exits 1.
- A model counts as cached only when complete: a finished download is recorded in
  `<models_dir>/download_manifest.json`. Older downloads show as incomplete once; a
  re-run only re-checks them.
- Diarization uses `pyannote/speaker-diarization-community-1` (pyannote.audio 4.x,
  CC-BY-4.0, about 34 MB). It is gated: accept its terms on Hugging Face once and set
  `HF_TOKEN` before the download.
- STT tiers: `ibm-granite/granite-speech-5.0-2b` (~5.1 GB), `Qwen/Qwen3-ASR-1.7B-hf`
  (~4.1 GB), `Qwen/Qwen3-ForcedAligner-0.6B-hf` (~1.9 GB) and `openai/whisper-large-v3`
  (~3.1 GB: only the fp16 safetensors are fetched), all Apache-2.0, all on transformers.
  The `qwen-asr` package is not used (it pins transformers 4.57 and pulls soynlp, LGPL /
  GPL), nor faster-whisper (PyAV bundles a GPL FFmpeg build). Laya's multilingual
  weights are about 650 MB.
- An old `<models_dir>/faster-whisper/` folder (~3 GB) is no longer read and can be
  deleted by hand; so can `<models_dir>/speechbrain/` (ECAPA now reads the HF cache).
- The Thai word list (1.5 MB, CC0) is an optional item of its own.

At runtime `offline: true` (default) sets `HF_HUB_OFFLINE=1` and points every cache
(Hugging Face, pyannote) at the models dir, and pyannote telemetry is switched off, so
nothing is fetched and no third-party service is called.

## Running without any models

`configs/model_free.yaml` (or `Config.model_free()`) runs the acoustic tier only:
energy VAD, MFCC + Ward-clustering diarization, prosody, voice quality, arousal,
interaction metrics, main-speaker ranking. No transcript, so `speakers[].delivery` and
`speakers[].content` are `null` and `language_support[].tier_reached == "acoustic"`.

```
.venv\Scripts\audioanalizer analyze meeting.mp3 -c configs\model_free.yaml -o out.json
```

The model-free diarizer assigns every moment to one speaker, so overlap and
interruptions are `null` (warning `OVERLAP_NOT_MEASURED`). It separates voices by
timbre; a speaker whose voice changes a lot (much higher and louder) can come out as an
extra speaker. pyannote has neither limitation.

## Video input (mp4 and other containers)

A file with a video stream, such as an mp4 downloaded from YouTube, is accepted as
is (on Windows). Its audio track is converted to a temporary 320 kbps mp3 with
Windows' own MP3 encoder (32 / 44.1 / 48 kHz; other rates are resampled), the mp3 is analyzed
like any other, and the frames are ignored. `input.audio_extraction` in the JSON
records the conversion. Add `--keep-mp3` to save the mp3:

```
.venv\Scripts\audioanalizer analyze talk.mp4 -c configs\model_free.yaml -o out.json --keep-mp3 talk.mp3
```

## Analyzing on the second PC (MSI)

The laptop's venv has no ML stack and no weights; the MSI (`ssh msi`) has both (venv
`D:\AudioAnalizer\.venv`, models `D:\aa-models`, pyannote included). From the laptop:

```
powershell -ExecutionPolicy Bypass -File scripts\second_pc\analyze_on_msi.ps1 "C:\Videos\talk.mp4"
```

- It copies this checkout's code to the MSI (reinstalling the package there only when
  `pyproject.toml` changed), copies the input, runs `audioanalizer analyze` on the MSI's
  GPU and writes `talk.analysis.json` next to the input.
- `-KeepMp3` also brings back the mp3 extracted from a video (`talk.mp3`), `-Output`
  names the JSON, `-Config configs\model_free.yaml` runs without models, `-NoSync`
  skips the code copy. Inputs and outputs stay on the MSI in `D:\aa-runs\<time>\`.
- Speed: a 14-minute meeting video took 12 minutes (STT 8.5, diarization 2.2, the rest
  about 1). The MSI's RTX 3060 Laptop throttles at 88 °C (SM clock 210-1050 of 2100 MHz
  under load), so better cooling (a stand, clean fans, the vendor's fan boost mode) makes
  it several times faster.
- YouTube downloads: mp4 (H.264 + AAC) or m4a work, e.g. `yt-dlp -f "ba[ext=m4a]/b[ext=mp4]"`.
  WebM / Opus goes through Windows' Web Media Extensions (installed on both PCs) but has
  not been tried; if it fails to decode, download the m4a instead.

## Tests

```
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check .
```

The tests run offline on synthetic speech (`tests/synth.py`); the end-to-end test runs
under a guard that fails on any network socket. Model backends are tested with fake
modules.

## Licenses

Only MIT / Apache-2.0 / BSD-style code, models and data (CC-BY-4.0 for the pyannote
weights, credited). No GPL, LGPL or non-commercial component, and no FFmpeg. The policy
and the full inventory are in `LICENSES.md`, the attributions in `NOTICE.md`.

```
.venv\Scripts\python scripts\check_licenses.py            # installed packages
.venv\Scripts\python scripts\check_licenses.py --models   # plus the cached model cards
```

## Quality target

The STT + diarization layer inside this pipeline (the part that plays the role
ElevenLabs Scribe plays, without using Scribe) must beat Scribe on WER and DER.
The analysis layers above it have no Scribe equivalent. The benchmark harness is
`bench/` (method: [bench/README.md](bench/README.md), all numbers and caveats:
[bench/RESULTS.md](bench/RESULTS.md)).

Where it stands (2026-11-09, default config on the MSI's 6 GB GPU; samples of the Open
ASR Leaderboard test sets joined into 10-minute sessions; WER %):

| Set | This pipeline | Whisper large-v3, same harness | Qwen3-ASR 1.7B, leaderboard | Scribe v2, third party |
|---|---|---|---|---|
| LibriSpeech clean | 1.14 | | 1.63 | |
| LibriSpeech other | 3.26 (session) | 3.90 | 3.40 | 2.5 |
| AMI (utterances) | 12.70 | 21.76 | 10.56 | 11.0 |
| Earnings-22 | 11.55 | 12.89 | 10.25 | 8.0 |
| VoxPopuli | 8.42 | | 6.35 | |

Ahead of Whisper large-v3 on every set measured in the same harness. Against Qwen3-ASR
(which the leaderboard puts level with Scribe v2 on average, 5.76 against 5.83): ahead on
LibriSpeech, about level on AMI and Earnings-22 once this harness's extra strictness is
allowed for (it scores Whisper 36 % worse than the leaderboard on AMI, 14 % on
Earnings-22), behind on VoxPopuli (8.42 against 6.35; Whisper large-v3's leaderboard
number is 9.54). Behind Scribe's third-party numbers on
Earnings-22 and LibriSpeech other. Not proven better than Scribe. No published Scribe number is
on the same sample; `bench/run_scribe.py` runs Scribe on exactly these sessions for
whoever holds an ElevenLabs key.

Other languages (FLEURS, 30 utterances each, so wide intervals): CER Korean 3.4, Chinese
9.6, Japanese 9.7; WER German 7.8, French 5.9, Spanish 10.1, Portuguese 12.7, Italian 11.6.
Whisper large-v3 alone does better than the Granite tier on Spanish (6.2) and German
(4.1), both with paired intervals clear of zero: routing those languages to Granite is
a choice to revisit on more data. Scribe v2's published averages for these languages are
2.3-3.3 % (over FLEURS, Common Voice and MLS), well below either.

A quiet voice right after a loud one used to be dropped by the VAD (Silero's recurrent
state); a second VAD pass over the long silences, now on by default, fixed it (FLEURS
Japanese CER 14.4 -> 9.7, a few seconds added on AMI meetings, almost no false alarms).
Routing Japanese to Qwen3-ASR instead of Granite would take it to 6.4 (paired interval
clear of zero); the default is unchanged, pending the owner's decision.

Whole AMI meetings (Mix-Headset, diarization included; cpWER with the best speaker
mapping; DER on 10 ms frames against the reference words, overlap scored):

| Input | WER | cpWER | DER (collar 0 / 0.25 s) | Run time |
|---|---|---|---|---|
| AMI ES2004a, 17.5 min | 0.182 | 0.218 | 0.188 / 0.113 | 14.0 min |
| AMI IS1009a, 14.0 min | 0.225 | 0.272 | 0.196 / 0.116 | 9.8 min |
| IS1009a as a YouTube-like mp4 (AAC 128 kbps), earlier routing | 0.216 | 0.271 | 0.197 / 0.121 | 12.0 min |

70-76 % of the deleted words are overlapped speech: one mixed channel is transcribed
once, so the quieter of two simultaneous talkers is mostly lost. Separating overlaps by
signal analysis (`audioanalizer.separation`, NMF on each speaker's solo speech) gains
about 3 dB but does not yet lower the WER on a real meeting (bench/RESULTS.md). The
same weakness shows on single utterances: steady pink noise at 10 dB SNR changes nothing
(LibriSpeech clean 1.01 -> 0.86 %), five background talkers at 5 dB cost eight points
(-> 8.92 %). Word starts are within 24-28 ms (median) of the reference.
Fine-tuning and training runs never run on the laptop: they go to the second PC (MSI,
reachable over Tailscale as `ssh msi`). This repo holds the data specs and recipes.
