# AudioAnalizer

One mp3 of a multi-speaker conversation in. One JSON with every measurement we can
compute locally out. No cloud calls, no LLM in this stage.

Stage 2 (criteria-based judgement of the main speaker(s)) consumes the JSON and is
out of scope for this package. The output contract is `schema/SCHEMA.md` (v0.8.0).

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
  emotion.py            the trained emotion classifiers (voice, text), safetensors only, no repo code
  viewer.py             the offline HTML view of an analysis (`audioanalizer view out.json`)
  text/                 tokenizer, syllable counters, lexicons, Laya sentiment
  pipeline/base.py      Stage interface + shared context
  pipeline/runner.py    Runs stages in order, assembles the result
  pipeline/stages/      One module per stage
  evaluation/           WER / CER / cpWER / DER and text normalisers (used by bench/)
  separation.py         overlapped-speech separation, NMF + pitch, numpy / scipy only (bench/ only, not in the pipeline)
  cli.py                `audioanalizer analyze file.mp3 -o out.json`, `audioanalizer view out.json`
bench/                  benchmarks against public test sets and published systems (RESULTS.md)
data/lexicons/          Per-language fillers, backchannels, corrections, questions, stopwords
tests/                  offline tests on synthetic audio (no model, no network)
```

## Pipeline (Stage 1)

```
ingest -> vad -> audio_quality -> diarization -> language_id -> stt -> speaker_stt
       -> align -> prosody -> interaction -> audio_events -> emotion -> text_metrics
       -> main_speaker -> assemble
```

Every stage reads from and writes to a shared `Context` and declares what it reads
and provides; the runner checks the order.

STT is routed per piece of speech by language, with no file-level language, to the model
measured best for it (`bench/RESULTS.md`): Parakeet TDT 0.6B v3 (NVIDIA's, as Moondream's
`parakeet-ultra`) for English, Spanish, German, French, Italian, Portuguese and 19 more European
languages (in the first five IBM's Granite Speech TurboCTC reads the same audio, in
sixteen smaller ones NVIDIA's Canary 1B v2, and the two readings are made one, word by word the surer one's),
NVIDIA's FastConformers for Georgian, Uzbek, Armenian, Belarusian, Kazakh and Arabic, AI4Bharat's
IndicConformer for Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia,
Assamese, Nepali and Urdu, Third Intelligence's Haas for Japanese, NECTEC's Pathumma for Thai, Reson8's
Rumble-2-Flash for Greek, Turkish, Macedonian, Malay, Persian, Filipino, Afrikaans, Icelandic, Serbian,
Maltese and Galician, Qwen3-ASR 1.7B for Korean, Chinese and its other languages (Rumble-2-Flash drafts its text, of which it
then reads many tokens in a pass; where the two would write another token, what the two together give
the most is written), Whisper large-v3 for anything else. A Danish, a Swedish or a Norwegian file goes to
a Parakeet trained further on that language (KlangAI's pianissimo, norwegian-parakeet), a Turkish one to
Bitig, a Whisper trained further on Turkish, one in Hebrew to a Whisper trained further on that language
(ivrit.ai's), and a file in Amharic, Burmese, Hausa, Javanese, Khmer, Lao, Lingala, Luxembourgish, Mongolian,
Māori, Pashto, Shona, Sindhi, Somali, Tajik or Yoruba to Meta's omniASR CTC 1B (kept to the language's own
letters; its numbers are often wrong).
English -> Korean -> English runs Parakeet -> Qwen3-ASR -> Parakeet; mixed Korean / English
speech goes to Qwen3-ASR, mixed Japanese / English to IBM Granite Speech 5.0 2B, a mix of
Parakeet's languages to Parakeet. A piece of 4 s or less the
language-ID classifier places in a language the file shows nowhere else takes the language
of the speech around it when Whisper hears that language too, else another language the
file speaks that Whisper hears most (a longer one is only decoded in it, still checked); in a file of one
language that Qwen3-ASR, Rumble or a model of its own writes, up to 10 s nobody can place goes to that
model, and in one nearly all in it any two seconds and any piece language ID is sure of no other language
in (also the pieces of a Shona file both detectors hear as Swahili, of a Sindhi one as Punjabi or Urdu, of a
Hebrew one as Arabic). In a file whose question is which of some sister languages it is in (Spanish or Galician), Whisper hears
eight pieces of it, and the others where those are not alike. Qwen3-ASR and Rumble read clips cut at the pauses, with up to a second of the recording beside them;
the FastConformers, IndicConformer and omniASR clips cut at pauses of 1.9 s, with 2 s beside them (omniASR
writes a clip's ends, and its numbers in digits, where it hears more of the recording).
Any number of languages can alternate in one file. Where Whisper wrote far fewer
words for a chunk's speech than for the other chunks of its language, or next to none for
one stretch of it (it skips whole sentences inside its 30 s window), the chunk is decoded
again in shorter parts. Parakeet, the FastConformers, Haas and Pathumma time their own words, and
Rumble's are timed by the CTC head of its encoder (as are Qwen3-ASR's by Rumble's drafts, in the
languages the aligner lacks); words from Granite / Qwen3-ASR
are timed by the Qwen3 forced aligner, and so are Whisper's in the aligner's 11 languages
(Whisper's own word starts run early). Details: "STT routing" in `schema/SCHEMA.md`.
In English conversation (diarized speakers taking turns at least 10 times a minute, as in
meetings; not speeches) `speaker_stt` then transcribes each speaker on its own with Pandemonium,
the whole recording at once and overlapped speech included, and its words replace the first
pass's: on held-out ICSI meetings speaker-attributed WER 22.1 -> 15.8 %.
`audio_events` finds laughter, applause, cheering, music, coughs, crying and phone rings
(an AudioSet tagger on 10 s windows every 2 s; optionally laughter also from a
conversational-laughter detector, which finds a meeting's short chuckles but hears laughter in
speeches, so it is off by default), each with the speakers active during it and
whose turn it fell in; `speakers[].interaction.events_in_turns` counts the reactions to a
speaker's turns ("Audio events" in `schema/SCHEMA.md`). `emotion` gives the probability of
every emotion two trained classifiers know, for every segment, every word, every speaker and
the whole recording: a speech emotion classifier on the voice (7 labels, any language) and a
text emotion classifier on the transcript (the 28 GoEmotions labels, 36 languages, Korean
included); a word's are those of a window around it, 1.5 s of voice and 3 words of text either
side ("Emotion" in `schema/SCHEMA.md`). `configs/finetuned.yaml` uses this project's own
emotion models instead (`emo-voice-v2`: Whisper large-v3 and w2v-BERT 2.0 with heads trained
here, Ekman's six emotions and neutral, one speaker head also on AMI meetings labelled by the
text model; `emo-text-v1`: the text model fine-tuned further),
trained only on data that allows commercial use; their voice model reads each speaker against
their own usual voice, so how a person always sounds is not taken for an emotion (speaker
decoupling). Where the voice model's labels are those seven (`emo-voice-v2`'s are), a third,
`combined`, puts voice and text together as one distribution over them (the text's labels
grouped into Ekman's seven; `emotion.combined_voice_weight`), and a fourth, `fine`, splits each
of those seven into fifteen finer labels (anger / annoyance, fear / nervousness, joy /
excitement / amusement / relief / pride, sadness / disappointment, surprise / confusion, with
disgust and neutral as they are): by the text model's labels behind each, the speaker's own
prosodic arousal there and laughter heard there (`emotion.fine_labels`). `assemble` turns the context into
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
  which would upload ~20 GB of weights.
- `--check` also reports which packages are importable and exits 1 when a required
  one is missing. A download that is skipped or fails exits 1.
- A model counts as cached only when complete: a finished download is recorded in
  `<models_dir>/download_manifest.json`. Older downloads show as incomplete once; a
  re-run only re-checks them.
- Diarization uses `pyannote/speaker-diarization-community-1` (CC-BY-4.0, about 34 MB), run by
  `audioanalizer/community.py` without pyannote.audio's package (`diarization.own_code: false`,
  or another model: pyannote.audio 4.x). It is gated: accept its terms on Hugging Face once and
  set `HF_TOKEN` before the download.
- STT tiers: `moondream/parakeet-ultra` (~1.3 GB, CC-BY-4.0, attribution in `NOTICE.md`),
  `nvidia/canary-1b-v2` (~3.9 GB, kept as 2 GB) and six FastConformers (ar be hy ka kk uz, ~0.5 GB each), both
  NVIDIA's and CC-BY-4.0 too, AI4Bharat's IndicConformer (~2.5 GB, kept as 1.3 GB; MIT),
  `hf-audio/omniasr-ctc-1b-v2` (~3.9 GB, kept as 2 GB; Apache-2.0),
  `Horizon-Labs/punctuation-restoration-base` (~1.3 GB, Apache-2.0: the sentence marks of the models that write
  none), `third-intelligence/Haas-ja-v1.0` (~1.2 GB), `nectec/Pathumma-parakeet-rnnt-th-0.6b` (~2.5 GB,
  CC-BY-4.0, attribution in `NOTICE.md`), `Reson8/Rumble-2-Flash`
  (~1.4 GB), `ibm-granite/granite-speech-5.0-470m-turboctc` (~1 GB),
  `ibm-granite/granite-speech-5.0-2b` (~5.1 GB), `Qwen/Qwen3-ASR-1.7B-hf`
  (~4.1 GB), `Qwen/Qwen3-ForcedAligner-0.6B-hf` (~1.9 GB), `turkish-sa-asr/bitig-large-v1.0` (~3.1 GB) and
  `openai/whisper-large-v3` (~3.1 GB: only the fp16 safetensors are fetched), the last eight Apache-2.0;
  `ivrit-ai/whisper-large-v3` (~6.2 GB, its weights in fp32; Apache-2.0);
  `KlangAI/pianissimo-da` and `-sv` (~2.5 GB each) and `ahdrage/norwegian-parakeet` (~2.5 GB), CC-BY-4.0
  (attribution in `NOTICE.md`).
- Speaker-attributed English STT: `BUT-FIT/Pandemonium` (~2.8 GB, CC-BY-4.0, attribution in
  `NOTICE.md`), Parakeet's encoder conditioned on the diarization, read by
  `pipeline/stages/pandemonium.py`; its model code is never fetched, its one weights file only as
  tensors (the download script turns it into safetensors). `stt.target_speaker.backend: dicow`
  (`BUT-FIT/DiCoW_v3_3`, ~3.4 GB, CC-BY-4.0) is the one before it.
  The `qwen-asr` package is not used (it pins transformers 4.57 and pulls soynlp, LGPL /
  GPL), nor faster-whisper (PyAV bundles a GPL FFmpeg build). Laya's multilingual
  weights are about 650 MB.
- An old `<models_dir>/faster-whisper/` folder (~3 GB) is no longer read and can be
  deleted by hand; so can `<models_dir>/speechbrain/` (ECAPA now reads the HF cache).
- The Thai word list (1.5 MB, CC0) is an optional item of its own.
- Audio events use `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3-Clause, ~350 MB; only
  the safetensors copy of its weights is fetched) and, when `audio_events.laughter_backend`
  is `jrgillick` (off by default), the checkpoint of
  jrgillick/laughter-detection (MIT, ~10 MB), fetched from a pinned commit, checked against
  its SHA-256, unpickled with torch's weights-only loader and stored as safetensors.
- Emotion uses `Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual` (voice, Apache-2.0,
  ~1.3 GB) and `Horizon-Labs/multilingual-emotions-base` (text, Apache-2.0, ~1.3 GB); only the
  root safetensors, configs and the text model's `thresholds.json` are fetched, not their
  quantized copies, ONNX files or code. Both load with `trust_remote_code=False`. The
  fine-tuned config's own emotion models (`emo-voice-v2`, 2.3 GB; `emo-text-v1`, 0.6 GB) are
  local folders made on the second PC, not downloaded; LICENSES.md lists what they were
  trained on.

At runtime `offline: true` (default) sets `HF_HUB_OFFLINE=1` and points every cache
(Hugging Face, pyannote) at the models dir, and pyannote telemetry is switched off, so
nothing is fetched and no third-party service is called.

## Viewing an analysis (emotion)

```
.venv\Scripts\audioanalizer view out.json
```

writes `out.html` beside the JSON: one self-contained page (no network) with the recording's
and each speaker's emotion mix (voice, text, and the two combined where there is a combined,
with its fifteen finer labels), emotion over time per speaker, and the transcript with every
word coloured by its most probable fine, combined, voice or text emotion. Hovering a
word shows all its probabilities (labels at or over the text model's own thresholds in bold).

To listen, the page needs the audio: the analysed file beside the JSON, `--audio file.mp3`, or
"Open audio" on the page. The emotion timeline's panel then holds the player (play / pause,
time, who is speaking now and their emotion, speed), and the timeline is its position bar. A
click on a word or on a timeline lane plays from there, a drag along the lanes moves through
the recording, a segment's ▶ plays that segment, a speaker's "Listen to ... only" plays just
their segments one after another, and the word and segment being spoken are outlined while the
transcript, in a box of its own that fits under the timeline on one screen, scrolls to them
without moving the page (space plays or pauses, the arrow keys skip 5 s). Open the HTML file
itself: a plain web server such as `python -m http.server` does not let the browser skip in
the audio. Another JSON can be opened from the page itself.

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
- Speed: the MSI's RTX 3060 Laptop throttles at 88 °C with the default fan settings (SM
  clock 210-1050 of 2100 MHz under load). A 14-minute meeting video then took 12 minutes
  (STT 8.5, diarization 2.2, the rest about 1).
  - With Dragon Center's Extreme Performance mode and Cooler Boost (fans on full), the GPU
    holds about 1340 MHz at 87 °C.
  - The 14-minute AMI meeting IS1009a then takes 4.9 minutes, and the 17.5-minute ES2004a
    takes 9.5.
  - Cooler Boost is loud. Turn it on before long runs.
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

**Where it stands (2026-11-25, the MSI's 6 GB GPU; 100 to 300 utterances a set, joined into
10-minute sessions; WER %, CER for Japanese, Korean and Chinese).** The same utterances on every
version; the whole table, with intervals, 19 more languages, what got worse and the caveat that
these samples also chose the models: "The default now" in [bench/RESULTS.md](bench/RESULTS.md).

| Set | 2026-11-16 | Now | Seconds 2026-11-16 -> now |
|---|---|---|---|
| English: LibriSpeech clean / other | 1.16 / 3.23 | 1.39 / 3.04 | 959 -> 45 |
| English: AMI / Earnings-22 | 12.27 / 12.61 | 9.25 / 9.36 | 669 -> 44 |
| English: GigaSpeech / SPGISpeech | 10.25 / 3.52 | 9.02 / 3.72 | 589 -> 44 |
| English: VoxPopuli / FLEURS | 7.20 / 6.93 | 5.59 / 5.32 | 766 -> 58 |
| English, all eight (20,564 words) | 6.10 | **5.07** | 2,984 -> 191 |
| German, FLEURS / VoxPopuli | 6.20 / 11.82 | 5.19 / 9.56 | 999 -> 44 |
| Spanish, FLEURS / VoxPopuli | 5.09 / 7.81 | 4.26 / 5.73 | 1,101 -> 61 |
| French, FLEURS / VoxPopuli | 8.57 / 13.35 | 5.84 / 12.21 | 817 -> 43 |
| Italian, FLEURS / VoxPopuli | 5.75 / 19.59 | 4.68 / 16.43 | 1,237 -> 34 |
| Portuguese, Galician | 5.73, 15.71 | 5.40, 11.90 | 869 -> 46 |
| Japanese, Korean, Chinese (CER) | 6.29, 3.42, 6.05 | 5.49, 2.26, 4.95 | 1,212 -> 89 |
| Georgian, Tamil | 79.57, 54.93 | 16.94, 25.01 | 11,524 -> 27 |
| All 23 sets (61,812 words) | 10.93 | **7.10** | 20,744 -> 535 |
| AMI meeting EN2002a, 36 min: WER / cpWER | 29.20 / 23.36 | 23.62 / 23.43 | 1,552 -> 56 |
| AMI meeting EN2002b, 30 min | 28.39 / 23.07 | 21.52 / 20.94 | 1,244 -> 46 |
| AMI meeting TS3003a, 25 min | 18.93 / 19.72 | 13.69 / 15.82 | 670 -> 38 |

Against Scribe v3 on the one meeting excerpt both transcribed (EN2002b-5m, 1,144 words): WER
29.63 against its 33.39, cpWER 28.93 against 34.09. On Korean read speech (FLEURS) Scribe is
ahead: CER 1.66 against 2.26. Neither is enough to say which is better in general.

### Every language: accuracy %

**2026-11-26, the default (arm new99zm), FLEURS test, 100 read utterances a language.** Accuracy is 100 minus
the word error rate (WER), or minus the character error rate (CER) for Japanese, Korean, Chinese, Cantonese, Thai,
Lao, Burmese and Khmer, which put no spaces between words. Each language's utterances (drawn at random from FLEURS's
test split, seed 0; Icelandic's split gave 46) were joined into 10-minute sessions and run through the whole pipeline
(VAD, language ID, routing, the model chosen) on the MSI's 6 GB GPU. 31 languages come from the 23-set suite above and
its 19 more European languages (2026-11-25), 34 from the same evening's run of each language's own model (arm
new99zk, which differs from the default only on files a few seconds long and on Croatian), and 20 were measured on
2026-11-26. Intervals, word counts and the models each piece went to: "Every language" in
[bench/RESULTS.md](bench/RESULTS.md).

Read it with care:

- **It is read speech.** FLEURS is Wikipedia sentences read aloud, one at a time. Conversation is harder: English is
  94.7 % here, 90.7 % on AMI meeting utterances and 76 to 86 % on whole AMI meetings (the table above).
- **How many speakers.** FLEURS gives no speaker IDs, only gender, so how many different people read a language's
  100 recordings is not known. Each sentence is read by up to three people, and FLEURS's test speakers are not in
  its training split. The 100 recordings hold about 1,000 to 3,100 words (Thai 12,500 characters); the gender split
  varies (Korean 67 male / 33 female, German all male, Arabic all female).
- **100 utterances give intervals of about ±1.5 to 6 points** (Afrikaans 77.0 %: 73.1 to 80.8).
- **The samples also chose the models.** For many languages the route was picked on these same utterances, so the
  numbers are a little optimistic.
- 27 languages are at 90 % or more, 32 at 80 to 90 %, 16 at 70 to 80 % and 10 below 70 %.

| Language | Code | Read by | Error | Accuracy |
|---|---|---|---|---|
| Afrikaans | af | Rumble-2-Flash | WER 22.97 | **77.0 %** |
| Amharic | am | omniASR CTC 1B | WER 32.83 | **67.2 %** |
| Arabic | ar | NVIDIA FastConformer (ar) | WER 8.88 | **91.1 %** |
| Armenian | hy | NVIDIA FastConformer (hy) | WER 12.45 | **87.5 %** |
| Assamese | as | IndicConformer 600M | WER 20.21 | **79.8 %** |
| Azerbaijani | az | Whisper large-v3 | WER 21.89 | **78.1 %** |
| Belarusian | be | NVIDIA FastConformer (be) | WER 13.54 | **86.5 %** |
| Bengali | bn | IndicConformer 600M | WER 15.47 | **84.5 %** |
| Bosnian | bs | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 12.79 | **87.2 %** |
| Bulgarian | bg | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 9.84 | **90.2 %** |
| Burmese | my | omniASR CTC 1B | CER 13.55 | **86.5 %** |
| Cantonese | yue | Qwen3-ASR 1.7B | CER 19.35 | **80.6 %** |
| Catalan | ca | Whisper large-v3 | WER 7.24 | **92.8 %** |
| Cebuano | ceb | Rumble-2-Flash (heard as Filipino) | WER 24.98 | **75.0 %** |
| Chinese (Mandarin) | zh | Qwen3-ASR 1.7B | CER 4.95 | **95.0 %** |
| Croatian | hr | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 8.68 | **91.3 %** |
| Czech | cs | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 10.31 | **89.7 %** |
| Danish | da | pianissimo-da (Parakeet) | WER 9.73 | **90.3 %** |
| Dutch | nl | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 6.44 | **93.6 %** |
| English | en | Parakeet TDT 0.6B v3 + Granite TurboCTC | WER 5.32 | **94.7 %** |
| Estonian | et | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 15.11 | **84.9 %** |
| Filipino | fil | Rumble-2-Flash | WER 13.05 | **87.0 %** |
| Finnish | fi | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 8.14 | **91.9 %** |
| French | fr | Parakeet TDT 0.6B v3 + Granite TurboCTC | WER 5.84 | **94.2 %** |
| Galician | gl | Rumble-2-Flash | WER 11.90 | **88.1 %** |
| Georgian | ka | NVIDIA FastConformer (ka) | WER 16.94 | **83.1 %** |
| German | de | Parakeet TDT 0.6B v3 + Granite TurboCTC | WER 5.19 | **94.8 %** |
| Greek | el | Rumble-2-Flash | WER 13.17 | **86.8 %** |
| Gujarati | gu | IndicConformer 600M | WER 15.95 | **84.0 %** |
| Hausa | ha | omniASR CTC 1B | WER 26.16 | **73.8 %** |
| Hebrew | he | ivrit.ai Whisper large-v3 | WER 20.97 | **79.0 %** |
| Hindi | hi | IndicConformer 600M | WER 11.12 | **88.9 %** |
| Hungarian | hu | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 13.95 | **86.0 %** |
| Icelandic | is | Rumble-2-Flash | WER 22.92 (46 utterances) | **77.1 %** |
| Indonesian | id | Qwen3-ASR 1.7B | WER 5.89 | **94.1 %** |
| Italian | it | Parakeet TDT 0.6B v3 + Granite TurboCTC | WER 4.68 | **95.3 %** |
| Japanese | ja | Haas-ja (Parakeet) | CER 5.49 | **94.5 %** |
| Javanese | jv | omniASR CTC 1B | WER 22.82 | **77.2 %** |
| Kannada | kn | IndicConformer 600M | WER 19.48 | **80.5 %** |
| Kazakh | kk | NVIDIA FastConformer (kk) | WER 10.63 | **89.4 %** |
| Khmer | km | omniASR CTC 1B | CER 16.27 | **83.7 %** |
| Korean | ko | Qwen3-ASR 1.7B | CER 2.26 | **97.7 %** |
| Lao | lo | omniASR CTC 1B | CER 25.33 | **74.7 %** |
| Latvian | lv | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 11.39 | **88.6 %** |
| Lingala | ln | omniASR CTC 1B | WER 19.65 | **80.3 %** |
| Lithuanian | lt | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 13.05 | **87.0 %** |
| Luxembourgish | lb | omniASR CTC 1B | WER 39.48 | **60.5 %** |
| Macedonian | mk | Rumble-2-Flash | WER 12.91 | **87.1 %** |
| Malay | ms | Rumble-2-Flash | WER 9.94 | **90.1 %** |
| Malayalam | ml | IndicConformer 600M | WER 28.41 | **71.6 %** |
| Maltese | mt | Rumble-2-Flash | WER 14.47 | **85.5 %** |
| Maori | mi | omniASR CTC 1B | WER 32.45 | **67.5 %** |
| Marathi | mr | IndicConformer 600M | WER 17.30 | **82.7 %** |
| Mongolian | mn | omniASR CTC 1B | WER 47.21 | **52.8 %** |
| Nepali | ne | IndicConformer 600M | WER 24.25 | **75.8 %** |
| Norwegian | nb | norwegian-parakeet | WER 10.22 | **89.8 %** |
| Occitan | oc | none of its own (heard as other languages) | WER 78.83 | **21.2 %** |
| Odia | or | IndicConformer 600M | WER 22.55 | **77.5 %** |
| Pashto | ps | omniASR CTC 1B | WER 42.54 | **57.5 %** |
| Persian | fa | Rumble-2-Flash | WER 17.62 | **82.4 %** |
| Polish | pl | Parakeet TDT 0.6B v3 | WER 7.76 | **92.2 %** |
| Portuguese | pt | Parakeet TDT 0.6B v3 | WER 5.40 | **94.6 %** |
| Punjabi | pa | IndicConformer 600M | WER 15.81 | **84.2 %** |
| Romanian | ro | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 7.89 | **92.1 %** |
| Russian | ru | Parakeet TDT 0.6B v3 | WER 8.11 | **91.9 %** |
| Serbian | sr | Rumble-2-Flash | WER 11.74 | **88.3 %** |
| Shona | sn | omniASR CTC 1B | WER 22.73 | **77.3 %** |
| Sindhi | sd | omniASR CTC 1B | WER 27.47 | **72.5 %** |
| Slovak | sk | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 8.79 | **91.2 %** |
| Slovenian | sl | Parakeet TDT 0.6B v3 + Canary 1B v2 | WER 16.68 | **83.3 %** |
| Somali | so | omniASR CTC 1B | WER 39.09 | **60.9 %** |
| Spanish | es | Parakeet TDT 0.6B v3 + Granite TurboCTC | WER 4.26 | **95.7 %** |
| Swahili | sw | Whisper large-v3 | WER 42.34 | **57.7 %** |
| Swedish | sv | pianissimo-sv (Parakeet) | WER 9.23 | **90.8 %** |
| Tajik | tg | omniASR CTC 1B | WER 16.40 | **83.6 %** |
| Tamil | ta | IndicConformer 600M | WER 25.01 | **75.0 %** |
| Telugu | te | IndicConformer 600M | WER 24.77 | **75.2 %** |
| Thai | th | Pathumma (Parakeet) | CER 7.12 | **92.9 %** |
| Turkish | tr | Bitig (Whisper large-v3) | WER 6.22 | **93.8 %** |
| Ukrainian | uk | Parakeet TDT 0.6B v3 | WER 6.79 | **93.2 %** |
| Urdu | ur | IndicConformer 600M | WER 14.57 | **85.4 %** |
| Uzbek | uz | NVIDIA FastConformer (uz) | WER 13.46 | **86.5 %** |
| Vietnamese | vi | Qwen3-ASR 1.7B | WER 9.87 | **90.1 %** |
| Welsh | cy | Whisper large-v3 | WER 36.54 | **63.5 %** |
| Yoruba | yo | omniASR CTC 1B | WER 55.62 | **44.4 %** |

Notes on single rows: Cantonese loses mostly to variant characters (羣 for 群, 温 for 溫), digits against numbers
written out, and 10 of its 100 utterances partly sent to the Thai model. Occitan has no model of its own; its speech
was spread over five (Whisper large-v3, Parakeet, omniASR as Lingala, Rumble-2-Flash, Qwen3-ASR). Swahili and Welsh
go to Whisper large-v3 alone. Cebuano is heard as Filipino.

**Not supported (17 of FLEURS's 102 languages).** No model is routed for Asturian (ast), Central Kurdish (ckb), Fula
(ff), Ganda (lg), Igbo (ig), Irish (ga), Kabuverdianu (kea), Kamba (kam), Kyrgyz (ky), Luo (luo), Northern Sotho
(nso), Nyanja (ny), Oromo (om), Umbundu (umb), Wolof (wo), Xhosa (xh) and Zulu (zu). Whisper large-v3 does not know
them, and their speech goes to whichever language the classifier hears, so expect output about as poor as Occitan's.
omniASR CTC 1B knows all of them; none has been measured.

### Earlier numbers (2026-11-10 to 2026-11-12)

**Earlier (2026-11-10).** The rest of this section is as it stood then: the MSI's 6 GB GPU,
samples of the Open ASR Leaderboard test sets joined into 10-minute sessions; WER %. "Same harness"
columns ran on the same utterances: the default of then (Granite first for English), Qwen3-ASR
first instead, and Whisper large-v3 alone.

| Set | This pipeline (default) | Qwen3-ASR first, same harness | Whisper large-v3 alone, same harness | Whisper large-v3, leaderboard | Qwen3-ASR 1.7B, leaderboard | Scribe v2, third party |
|---|---|---|---|---|---|---|
| LibriSpeech clean | 1.14 | 1.51 | 2.08 | 2.01 | 1.63 | |
| LibriSpeech other | 3.45 | 3.78 | 4.95 | 3.91 | 3.40 | 2.5 |
| AMI (utterances) | 12.27 | 15.77 | 21.14 | 15.95 | 10.56 | 11.0 |
| Earnings-22 | 11.55 | 12.05 | 13.34 | 11.29 | 10.25 | 8.0 |
| VoxPopuli | 8.42 | 8.03 | 8.56 | 9.54 | 6.35 | |
| GigaSpeech | 10.51 | 9.02 | 11.37 | 10.02 | 8.74 | |
| SPGISpeech | 4.79 | 4.87 | 3.36 | 2.94 | 2.84 | |

With the language-merge fixes of 2026-11-10 evening (see the routing section of
bench/RESULTS.md) the default gives AMI 13.28 and VoxPopuli 8.82 on the same utterances, a
little worse but not clearly (paired +1.01, -0.16 to +2.22; +0.39, -1.51 to +2.32): short
pieces the language classifier cannot place are now checked one by one, and more of them
stay on the catch-all Whisper, which writes AMI's disfluencies cleaned up.
With short pieces joining the speech around them (2026-11-12) AMI is clearly better again:
12.56 against 14.00 for the default before it on the bench's AMI sample (278 utterances
scored; paired -1.44, -2.69 to -0.29); VoxPopuli 8.34 against 8.38.

**Against Whisper large-v3 in the same harness:** clearly ahead on AMI, Earnings-22 and both
LibriSpeech sets, level on VoxPopuli and GigaSpeech, clearly behind on SPGISpeech (4.79
against 3.36).

**Against Qwen3-ASR in the same harness:** clearly ahead on AMI (12.27 against 15.77) and
by a little on LibriSpeech clean, level on Earnings-22, LibriSpeech other, VoxPopuli and
SPGISpeech, behind on GigaSpeech (10.51 against 9.02). Granite is the right first tier for
English. This harness is stricter than the leaderboard's (it scores Whisper 33 % worse on AMI
and 18 % worse on Earnings-22), so compare the leaderboard columns only with care.

**Why SPGISpeech and Earnings-22 lose:** their references are edited earnings-call
transcripts, and the output is verbatim (repeats, "you know"). Part of the loss is also a
scoring artefact: Granite's "…" survives the leaderboard's normaliser as a "." word.
Written as "...", Earnings-22 goes to 10.76 and SPGISpeech to 4.26.

**Against Scribe:** behind its third-party numbers on Earnings-22 and LibriSpeech other.
Not proven better than Scribe. No published Scribe number is
on the same sample; `bench/run_scribe.py` runs Scribe on exactly these sessions for
whoever holds an ElevenLabs key.

Other languages (FLEURS read speech, 150 utterances each, WER or CER %; paired 95 %
intervals in bench/RESULTS.md). The default on the current code, and on the same
utterances Granite, Qwen3-ASR and Whisper large-v3 alone as each language's first model
(those three columns ran before the routing fixes of 2026-11-10 evening and, but for
Italian, before the sparse re-decode of 2026-11-11):

| Language | Routed to | This pipeline (default) | Granite | Qwen3-ASR | Whisper large-v3 alone |
|---|---|---|---|---|---|
| Spanish (WER) | Whisper | 4.5 | 9.5 | 7.2 | 5.3 |
| Portuguese (WER) | Qwen3-ASR | 6.5 | 13.0 | 7.3 | 6.1 |
| German (WER) | Whisper | 6.5 | 9.1 | 8.7 | 5.4 |
| French (WER) | Granite | 8.6 | 10.7 | 9.3 | 11.0 |
| Japanese (CER) | Whisper | 6.7 | 10.6 | 9.1 | 7.9 |
| Italian (WER) | Whisper | 6.0 | | 7.4 | 5.8 |
| Korean (CER) | Qwen3-ASR | 3.4 | | 4.8 | 3.5 |
| Chinese (CER) | Qwen3-ASR | 7.1 | | 7.1 | 8.5 |

Parliament speeches (VoxPopuli, 150 utterances each, WER %; Whisper alone with the sparse
re-decode but for Spanish):

| Language | Routed to | This pipeline (default) | Granite | Qwen3-ASR | Whisper large-v3 alone |
|---|---|---|---|---|---|
| Spanish | Whisper | 8.2 | 13.9 | 8.4 | 8.9 |
| German | Whisper | 12.7 | 12.4 | 14.5 | 12.3 |
| French | Granite | 16.1 | 16.3 | 14.5 | 16.0 |
| Italian | Whisper | 20.5 | | 20.2 | 21.5 |

Spanish moved from Granite to Whisper and Portuguese to Qwen3-ASR: against the old
routing on the same code, Spanish 9.4 -> 6.2 on FLEURS and 13.9 -> 8.3 on VoxPopuli,
Portuguese 14.0 -> 6.8 (FLEURS; no Portuguese parliament set). On Portuguese, Whisper
and Qwen3-ASR are level on FLEURS (Whisper ahead only on the sentences read once), but in
a session mixed with English Whisper dropped two whole Portuguese utterances, so
Portuguese goes to Qwen3-ASR. A language moved only where the paired interval excluded 0
and no set said the opposite.

Whisper alone is also clearly better on German and Italian read speech, but on the
speeches it dropped whole utterances (Italian 18 of 150, German 9, against 2 and 2): it
skips sentences inside its window and stretches the rest over the chunk. Such chunks are
now found by their words per second of speech and decoded again in parts (Italian
VoxPopuli 24.0 -> 21.5, clear; German 13.2 -> 12.3, French 17.7 -> 16.0, Spanish
FLEURS 6.2 -> 4.6 where two sentences read twice had come out once; nothing else
changed). With that, Whisper is level with Qwen3-ASR on Italian VoxPopuli and clearly
ahead on the Italian sentences of FLEURS read once and on the Italian side of a session
mixed with English, so **Italian moved to Whisper**; it costs speed (RTFx about 2.9 -> 2.2
on Italian). **German followed** once two more of Whisper's losses on it were fixed: short
pieces the language ID places in a language the file shows nowhere else now take the
language of the speech around them when Whisper hears it too, and a chunk with a stretch
of speech holding next to none of its words (a short sentence skipped beside a long one)
is decoded again in parts. On the speeches the Whisper route went 13.8 -> 12.9 (clear) and
is level with Granite (+0.2, not clear); on FLEURS it is clearly ahead (-2.8, read once
-2.2). The same check then took, failing the span's language, the file's other language
Whisper hears (English pieces inside a Korean or German span that the language ID heard
as Uzbek or Albanian, and that the combined opinions had put in Romanian): English
VoxPopuli 8.8 -> 8.4 (clear), AMI level, English in the three-language file 8.9 -> 6.1.
A piece both language detectors misplace, each its own way (1.3 s of German the classifier
hears as Tatar and Whisper as Russian), is now decoded by Whisper in its span's language
as well, and the more probable decoding is kept ("Denken Sie daran." for "Денкен зи
даран."): FLEURS German read once 7.6 -> 7.2 (clear), all of it 6.8 -> 6.6, VoxPopuli
German 12.8 -> 12.7, nothing else clearly moved. Whisper alone stays ahead on FLEURS
German by 1.2 (read once 0.6, not clear).
A segment's language label is then checked against its words: Whisper forced to a German
span writes the English it hears in English, and such a segment now reads as English by
its function words and is labelled English, its text unchanged. Segments labelled other
than their utterance on the German + VoxPopuli mix 21 -> 3, on the Spanish one 10 -> 1;
WER the same.
French leans to Qwen3-ASR on both sets, clearly on neither, and stays on Granite.

**Japanese moved to Whisper** (2026-11-12). FLEURS reads most sentences two or three
times, one reading after the other; a chunk holding two readings came out of Granite or
Qwen3-ASR as the sentence once, so second readings were empty (650 Japanese utterances:
CER 15.3, 42 empty; first readings 12.1, third and later 21.9). The speech LLMs' chunks
are now held to Whisper's words-per-second check and decoded again in parts by the same
model (15.3 -> 9.1, clear; 6 empty), but Whisper is still clearly ahead (7.2: -1.9, read
once -2.5) and level or better on the mixes, so Japanese goes to it (6.8 on the 650 with
the fixes below, 6.7 on the 150 of the table); Japanese mixed with
English still goes to Granite. Korean stays on Qwen3-ASR (3.7 with the check against 3.7
on Whisper). No chunk shorter than 10 s is cut any more: in parts of 3 s or less Whisper
writes phrases it learned from video captions ("Vielen Dank.", "ご視聴ありがとうございました").
Those captions ("Thanks for watching" in seven languages, Korean news sign-offs, a
Chinese channel's promotion, Amara.org credits) are now removed from Whisper's output,
which wrote them inside sentences too (8 of the 650 Japanese utterances). A short piece
that takes the language of the speech around it now joins that speech on its own route;
cut out of Granite's French sentences and decoded by Whisper alone, 1-3 s pieces had
lost words ("le front de mer de Kowloon" -> "le front de mer de"): FLEURS French 9.4 ->
8.6, read once 8.7 -> 8.0 (both clear), Korean 3.6 -> 3.4; VoxPopuli French level
(15.9 -> 16.1, not clear: Granite still leaves out the start of a chunk now and then).

Japanese and French changed only with the code: the chunk merge of 2026-11-10 evening
moves chunk boundaries, and Granite sometimes leaves out the start of a chunk, which cost
four Japanese utterances their first words and gave several French ones theirs back
(Japanese +1.3, not clear; French -1.1, clear).

Languages switching every few seconds (two sets alternating, 40 utterances each, one
session): each piece goes to its own model, so the routing is far ahead of one model.
Final default against Whisper large-v3 alone: Korean + English, Korean CER 2.6 against
20.3 and English WER 7.1 against 53.8 (Whisper writes the English in Hangul or drops it);
Japanese + English, 6.6 against 24.1 and 7.1 against 57.5; Korean + Japanese, 3.0 against
6.2 and 6.5 against 11.6. Spanish + English: Spanish 5.9 against 8.4 with the old routing,
English level (7.5 against 7.4). German + English: German 5.1 on Whisper against 7.6 on
Granite, the old route, English 7.2 against 9.4. Portuguese + AMI English: Portuguese 7.5
against 11.4, English 24.7 against 21.8; short English backchannels between Portuguese
utterances are lost ("Yeah.", "Okay.": too short for either language detector, they join
the Portuguese decoding), which Granite, the old route, wrote in English. Italian + AMI
English: Italian 5.7 on Whisper against 7.8 on Qwen3-ASR, the old route (clear), English
20.2 against 20.6. Three languages in one file (Korean, then Japanese and English in turn,
two sessions of about 9 minutes, nothing set per file): Korean 2.9, Japanese 7.2, English
6.1 against
8.6, 6.9 and 41.7 for Whisper alone (it translates the English into Korean). There is no limit on the number of languages: each piece goes to the model for
its own language.

The scoring follows Whisper's basic rules, which also delete the words FLEURS puts in
parentheses: kept, the Latin-script rates drop by 1.1 to 2.7 points for every system
(Whisper alone: Spanish 3.8, German 4.2, Italian 3.7, Portuguese 3.7, close to its
published averages). Scribe v2's published averages for these languages are 2.3-3.3 %
(over FLEURS, Common Voice and MLS).

A quiet voice right after a loud one used to be dropped by the VAD (Silero's recurrent
state); a second VAD pass over the long silences, now on by default, fixed it (FLEURS
Japanese CER 14.4 -> 9.7 on 30 utterances, a few seconds added on AMI meetings, almost
no false alarms). Speech said twice in a row (a FLEURS sentence read by two speakers)
used to be dropped as a decoding loop by every model; the least repetitive output is
now kept when the repetition is mild (Japanese on 150 utterances 14.0 -> 10.6).

Whole AMI meetings (Mix-Headset, diarization included; cpWER with the best speaker
mapping; DER on 10 ms frames against the reference words, overlap scored):

| Input | WER | cpWER | DER (collar 0 / 0.25 s) | Run time |
|---|---|---|---|---|
| AMI ES2004a, 17.5 min | 0.183 | 0.218 | 0.188 / 0.113 | 9.5 min |
| AMI IS1009a, 14.0 min | 0.226 | 0.273 | 0.196 / 0.116 | 4.9 min |
| IS1009a as a YouTube-like mp4 (AAC 128 kbps), earlier routing | 0.216 | 0.271 | 0.197 / 0.121 | 12.0 min |

On the final default (2026-11-11) ES2004a gives WER 0.189 and cpWER 0.221, IS1009a 0.218
and 0.270; DER and run times are the same.

70-76 % of the deleted words are overlapped speech: one mixed channel is transcribed
once, so the quieter of two simultaneous talkers is mostly lost. Separating overlaps by
signal analysis (`audioanalizer.separation`, NMF on each speaker's solo speech) gains
about 3 dB but does not lower the WER on either meeting (bench/RESULTS.md). The same
weakness shows on single utterances: steady pink noise at 10 dB SNR changes nothing
(LibriSpeech clean 1.01 -> 0.86 %), five background talkers cost three points at 10 dB
(-> 4.17 %) and eight at 5 dB (-> 8.92 %). Word starts are within 24-28 ms (median) of the reference.
Fine-tuning and training runs never run on the laptop: they go to the second PC (MSI,
reachable over Tailscale as `ssh msi`). This repo holds the data specs and recipes.

Fine-tuned models plug in through the config, with no code change:

- `language_id.model` (and `text.accent_model`): a folder written by
  `scripts/finetune/ecapa_head.py --export DIR`, the original model's files with a fine-tuned
  `classifier.ckpt`; `audioanalizer.ecapa.load_classifier` takes the folder as it is.
- `stt.per_language_models: {ka: DIR}`: a folder written by `scripts/finetune/lora_export.py`,
  Whisper large-v3 with a LoRA adapter (`scripts/finetune/whisper_lora.py`) folded in (float16,
  about 3 GB). `--check N` confirms that the folder decodes exactly like base + adapter.
  Common Voice has no digits, so these models write numbers as words; on their routes the
  STT turns spelled numbers back into digits (`stt.spelled_numbers`, text2num, in the `ml`
  extra; Japanese kanji numerals by `text.numbers`' own rules) and passes a chunk written in
  another script to the next model.
- `text.accent_models: {fr: DIR}`: an accent model per language, a folder written by
  `scripts/finetune/ecapa_finetune.py --locale fr --export DIR` (CommonAccent's ECAPA trained
  whole with that language's label set, `ecapa_head.ACCENT_RULES_BY_LOCALE`).
  `scripts/finetune/accent_calibrate.py --write` adds `calibration.json` (a temperature fitted
  on held-out speakers and an abstain threshold); the pipeline then reports calibrated
  probabilities and `"und"` below the threshold.
- `data/norms/prosody_by_accent.json` (`scripts/accent_norms.py --table`): per accent group the
  median and spread of the pitch spread, the syllable-peak intensity spread and the syllable rate
  on Common Voice read speech, measured with the pipeline's own prosody code (spreads, not
  p5-p95 ranges: a range moves with how much quiet material the recording keeps at the
  utterance edges). With it,
  `speakers[].affect.group_relative` gives the speaker's delivery as z-scores against their
  accent group's norm, and against a listener group's with `text.listener_groups`
  (docs/ACCENT_AFFECT_PLAN.md).

`configs/finetuned.yaml` is the default with the fine-tunes that passed (paths on the MSI,
where they were made): run `analyze_on_msi.ps1 talk.mp4 -Config configs\finetuned.yaml`.
Since 2026-11-25 it has one speech model in it, Galician (FLEURS 400: 9.20 % against the default's
11.38), and the accent models: the default reads the other fourteen languages that had a fine-tune
better or level on FLEURS and VoxPopuli ("The same on 400 utterances" in
[bench/RESULTS.md](bench/RESULTS.md)); on Common Voice, what they were trained on, the fine-tunes of
Galician, Tamil, Romanian, Danish and Dutch are still ahead of it. The rest of this paragraph is how
they were chosen in November, against the models of then.
On Common Voice test speakers none of them had heard (1,000 clips, word error rate, base ->
fine-tune, 95 % intervals excluding 0): Italian 5.62 -> 3.81 %, French 11.29 -> 7.53 %,
German 5.77 -> 4.67 %, Spanish 4.31 -> 3.19 %; the English accent model 0.418 -> 0.472
clip accuracy over 16 accents; the accent models with this project's label sets, per speaker
against the frozen model's nearest-class-mean head, French 0.27 -> 0.45 (9 labels), German
0.57 -> 0.76 (4), Spanish 0.24 -> 0.38 (10), each calibrated so that a speaker it is unsure
of gets `"und"`. Out of domain (FLEURS and VoxPopuli, 400 utterances each,
Whisper alone, numbers as digits) no language got worse and French FLEURS and German
VoxPopuli got clearly better. French, which the default sends to Granite, was also compared
through the whole pipeline: FLEURS 9.05 -> 7.49 %, VoxPopuli 12.19 -> 11.68 % (no worse), so
the config sends it to its fine-tune. Logs: `ops/log/2026-11-14/results.md`,
`ops/log/2026-11-15/results.md`.

The recipes in `scripts/finetune/`: `cv_prepare.py` (Common Voice subsets with disjoint
speakers), `whisper_eval.py` (error rate with a 95 % CI, and paired comparisons),
`whisper_lora.py` and `lora.py` (LoRA without peft), `ecapa_embed.py` and `ecapa_head.py`
(language-ID and accent heads trained on stored embeddings, with distillation to the original
head), `ecapa_finetune.py` (an accent model trained whole; `--locale` for a new label set),
`cv_accent_subset.py` (speaker-disjoint accent splits), `accent_calibrate.py`,
`lora_export.py` and `check_export.py` (folders for the config above).
