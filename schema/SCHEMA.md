# Stage-1 Output Schema (v0.5.0)

Input: one mp3. A video file (mp4, mkv, webm, mov) is accepted too: its audio
track is converted to an mp3 first and the frames are ignored (see "Video input").
Output: one JSON holding every measurement we can compute deterministically
(STT + signal processing + rule-based text metrics + small non-generative
classifiers). No LLM. Criteria-based judgement is Stage 2 and consumes this JSON.

Example: `analysis_output.example.json`. JSON Schema: `analysis_output.schema.json`
(regenerate with `audioanalizer schema`). The Pydantic models in
`src/audioanalizer/schema/output.py` are the contract; this file explains them.

Changes in 0.5.0 (sounds other than speech): new `audio_events` (laughter, applause,
cheering, music, coughs, crying and phone rings with their times, the diarized speakers
active during each and whose turn it fell in; `null` when not computed),
`speakers[].interaction.events_in_turns`, `analysis.pipeline.audio_events` (the AudioSet
tagger) and `analysis.pipeline.laughter` (the conversational-laughter detector). See
"Audio events".

Changes in 0.4.0 (accent-aware affect, fine-tuned STT): new `speakers[].affect.group_relative`
(the speaker's delivery as z-scores against their accent group's norm and an optional
listener group's; `null` without norms) and `analysis.pipeline.accent_models` (every accent
model with its languages; `accent_id` is the first). `speakers[].accent` is classified per
language (`text.accent_models`), its probabilities are calibrated when the model folder has a
`calibration.json`, and `label` is `"und"` below the abstain threshold. On the fine-tuned STT
routes spelled-out numbers become digits (`stt.spelled_numbers`; warning
`STT_NUMBERS_NOT_CONVERTED` without text2num).

Changes in 0.3.0 (license cleanup: no FFmpeg, faster-whisper, SpeechBrain or Omnilingual):
`analysis.pipeline.*.compute_type` is renamed `dtype` (the torch dtype the weights ran
in); Whisper runs on transformers and reports `name: "whisper"` with the repo id in
`model`; language and accent ID report `name: "ecapa"` with the weights repo in `model`.
Whisper's words in the forced aligner's languages are timed by the aligner and keep
Whisper's word probabilities (`stt.align_whisper`). Loudness, true peak and clipping
are measured at the file's own sample rate with the channels apart (stereo loudness used
to read 3 dB low; a video's source track is measured, not the mp3). New
`analysis.stage_times_sec` (seconds per stage) and `analysis.omitted` (`"timeline"`,
`"words"` when left out with `--no-timeline` / `--no-words`; the timeline keeps its
`resolution_sec`). Turns run on across pauses up to `thresholds.turn_lapse_sec` (10 s).

Changes in 0.2.0: fields that can be "not computed" are nullable (see the table
below); new `analysis.thresholds` / `analysis.main_speaker_weights`,
`audio_quality.noise_floor_is_upper_bound` / `digital_silence_ratio` /
`spectral_rolloff_99_hz`, `language.primary_confidence`, `conversation.response_latency.count`,
`main_speaker_candidates[].raw_score` / `signals_missing`, `content.character_count`,
`transcript.segments[].stt_model`, `analysis.pipeline.stt_models`; `words[].confidence`
is nullable (words timed by the forced aligner have no score).

## Design rules

- **Measure, don't judge.** Every field is a measurement or a model probability.
  The only derived ranking is `main_speaker_candidates[].score`, and even that
  ships with its raw `signals` so a consumer can re-rank. The thresholds and
  weights behind the run are echoed in `analysis.thresholds` and
  `analysis.main_speaker_weights`.
- **Units in key names.** `_sec`, `_hz`, `_db`, `_dbfs`, `_lufs`, `_wpm`, `_ratio`.
- **Confidence next to every model output.** STT, language ID, accent, sentiment and
  speaker count carry a confidence or probability (`null` when the backend exposes
  none). Probabilities from Laya are **uncalibrated**, and so are the accent
  classifier's unless its model folder carries a `calibration.json` (temperature
  fitted on held-out speakers); `speakers[].accent.note` says which.
- **`null` means not computed / not applicable**, never "zero". A `0` is always a
  measured zero. The cases where a value is `null`:

  | Field | `null` when |
  |---|---|
  | `speakers[].delivery`, `speakers[].content` | no transcript for the speaker (STT off or the language not covered) |
  | `delivery.fillers` | no filler lexicon for the language |
  | `delivery.fillers.ratio_of_words` | the speaker has no countable words |
  | `delivery.disfluencies.self_corrections` | no correction-marker lexicon for the language |
  | `delivery.disfluencies.false_starts` / `prolongations`, `delivery.pauses.count` / `per_minute` / `long_pause_count` / `pause_time_ratio`, `delivery.articulation_rate_syl_per_sec` | none of the speaker's utterances has word timings (see `transcript.segments[].words` below); when only some lack them, these fields cover the timed ones and `language_support[].skipped_metrics` lists them under the untimed utterances' language; `prolongations` also with fewer than 3 words |
  | `delivery.disfluencies.repetitions` | words cannot be delimited (zh / ja / th ... without a segmenter) |
  | `delivery.disfluencies.total_per_minute` | none of its components was computed |
  | `delivery.pauses.mean_sec` / `median_sec` / `max_sec` | the speaker made no pause (`count` is `0`) |
  | `delivery.speaking_rate_syl_per_sec` | no text syllable counter for the language and no acoustic syllable nucleus in the speaker's speech |
  | `delivery.speaking_rate_wpm`, `content.word_count` / `unique_word_count` / `type_token_ratio` / `mean_sentence_length_words` | words cannot be delimited (then `content.character_count` is given), or no words |
  | `delivery.sentence_completion_ratio`, `content.mean_sentence_length_words` / `sentence_length_std` | the STT wrote no sentence-ending punctuation in the speaker's runs; `sentence_length_std` also with fewer than 2 sentences |
  | `delivery.clarity` | the STT backend gives neither word nor segment confidences (with words lacking scores, clarity comes from the segments' `avg_logprob`, and `language_support[].notes` says so; it is not in `skipped_metrics`) |
  | `transcript.segments[].words[].confidence` | the word is Granite / Qwen3-ASR text timed by the forced aligner: no per-word score (Whisper words timed by the aligner keep Whisper's) |
  | `transcript.segments[].words` (empty) | no word timings: Granite / Qwen3-ASR text in a language the aligner lacks (warning `STT_NO_WORD_TIMINGS`), or a Whisper fine-tune without alignment heads in such a language |
  | `content.sentiment` | Laya is not installed / its weights are missing, or the speaker has no utterance of >= 1 word |
  | `conversation.speaker_count_confidence` | the backend gives no confidence (pyannote), or under 2 s of speech |
  | `conversation.overlap_sec` / `overlap_ratio` / `interruption_matrix`, `interaction.interruptions_*` / `overlap_*` / `yielded_turn_count` / `held_turn_through_overlap_count` | the diarization cannot represent overlap (the model-free clusterer; warning `OVERLAP_NOT_MEASURED`), or the interaction stage did not run |
  | `conversation.turn_count`, `speakers[].turn_count` | no conversation turns were built (interaction stage did not run) |
  | `conversation.mean_turn_sec`, `speakers[].mean_turn_sec` / `longest_turn_sec` | no turn |
  | `conversation.response_latency.mean_sec` / `median_sec` / `p90_sec` | no floor transition with a gap (`count` is `0`) |
  | `interaction.questions_*` / `backchannels_*` | no transcript segment for the speaker |
  | `main_speaker_candidates[].signals.question_ratio` / `answer_ratio` / `backchannel_ratio` | no transcript for the speaker (listed in `signals_missing`) |
  | `language.primary_confidence` | language ID did not run or saw no speech |
  | `audio_quality.noise_floor_dbfs`, `snr_db` | no usable frame for a floor (warning `NOISE_FLOOR_UNKNOWN`) |
  | `audio_quality.true_peak_dbtp` | the file is digital silence |
  | `audio_quality.stereo_correlation` | the file is mono, or one channel is digital silence |
  | `voice.*`, `affect.*` | too few of the speaker's own non-overlapped voiced frames (f0 statistics, intensity, voice quality: under 0.5 s voiced, intensity then taking all the speaker's non-silent frames; jitter / shimmer: under 10 period pairs) |
  | `transcript.segments[].avg_logprob`, `no_speech_prob` | the STT backend does not expose them: Granite / Qwen3-ASR never give `no_speech_prob` (only Whisper does) |
  | `audio_events` | `audio_events.backend` and `laughter_backend` are both `none`, or neither model loads (warning `BACKEND_FALLBACK`) |
  | `analysis.pipeline.audio_events` / `laughter` | that model is off or did not load (the other may still give events) |
  | `interaction.events_in_turns` | no audio events, or no conversation turns were built |
  | `audio_events.events[].turn_speaker_id` | the event is in nobody's turn and not within `audio_events.response_window_sec` after one |
  | `transcript.segments[].speaker_id` (`"SPK_UNK"`, never `null`; not in `speakers[]`) | alignment could not decide (warnings `ALIGN_SPEAKER_AMBIGUOUS`, `ALIGN_UNASSIGNED`) |

  `language_support[].skipped_metrics` lists the paths that are `null` because of
  the language, and `notes` says why, so a consumer can tell "not measurable here"
  from "not present".
- **Time-series live in `timeline` or `*_curve` arrays**, scalars live in the
  section they belong to. Consumers that only need scalars can drop `timeline`
  and `transcript.segments[].words` to shrink the payload.
- **Speaker IDs are opaque** (`SPK_00`...). `label` is reserved for a future
  enrollment / naming step and is `null` for now.
- **Language-dependent metrics are normalised per language** (speaking rate,
  filler lexicon, syllable counting). The lexicons and rate tables live in
  data files, not code.

## Sections

| Section | What it answers | Source |
|---|---|---|
| `analysis` | Which models/versions produced this, thresholds and weights used, timing, warnings | pipeline |
| `input` | File facts; for a video, how its audio became the analyzed mp3 | miniaudio, Windows Media Foundation, own tag readers |
| `audio_quality` | Is the recording good enough to trust the rest? | BS.1770 loudness, custom DSP |
| `language` | Which language(s), where, code-switching | ECAPA lang-id (VoxLingua107 weights), Whisper |
| `language_support` | Per language: tier reached, STT used, metrics skipped, caveats | pipeline |
| `conversation` | Whole-group dynamics: turns, overlaps, latency, balance | diarization + transcript |
| `main_speaker_candidates` | Ranked speakers with the raw signals behind the rank | derived |
| `speakers[]` | Everything about one speaker: voice, delivery, interaction, content, affect | all of the above |
| `transcript` | Speaker-attributed, word-timed text with STT confidences | Granite Speech / Qwen3-ASR / Whisper (routed per piece of speech) + forced aligner + alignment |
| `timeline` | Fixed-resolution arrays for plotting / windowed analysis | all |
| `audio_events` | Laughter, applause, music and other sounds that are not speech, with their times | AST (AudioSet) + a laughter detector + diarization + turns |

## Video input

A file counts as video when its container holds a real video track (read through
Windows Media Foundation). Cover art in an mp3 (ID3 `APIC`) or m4a (`covr`) is metadata,
not a track, and does not count. For a video file:

1. The audio track (the one flagged default, else the first) is re-encoded to a
   temporary mp3 at 320 kbps by Windows' own MP3 encoder (MPEG-1 Layer III). The source
   rate is kept when it is 32, 44.1 or 48 kHz; other rates are resampled to one of those
   (22.05 kHz to 44.1; 16, 24 and 96 kHz to 48). `audio_extraction` is read back from
   the written file.
2. That mp3 goes through the same pipeline as any mp3 input. The frames are never
   decoded, so nothing in the output comes from the picture.
3. The mp3 is deleted after decoding unless `--keep-mp3 PATH` is given.

The re-encode is a second lossy step on top of the source's AAC or Opus. At 320
kbps its artefacts sit far below what the 16 kHz analysis resolves. In exchange,
a video's measurements are identical to those of its own mp3, which `--keep-mp3`
saves for listening or for re-runs.

`input` then describes the file as given and its audio track, and
`input.audio_extraction` describes the mp3:

```json
"input": {
  "file_name": "keynote.mp4", "format": "mp4", "duration_sec": 1834.6,
  "sample_rate_hz": 48000, "channels": 2, "bitrate_kbps": 128,
  "audio_codec": "aac", "has_video": true, "video_codec": "h264",
  "audio_extraction": {
    "source_stream_index": 1, "audio_stream_count": 1, "codec": "mp3",
    "bitrate_kbps": 320, "sample_rate_hz": 48000, "channels": 2, "kept_path": null
  }
}
```

Stereo sources are decoded as two channels so `audio_quality.stereo_correlation`
can be measured before the downmix. The channels are averaged, except when one is
silent or they are phase-inverted: averaging would then cost 6 dB or cancel the
speech, so one channel is analyzed alone and a `SINGLE_CHANNEL_ANALYZED` warning
says which.

## Audio quality

Levels are dB re digital full scale (dBFS). Speech / non-speech frames come from the
VAD's speech regions. Loudness, true peak and clipping are measured on the decoded file
at its own sample rate with the channels apart (for a video: its audio track before the
mp3 conversion); everything else on the 16 kHz mono analysis signal.

- `integrated_loudness_lufs`, `loudness_range_lu`: ITU-R BS.1770-4 / EBU Tech 3342 on
  the raw signal, the channels' K-weighted energies added (weight 1; more than two
  channels arrive downmixed to stereo). `timeline.loudness_lufs_short_term` is the 3 s
  short-term loudness.
- `true_peak_dbtp`: largest |x| of any channel after 4x oversampling (BS.1770-4 Annex
  2). A hard-clipped file reads above 0 dBTP: the interpolation overshoots the flat top.
- Level track: RMS of 25 ms frames every 10 ms without the DC offset. Digital silence = frames
  within 1 dB of -120 dBFS; `digital_silence_ratio` is their share of the non-speech
  frames.
- `noise_floor_dbfs`: 10th percentile level of the non-speech frames that are not
  digital silence, when they add up to >= 1 s. Otherwise (noise gate, edited or padded
  audio, speech everywhere) the 5th percentile of the non-silent speech frames, with
  `noise_floor_is_upper_bound: true` and warning `NOISE_GATED`.
- `snr_db`: median level of the non-silent speech frames minus the noise floor (a
  lower bound when the floor is an upper bound).
- `clipping_ratio` / `clipping_segments`: share of the samples (all channels) with
  |x| >= 0.99 in runs of >= 3 samples of one channel; spans closer than 50 ms merged.
- `effective_bandwidth_hz`: the highest frequency at which the speech spectrum
  (1/3-octave smoothed Welch PSD of the speech frames) is >= 10 dB above the background
  spectrum and within 50 dB of its own peak, and below any codec cliff (> 25 dB fall
  within 1/3 octave). A phone call reads about 3.4 kHz, a 16 kHz recording up to 8 kHz.
- `spectral_rolloff_99_hz`: frequency below which 99 % of the speech energy lies. It
  follows spectral tilt and noise and is not a bandwidth.
- `dropout_segments`: runs of >= 0.2 s below -80 dBFS that cut speech off: the signal
  was at speech level (within 12 dB of the median speech level) at most 80 ms before
  the run. Silence at the very start or end of the file is padding, not a dropout. On heavily gated audio (`digital_silence_ratio` >
  0.5) a fast gate looks like a cut, so `DROPOUT_DETECTED` says "low confidence".
- `hum_detected_hz`: 50 or 60 when a narrow peak there stands >= 20 dB above its
  neighbourhood.

## Per-speaker sub-sections

- `voice` — acoustic/prosodic: F0 stats, intensity, jitter / shimmer / HNR, formants,
  monotony, spectral tilt.
- `delivery` — rate, pauses, fillers, disfluencies, sentence completion, STT-confidence
  clarity proxy.
- `interaction` — interruptions, overlaps, backchannels, questions asked / received.
- `content` — lexical stats (TTR, MATTR), keywords (TF-IDF), text sentiment.
- `affect` — speaker-relative prosodic arousal. **No trained emotion model.** See below.

Turn statistics (`turn_count`, `mean_turn_sec`, `longest_turn_sec`) are over the
speaker's conversation turns (see "Conversation"), the same turns behind
`conversation.turn_count`. `first_speech_sec`, `last_speech_sec` and
`active_segments` are the raw diarization segments.

### Voice

- Frames: every `prosody.frame_sec`, rounded to whole samples (`round(frame_sec x sr) / sr`).
- f0: normalised cross-correlation pitch tracker on the DC-blocked signal with mains
  hum notched out. A frame is voiced when its correlation peak is >= 0.6 (an interior
  peak, not the search edge) and its level is >= the noise floor + 10 dB. Range
  `prosody.f0_min_hz`..`f0_max_hz`.
- Overlap: frames where two or more speakers are active hold a mix and belong to
  nobody. Every per-speaker voice and affect number uses only the speaker's own
  non-overlapped frames, and is `null` when none are left.
- Units: `f0_*_hz` in Hz; `f0_range_semitones` is the p5-p95 span in semitones.
  `intensity_mean_db` is the 30 ms frame level in **dBFS** (relative to digital full
  scale: normal speech sits around -20 to -35), not Praat's dB SPL, which needs a
  calibrated recording; `intensity_std_db` and `intensity_range_db` (p5-p95) are in dB.
  `spectral_tilt_db` is the least-squares slope of the long-term spectrum between 100
  and 4000 Hz in **dB per octave** (negative; closer to 0 = brighter, more pressed
  voice). `hnr_db` in dB; `jitter_local` / `shimmer_local` are ratios.
- f0 and intensity statistics need 0.5 s of the speaker's own voiced frames; below
  that intensity uses all their non-silent frames and the f0 fields are `null`.
- Jitter, shimmer, HNR and formants follow Praat's definitions (cross-correlation
  pitch, `local` jitter and shimmer, HNR = 10 log10(r / (1 - r)), Burg LPC formants)
  but are computed by `audioanalizer.voice_quality` in numpy / scipy: no Praat, no GPL.
- Syllable nuclei (de Jong & Wempe 2009): voiced 30 ms intensity peaks with a >= 2 dB
  dip on both sides, >= 60 ms apart, at or above the speaker's own 99th-percentile
  intensity minus 25 dB (so a quiet or distant speaker is not judged against the
  loudest one).

### Delivery

- Utterance = one of the speaker's transcript segments that is not a backchannel;
  backchannels and their time are left out of delivery and content.
- Run = the speaker's utterance words in time order; a new run starts when another
  speaker's floor speech falls in the gap, or after a lapse of >= 10 s.
- Floor time = sum over runs of (last word end - first word start). Pause = a gap of
  >= `thresholds.pause_min_sec` between consecutive words of one run. Articulation time
  = floor time - pause time.
- `speaking_rate_wpm` = words / floor time; `speaking_rate_syl_per_sec` = syllables /
  floor time; `articulation_rate_syl_per_sec` = syllables / articulation time;
  `pauses.pause_time_ratio` = pause time / floor time. `rate_curve_wpm`: 60 s windows
  that hold >= 5 s of floor time.
- Syllables: text counting where the language has a counter (ko, ja, zh, yue, en, es,
  it, pt, de, fr), else acoustic nuclei inside the speaker's own non-overlapped speech
  (a stretch with no nucleus is a detection miss and is left out). Japanese counts
  morae; without fugashi + unidic-lite each kanji is estimated at 2 morae and
  `language_support` notes it. Tokens with digits are not counted (`null`) and their
  time is left out of the rates. Acronyms count by letter names (IBM = 3 in English).
  Latin-script words in ko / ja / zh / yue text use the English rules; ko and ja
  acronyms use their local letter names (API = 에이피아이 = 5).
- Languages written without spaces (ja, zh, yue, th, lo, my, km) are split per
  character when no segmenter is installed: word-based fields are `null` for those
  utterances and `content.character_count` counts their letters.
- Fillers and self-corrections come from per-language lexicons with context rules
  (`data/lexicons/fillers.json`, `correction_markers.json`): a word that is also an
  ordinary word ("like", "그") counts as a filler only in filler context (pause,
  clause start, prolongation ...). Self-correction hits <= 2 tokens or 1 s apart are
  one repair.
- Repetition = an immediately repeated token or bigram inside one run (<= 1 s apart).
  False start = a word ending in "-", or a short low-confidence word followed by a
  pause. Prolongation = a word longer than 3x the speaker's median for words of the
  same length.
- Sentence: tokens up to a sentence end (`. ! ? 。！？ । ॥ ؟ ۔ ...`, never after an
  abbreviation, initial or decimal; `…` only before an upper-case word). It is complete
  when it ends with terminal punctuation; a final ellipsis is unfinished. Only runs in
  which the STT wrote such punctuation count.

### Content

- `top_keywords`: TF-IDF of the speaker's words, `(1 + ln tf) x ln((1 + N) / (1 + df))`,
  where a document is what one speaker said in one window of the conversation (an
  eighth of the file, 15-60 s; a 14-minute meeting has 60 s windows). A word said all
  through the conversation scores near 0; a word of one speaker or one stretch scores
  high. Function words (`data/lexicons/stopwords.json`: en ko ja zh es fr de pt it) and
  single-token fillers / backchannels are left out; a keyword is shown in its most
  frequent transcribed form. Korean keywords are whole eojeol ("사람들이"): there is no
  morphological analyser. Under 2 documents (a clip shorter than about 15 s) no keywords,
  with a `language_support` note.
- `sentiment`: the Laya multilingual classifier per utterance, with the label options
  presented in 3 rotated orders and averaged per label, then a word-count-weighted mean over
  the speaker's utterances (>= 1 word). Uncalibrated probabilities, 4 decimals.
- `accent` (`speakers[].accent`): up to `text.accent_max_windows` windows of
  `text.accent_window_sec` over the speaker's non-overlapped speech, classified by the
  model of the speaker's language (`text.accent_models`, else `text.accent_model` for
  `text.accent_languages`); softmax(30 x cosine / T) per window (an x-vector head:
  softmax(log p / T)), length-weighted mean. T is the model's `calibration.json`
  temperature, else 1 (uncalibrated). Below the abstain threshold
  (`text.accent_min_confidence`, else the model's `abstain_below`) `label` is `"und"`
  and `confidence` / `alternatives` still say what it heard. A language without a model:
  `label` `null` with a note. Label sets (scripts/finetune/ecapa_head.py): English, the
  16 CommonAccent accents (`us`, `england`, `indian`, `canada`, `australia`, `scotland`,
  `ireland`, `african`, `malaysia`, `newzealand`, `southatlandtic`, `bermuda`,
  `philippines`, `hongkong`, `wales`, `singapore`); French `canada`, `belgium`,
  `switzerland`, `france`, `maghreb`, `west_central_africa`, `caribbean`,
  `indian_ocean`, `non_native`; German `germany`, `austria`, `switzerland`,
  `non_native`; Spanish `mexico`, `andean`, `spain_north`, `caribbean`, `rioplatense`,
  `spain_centre_south`, `central_america`, `chile`, `spain_south`, `canary_islands`
  (a model reports the labels it was trained with). Accent can stand in for national or
  ethnic origin: it is reported only to read a delivery fairly (below), never as
  nationality, and `text.accent_backend: none` switches it off.

## Conversation

Two layers. The **turn layer** uses the diarization alone, so it is identical with or
without a transcript:

- run = one speaker's diarization segments merged across gaps < `thresholds.turn_gap_merge_sec`
  in which nobody else is active.
- listener contribution = a run of at most `thresholds.backchannel_max_sec` inside
  another speaker's turn, or bridging it (that speaker resumes within
  `thresholds.backchannel_resume_within_sec`). That turn is the other speakers' latest
  one, unless the run's own speaker spoke after it ("Okay." closing a long answer is the
  answerer's, not feedback to the question). It is not a turn.
- turn = a speaker's remaining runs, merged across gaps shorter than
  `thresholds.turn_lapse_sec` (10 s; a longer silence is a lapse) in which no other
  speaker takes a turn. Pauses do not split a turn, so `longest_monologue_sec` is a whole
  answer.
- floor = held by the latest turn not nested inside the holder's turn. A transition is
  the floor passing from A to B; `turn_transitions` counts them per pair.
- `response_latency` = B's turn start - A's turn end per transition, when >= 0 (an
  overlapping hand-over has none) and shorter than `thresholds.turn_lapse_sec` (a lapse
  or a music break is no response time). With the simple backend (no overlap) a gap of
  exactly 0 is the cut it puts in an overlapped hand-over and is not counted. `count` is
  the number of gaps.
- overlap = time when two or more speakers are active; per speaker, the time they and
  at least one other speaker are active.
- interruption = B starts inside A's turn, they speak together for >=
  `thresholds.interruption_overlap_min_sec`, B is still speaking when A stops, and A
  stops within `thresholds.interruption_yield_within_sec` of B's start (A yielded). Any
  other such overlap is a held turn for A. `interruption_matrix[interrupter][interrupted]`.

The **transcript layer** works per transcript segment:

- question = terminal question mark of the segment's script (`?`, `？`, `؟`, Greek `;`
  ...), or, without punctuation, a per-language question-ending rule (ko -ㅂ니까 / -ㄹ까요
  / -나요, ja か after です / ます ..., zh 吗 / 呢 with a wh-word ...).
- reply = another speaker's segment that starts after the question starts, at most
  `thresholds.answer_window_sec` after it ends, and ends after it ends. The speaker of
  the earliest reply receives the question. A reply is never a backchannel.
- backchannel = a short segment (<= `backchannel_max_sec`, <= `backchannel_max_words`)
  that is neither a question nor a reply and lies inside or bridges another speaker's
  turn; when the language has a backchannel lexicon it must consist of its entries.
- `topic_boundaries_sec`: TextTiling-lite (lexical cohesion dips) over the transcript;
  `[]` and method `null` with fewer than 8 segments.

`speaker_count_confidence` for the model-free clusterer is P(k clusters are separated)
x P(k + 1 are not), from Fisher's d' between Ward clusters (>= 4.5 counts as
separated). A speaker whose voice changes a lot (very different pitch and loudness)
can come out as two speakers there; pyannote does not have this weakness.

## Alignment and timeline

- A word goes to the diarization speaker it overlaps most; on a tie, the previous
  word's speaker, else the next one's, else the best-matching segment. Short runs
  (< 2 words or < 0.5 s) inside overlap join their neighbours.
- A segment without word timings goes to the speaker holding >= 80 % of the diarized
  speech in its span; otherwise `speaker_id: "SPK_UNK"` and `ALIGN_SPEAKER_AMBIGUOUS`.
  A segment with no diarized speech at all goes to the nearest segment within 0.5 s,
  else `SPK_UNK` and `ALIGN_UNASSIGNED`. `SPK_UNK` is never in `speakers[]`.
- `timeline` has n = ceil(duration / `resolution_sec`) bins; bin i covers
  [i x res, (i + 1) x res) and is labelled `t_sec = i x res`. The loudness and f0
  arrays use the same bins; a speaker is active in a bin when any of their segments
  overlaps it.

## Language

- `primary` / `primary_confidence`: the language with the most detected speech and the
  mean confidence of its trusted windows. `distribution`: share of the classified speech per
  language. `segments`: one span per run of the same language after smoothing.
- Smoothing: a chunk below `language_id.min_confidence` takes its neighbours' label,
  and a language run shorter than `language_id.min_dwell_sec` is merged into its
  neighbours. With nothing confident, the best guess is kept with
  `LANGUAGE_ID_LOW_CONFIDENCE` and `segments` stays empty.
- The spans then follow the transcript (with `stt.text_language_check`): a span holding at
  least 20 transcript words of which at least 80 % carry one other language's label (the
  language they were decoded in, or moved to by their words) takes that language
  (`LANGUAGE_RELABELLED`), its `confidence` then that share; neighbouring spans of one
  language are joined, the span's share of `distribution` moves with it and `primary`
  follows. Language ID hears some accented English as Welsh, Dutch or Albanian (0.88-0.95
  on VoxPopuli speakers); the words say English.
- Codes are ISO 639-1 where one exists; legacy codes are mapped (iw -> he, jw -> jv,
  in -> id, ji -> yi).
- Besides the smoothed summary, language ID keeps each window's full posterior
  (3 s windows over regions of at least 1 s by default). The STT router reads those
  directly, without smoothing (see "STT routing").

## STT routing

Every piece of speech (a speech region, or part of one longer than `stt.max_chunk_sec`)
picks its STT model by language; there is no file-level language and no sticky fallback.

- Routes, best first: `stt.per_language_models` entries, then `stt.tiers`, then the
  default Whisper model. Default tiers: Whisper large-v3 for es de it ja el sv tr mk -> Qwen3-ASR 1.7B
  for pt -> IBM Granite Speech 5.0 2B for en fr de es pt ja -> Qwen3-ASR 1.7B for its 30
  languages incl. ko zh -> Whisper for anything. Whisper is the model measured best on
  Spanish, German, Italian, Japanese, Greek, Swedish, Turkish and Macedonian
  (Greek since 400 FLEURS utterances through the whole STT path: Qwen3-ASR 35.46 %, Whisper
  15.53 %; Swedish, Turkish and Macedonian the same way, assignment-blind
  2.8 to 11.2 points better each; Dutch, 2.7 better there, stays on Qwen3-ASR because
  language ID hears Dutch-accented English as Dutch and Whisper forced to Dutch wrote Dutch;
  Romanian, 11.0 better there, stays on Qwen3-ASR because Italian pieces with part of their
  posterior on Romanian then went to Whisper and lost words at session joins (FLEURS Italian
  0.21 points worse); Italian since sparse chunks are decoded again:
  before, Whisper skipped whole sentences of parliament speech; German since short
  misplaced pieces take their span's language and sentences skipped beside well-decoded
  speech are decoded again; Japanese since 650 FLEURS utterances showed the speech LLMs
  writing a sentence read twice in a row once, Whisper ahead even with their chunks
  decoded again), Qwen3-ASR on Portuguese (level with Whisper on read speech; Whisper
  dropped whole utterances in speech mixed with English). Because a route needs 80 % of a
  piece's posterior on its languages, only speech clearly in Spanish, German, Italian,
  Japanese, Greek, Swedish, Turkish, Macedonian or Portuguese goes to those tiers; mixed Spanish, German, Portuguese or
  Japanese with English stays with Granite, mixed Italian and English goes to Qwen3-ASR.
  The two Qwen3-ASR tiers share one loaded model, and the two Whisper tiers one Whisper.
- A piece's evidence is the overlap-weighted mean posterior of the language-ID windows
  over it (`stt.window_pooling` "geometric": their normalised geometric mean instead;
  `stt.file_language_prior` > 0: multiplied by the file's mean posterior to that power). A
  route takes the piece when its languages hold at least
  1 - `stt.max_unsupported_mass` (0.2) of that posterior; the piece goes to the first route
  that takes it.
- A chunk that only the catch-all Whisper takes gets a second opinion first
  (`stt.whisper_route_check`, on): Whisper's language detection on it, multiplied with the
  classifier's posterior and normalised, routes it again. The VoxLingua107 classifier
  hears much far-field, telephone and accented English as Welsh, Latin or Swahili; Whisper
  does not, so that speech goes back to the English tier, while speech both hear as
  Swahili stays with Whisper. The rule is deliberately asymmetric: Korean sent to a model without Korean
  is lost, English sent to the next tier costs a little accuracy. Mixed Korean / English
  speech therefore goes to Qwen3-ASR, which has both.
- A piece too short to classify takes the posterior of the same speaker's nearest
  classified piece (within 60 s), else its language span, else the nearest classified
  piece. With no language evidence in the whole file, Whisper's language detection scores
  each chunk.
- Consecutive pieces with the same route form one chunk (at most `stt.max_chunk_sec`), so
  en -> ko -> en runs Granite -> Qwen3-ASR -> Granite: the router leaves a model at each
  switch and comes back at the next.
- Execution is grouped by model (one model in GPU memory at a time,
  `stt.unload_between_tiers`; two routes of one model, such as the Whisper tier and the
  catch-all Whisper, run back to back and load it once); a model that cannot be loaded
  hands its chunks to the next route that takes them (`BACKEND_FALLBACK`), and is not
  tried again for its other route. Output order is by time.
- The language is passed to the model only by routes with `force_language` (Whisper by
  default). Granite and Qwen3-ASR detect it themselves, which keeps code-switched speech
  intact; Qwen3-ASR's reported language becomes the segment language. Qwen3-ASR names one
  language per call and translates the rest into it, so when it writes a chunk in a
  language that has less than 0.3 of the chunk's language evidence, and the chunk holds
  pieces too short to classify whose evidence was borrowed from a neighbour or a language
  span, the chunk is decoded again in runs of pieces with and without evidence of their own
  (`STT_CHUNK_SPLIT`): a second of English after Korean had made it translate the Korean
  ("마다가스카르는 ..." -> "Madagascar is ..."). Before a language
  is forced on Whisper, Whisper's own detection on the chunk must give it at least
  `stt.min_forced_language_prob` (0.1); otherwise the chunk is decoded in the language
  Whisper detects (`STT_LANGUAGE_OVERRIDDEN`). The VoxLingua107 classifier sometimes hears
  English as Welsh, Latin or Swahili, and Whisper forced to such a language translates.
  When a Whisper chunk's posterior, or Whisper's own detection on it, gives a second
  language at least `stt.rescore_language_mass` (0.1), the chunk is decoded in that language too and the
  decoding with the higher mean token log-probability is kept (`STT_LANGUAGE_OVERRIDDEN`
  when that is the second): Whisper's own detection also hears Welsh-accented English as
  Welsh, and the English decoding of English is the more probable one.
- Whisper can skip whole sentences inside its 30 s window (parliament speech: a 22-word
  sentence came out as "Grazie a tutti."), the words it keeps stretched over the chunk,
  and the speech LLMs (Granite, Qwen3-ASR) can write a sentence said twice in a row once.
  After a route has decoded its chunks, a chunk with at least 3 s of speech, spanning
  10 s or more, and fewer words per second of speech (letters and digits in languages
  written without spaces) than `stt.sparse_redecode_ratio` (0.75) of the median of the
  route's chunks in that language (chunks with 5 s of speech or more, at least five of
  them; a route with fewer, such as the catch-all, is held against the chunks every route
  before it decoded in that language) is decoded again by the same model in parts of at
  most `stt.sparse_part_sec` (12 s) and half the chunk, cut between its pieces of speech,
  in the language it was decoded in. The parts replace the one decoding when they hold at
  least 1.15 times its words plus one per part, and three more (`STT_SPARSE_REDECODED`);
  speech that is only slower than the rest comes out the same in parts and keeps its one
  decoding. A shorter chunk is not cut: in parts of 3 s or less Whisper writes its filler
  phrases ("Vielen Dank."). A Whisper chunk (of 10 s or more too) with a stretch of speech
  (touching pieces joined) of 1 s or more holding fewer words per second, by Whisper's word times, than
  `stt.sparse_hole_ratio` (0.25) of that median (a short sentence skipped beside a long
  one) is decoded again in parts cut before and after that stretch, kept when they hold
  three words more. With `stt.sparse_redecode_llm` false only Whisper chunks are checked,
  each route against its own chunks.
- Whisper writes subtitle credits it learned from videos over a pause, a noise or speech
  it does not make out, in the middle of real text too ("同じように男性はご視聴ありがとう
  ございました本を履く"; 8 of 650 FLEURS Japanese utterances on Whisper): thanks for
  watching in seven languages, Korean broadcast sign-offs ("MBC 뉴스 김성현입니다." for a
  breath before a sentence), a Chinese channel promotion and the Amara.org captioning
  credits (`stt_models.WHISPER_FILLERS`) are removed from every Whisper decoding with their words
  (`STT_FILLER_REMOVED`; `stt.whisper_drop_fillers`). Nobody says them in a meeting; a
  video that ends on one loses it. "Thank you." and "Vielen Dank." are speech and stay.
- Whisper fine-tuned on Common Voice (`scripts/finetune`, `configs/finetuned.yaml`) writes
  numbers as words: Common Voice's sentences hold no digits ("centocinquanta" where the base
  model writes "150"). On the `stt.per_language_models` routes (`stt.spelled_numbers`;
  "all": every Whisper route, "off": none) spelled numbers are turned into digits by
  text2num in en, fr, es, pt, de, nl, it and da (`audioanalizer.text.numbers`), and the
  words a number spans become one word from the first's start to the last's end, with
  their mean probability. Scale words stay words ("8 Millionen", "des millions"), so do
  percent phrases ("5 per cento") and isolated small numbers ("un", "two"). Without
  text2num nothing is converted (`STT_NUMBERS_NOT_CONVERTED`, once). Japanese kanji
  numerals follow the module's own rules, no text2num needed (newspaper style: "二十九日" ->
  "29日", "三万人" -> "3万人", "三分の一" -> "3分の1"; kept in words and idioms such as
  "一緒", "一つ", "十分", "二酸化", and a lone numeral only before a unit or, from 2 up, a
  counter: "三人" -> "3人", "一人" stays); the words a number touches become one word. A chunk such a route
  writes with letters outside its language's script (the French fine-tune once wrote
  "deux милли-cinq") goes to the chunk's next route (`stt.per_language_script_check`,
  `BACKEND_FALLBACK` naming the letters).
- A chunk in a language-ID span, with no more speech than `language_id.min_dwell_sec`
  (4 s: too short for a span of its own), whose posterior gives the languages of the
  file's spans less than half (a language the file shows nowhere else) is checked by Whisper's
  detection too, whatever route it was planned for (with `stt.whisper_route_check`):
  German cut into 1-2 s pieces the classifier is sure are Luxembourgish, Yiddish or
  Czech, which Whisper hears as German. When Whisper gives the span language at least
  `stt.span_language_share` (0.8) of what it gives its own top language, and more than
  it gives the classifier's language, the chunk takes the span language; failing that,
  on the same terms, the language of the file's spans Whisper hears most (English inside
  a Korean span the classifier hears as Uzbek, which by the combined opinions came out in
  Romanian). The forced-language veto and the rescoring do not apply to such a chunk (the
  same detection was just weighed). The chunk is then merged with the speech around it in
  that language, on whatever route that language takes. (`stt.span_piece_alone` true has
  the catch-all Whisper decode it alone when that route is a speech LLM's, since Granite
  left out the start of German chunks a piece merged into, "Wenn wir das wollen" -> "wir
  das wollen", when German went to Granite; on French, 1-3 s pieces cut out of Granite's
  sentences lost words on Whisper alone, "le front de mer de Kowloon" -> "le front de mer
  de".) Otherwise a catch-all chunk takes
  the combined opinions as above, and a chunk a tier took keeps its route, unless the two
  detectors' top languages differ (`stt.span_doubt_rescore`; 1.3 s of German the
  classifier hears as Tatar and Whisper as Russian): then Whisper decodes it alone, forced
  to its span language, and when the veto sets that language aside, in both, keeping the
  more probable decoding ("Denken Sie daran." against "Денкен зи даран."). A short switch
  both detectors hear stays as it was. A catch-all
  chunk longer than the dwell is not taken outright (it can hold two languages), but when
  its span language fails the test and another language of the file passes it, Whisper is
  forced to that language instead of the span's, the veto and the rescoring still
  applying (English in a German span, Whisper English 0.27 and German 0.12, came out in
  German). A chunk the
  classifier places in another of the file's languages is not doubted: English between
  German utterances, which Whisper heard as German, came out translated; nor is a longer
  one, which can hold two languages of which Whisper hears the one that dominates (a
  German and an English utterance in one 19 s chunk: Whisper German 0.97). 0 turns the
  check off.
- A segment's language label is then checked against its words
  (`stt.text_language_check`): among English, Spanish, French, German, Portuguese and
  Italian, each language counts the words of its `data/lexicons/stopwords.json` list that
  no other of the six lists ("the", "der", "las"; not "in" or "die"). When a segment of 4
  words or more has at least 2 of another language's, at least a fifth of its words, and
  more than twice its label's own, the label moves to that language and the text stays
  (`STT_LANGUAGE_RELABELLED`): Whisper forced to a German span writes the English it hears
  in English ("It is a very important achievement." labelled German), and a chunk vetoed
  to Welsh or Latin comes out in English words. Replayed on the bench runs with a dump, it
  fixed 29 of 44 wrong labels in 783 segments and broke none; on 1,700 single-language
  utterances it moves nothing.
- In a file one language holds 80 % of the transcribed speech, runs of segments (consecutive,
  less than 1 s apart, at most 10 s together) in a language with under 10 % of it are decoded
  again by Whisper forced to the main language when Whisper's detection on the run still gives
  that language `stt.min_forced_language_prob` (`stt.redecode_minority`,
  `STT_MINORITY_REDECODED`). Forced to the classifier's Dutch, Whisper translates
  Dutch-accented English ("First I will introduce myself" became "bestel introduceer
  mezelf"), and its hallucinated subtitle credits come out in Norwegian; all 36 such segments
  of three AMI meetings were English. A short switch Whisper hears clearly (the main language
  under that probability) stays, and a file that switches language every utterance has no
  main language.
- Granite / Qwen3-ASR return text and token scores (`avg_logprob`), not timings. The Qwen3
  forced aligner (11 languages: zh en yue fr de it ja ko pt ru es) times the words; the text
  is then split into segments after sentence ends and at gaps of 1 s or more, like
  Whisper's. Korean is aligned on whitespace words (the aligner's Korean splitter needs
  soynlp, which is LGPL / GPL and not used). The aligner drops punctuation inside a word
  ("3.5%" -> "35", "U.S." -> "US"); its words are matched back to the text with that
  punctuation, so `3.5%.` stays one word with its own timing.
- Whisper times its words itself (DTW over the cross-attention of its alignment heads),
  but those starts run early: by ~0.1 s inside speech and by up to ~0.5 s for a word
  after a pause, which DTW starts in the silence before it. Every Whisper word is
  therefore pulled into the VAD speech it overlaps most, and in the aligner's 11
  languages the chunk's text is retimed by the aligner (`stt.align_whisper`, on by
  default); each word keeps Whisper's probability (shared characters carry it over).
  The DTW timings stay when the aligner is missing or cannot align the text.
  On a two-voice TTS test (English, 106 s) median word-start error: DTW 115 ms,
  DTW + VAD 86 ms, retimed 29 ms (the same as Granite text timed by the aligner).
- `stt.keywords` biases every model that supports it: Granite's keyword list (up to
  2,000), Qwen3-ASR's context prompt, Whisper's initial prompt (capped at 223 tokens).
- `transcript.segments[].stt_model` names the model of each segment;
  `analysis.pipeline.stt_models` lists every model used with its languages, and
  `analysis.pipeline.stt` is the one that transcribed the most speech.
- Speaker-attributed STT (`stt.target_speaker.backend: dicow`, the default; stage
  `speaker_stt`, after `stt`): for multi-speaker English conversation (at least
  `min_speakers` diarized speakers who change at least `min_changes_per_min` times a minute,
  `min_language_share` of the first-pass words in `languages`) DiCoW
  (BUT-FIT/DiCoW_v3_3, Whisper large-v3-turbo conditioned on the diarization) transcribes
  each speaker on its own, in windows of at most 30 s over its diarized speech, overlapped
  speech included. Its segments replace the first pass's in that language and keep their
  speaker (stage `align` does not move them); `stt_model` is `"dicow:<model>"` and
  `analysis.pipeline.stt` names it `dicow`. Its words are timed by DTW over its alignment
  heads, kept inside the speaker's diarized speech; their text is DiCoW's lower case without
  punctuation, its spelled numbers as digits (unless `stt.spelled_numbers` is off), except
  that a run of single letters becomes the first-pass acronym they spell nearby ("GCC"), each
  word takes the cased, punctuated form of the first-pass word with the same letters closest
  in time (within `format_max_shift_sec`), and the first word of a segment is capitalised. A word confidence is DiCoW's token probability. First-pass
  segments in other languages stay, as does one no diarized speech touches.
- STT runs in chunks of at most `stt.max_chunk_sec`, cut at speech-region boundaries; a
  longer region is split at its quietest 20 ms frame.

## Affect without a trained model

Each speaker is their own reference, so no per-language or per-person training.

- F0 is converted to **semitones** (log scale). A +3 semitone jump means the same
  thing for a 100 Hz voice and a 220 Hz voice; raw Hz does not.
- Intensity for affect is the **syllable-peak envelope**: the highest 30 ms level of
  the speaker's voiced frames within a centred 0.3 s window. Raw frame levels swing by
  10 dB or more inside every syllable, which would bury a turn spoken 4-6 dB louder.
  (`voice.intensity_*` stays frame-level.)
- Syllable rate: the speaker's nuclei within +-1 s, divided by their own active time
  in that window.
- Two baselines per speaker:
  - **global**: median and MAD over the whole session. Answers "is this unusual
    for this person?" A speaker who is heated for 5 minutes stays flagged.
  - **ema** (f0 only): a time-aware exponential moving average of the speaker's earlier
    f0, `alpha_i = 1 - exp(-dt_i / ema_window_sec)` in wall-clock seconds, each value
    held until the next voiced frame, seeded with the speaker's median. Answers "did
    this just change?" It adapts, so sustained states fade out of it. That is why it
    is reported next to the global z, not instead of it.
- Robust z: `(x - median) / (1.4826 x MAD)`, with a floor on the MAD (0.5 st, 1 dB,
  0.25 syl/s) so a very steady voice does not turn noise into huge z-scores.
- `arousal_index` = mean of the available global z-scores for f0, intensity and
  syllable rate, per voiced frame. `arousal_timeline` averages it per
  `prosody.affect_timeline_sec`.
- `high_arousal_segments`: `arousal_index` smoothed by a 0.75 s running median over the
  speaker's voiced frames; frames >= `high_arousal_threshold` are hot; hot stretches
  less than 1 s apart are bridged; a span is kept when it holds >= 1 s of hot frames.
  `high_arousal_ratio` = hot frames inside kept spans / the speaker's voiced frames.

### Against the accent group (`affect.group_relative`)

The speaker-relative block cannot tell an ordinary regional style from a heated state
when a speaker is intense from start to end, and the raw `voice.*` numbers invite a
reader to compare them with their own group's norm. `group_relative` puts the speaker's
delivery next to a group norm instead (docs/ACCENT_AFFECT_PLAN.md part C):

- Norms: `data/norms/prosody_by_accent.json` (scripts/accent_norms.py --table), per
  group `"<language>:<accent label>"` the median and spread (1.4826 x MAD across
  speakers) of `affect.baseline.f0_mad_semitones` (how far the pitch moves around the
  speaker's own median), `affect.baseline.intensity_mad_db` (the same for the
  syllable-peak level) and `affect.baseline.rate_median_syl_per_sec`, measured with
  this pipeline's own Prosody stage on Common Voice 27 read speech (one speaker per
  recording, CC0). A feature with no spread in a group is left out.
- Why spreads and not the `voice.*` ranges: the same speakers' clips with their quiet
  leading and trailing frames trimmed moved `voice.intensity_range_db` by up to -10.8 dB
  and `voice.f0_range_semitones` by up to +7.4 st, the two MADs by at most 0.4 dB and
  0.1 st (19 speakers, 2026-11-15). A p5-p95 range depends on how much quiet material
  sits at the utterance edges, which says more about the recording or its editing than
  about the voice. `voice.monotony_index` is 0 for most speakers (58-69 %), so its spread
  across a group is near 0 and any z-score against it is meaningless.
- `own_group`: when the accent label is calibrated (its model has a `calibration.json`:
  an uncalibrated softmax is overconfident and gates nothing), reaches
  `text.group_relative_min_confidence` (0.5) and its group has a norm: `z` = robust z-scores `(speaker value - group
  median) / group spread`, keyed by the field compared; `accent` and
  `accent_confidence` name the group.
- `listener_group`: `text.listener_groups` (language -> label, e.g. `{"en": "us"}`)
  gives the same z-scores against that group of the speaker's language, so Stage 2 can
  say "ordinary for the speaker's group, well above the listener group's norm". Empty by
  default (`null` here): the audience is a fact about the deployment, set by whoever
  knows it. Accent analysis itself is on by default (`text.accent_backend: ecapa`).
- Shipped table (2026-11-15): 38 groups, en 15, fr 9, de 4, es 10, at least 15 speakers
  each (5,068 speakers). On that data the raw delivery differs between accent groups
  (syllable rate in every language; the f0 spread in en and es, the intensity spread in
  en and fr) while the speaker-relative arousal does not, and the effects are small: a
  group norm moves a z-score by part of a spread.
- `null` when the language has no norms (or `text.accent_norms: false`); with norms
  but no confident accent, `own_group` is `null` and `note` says why.
- Limits: read speech has a narrower range than conversation, so the z-scores are
  relative positions, not thresholds; the median syllable rate comes from 2 s windows,
  so it moves in steps of about 0.5 syl/s (0.7-1.1 of a group spread) and its z-score is
  coarse; it is a distance in acoustic features, not a model of how
  listeners hear the speaker (no permissively licensed listener-judgement data is
  known).
- Stage 2 rule: never call a speaker aggressive from prosody while their delivery is
  within their own group's norm; anger needs the text as well.

What this does **not** do: tell angry from excited. Both are high arousal; the
difference (valence) is not reliably recoverable from prosody alone. Stage 2 can
combine `arousal` with `content.sentiment` and the transcript if it needs that.
`model_emotion` stays as an optional slot for a trained SER model, off by default.
The threshold 1.5 is a starting value, not yet calibrated on labelled speech.

## Audio events

`audio_events` lists sounds other than speech. The model is the Audio Spectrogram
Transformer fine-tuned on AudioSet (`MIT/ast-finetuned-audioset-10-10-0.4593`,
BSD-3-Clause weights, 527 classes). Each reported type is a set of AudioSet classes
(`audio_events.types`):

| Type | AudioSet classes |
|---|---|
| `laughter` | Laughter, Baby laughter, Giggle, Snicker, Belly laugh, Chuckle, chortle |
| `applause` | Applause, Clapping |
| `cheering` | Cheering |
| `music` | Music |
| `cough` | Cough, Throat clearing, Sneeze |
| `crying` | Crying, sobbing |
| `phone` | Telephone bell ringing, Ringtone |

- The model classifies windows of `window_sec` (10.24 s, its input length) every
  `hop_sec` (2 s). A type's score in a window is the highest sigmoid of its classes.
- A window says whether a sound is somewhere in it, not where. The file is cut into
  cells of `hop_sec`. A cell's score is the lowest score of the windows that contain it,
  so one window without the sound rules its cells out. Times are on this grid: a short
  laugh comes out as about one cell, less tightly in the last window's length of the file.
- An event is a run of cells at or above the type's threshold (`audio_events.thresholds`,
  else `threshold`), joined across gaps of at most `merge_gap_sec`. `confidence` is its
  highest cell score. `count_by_type` and `total_sec_by_type` cover every type the model
  has a class for, zeros included.
- Laughter can also come from a conversational-laughter detector (`laughter_backend`
  `jrgillick`, off by default: jrgillick/laughter-detection's `resnet_with_augmentation`, MIT, trained on
  Switchboard telephone conversations). AudioSet's laughter is mostly laughter that fills
  a clip; a meeting's is mostly one person's short chuckle among others' speech, which AST
  scores near zero. The detector scores 1 s windows of an 8 kHz mel spectrogram every
  `laughter_stride` frames (186 ms at 8), its track is low-passed at 0.215 Hz, and a run
  over `laughter_threshold` (0.3) longer than `laughter_min_sec` (0.2 s) is a laugh; its
  `confidence` is the run's highest smoothed probability. Its laughs and AST's are joined
  (overlapping or at most `merge_gap_sec` apart). On AMI's four test meetings (274
  annotated laughs) it finds half at precision 0.64, where AST finds a fifth at its best
  threshold. It is off by default because on speeches it hears laughter in speech: 232
  laughs an hour on parliament speeches (VoxPopuli) that hold none, where AST reports none,
  and about 210 an hour on podcasts (GigaSpeech) and earnings calls (Earnings-22); on
  ICSI's meetings, held out, its F1 is 0.21. Setting its dB reference from the speech level
  instead of the file's peak (`laughter_speech_ref_db`) does not remove those false laughs.
  Either model alone still reports laughter.
- `speakers_active`: the diarized speakers during the event, most overlap first. A laugh
  is often diarized as its laugher's speech; a listener's laugh may not be diarized at all.
- `turn_speaker_id`: whose conversation turn the event's start fell in (the latest such
  turn), else whoever ended a turn at most `response_window_sec` (2 s) before it.
- `speakers[].interaction.events_in_turns`: per type, the events whose
  `turn_speaker_id` is the speaker. These are laughter or applause in or right after their
  turns, whoever made the sound.

## Main-speaker signals (all deterministic)

| Signal | Definition | Weight (default) |
|---|---|---|
| `speech_share` | the speaker's speech time / the speech time of all speakers (overlap counts for each speaker; `conversation.speech_share` is per file duration) | +0.30 |
| `turn_share` | the speaker's turns / all turns | +0.10 |
| `longest_monologue_sec` | the speaker's longest turn (scored as min(sec / 180, 1)) | +0.20 |
| `answer_ratio` | questions received (the speaker gave the earliest reply) / contributions | +0.15 |
| `question_ratio` | questions asked / contributions | -0.10 |
| `transition_centrality` | eigenvector centrality in the symmetrised turn-transition graph, max speaker = 1 | +0.15 |
| `backchannel_ratio` | backchannels / the speaker's contributions | -0.10 |
| `spoke_first` / `spoke_last` | opens / closes the session | +0.05 each |

A contribution is a turn or a transcript segment outside the speaker's turns (a
backchannel, or a short answer or question the turn layer counts as listener feedback);
the three ratios are capped at 1 for scoring. A signal that is `null` (no transcript) is
listed in `signals_missing`, and its weight is shared out over the computed signals of
the same sign, so the positive and the negative weight totals stay as configured. `raw_score` is the weighted
sum and decides `rank`; `score` is `raw_score` clipped to [0, 1] for display. Weights
are config (`main_speaker_weights`), echoed in `analysis.main_speaker_weights`. The
threshold for "is main" is left to Stage 2 because it depends on the format (panel vs
interview).

## Warnings

`analysis.warnings[]` carries `code`, `message` and, where it applies, a time span.

| Code | Meaning |
|---|---|
| `MULTIPLE_AUDIO_STREAMS` | the file has several audio tracks; the default (else the first) one is analyzed |
| `KEEP_MP3_IGNORED` | `--keep-mp3` given for an audio file: there is no video, so no mp3 is made |
| `KEEP_MP3_FAILED` | the extracted mp3 could not be saved where `--keep-mp3` says (the analysis goes on) |
| `STAGE_FAILED` | a stage raised an error; the run went on without its output (message: stage, error) |
| `AUDIO_TOO_SHORT` | audio shorter than 0.5 s: audio-quality metrics skipped |
| `SINGLE_CHANNEL_ANALYZED` | stereo with a silent or phase-inverted channel: one channel analyzed |
| `CLIPPING_DETECTED` | clipped samples found (spans in `clipping_segments`) |
| `DROPOUT_DETECTED` | digital-silence cuts inside speech; "low confidence" on gated audio |
| `HUM_DETECTED` | 50 / 60 Hz mains hum |
| `NOISE_GATED` | too little real background: noise floor is an upper bound, SNR a lower bound |
| `NOISE_FLOOR_UNKNOWN` | no usable frame for a noise floor |
| `AQ_NO_VAD` | no speech regions: audio quality used percentile heuristics |
| `NO_SPEECH` | VAD found no speech |
| `NO_SPEAKERS` | diarization produced no segment |
| `OVERLAP_NOT_MEASURED` | the diarization backend cannot represent overlap: overlap fields are null |
| `SPEAKER_CAP_REACHED` | the speaker count hit `diarization.max_speakers` and one more was supported |
| `BACKEND_FALLBACK` | a configured model was not available; a model-free fallback (or, for STT, the next model covering the language) ran |
| `LANGUAGE_ID_SKIPPED` | language ID off: language is `und` |
| `LANGUAGE_ID_NO_INPUT` | language ID had no speech to classify |
| `LANGUAGE_ID_LOW_CONFIDENCE` | no confident language decision; best guess kept |
| `STT_SKIPPED` | STT off or no STT model loadable: transcript tier unavailable |
| `STT_EMPTY` | STT ran but produced no text |
| `STT_UNTRANSCRIBED` | some speech regions got no transcript (spans given) |
| `STT_LANGUAGE_REJECTED` | Whisper does not support the detected language; re-run with its own detection |
| `STT_LANGUAGE_OVERRIDDEN` | language ID's language for a chunk got less than `stt.min_forced_language_prob` in Whisper's own detection, so the chunk was decoded in the language Whisper detected; or the chunk was decoded in two candidate languages (`stt.rescore_language_mass`, or the span language the veto set aside: `stt.span_doubt_rescore`) and the second was the more probable (forcing a wrong language makes Whisper translate) |
| `LANGUAGE_RELABELLED` | a language-ID span's transcript words are mostly another language's (at least 20 words, 80 %): the span, the distribution and the primary language moved to it (span given) |
| `STT_MINORITY_REDECODED` | a run of segments in a language with under 10 % of the file's speech, in a file one language holds 80 % of, was decoded again in the main language, which Whisper's detection still heard there (`stt.redecode_minority`); the old and new text given (span of the run given) |
| `STT_LANGUAGE_RELABELLED` | a segment's words are clearly another language's than the one it was decoded in (`stt.text_language_check`): its label moved to that language, its text unchanged (span of the segment given) |
| `STT_FILLER_REMOVED` | Whisper wrote a subtitle credit it learned from videos ("ご視聴ありがとうございました", "Thanks for watching!", an Amara.org credit) where nobody said it, and the phrase was removed with its words (`stt.whisper_drop_fillers`; span of the chunk given). The parts of a chunk decoded again for skipped speech lose theirs without it (`STT_SPARSE_REDECODED` gives their words) |
| `STT_NUMBERS_NOT_CONVERTED` | `stt.spelled_numbers` asks for spelled numbers to become digits on some Whisper route but text2num is not installed: the numbers a Common Voice fine-tune writes as words stay words |
| `STT_CHUNK_SPLIT` | Qwen3-ASR wrote a chunk in a language its language evidence barely gives, and the chunk held pieces too short to classify: it was decoded again in parts, those pieces apart (span of the original chunk given) |
| `STT_SPARSE_REDECODED` | a chunk held far fewer words for its speech than the other chunks of its language (`stt.sparse_redecode_ratio`), or a Whisper chunk next to none in one stretch of speech (`stt.sparse_hole_ratio`), and was decoded again in parts by the same model, which held clearly more: the model had skipped speech or written a sentence said twice once (span of the chunk given) |
| `STT_NO_WORD_TIMINGS` | text the forced aligner could not time and that has no timings of its own (Granite / Qwen3-ASR text, or Whisper's without alignment heads; aligner missing, a language it lacks, or an alignment that failed again on retry and on the CPU, named in the message): those segments have no words |
| `TARGET_SPEAKER_SKIPPED` | `stt.target_speaker` is on but less than its `min_language_share` of the first-pass words are in its languages: the first-pass transcript is kept |
| `TARGET_SPEAKER_UNAVAILABLE` | `stt.target_speaker` is on but its model could not be loaded: the first-pass transcript is kept |
| `AUDIO_EVENTS_UNKNOWN_CLASS` | `audio_events.types` names AudioSet classes the model does not have: they are left out (a type with none left is not reported) |
| `ALIGN_SPEAKER_AMBIGUOUS` | a segment without word timings has no dominant speaker |
| `ALIGN_UNASSIGNED` | a segment overlaps no diarized speech |

## Language coverage (requirement: every language IBM operates in)

"All languages" is not one switch. Each metric has its own coverage ceiling, so
the design is **tiered degradation + honest reporting**, not a fixed language list.

| Tier | What works | Depends on |
|---|---|---|
| A. acoustic | diarization, VAD, voice, affect/arousal, overlaps, interruptions, latency, acoustic syllable rate | nothing language-specific |
| B. transcript | STT text, word confidences, WPM, sentence punctuation, TTR | an STT model that covers the language |
| C. lexical | filler / backchannel / correction / question lexicons, text sentiment (Laya), text syllable counting, CJK word segmentation | per-language data or model support |

Rules:
- Tier A is always computed. Speaking rate uses **acoustic syllable-nucleus
  detection** (de Jong & Wempe) where no text counter exists, so it works for every
  language.
- Tier B routes each piece of speech by language (see "STT routing"): Whisper large-v3
  (es de it), Qwen3-ASR (pt), Granite Speech (en fr ja, and mixed es de pt with English),
  Qwen3-ASR (ko zh and its other languages), Whisper (99). For a
  language Whisper does badly on, `per_language_models` routes to a Whisper fine-tune
  (a repo or local folder) whose license passes `LICENSES.md`. Meta Omnilingual ASR is
  not used (its decoder needs kenlm, LGPL); MMS / SeamlessM4T are CC-BY-NC. Neither is
  eligible.
- Tier C degrades per language. Missing lexicon -> the metric is `null` with a note,
  never a silent zero. `tier_reached` reports the tier whose resources were actually
  applied.
- Every output carries `language_support`: for each detected language, which tier
  was reached and which specific metrics were skipped. Stage 2 reads this before
  trusting a criterion.
- Lexicon files are keyed by ISO 639-1/639-3 so adding a language is a data PR, not code.

Priority order for Tier C data: en, es, pt, de, fr, it, ja, zh, ko, hi, ar, then
by IBM workforce footprint.

## Open questions

1. Accent models: only English has a usable open classifier today. The field stays
   for all languages with `null` + a note elsewhere.
2. `topic_boundaries_sec` via TextTiling is weak on short conversations. It now
   needs >= 8 segments and reports the method name; revisit with real data.
3. ~~Emotion model is English-trained.~~ Resolved 2026-11-07: replaced by the
   speaker-relative `affect` block; trained SER is optional and off.
4. `timeline.resolution_sec` fixed at 1.0 or configurable? (Currently config.)
5. Do we want per-segment `voice` metrics (F0 per segment) or is the
   per-speaker aggregate + `timeline.f0_hz_by_speaker` enough?
6. Calibration needs labelled data (second PC): Laya temperature, accent softmax (done
   for the fine-tuned accent models: calibration.json),
   language-ID `min_confidence` / `min_dwell_sec` / `window_sec`, the router's
   `stt.max_unsupported_mass` (0.2) on code-switched speech, the clusterer's d' 4.5,
   `high_arousal_threshold`, lexicon rules per language.
