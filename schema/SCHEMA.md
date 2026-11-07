# Stage-1 Output Schema (v0.1.0 draft)

Input: one mp3. Output: one JSON holding every measurement we can compute
deterministically (STT + signal processing + rule-based text metrics). No LLM.
Criteria-based judgement is Stage 2 and consumes this JSON.

Example: `analysis_output.example.json`

## Design rules

- **Measure, don't judge.** Every field is a measurement or a model probability.
  The only derived ranking is `main_speaker_candidates[].score`, and even that
  ships with its raw `signals` so a consumer can re-rank.
- **Units in key names.** `_sec`, `_hz`, `_db`, `_lufs`, `_wpm`, `_ratio`.
- **Confidence next to every model output.** STT, language ID, accent,
  emotion, speaker count all carry a confidence or probability.
- **`null` means not computed / not applicable**, never "zero".
  A `note` string explains why where useful (e.g. no accent model for `ko`).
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
| `analysis` | Which models/versions produced this, how long it took, warnings | pipeline |
| `input` | File facts | ffprobe / mutagen |
| `audio_quality` | Is the recording good enough to trust the rest? | pyloudnorm, custom DSP |
| `language` | Which language(s), where, code-switching | SpeechBrain lang-id, Whisper |
| `conversation` | Whole-group dynamics: who talks to whom, overlaps, balance | diarization + transcript |
| `main_speaker_candidates` | Ranked speakers with the raw signals behind the rank | derived |
| `speakers[]` | Everything about one speaker: voice, delivery, interaction, content | all of the above |
| `transcript` | Speaker-attributed, word-timed text with STT confidences | faster-whisper + alignment |
| `timeline` | Fixed-resolution arrays for plotting / windowed analysis | all |

## Per-speaker sub-sections

- `voice` — acoustic/prosodic: F0 stats, intensity, jitter/shimmer/HNR, formants, monotony.
- `delivery` — rate, pauses, fillers, disfluencies, STT-confidence-based clarity proxy.
- `interaction` — interruptions, overlaps, backchannels, questions asked/received, response latency.
- `content` — lexical stats (TTR, MATTR), keywords (TF-IDF), text sentiment.
- `affect` — speaker-relative prosodic arousal. **No trained emotion model.** See below.

## Affect without a trained model

Each speaker is their own reference, so no per-language or per-person training.

- F0 is converted to **semitones** (log scale). A +3 semitone jump means the same
  thing for a 100 Hz voice and a 220 Hz voice; raw Hz does not.
- Two baselines per speaker:
  - **global**: median and MAD over the whole session. Answers "is this unusual
    for this person?" A speaker who is heated for 5 minutes stays flagged.
  - **ema**: exponential moving average, window ~60 s. Answers "did this just
    change?" It adapts, so sustained states fade out of it. That is why it is
    reported next to the global z, not instead of it.
- `arousal_index` = mean of available global z-scores for f0, intensity and
  syllable rate. Robust z: `(x - median) / (1.4826 * MAD)`.
- `high_arousal_segments` are runs with `arousal_index >= high_arousal_threshold`.

What this does **not** do: tell angry from excited. Both are high arousal; the
difference (valence) is not reliably recoverable from prosody alone. Stage 2 can
combine `arousal` with `content.sentiment` and the transcript if it needs that.
`model_emotion` stays as an optional slot for a trained SER model, off by default.

## Main-speaker signals (all deterministic)

| Signal | Intuition |
|---|---|
| `speech_share` | Talks the most |
| `turn_share` | Takes many turns (moderators also score high here) |
| `longest_monologue_sec` | Holds the floor for long stretches (presenters) |
| `question_ratio` / `answer_ratio` | Askers tend to be hosts/interviewers; answerers tend to be the subject |
| `transition_centrality` | Turn-taking graph: everyone speaks before/after this person |
| `spoke_first` / `spoke_last` | Opens/closes the session |
| `backchannel_ratio` | High = mostly "yeah / 네 / 음" → listener, not main |

Score is a weighted combination; weights are config, not code. Threshold for
"is main" is left to Stage 2 because it depends on the format (panel vs interview).

## Language coverage (requirement: every language IBM operates in)

"All languages" is not one switch. Each metric has its own coverage ceiling, so
the design is **tiered degradation + honest reporting**, not a fixed language list.

| Tier | What works | Depends on |
|---|---|---|
| A. acoustic | diarization, VAD, voice, affect/arousal, overlaps, interruptions, latency, acoustic syllable rate, acoustic filler detection | nothing language-specific |
| B. transcript | STT text, word confidences, WPM, question marks, TTR | an STT model that covers the language |
| C. lexical | filler/backchannel lexicons, text sentiment (Laya), per-language rate norms, CJK word segmentation | per-language data or model support |

Rules:
- Tier A is always computed. Speaking rate uses **acoustic syllable-nucleus
  detection** (de Jong & Wempe) as the primary method so it works for every
  language; text-based syllable counting is an upgrade where a counter exists.
- Tier B uses an STT registry keyed by language. Default Whisper large-v3
  (99 langs). For languages Whisper lacks or does badly on, route to Meta
  Omnilingual ASR (1,600+ langs, Apache-2.0). MMS / SeamlessM4T are CC-BY-NC and
  are **not** eligible.
- Tier C degrades per language. Missing lexicon → the metric is `null` with a note,
  never a silent zero.
- Every output carries `language_support`: for each detected language, which tier
  was reached and which specific metrics were skipped. Stage 2 reads this before
  trusting a criterion.
- Lexicon files are keyed by ISO 639-1/639-3 so adding a language is a data PR, not code.

Priority order for Tier C data: en, es, pt, de, fr, it, ja, zh, ko, hi, ar, then
by IBM workforce footprint.

## Open questions

1. Accent models: only English has a usable open classifier today. Keep the
   field for all languages and fill `null` + `note` elsewhere?
2. `topic_boundaries_sec` via TextTiling is weak on short conversations.
   Keep as-is with method name attached, or drop until better?
3. ~~Emotion model is English-trained.~~ Resolved 2026-11-07: replaced by the
   speaker-relative `affect` block; trained SER is optional and off.
4. `timeline.resolution_sec` fixed at 1.0 or configurable? (Currently config.)
5. Do we want per-segment `voice` metrics (F0 per segment) or is the
   per-speaker aggregate + `timeline.f0_hz_by_speaker` enough?
