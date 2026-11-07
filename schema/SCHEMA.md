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
- `content` — lexical stats (TTR, MATTR), keywords (TF-IDF), sentiment, speech-emotion.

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

## Open questions

1. Accent models: only English has a usable open classifier today. Keep the
   field for all languages and fill `null` + `note` elsewhere?
2. `topic_boundaries_sec` via TextTiling is weak on short conversations.
   Keep as-is with method name attached, or drop until better?
3. Emotion model is English-trained (IEMOCAP). Report for all languages with a
   warning, or gate on `language.primary == "en"`?
4. `timeline.resolution_sec` fixed at 1.0 or configurable?
5. Do we want per-segment `voice` metrics (F0 per segment) or is the
   per-speaker aggregate + `timeline.f0_hz_by_speaker` enough?
