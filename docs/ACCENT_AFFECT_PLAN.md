# Accent-aware affect: design proposal (2026-11-12)

Status (2026-11-15): in stage 1 (the owner's decision, 2026-11-15). Built: part C in the
pipeline (per-language accent models, calibrated probabilities with abstention,
`speakers[].affect.group_relative`, schema 0.4.0), the part B norms for en / fr / de / es
and their table (`data/norms/prosody_by_accent.json`, 38 groups), the part A label sets and
training / calibration scripts, the fr / de / es accent models (adopted in
`configs/finetuned.yaml`) and an end-to-end check on test conversations. Results:
`ops/log/2026-11-15/results.md`. Training runs on the second PC only.

Changes from the proposal below, from the results so far:
- Part A trains CommonAccent's ECAPA whole with a new head per language
  (`ecapa_finetune.py --locale`) rather than a head on the frozen VoxLingua107 encoder:
  for English the whole-model fine-tune beat the head-only one (2026-11-14, clip accuracy
  0.472 against 0.445). The frozen encoder with a nearest-class-mean head is the bar each
  model has to clear. The CommonAccent XLS-R models for German / Spanish / Italian (MIT,
  trained on Common Voice) are held back (main session, 2026-11-15, on the owner's "your
  call"): they are tried for German and Spanish only if the ECAPA models with this
  project's label sets miss the bar, since they need a wav2vec2 port (300 M parameters,
  several times the ECAPA cost per window) and use other label sets; Italian cannot be
  checked on held-out speakers (216 speakers with an accent field), so its model would
  be adopted untested, which the adoption rule does not allow.
- Italian and Japanese get no accent model: their accents field is free text with too few
  speakers per value (Italian 216 speakers in 171 values).
- Part B, all four languages (5,068 speakers): the raw delivery numbers differ between
  accent groups (syllable rate p 3e-15 to 4e-5, intensity range p <= 0.004), the
  speaker-relative arousal does not (every p >= 0.088): part C is needed. The effects are
  small (epsilon^2 at most 0.054), so a group norm moves a z-score by part of a spread.
- The own-group comparison needs a calibrated accent label (`calibration.json`): an
  uncalibrated softmax is overconfident and would gate nothing.
- The norms compare spreads, not ranges (2026-11-15, after the end-to-end test): the
  p5-p95 pitch and intensity ranges moved by up to 7 st / 11 dB when the same speakers'
  clips had their quiet edges trimmed, the f0 and syllable-peak MADs by at most 0.1 st /
  0.4 dB; the monotony index is 0 for most speakers. The table now holds the f0 MAD, the
  syllable-peak intensity MAD and the median syllable rate. Of the part B group
  differences, the syllable rate holds in all four languages, the f0 spread in en and es,
  the intensity spread in en and fr; the intensity-range difference may partly be
  recording set-ups.

## The problem

The same delivery means different things in different places. A speaker from region A
whose ordinary speech is loud, fast and wide in pitch can sound harsh or angry to
listeners from region B who do not know A's way of speaking. The transcript is not
affected (a word is the same word in any accent, and British / American spelling is
already scored as one: Whisper's English normaliser). What is affected is the reading of
the delivery: arousal, "sounds aggressive", "sounds rude".

## What the pipeline does today

- `speakers[].affect` is **speaker-relative**: f0 in semitones, syllable-peak intensity
  and syllable rate as robust z-scores against the speaker's own session median (global)
  and recent past (EMA). A speaker whose normal is loud and fast is not flagged for it,
  only for what rises above their own normal. No trained emotion model; valence comes
  from the text (`content.sentiment`), not from prosody (`schema/SCHEMA.md`, "Affect
  without a trained model").
- `speakers[].accent` exists for **English only**: CommonAccent ECAPA (MIT), English
  accents of Common Voice, uncalibrated. Every other language gets `null` with a note.

Three gaps follow:

1. **No baseline to compare against.** On a short clip, or with a speaker intense from
   start to end, "their normal" is the intense delivery, and an ordinary regional style
   cannot be told from a heated state.
2. **No group reference.** The absolute delivery numbers (`voice.*`, pitch range,
   speech rate) are reported raw; a reader, or Stage 2, compares them with its own norm,
   which is exactly B judging A.
3. **No accent outside English** (French: Paris, the south, Québec, Belgium, Africa
   cannot be told apart).

## The proposal

Three parts. Only the first needs training; none touches the speech recognisers.

### A. Accent ID per language (training on the second PC)

- **Model.** Keep the ECAPA encoder the pipeline already runs for language ID
  (`speechbrain/lang-id-voxlingua107-ecapa`, Apache-2.0) frozen, and train a small head
  per language on its pooled embeddings. Unfreeze the last block only if the head alone
  is weak. Fits the 6 GB GPU easily; no new runtime dependency.
- **Existing models to beat.** CommonAccent has MIT-licensed XLS-R accent classifiers for
  English, German (4 accents), Spanish and Italian on Hugging Face; none for French.
  They are evaluated first on the same held-out speakers. If one beats the head, it is
  used for that language (cost: an XLS-R 300M model per language, slower than ECAPA).
- **Data.** Common Voice Scripted Speech (CC0-1.0, on Mozilla Data Collective), whose
  `accents` column is self-reported and free text since version 8. Downloading means
  accepting the Data Collective's terms (among them: no attempt to identify speakers), so
  **the owner downloads it**; it goes to the second PC, not into OneDrive. The free text
  is mapped to a fixed label set per language; labels with too few speakers fold into
  "other".
- **Order.** French first (no model exists), then German / Spanish / Italian (against
  CommonAccent), English (against the current model), Portuguese and Japanese. Korean
  last: no dialect-labelled data under a permissive license is known (the large Korean
  dialect corpora are not MIT / Apache / CC0 and stay out).
- **Training rules.** Speaker-disjoint train / dev / test splits (otherwise it learns
  speakers, not accents); clips capped per speaker; class balance by speaker, not clip.
- **Measures.** Per-class recall and macro accuracy on held-out speakers with bootstrap
  intervals, the confusion matrix, calibration error before and after temperature
  scaling. Below a confidence threshold the output abstains (`und`). For English, also
  non-read speech with first-language labels (VoxPopuli's accented English, to check).
- **Adoption rule.** A head replaces "no accent" or an existing model for a language only
  where its macro recall is clearly higher on held-out speakers (interval excluding 0).

### B. Prosody norms per accent group (statistics, no training)

- Run the existing prosody code on Common Voice, per speaker, and aggregate per accent
  group: median and spread across speakers of pitch range (semitones), intensity
  dynamics, syllable rate, with bootstrap intervals and the speaker count. Shipped as a
  small table (`data/norms/prosody_by_accent.json`; numbers derived from CC0 data).
- **Measure before changing any output.** On Common Voice's neutral read sentences:
  does today's speaker-relative `high_arousal_ratio` differ between accent groups (it
  should not), and do the raw delivery numbers differ (expected: yes, and that is what
  gets misread)? If the groups do not differ, part C is not needed and the plan stops
  here with that result written down.
- **Caveat.** Common Voice is read aloud; spontaneous speech has a wider range. The norms
  are used as relative positions within a group, and checked on spontaneous speech with
  region metadata if a permissively licensed set turns up.

### C. Output and Stage 2

- `speakers[].accent` for every language with a model; calibrated probabilities; `und`
  when abstaining; the label set per language documented in `schema/SCHEMA.md`.
- New `speakers[].affect.group_relative` (name to settle): for a confident accent, the
  speaker's pitch range, intensity dynamics and syllable rate as z-scores against their
  group's norm, with the group, its speaker count and "read speech" as the source.
- Optional `listener_group` (config): the same z-scores against another group's norm, so
  Stage 2 can say "ordinary for A, well above B's norm: may sound harsh to listeners from
  B". This is a distance in acoustic features, not a model of perception: no permissively
  licensed data with listener judgements across regions is known.
- Stage 2 rule: never call a speaker aggressive from prosody while their delivery is
  within their group's norm; anger needs the text as well.

## Accent is a sensitive attribute

An accent can stand in for national or ethnic origin. It is used here only to read a
delivery fairly, never reported as nationality, and stays switchable off
(`text.accent_backend: none`).

## Steps, and what needs the owner

| Step | Work | Owner needed for |
|---|---|---|
| 0 | Common Voice French (then German, Spanish, Italian, English) to the second PC | the Data Collective download and its terms |
| 1 | Label counts per accent; prosody norms; the bias check of part B | |
| 2 | Accent heads trained and compared with CommonAccent | |
| 3 | Schema, pipeline, tests, `bench/RESULTS.md` | |
| 4 | The Stage 2 contract | whether accent stays on by default; whether `listener_group` is wanted |

Step 1 already answers whether the problem shows in numbers; training starts only after.

Decided (2026-11-15): accent analysis stays on by default (the owner), with
`affect.group_relative` from the shipped norms table. `text.listener_groups` stays empty
by default (main session, on the owner's "your call"): who is listening is a fact about
the deployment, not something the recording shows, so an integration sets it when it
knows its audience.
