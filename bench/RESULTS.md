# Results

Measured on the second PC (RTX 3060 6 GB laptop GPU, thermally throttled to 200-1000 MHz
during these runs, so the speed figures are a floor), 2026-11-09, with this checkout's
code as it stood at each run (it changed during the day: see Caveats at the end). How the
numbers are made: [README.md](README.md).

## English: the Open ASR Leaderboard sets

WER %, default config (`audioanalizer analyze` as it runs), a random sample of each test
set (seed 0) joined into ~10-minute sessions. "Session" is the same corpus WER over each
session's text joined in order, blind to which utterance a word was assigned to (see the
alignment note below); it is the transcript's own quality. Published columns are the
leaderboard's numbers for the full test sets.

| Set | Utterances | This pipeline | 95 % CI | Session | Whisper large-v3, this harness (utterance / session) | Whisper large-v3, leaderboard | Qwen3-ASR 1.7B, leaderboard | Scribe v2, third party |
|---|---|---|---|---|---|---|---|---|
| LibriSpeech test-clean | 200 | 1.14 | 0.73-1.56 | 1.09 | | 2.01 | 1.63 | |
| LibriSpeech test-other | 200 | 5.41 | 3.14-8.60 | 3.26 | 4.01 / 3.90 (100) | 3.91 | 3.40 | 2.5 |
| AMI (IHM) | 300 (278 with words) | 12.70 | 10.64-15.17 | 11.12 | 21.76 / 18.60 | 15.95 | 10.56 | 11.0 |
| Earnings-22 | 100 | 11.55 | 9.58-13.82 | 10.76 | 12.89 / 11.10 | 11.29 | 10.25 | 8.0 |
| VoxPopuli | 100 | 8.42 | 6.43-10.85 | 7.20 | | 9.54 | 6.35 | |

Paired differences on the same utterances (bootstrap 95 % CI):

| Set | Comparison | Utterances | WER | Difference |
|---|---|---|---|---|
| AMI | Whisper alone -> this pipeline | 278 | 21.76 -> 12.70 | -9.06 (-11.83 to -6.38) |
| LibriSpeech test-other | Whisper alone -> this pipeline | 100 | 4.01 -> 3.56 | -0.45 (-2.00 to +1.36) |
| Earnings-22 | Whisper alone -> this pipeline | 100 | 12.89 -> 11.55 | -1.35 (-3.03 to +0.16) |
| AMI | first run (old routing) -> current | 73 | 13.06 -> 7.05 | -6.01 (-8.97 to -3.43) |
| LibriSpeech test-other | first run -> current | 200 | 7.31 -> 5.41 | -1.90 (-3.83 to -0.31) |
| LibriSpeech test-clean | first run -> current | 200 | 2.15 -> 1.14 | -1.02 (-2.96 to -0.05) |
| VoxPopuli | before -> after the two-language rescoring | 100 | 12.66 -> 11.48 | -1.18 (-3.95 to 0.00) |
| VoxPopuli | before -> rescoring also on Whisper's own second language (current) | 100 | 12.66 -> 8.42 | -4.23 (-9.55 to 0.00) |

**Alignment note.** On LibriSpeech test-other the gap between 5.41 and 3.26 is one
30-second chunk spanning three utterances whose forced alignment failed on the GPU (the
same text and audio align on the CPU, so most likely CUDA out of memory on the 6 GB card;
the exception was not recorded then, the warning now names it): with no word timings, the
harness gave the chunk's whole text to one utterance, which cost about 80 errors (2.2
points) for words that were recognised correctly. The analyzer now retries a failed alignment after emptying the
CUDA cache and then on a CPU copy of the aligner, and the harness spreads an untimed
segment's words over its span; runs after LibriSpeech used both.

On AMI 44 of the 300 utterances came back empty, all short backchannels (median 0.31 s,
one word); Whisper alone in the same harness lost 55. The leaderboard transcribes each such
utterance alone; a meeting transcribed as a whole loses them, so these numbers stay
pessimistic against the leaderboard's on AMI.

## The harness against the leaderboard

Whisper large-v3 alone (`--engine whisper`) through this harness, against its published
Open ASR Leaderboard numbers on the same test sets:

| Set | Utterances | This harness | 95 % CI | Leaderboard |
|---|---|---|---|---|
| LibriSpeech test-other | 100 | 4.01 | 2.91-5.21 | 3.91 |
| Earnings-22 | 100 | 12.89 | 10.61-15.73 | 11.29 |
| AMI (IHM) | 300 (278 with words) | 21.76 | 18.84-25.08 | 15.95 |

LibriSpeech and Earnings-22 agree within the interval. AMI is much harsher here: the
leaderboard transcribes each utterance alone, this harness joins them into 10-minute
sessions that go through VAD and 30-second chunks, the way the analyzer runs, and Whisper
then drops many of AMI's short backchannels ("yeah", "mm-hmm"): 55 of the 300 utterances
came back empty. So numbers below are, if anything, pessimistic against published ones on
AMI, and comparable on the others.

## Language routing: the first run, and the fix

The first full run (this morning's code, files `*_v1`) lost to Whisper alone on
LibriSpeech test-other: 6.55 % against 4.01 % WER on the same 100 utterances (paired
difference +2.54 points, 95 % CI -0.54 to +6.52). On AMI it already won (13.06 % against
17.07 % on 73 utterances, difference -4.01, CI -7.30 to -0.94).

The cause: the language-ID classifier (ECAPA VoxLingua107) hears much far-field,
read-aloud and accented English as Welsh, Latin, Swahili and the like. A piece with more
than 20 % of its posterior outside Granite's and Qwen's languages goes to the catch-all
Whisper, with the language the classifier found forced on it, and Whisper forced to Welsh
translates English into Welsh.

Two changes, both in the current default config:

- **Second opinion before the catch-all** (`stt.whisper_route_check`): a chunk only
  Whisper would take is first run through Whisper's own language detection; the product
  of the two posteriors routes it again. Real Welsh stays (both hear it); English the
  classifier took for Welsh goes to Granite.
- **Forced-language veto** (`stt.min_forced_language_prob`, 0.1): when the language is
  forced on Whisper but Whisper's own detection gives it under 10 % and puts another
  language on top, that one is used (warning `STT_LANGUAGE_OVERRIDDEN`).

Share of each language's speech time reaching each route, from `route_sim.py --stt` (the
real STT stage with transcription stubbed out, so only the routing runs):

| Set | Utterances | Before: Granite / Qwen / Whisper | After: Granite / Qwen / Whisper |
|---|---|---|---|
| LibriSpeech test-other | 200 | 42.4 / 8.3 / 49.2 | 89.4 / 9.0 / 1.6 |
| AMI | 300 | 29.8 / 8.1 / 62.1 | 82.8 / 11.9 / 5.3 |
| Earnings-22 | 100 | 23.8 / 7.3 / 68.9 | 82.4 / 13.5 / 4.0 |
| test-other with 1 Korean utterance per 9 English | 200 | en 38.9 / 8.8 / 52.4, ko all Qwen | en 88.9 / 9.5 / 1.6, ko all Qwen |
| VoxPopuli (classifier alone, no Whisper check) | 100 | 6.2 / 5.0 / 88.9 | see below |

**VoxPopuli: when both detectors hear Welsh.** The first VoxPopuli run with the check
still turned some English into Welsh: speakers whose English both the classifier and
Whisper's own detection took for Welsh, so neither the check nor the veto applied and
Whisper, decoding in Welsh, translated. The six utterances Whisper alone transcribed (200
words) had a WER of 39 %, most of it English written out in Welsh, over 3 points on the
set. Third change: a Whisper chunk whose posterior gives a
second language at least 10 % (`stt.rescore_language_mass`) is decoded in both, and the
decoding Whisper itself finds more probable (mean token log-probability) is kept; a
translation is less probable than a transcription.

That fixed one of the two Welsh chunks (12.66 -> 11.48 % on the set). The other one, taken
apart on the CPU: the classifier gave Welsh 0.92 and English 0.08, Whisper's detection
Welsh 0.68 and English 0.24, and their product left English at 0.03, under the 10 % that
triggers the second decoding. Decoded both ways, Whisper's mean log-probability is -0.09
for the (correct) English and -0.31 for the Welsh translation, so the rule itself picks
right; the trigger now also takes the second language of Whisper's own detection. The
third VoxPopuli run, with that change: 8.42 % on the set (12.66 before any rescoring,
paired -4.23, CI -9.55 to 0.00); the utterances Whisper transcribed went from 39 % WER to
4 %. Both Welsh chunks now come out in English.
English on Qwen is a piece the classifier gives over 20 % of languages Granite lacks and
Qwen has; Qwen3-ASR is about as strong on English as Granite (leaderboard 5.76 average).
Two other rules were measured and left off by default, as options: a file-level language
prior (`stt.file_language_prior`; at 0.5 it adds 0-3 points to Granite's share on top of
the check) and geometric pooling of the classifier's windows (`stt.window_pooling`).

## Other languages: FLEURS

30 utterances per language (FLEURS test, seed 0), one session each, default config; WER
after the basic rules (lower case, punctuation dropped), CER for Japanese, Chinese and
Korean. Small samples: the intervals are wide.

| Language | Unit | This pipeline | 95 % CI | Routed to | Whisper large-v3, this harness |
|---|---|---|---|---|---|
| Korean | CER | 3.41 | 1.85-5.27 | Qwen3-ASR | |
| Japanese | CER | 14.39 | 6.69-25.05 | Granite (29 of 30) | |
| Japanese, VAD second pass (now the default) | CER | 9.70 | 6.20-14.26 | Granite | |
| Japanese, VAD second pass, routed to Qwen3-ASR | CER | 6.40 | 4.02-9.61 | Qwen3-ASR | |
| Chinese | CER | 9.59 | 4.83-15.73 | Qwen3-ASR | |
| German | WER | 7.82 | 4.38-12.11 | Granite | 4.07 |
| French | WER | 5.91 | 3.61-8.60 | Granite | |
| Spanish | WER | 10.14 | 6.07-15.29 | Granite | 6.21 |
| Portuguese | WER | 12.67 | 7.53-19.14 | Granite | |
| Italian | WER | 11.58 | 5.74-19.16 | Qwen3-ASR | |

Much of the error is written-form, not hearing: the references write numbers as digits
and Granite spells them out ("2,4 GHz" -> "zwei komma vier gigahertz", "3:2" -> "três
para dois"), Qwen3-ASR does the same in Chinese ("29¾" -> 二十九又四分之三) and Korean
("1~3마리" -> "한 마리에서 세 마리"); the basic rules do not map one onto the other. The
leaderboard's per-language numbers (table at the end: Scribe v2 2.3-3.3 % on German,
French, Italian, Spanish, Portuguese) average FLEURS, Common Voice and MLS; even so,
Scribe v2 is clearly ahead on these languages.

**Whisper large-v3 alone beats the routing on Spanish and German.** The same 30
utterances, `--engine whisper` (paired, bootstrap 95 % CI):

| Language | This pipeline (Granite) | Whisper large-v3 alone | Difference |
|---|---|---|---|
| Spanish | 10.14 | 6.21 | +3.93 (+2.31 to +5.60) |
| German | 7.82 | 4.07 | +3.76 (+0.63 to +8.26) |

Numbers written out explain only part of it: on the Spanish utterances whose reference
has no digit, Granite still makes about twice Whisper's errors. What is left is Granite
mishearing words ("los felinos" -> "ofinos") and losing an utterance's first word, which
Whisper does not. The routing sends en, fr, de, es, pt and ja to Granite, its first
tier; for these two languages that choice loses in this harness, and Whisper (or
Qwen3-ASR, not run on them) should be measured as their
first tier on more data before the default changes (a choice left to the project owner).
French and Portuguese with Whisper alone did not run in time (the throttled GPU ran
the German one at 0.4 times real time).

**Japanese: Granite against Qwen3-ASR.** The same 30 utterances with Japanese routed to
Qwen3-ASR instead of Granite (a config with Granite's languages narrowed to en fr de es pt,
`run_asr.py --config`): CER 14.39 -> 11.02, paired difference -3.37 (95 % CI -7.42 to
-0.48). Both runs lost the quiet recordings described next; with the VAD second pass on
in both, Granite 9.70 against Qwen3-ASR 6.40, difference -3.30 (-7.39 to -0.39). Qwen3-ASR
is the better Japanese model here either way; the default still sends Japanese to Granite
(a choice left to the project owner). With both changes Japanese goes from 14.39 to 6.40.

**A quiet voice after a loud one was lost, and is now found.** Both models failed on the
same two Japanese utterances: one came back empty, the other lost its first half and
started with a made-up word ("Okay.", in Qwen's run a Hindi one). Four of the 30
recordings are very quiet (RMS -61 to -65 dBFS, the others -17 to -28). The level alone
is not the problem: Silero VAD run on such a recording by itself finds its speech (12.4 s
of 18.7 s, the same as on a copy 40 dB louder). In the session, after a loud utterance,
it found 0.0 s of the same recording. Silero carries its recurrent state through the
whole file, and after loud speech it stays deaf to a voice 40 dB quieter; in a meeting
that is a participant far from the microphone after one close to it.

The fix (`vad.rescan_gap_sec`, 2 s, on by default): every stretch the first pass calls
silence, 2 s or longer, is run through Silero again on its own, with a fresh state, and
what it finds there is added. Measured:

| | First pass only | With the second pass |
|---|---|---|
| FLEURS ja, the 4 quiet recordings (61.4 s): speech found | 18.2 s | 40.3 s |
| FLEURS ja, 30 utterances: CER | 14.39 | 9.70 (paired -4.69, CI -12.10 to 0.00) |
| AMI ES2004a (828 s of annotated speech): speech found | 662 s | 666 s (4.2 s added, 4.0 of it annotated speech) |
| AMI IS1009a (629 s): speech found | 581 s | 583 s (1.9 s added, 0.5 of it annotated speech) |

The utterance that came back empty now comes back with all but its first words, and the
other starts right instead of with a made-up word. On the two meetings the second pass adds a few seconds
and almost no false alarms (1.4 s on IS1009a); what it does to the meetings' WER was not
measured (a meeting run is 15 minutes on the throttled GPU). All other runs in this file
were made before the second pass, with it off.

## Meetings: whole AMI meetings, diarization included

`audioanalizer analyze` on the Mix-Headset recording (all headsets mixed into one channel),
scored by `score_meeting.py` against the AMI manual annotations 1.6.2: WER after Whisper's
English normaliser; cpWER (each reference speaker's words against one output speaker's,
best mapping); DER on 10 ms frames, against the reference words' times ("words") and the
annotated segments ("segments"), overlap scored, collar 0 and 0.25 s.

| Meeting | Minutes | WER | cpWER | DER words, c0 / c0.25 | DER segments, c0 / c0.25 | Deletions in overlapped speech | Run time |
|---|---|---|---|---|---|---|---|
| ES2004a | 17.5 | 0.182 (first run 0.208) | 0.218 (0.245) | 0.188 / 0.113 | 0.256 / 0.169 | 277 of 394 | 14.0 min |
| IS1009a | 14.0 | 0.225 (first run 0.217) | 0.272 (0.272) | 0.196 / 0.116 | 0.230 / 0.139 | 245 of 323 | 9.8 min |
| Both | 31.5 | 0.200 (0.212) | | | | 522 of 717 | |

First run: this morning's output (old routing) scored with the current scorer. The
routing change moved most speech from Whisper to Granite (ES2004a: Whisper 71 % of the
transcribed time -> 16 %, IS1009a: 76 % -> 0 %); on ES2004a that removed 59 deletions
outside overlap, on IS1009a the two models are about even (more substitutions, fewer
insertions). Diarization did not change (same model, same output).

Most of the remaining word error is deletion, and most deletion is overlapped speech: one
mixed channel is transcribed once, so of two people talking at once mostly the louder one
is written down. 25 % of ES2004a's reference words lie in overlap. DER's miss share is the
same story (segments c0.25: miss 0.145, confusion 0.018, false alarm 0.006): who spoke
is rarely wrong, overlapped second voices are missed. No Scribe number on these meetings
has been published; `run_scribe.py meeting:ES2004a` gives one with a key.

## Overlapped speech: separation by signal analysis, no learned separator

`audioanalizer.separation` (not used by the analyzer yet) splits a two-speaker overlap
from the spectrum alone: each speaker's voice is learned from their own solo speech in the
same recording as a dictionary of spectral shapes (KL non-negative matrix factorisation,
plus a few shapes for the background), the overlap's magnitude spectrogram is explained
as a sum of both dictionaries, and Wiener masks split it. Options: context stacking (each
shape spans 2c + 1 frames, a short spectral movement rather than one spectrum) and pitch
combs (each speaker's f0 track sharpens their estimate onto their harmonics). No neural
separation model, nothing trained.

Synthetic test (`sep_synth.py`): two LibriSpeech test-clean speakers, each with a
"recording" of their other utterances as solo speech, then one utterance of each mixed
with half of the first overlapped. SI-SDR over the overlap, mean of the pairs (10 pairs,
seed 0, unless stated); A is the speaker who is quieter at 0 dB in these pairs.

| Settings | A: mixture -> separated | B: mixture -> separated |
|---|---|---|
| 40 shapes | -3.11 -> -0.52 (+2.59) | 3.09 -> 3.03 (-0.06) |
| 20 shapes | -3.11 -> -0.38 (+2.73) | 3.09 -> 3.33 (+0.24) |
| 20 shapes, pitch combs | -3.11 -> -0.19 (+2.92) | 3.09 -> 3.43 (+0.34) |
| 20 shapes, context 1 | -3.11 -> 0.03 (+3.15) | 3.09 -> 3.77 (+0.68) |
| **20 shapes, context 2** | -3.11 -> 0.36 (**+3.47**) | 3.09 -> 4.01 (**+0.92**) |
| 20 shapes, context 2, pitch combs | -3.11 -> 0.36 (+3.47) | 3.09 -> 3.92 (+0.83) |
| 20 shapes, context 3 | -3.11 -> 0.09 (+3.20) | 3.09 -> 3.80 (+0.71) |
| 30 shapes, context 2 | -3.11 -> -0.05 (+3.06) | 3.09 -> 3.81 (+0.72) |
| 20 shapes, context 2, B 6 dB quieter | 2.89 -> 4.60 (+1.71) | -2.92 -> 0.43 (+3.35) |
| 20 shapes, context 2, 20 other pairs (seed 1) | -1.57 -> 1.65 (+3.22) | 1.60 -> 3.59 (+1.99) |

So: a consistent gain of about 3.2-3.5 dB for the quieter voice and 0.7-2 dB for the
louder one, the same on other speaker pairs and with the levels swapped. Pitch combs add
nothing once the context is stacked. This is far from what trained separators reach
(published SI-SDR improvements of 10-15 dB on fully overlapped two-speaker benchmarks
such as WSJ0-2mix and LibriMix, a different test from this one), as expected of a model
that only knows each voice's average spectral shapes.

On a real meeting (`sep_meeting.py`, ES2004a with the analyzer's own speakers, 20 shapes,
context 2): each of the 76 two-speaker overlaps pyannote found (65 s in all) was
separated, each voice transcribed alone by Whisper large-v3, and the words put back.

| Condition | WER | cpWER | Sub | Del | Ins | Deletions in overlap |
|---|---|---|---|---|---|---|
| **baseline** (the analyzer's transcript) | **18.25** | **21.77** | 77 | 394 | 21 | 277 |
| separated, words added where the transcript has none | 19.14 | 22.07 | 142 | 329 | 45 | 219 |
| separated, overlap words replaced | 21.96 | 23.33 | 160 | 388 | 44 | 256 |
| control: overlap re-transcribed from the mixture, no separation | 22.77 | 24.22 | 190 | 331 | 93 | 207 |

**Negative result.** Separation recovers 58 of the 277 words lost in overlap, but each
separated stream still carries the other voice only ~3 dB down, and Whisper turns that
into 65 more substitutions and 24 more insertions: every condition is worse than the
baseline. Separation does beat the control (re-transcribing the overlap alone without
it), so it does some good, not enough. Speech recognisers need the interfering voice
roughly 10 dB or more below the target; NMF on average spectral shapes gives about 3.
Better algorithmic routes would have to use what a single mixed channel still carries
about who is talking: a pitch tracker that follows two f0s through the overlap (the comb
here only sharpened estimates and added nothing), or the meeting's spatial cues, which a
Mix-Headset recording does not have and a multi-microphone recording would.

## Noise

The same 40 LibriSpeech test-clean utterances (seed 0), clean and with noise mixed into
each at a signal-to-noise ratio over the whole utterance (`run_asr.py --noise`,
`bench/noise.py`); default config, the noisy copies paired with the clean ones:

| Condition | WER | 95 % CI | Difference from clean |
|---|---|---|---|
| clean | 1.01 | 0.32-1.81 | |
| pink noise, 10 dB SNR | 0.86 | 0.15-1.76 | -0.14 (-1.09 to +0.80) |
| babble (five other speakers), 5 dB SNR | 8.92 | 5.85-13.07 | +7.91 (+4.72 to +12.07) |

Steady noise at 10 dB does nothing measurable. Other voices 5 dB down cost about eight
points: 19 deletions and 32 substitutions, and the language routing sent pieces of 9
utterances to Qwen3-ASR instead of 3. This is the overlapped-speech problem again, in a
milder form: other voices together 5 dB below the target are already too close for the
recogniser, which is consistent with why the ~3 dB that spectral separation gains (above) does not help
on a meeting. A babble run at 10 dB, to find where it starts to hurt, did not run in
time.

## Caveats

- **Small samples.** 30 to 300 utterances per set, two meetings. Every rate has its
  bootstrap interval next to it; on FLEURS they are wide.
- **Speed is a floor.** The second PC's GPU ran at 84-91 °C and 210-1050 MHz throughout
  (thermal throttling); RTFx here says little about a cooled card.
- **The code changed during the day.** LibriSpeech test-clean and test-other ran before
  the aligner retry (see the alignment note); VoxPopuli "v3" and IS1009a ran with the
  rescoring triggered by the classifier's posterior only, later runs also by Whisper's
  own detection; every run except the rows marked "VAD second pass" ran with that pass
  off (it became the default at the end of the day).
- **Missing sets.** TED-LIUM is not in the mirror used (hf-audio/esb-datasets-test-only-sorted).
  GigaSpeech and SPGISpeech were queued but did not get their turn on the GPU in time.
- **No Scribe run.** Every Scribe number here is someone else's: the leaderboard paper's
  per-language averages and a third party's per-dataset numbers with its own protocol.
  Nothing in this file compares the two systems on the same audio; `run_scribe.py` does,
  with the key holder's API key.
- **Written form counts.** FLEURS is scored after the basic rules only, so "2,4" against
  "zwei komma vier" is two errors; the English sets use Whisper's English normaliser,
  which maps most such differences.

## Published numbers used for comparison

Not measured here; quoted so the tables above can be read against them.

Open ASR Leaderboard paper, arXiv 2510.06961 v4 (tables as of 27 March 2026):

| System | English short-form average WER (8 sets) | German | French | Italian | Spanish | Portuguese | English long-form |
|---|---|---|---|---|---|---|---|
| ElevenLabs Scribe v2 | 5.83 | 2.27 | 3.28 | 2.58 | 2.33 | 2.83 | 7.32 |
| Whisper large-v3 | 7.44 | 4.26 | 6.36 | 4.69 | 3.65 | 4.96 | 11.2 |
| Qwen3-ASR 1.7B | 5.76 | 4.12 | 5.74 | 5.61 | 3.87 | 6.29 | |
| Granite Speech 3.3 8B | 5.76 | | | | | | |
| Granite Speech 4.0 1B | 5.52 | | | | | | |

The per-language columns are the paper's average over that language's multilingual test
sets (FLEURS, Common Voice, MLS), not FLEURS alone. The paper lists no Granite Speech 5.0
and no per-dataset numbers for Scribe.

Per dataset (Open ASR Leaderboard; Qwen3-ASR from the results file in its model repo,
dated 2026-01-28; Whisper large-v3 as the leaderboard lists it, not re-read for this file,
but its mean is the paper's 7.44):

| System | AMI | Earnings22 | GigaSpeech | LS clean | LS other | SPGISpeech | TED-LIUM | VoxPopuli |
|---|---|---|---|---|---|---|---|---|
| Whisper large-v3 | 15.95 | 11.29 | 10.02 | 2.01 | 3.91 | 2.94 | 3.86 | 9.54 |
| Qwen3-ASR 1.7B | 10.56 | 10.25 | 8.74 | 1.63 | 3.40 | 2.84 | 2.28 | 6.35 |

Scribe v2 per dataset, from a third party with its own protocol (Superwhisper, September
2026): AMI 11.0, Earnings22 8.0, LibriSpeech other 2.5 (Whisper large-v3 through
whisper.cpp in the same test: AMI 13.6, Earnings22 14.0, LibriSpeech other 3.0).

Diarization: Gladia's DIHARD III table gives a weighted DER of 39.5 % for Scribe v1 and
23.0 % for pyannote community-1, the diarization model this analyzer runs (a competitor's
measurement; the collar is not stated). No DER has been published for Scribe v2.

## How to compare with Scribe directly

`run_scribe.py` sends exactly the sessions measured above to Scribe and writes the same
output format, so `score_asr.py` puts the two side by side on the same utterances. It needs
an ElevenLabs API key, which only its holder can use: see the README.
