# Results

Measured on the second PC (RTX 3060 6 GB laptop GPU) since 2026-11-09, each section on the
date it gives (2026-11-09 to 2026-11-12 where it gives none), with this checkout's code as it
stood at each run. The code changed between runs, and the GPU was thermally throttled on
2026-11-09 but cooled on 2026-11-10: see Caveats at the end.
How the numbers are made: [README.md](README.md).

## The default now (2026-11-25 evening, arm new99zm), against 2026-11-16 and 2026-11-23

The A/B suite (`ops/msi/tests/opt/ab_suite.ps1`) on the MSI's 6 GB RTX 3060: 23 utterance sets,
100 utterances each (LibriSpeech 200, AMI 300, of which 278 have words), the same sample for
every version (seed 0), joined into ~10-minute sessions and run as `audioanalizer analyze` runs
them; six AMI meetings and four two-language mixes whole. Word error rate (CER for Japanese,
Korean and Chinese) after Whisper's normalisers, paired bootstrap 95 % intervals over utterances.
"2026-11-16" is that day's code; "2026-11-23" the same models with faster loops (arm new87);
"now" is the working tree of 2026-11-25 23:00 (arm new99zm). The sections after this one were measured on the
versions their dates give, most of them with Granite, Qwen3-ASR and Whisper as the models.

| Set | Words | 2026-11-16 | 2026-11-23 | Now | Now - 2026-11-16 | Now - 2026-11-23 | Seconds 2026-11-16 / 2026-11-23 / now |
|---|---|---|---|---|---|---|---|
| LibriSpeech test-clean | 4,038 | 1.16 | 1.19 | **1.39** | +0.22 (-0.12 to +0.58) | +0.20 (-0.15 to +0.56) | 476 / 152 / 24 |
| LibriSpeech test-other | 3,680 | 3.23 | 3.18 | **3.04** | -0.19 (-0.78 to +0.42) | -0.14 (-0.73 to +0.47) | 483 / 166 / 21 |
| AMI (IHM) | 2,086 | 12.27 | 12.03 | **9.25** | -3.02 (-4.80 to -1.26) | -2.78 (-4.62 to -1.01) | 373 / 142 / 27 |
| Earnings-22 | 1,784 | 12.61 | 12.44 | **9.36** | -3.25 (-4.91 to -1.77) | -3.08 (-4.77 to -1.60) | 296 / 112 / 18 |
| GigaSpeech | 1,874 | 10.25 | 10.14 | **9.02** | -1.23 (-2.78 to +0.12) | -1.12 (-2.66 to +0.30) | 291 / 91 / 17 |
| SPGISpeech | 2,443 | 3.52 | 3.52 | **3.72** | +0.20 (-0.43 to +0.89) | +0.20 (-0.45 to +0.86) | 298 / 105 / 27 |
| VoxPopuli en | 2,291 | 7.20 | 7.20 | **5.59** | -1.62 (-2.68 to -0.73) | -1.62 (-2.66 to -0.71) | 455 / 176 / 39 |
| FLEURS en | 2,368 | 6.93 | 6.93 | **5.32** | -1.60 (-2.48 to -0.78) | -1.60 (-2.49 to -0.79) | 311 / 103 / 19 |
| FLEURS de | 2,178 | 6.20 | 6.20 | **5.19** | -1.01 (-2.03 to -0.05) | -1.01 (-2.00 to -0.05) | 528 / 168 / 22 |
| VoxPopuli de | 2,124 | 11.82 | 11.63 | **9.56** | -2.26 (-3.63 to -0.90) | -2.07 (-3.38 to -0.82) | 471 / 151 / 21 |
| FLEURS es | 2,395 | 5.09 | 5.09 | **4.26** | -0.84 (-1.86 to +0.00) | -0.84 (-1.85 to +0.00) | 473 / 145 / 14 |
| VoxPopuli es | 2,881 | 7.81 | 7.81 | **5.73** | -2.08 (-3.65 to -0.93) | -2.08 (-3.58 to -0.97) | 629 / 205 / 47 |
| FLEURS fr | 2,671 | 8.57 | 8.31 | **5.84** | -2.73 (-4.02 to -1.55) | -2.47 (-3.69 to -1.43) | 406 / 117 / 17 |
| VoxPopuli fr | 2,727 | 13.35 | 12.72 | **12.21** | -1.14 (-2.51 to -0.03) | -0.51 (-1.62 to +0.53) | 411 / 130 / 26 |
| FLEURS it | 2,434 | 5.75 | 5.75 | **4.68** | -1.07 (-1.82 to -0.36) | -1.07 (-1.78 to -0.34) | 626 / 182 / 16 |
| VoxPopuli it | 3,129 | 19.59 | 19.43 | **16.43** | -3.16 (-4.61 to -1.72) | -3.00 (-4.43 to -1.54) | 611 / 194 / 18 |
| FLEURS pt | 2,148 | 5.73 | 5.73 | **5.40** | -0.33 (-1.11 to +0.45) | -0.33 (-1.13 to +0.45) | 371 / 140 / 14 |
| FLEURS gl | 2,362 | 15.71 | 15.54 | **11.90** | -3.81 (-5.32 to -2.27) | -3.64 (-5.08 to -2.15) | 498 / 144 / 32 |
| FLEURS ja (CER) | 4,864 | 6.29 | 6.27 | **5.49** | -0.80 (-1.76 to +0.06) | -0.78 (-1.76 to +0.06) | 586 / 160 / 15 |
| FLEURS ko (CER) | 4,509 | 3.42 | 2.84 | **2.26** | -1.15 (-1.80 to -0.58) | -0.58 (-1.05 to -0.20) | 349 / 137 / 39 |
| FLEURS zh (CER) | 3,452 | 6.05 | 6.05 | **4.95** | -1.10 (-2.02 to -0.30) | -1.10 (-1.97 to -0.29) | 277 / 111 / 36 |
| FLEURS ka | 1,659 | 79.57 | 72.75 | **16.94** | -62.63 (-67.32 to -58.04) | -55.82 (-59.50 to -52.15) | 7206 / 779 / 11 |
| FLEURS ta | 1,715 | 54.93 | 52.77 | **25.01** | -29.91 (-33.51 to -26.43) | -27.76 (-31.30 to -24.23) | 4318 / 397 / 16 |
| All | 61,812 | 10.93 | 10.57 | 7.10 | | | 20,744 / 4,209 / 535 |
| The eight English sets | 20,564 | 6.10 | 6.04 | 5.07 | | | 2,984 / 1,048 / 191 |

Nineteen smaller European languages, FLEURS test, 100 utterances each (the suite's `extra`):

| Set | Words | 2026-11-23 | Now | Now - 2026-11-23 | Seconds 2026-11-23 / now |
|---|---|---|---|---|---|
| bg | 2,052 | 12.77 | **9.84** | -2.92 (-4.44 to -1.45) | 144 / 23 |
| cs | 1,794 | 25.42 | **10.31** | -15.11 (-18.02 to -12.25) | 227 / 32 |
| da | 2,147 | 29.02 | **9.73** | -19.28 (-22.28 to -16.27) | 207 / 16 |
| el | 2,361 | 14.36 | **13.17** | -1.19 (-2.99 to +0.47) | 232 / 21 |
| et | 1,714 | 21.41 | **15.11** | -6.30 (-8.13 to -4.50) | 161 / 24 |
| fi | 1,659 | 26.10 | **8.14** | -17.96 (-20.67 to -15.30) | 193 / 22 |
| hr | 1,958 | 15.27 | **8.68** | -6.59 (-8.46 to -4.81) | 162 / 24 |
| hu | 1,771 | 39.75 | **13.95** | -25.80 (-29.82 to -21.78) | 198 / 23 |
| lt | 1,755 | 30.83 | **13.05** | -17.78 (-22.05 to -13.95) | 178 / 25 |
| lv | 1,808 | 21.40 | **11.39** | -10.01 (-12.02 to -7.93) | 184 / 29 |
| mt | 2,481 | 70.82 | **14.47** | -56.35 (-60.13 to -52.79) | 403 / 19 |
| nl | 2,205 | 10.20 | **6.44** | -3.76 (-5.29 to -2.42) | 150 / 23 |
| pl | 1,933 | 14.59 | **7.76** | -6.83 (-8.80 to -5.00) | 160 / 12 |
| ro | 2,483 | 9.99 | **7.89** | -2.09 (-3.50 to -0.71) | 158 / 23 |
| ru | 1,813 | 7.72 | **8.11** | +0.39 (-0.82 to +1.58) | 170 / 25 |
| sk | 1,935 | 13.13 | **8.79** | -4.34 (-5.82 to -2.89) | 169 / 25 |
| sl | 1,942 | 22.45 | **16.68** | -5.77 (-8.47 to -2.17) | 171 / 22 |
| sv | 1,972 | 11.97 | **9.23** | -2.74 (-4.93 to -0.87) | 149 / 17 |
| uk | 1,915 | 10.50 | **6.79** | -3.71 (-5.99 to -1.85) | 202 / 15 |
| All | 37,698 | 21.73 | 10.49 | | 3,616 / 421 |

The same on 400 utterances (370 of AMI, 364 of FLEURS nl), where the runs of 2026-11-15 to 2026-11-22
exist (`ops/msi/tests/opt/pipe400.ps1`, `held400.ps1`): "default then" is the default of the day a
language's fine-tune was tested, before most of the smaller languages had a model of their own;
"Whisper large-v3" and "fine-tune" the same pipeline with that as the language's model ("Fine-tuned
models", below). The last column is the utterances that are in none of the suites above (FLEURS has
several readers of a sentence, so the sentence can be in both; a few languages' models were also read
alone on these 400 before they were chosen):

| Set | Words | Default then | Whisper large-v3 | Fine-tune | Now | Now - default then | Now - fine-tune | Utterances in no suite: then -> now |
|---|---|---|---|---|---|---|---|---|
| FLEURS en | 8,874 | 8.46 |  | 8.19 | **6.40** | -2.06 (-2.86 to -1.37) | -1.79 (-2.48 to -1.13) | 8.59 -> 6.66, -1.94 (-2.93 to -1.04) (n 300) |
| VoxPopuli en | 9,668 | 7.13 |  | 7.71 | **5.63** | -1.50 (-2.23 to -0.93) | -2.08 (-2.54 to -1.63) | 6.84 -> 5.68, -1.16 (-1.60 to -0.70) (n 304) |
| AMI (IHM) | 2,958 | 12.24 |  | 18.63 | **9.53** | -2.70 (-4.20 to -1.28) | -9.09 (-10.82 to -7.48) | 12.96 -> 8.37, -4.59 (-7.85 to -2.06) (n 92) |
| FLEURS de | 8,654 | 6.78 |  | 7.13 | **6.17** | -0.61 (-1.18 to -0.05) | -0.96 (-1.51 to -0.44) | 7.00 -> 6.39, -0.60 (-1.28 to +0.03) (n 300) |
| VoxPopuli de | 8,584 | 12.06 |  | 11.31 | **8.39** | -3.67 (-4.38 to -3.02) | -2.92 (-3.52 to -2.33) | 12.02 -> 8.07, -3.96 (-4.79 to -3.20) (n 301) |
| FLEURS es | 9,862 | 4.61 |  | 4.90 | **4.58** | -0.03 (-0.33 to +0.26) | -0.31 (-0.71 to +0.05) | 4.55 -> 4.70, +0.15 (-0.18 to +0.48) (n 300) |
| VoxPopuli es | 11,997 | 8.27 |  | 8.46 | **6.94** | -1.33 (-1.83 to -0.87) | -1.52 (-2.04 to -1.06) | 8.39 -> 7.21, -1.19 (-1.64 to -0.76) (n 303) |
| FLEURS fr | 10,460 | 9.05 |  | 7.49 | **6.25** | -2.80 (-3.49 to -2.13) | -1.23 (-1.83 to -0.66) | 9.00 -> 6.33, -2.67 (-3.44 to -1.94) (n 300) |
| VoxPopuli fr | 11,013 | 12.19 |  | 11.68 | **9.71** | -2.48 (-3.10 to -1.88) | -1.97 (-2.53 to -1.44) | 11.38 -> 8.90, -2.48 (-3.18 to -1.81) (n 304) |
| FLEURS it | 9,734 | 5.59 |  | 5.48 | **4.23** | -1.36 (-1.87 to -0.90) | -1.24 (-1.63 to -0.86) | 5.34 -> 4.07, -1.27 (-1.86 to -0.72) (n 300) |
| VoxPopuli it | 12,792 | 18.33 |  | 18.43 | **14.95** | -3.38 (-4.11 to -2.65) | -3.48 (-4.21 to -2.79) | 17.94 -> 14.49, -3.45 (-4.24 to -2.64) (n 306) |
| FLEURS pt | 9,184 | 6.93 |  | 6.41 | **5.97** | -0.96 (-1.49 to -0.46) | -0.45 (-1.11 to +0.10) | 7.16 -> 6.10, -1.07 (-1.67 to -0.55) (n 300) |
| FLEURS nl | 8,256 | 25.11 | 7.92 | 8.04 | **7.42** | -17.68 (-19.51 to -15.96) | -0.62 (-1.33 to +0.06) | 25.93 -> 7.77, -18.16 (-20.29 to -16.12) (n 264) |
| FLEURS ro | 9,219 | 32.26 | 11.34 | 17.43 | **8.76** | -23.49 (-25.29 to -21.76) | -8.67 (-9.80 to -7.59) | 32.88 -> 9.23, -23.65 (-25.72 to -21.63) (n 300) |
| FLEURS fi | 6,332 | 37.37 |  | 11.62 | **10.45** | -26.91 (-28.87 to -25.01) | -1.17 (-2.24 to -0.13) | 38.48 -> 11.32, -27.16 (-29.51 to -25.01) (n 300) |
| FLEURS da | 8,494 | 40.33 |  | 18.99 | **14.86** | -25.48 (-27.25 to -23.71) | -4.13 (-5.13 to -3.12) | 41.22 -> 14.53, -26.69 (-28.77 to -24.66) (n 300) |
| FLEURS sv | 7,871 | 35.54 | 10.80 | 10.48 | **7.75** | -27.79 (-29.72 to -25.78) | -2.73 (-3.68 to -1.81) | 35.02 -> 7.15, -27.87 (-30.18 to -25.62) (n 300) |
| FLEURS el | 8,912 | 35.46 | 15.53 | 17.16 | **13.62** | -21.84 (-23.77 to -20.02) | -3.53 (-4.76 to -2.43) | 34.74 -> 13.72, -21.02 (-23.15 to -18.93) (n 300) |
| FLEURS mk | 8,348 | 31.46 | 20.11 | 18.89 | **12.23** | -19.23 (-20.93 to -17.59) | -6.66 (-8.25 to -5.18) |  |
| FLEURS gl | 9,516 |  |  | 9.20 | **11.38** |  | +2.19 (+1.35 to +3.00) |  |
| FLEURS tr, Rumble (arm new99j) | 6,905 | 24.98 | 9.92 | 9.82 | 10.80 | -14.18 (-15.58 to -12.75) | +0.98 (+0.04 to +1.89) |  |
| FLEURS tr, Bitig (the default since) | 6,905 | 24.98 | 9.92 | 9.82 | **8.37** | -16.61 (-18.02 to -15.24) | -1.45 (-2.25 to -0.67) |  |
| FLEURS ja (CER) | 19,561 | 6.59 |  | 7.39 | **6.25** | -0.35 (-0.90 to +0.21) | -1.15 (-1.87 to -0.44) | 6.78 -> 6.32, -0.46 (-1.10 to +0.21) (n 300) |
| FLEURS id | 7,777 | 16.15 | 8.35 | 7.60 | **6.52** | -9.63 (-10.79 to -8.58) | -1.08 (-1.90 to -0.31) |  |
| FLEURS hi | 9,718 | 28.87 |  | 25.43 | **14.75** | -14.13 (-15.65 to -12.59) | -10.68 (-12.11 to -9.37) |  |
| FLEURS vi | 11,970 | 25.96 |  | 17.60 | **8.94** | -17.03 (-18.65 to -15.37) | -8.66 (-10.02 to -7.35) |  |

(The fine-tunes' outputs are those of then. Romanian's are from before `stt.standard_letters`, Turkish's
from before its number rules: with them 10.97 and 9.15 %. Galician's were made again with today's code.)

No set is worse than the default then. Level with it, or better inside the interval: FLEURS es (on the
utterances in no suite +0.15) and ja; nl against Whisper. One fine-tune is still better than the
default: Galician (9.20 against 11.38 %, at 686 s against 175).

Turkish was given to Rumble on 100 utterances (9.04 against Whisper's 9.92); on 400 Rumble is 0.88
behind Whisper large-v3 (-0.07 to +1.83). A Turkish file (half of it by language ID, as for
every model of a file's own language) goes since to Bitig (`turkish-sa-asr/bitig-large-v1.0`, Apache-2.0, a Whisper large-v3
trained further on 297 h of Voice of America's Turkish, Common Voice, ISSAI's corpus and FLEURS' train split):
8.37 %, against Rumble -2.43 (-3.35 to -1.48), Whisper large-v3 -1.55 (-2.41 to -0.79), our Turkish
fine-tune with its number rules (9.15) -0.78 (-1.49 to -0.03). It costs Whisper's time, 567 s for the
400 against Rumble's 75. It was trained on FLEURS' train split, so FLEURS is a friendly test for it. On 345
Common Voice test clips that are not in its published list of training clips (55 of the 400 are; numbers
as digits in reference and texts): Bitig 8.72, Rumble 10.59 (-1.86, -3.51 to -0.16), Whisper large-v3
told the language, clip by clip, 8.72, our fine-tune, trained on Common Voice, 6.38. So what it wins over
Rumble holds where it was not trained; over Whisper large-v3 it is level there. Its card gives phone calls
as its hardest audio and parliament speech as level with Whisper large-v3. The suites hold no Turkish, so
nothing else on this page changes.

The AMI meetings (Mix-Headset, `score_meeting.py`; DER on segments, collar 0.25 s):

| Meeting | WER 2026-11-16 / 2026-11-23 / now | cpWER | DER | Seconds |
|---|---|---|---|---|
| EN2002a (35.7 min) | 29.20 / 29.05 / **23.62** | 23.36 / 23.28 / 23.43 | 20.78 / 20.75 / 20.98 | 1,552 / 445 / **56** |
| EN2002b (29.8 min) | 28.39 / 28.38 / **21.52** | 23.07 / 23.04 / **20.94** | 17.88 / 17.88 / 17.72 | 1,244 / 343 / **46** |
| EN2002b-5m (its busiest 4.9 min) | 36.10 / 36.01 / **29.63** | 31.73 / 31.64 / **28.93** | 32.56 / 32.56 / 32.70 | 265 / 66 / **16** |
| ES2004a (17.5 min) | 17.28 / 17.51 / **13.50** | 13.98 / 14.06 / 14.32 | 16.92 / 16.92 / 16.95 | 531 / 152 / **32** |
| IS1009a (14.0 min) | 22.27 / 22.38 / **18.20** | 20.64 / 20.69 / **19.27** | 13.90 / 13.90 / 13.86 | 364 / 100 / **25** |
| TS3003a (25.1 min) | 18.93 / 18.74 / **13.69** | 19.72 / 19.45 / **15.82** | 18.15 / 18.15 / 18.14 | 670 / 260 / **38** |

A longer meeting of another corpus, ICSI's Bns001 (99.7 min, the suite's `long`), 2026-11-16 -> now:
WER 18.19 -> **14.93**, cpWER 20.90 -> **14.99**, DER 9.96 -> 9.94, 2,883 -> **122 s** (49 times
faster than real time), resident memory 11,582 -> 6,757 MB, GPU memory 10,469 -> 3,208 MB (new99j: the same output, 129 s).

Scribe v3 on EN2002b-5m (below): WER 33.39, cpWER 34.09. The excerpt has 1,144 words; nothing
else of the meetings was sent to Scribe.

All 33 items of the suite: 25,777 s on 2026-11-16, 5,690 s on 2026-11-23, 788 s now. Peak
allocated GPU memory over them 10,314 (spilled over the card's 6 GB) -> 4,881 -> 4,604 MB
(FLEURS ko, where Rumble-2-Flash drafts Qwen3-ASR's text), resident memory 11,398 -> 7,665 ->
7,033 MB (VoxPopuli it, run in one process per set). EN2002b-5m, the suite's first item, took 22 s
in the suite's run; timed again in turn with the default of the morning (arm new99j), both 16 s.

Against the default of 2026-11-25 00:09 (arm new99j, this section's "now" until the evening): the
23 sets 7.65 -> 7.10 %, 843 -> 535 s; FLEURS ta -12.77 (-15.87 to -9.76), ka -1.87, zh -1.16, ko
-0.40, VoxPopuli it -0.48 and es -0.17, by their intervals; the six meetings the same words, cpWER
and DER, and ICSI's Bns001 the same output. The four mixes the same words; in three a sentence or
two is cut at another pause of 0.1-0.5 s (Whisper's detection, asked about the first chunk of the
Spanish and French mixes before, is not: the chunks Parakeet reads are packed otherwise, and their
STT 4.9 and 5.9 -> 1.9 s; route-mix-j/zm). Worse: VoxPopuli fr +0.18 (+0.00 to +0.48), two
recordings' first words ("le micro est ouvert", which the reference does not hold, written longer;
"Bonjour" for "Monsieur le Président"); FLEURS pt +0.05 (one word). The nineteen languages 11.44 -> 10.49 %, 889 -> 421 s; worse ru +0.28
(+0.00 to +0.68: three words where Whisper's detection, asked about fewer chunks since new99v, sent
other stray pieces to Whisper, "песка в пустыне", "прокопятить", "цивитас" for "civitas") and bg
+0.19 (-0.05 to +0.50, a word each in four). AMI IHM's and Earnings-22's resident memory (2,959 ->
3,401 and 3,740 -> 4,175 MB in the suite's run) timed again, the two arms in turn: 3,490 / 3,512
against 3,521 / 3,481 MB and 3,878 / 4,253 against 4,145 / 4,176, the same.

What is worse than on 2026-11-23, none of it outside its interval: LibriSpeech test-clean
(+0.20), SPGISpeech (+0.20), FLEURS ru (+0.39); cpWER of ES2004a (14.06 -> 14.32) and EN2002a
(23.28 -> 23.43), whose words are 4 and 5.4 points better; the six meetings' DER, 20.03 -> 20.06
on average.

**These samples also chose the models.** Which model reads which language, and the rules for
joining two readings, writing numbers and placing short pieces, were settled on these sets (the
languages' models on FLEURS, 100 to 400 utterances each; the English join on the eight English
sets; the meeting model on AMI and ICSI). So the gains are partly in-sample: the large ones
(ka, ta, mt, hu, fi, AMI, the meetings) are far outside what choosing can give, differences of a
point or less are not.

What changed since 2026-11-23, with where it was measured (`ops/log/2026-11-24/results.md`,
`ops/log/2026-11-25/results.md`):

- English, German, French, Spanish, Italian, Portuguese and 19 more European languages are read by
  Parakeet TDT 0.6B v3 (`moondream/parakeet-ultra`); in the first five languages IBM's TurboCTC
  reads the same clips, in sixteen smaller ones NVIDIA's Canary 1B v2 (for which a Croatian piece's Bosnian
  and Serbian count as Croatian, `stt._read_as`: FLEURS hr 10.67 % without it, 8.68 with it), and the two readings are
  made one, word by word the surer one's.
- Models of one language's own (the table above): NVIDIA's FastConformers for Georgian, Uzbek, Armenian,
  Belarusian, Kazakh and Arabic, AI4Bharat's IndicConformer for thirteen languages of India, Haas for
  Japanese, Pathumma for Thai; and in a file of the language KlangAI's pianissimo for Danish and Swedish,
  norwegian-parakeet for Norwegian, Bitig for Turkish, ivrit.ai's Whisper for Hebrew, Meta's omniASR CTC 1B
  for sixteen languages Whisper read before. A model that writes no sentence marks has them written by
  `Horizon-Labs/punctuation-restoration-base` (`stt.marks_model`), and one that writes numbers as words
  has them as digits (`stt.large_numbers`).
- Rumble-2-Flash, told the language, reads Greek, Turkish in other files, Macedonian, Malay, Persian,
  Filipino, Afrikaans, Icelandic, Serbian and a Maltese file, untold Galician, and drafts Qwen3-ASR's text
  for Korean, Chinese and its other languages. What is written there is Qwen3-ASR's where the two agree; at
  a token on which they do not, what the two together give the most (`stt.draft_weight`).
- In a meeting Pandemonium (Parakeet's encoder conditioned on the diarization) writes each
  speaker's words in place of DiCoW, and the first pass, which gives it marks and capitals, is
  Parakeet's with TurboCTC. pyannote's community-1 diarization runs on its own weights without
  pyannote.audio's package.
- Language ID's doubtful pieces are read first and Whisper's detection is asked only what the
  readings do not show; a piece of a sister language (Spanish heard as Galician) stays in the
  file's language where Whisper hears it; in a file whose question is which of some sister languages it
  is in, Whisper hears eight pieces of it and the others only where those are not alike. A stray run in
  another language is decoded again by the main language's own model where it has one. A file of less
  than 30 s of speech that language ID gives to a model of one language is heard by Whisper's detection
  (so is a piece of it Whisper is asked about anyway: Belarusian, Danish, any of 2 s) and read as English
  where Whisper hears English at 0.55 or more (`stt._HEARS_ENGLISH`). Each utterance a file of its own
  (file-lid-zl), English speech on another language's model, without the guard -> now: LibriSpeech,
  GigaSpeech, FLEURS en 13 / 13.1 / 9.1 -> 0 s, AMI 25.9 -> 2.2, Earnings-22 55.4 -> 1.3, VoxPopuli
  128.6 -> 18.0 (Japanese and Luxembourgish pieces Whisper hears as English at 0.48 and 0.40), SPGISpeech
  5.3 (Galician, on Rumble-2-Flash, which the guard does not cover); language ID is sure of
  Luxembourgish, Maltese or Icelandic in such sentences, at 0.99. The languages' own files as before in
  27 sets of 28 (Hausa: a file Whisper hears as English at 0.70 goes to English's route); of 800 Common
  Voice clips of da sv nb ka ta th tr ja two move (file-lid-zk3/zl3): a Danish one Whisper hears as English
  at 0.96 ("Den anden skal stænges", 1.4 s, from pianissimo to English's route) and a Swedish one language
  ID calls Uzbek (from the Uzbek FastConformer to English's route; neither its language). Not mended: 19
  of the 100 Thai clips language ID gives Lao, and omniASR's Lao reads them; Whisper's detection hears them
  as Thai, but FLEURS Lao as Thai too (38 of 40 files), so it cannot tell the two apart.
- What a run imports and loads: no torch._dynamo and no sympy (2 to 5 s a run); every model's
  tensors are the same to the byte (loads99).

## The models of one language through the pipeline (2026-11-25 evening)

FLEURS test, 100 utterances each (Turkish 400) joined into ~10-minute sessions as above, the MSI; the same
utterances before and now, paired bootstrap 95 % intervals. Now is arm new99zk (new99zm, the default since, differs only in files of a
few seconds and in Canary's Croatian, neither of them here); before, the day's
default before these changes (omniASR's languages new99zf, the others new99zi, Hebrew Whisper large-v3, Turkish new99k).

omniASR CTC 1B. It reads the clips of a model of one language (`stt.own_pause_sec` 1.9, `stt.own_margin_sec` 2.0: the
speech up to a pause of 1.9 s, and 2 s more of the recording at either end, at most halfway to the speech beside it). It
had read Parakeet's (1 s, 0.5 s): heard so, it wrote most numbers as they are said, not in digits (Tajik 95 digits alone,
0 so), and the words at a clip's ends worse. Language ID's pieces of Shona heard as Swahili and of Sindhi as Punjabi or
Urdu (by Whisper's detection too) go to the file's own model in a file nearly all in its language (`stt._KIN`). "Alone":
each utterance read alone, the whole of its recording (om-mask); it writes a sentence read twice in one recording once,
as FLEURS's transcripts do, where the pipeline writes both (Hausa 1750, 1966, 1719; Javanese 1706).

| Language | Words | Before | Now | Now - before | Better / worse | Seconds before / now | Alone |
|---|---|---|---|---|---|---|---|
| Amharic | 1,651 | 33.98 | **32.83** | -1.15 (-2.31 to -0.06) | 19 / 11 | 20 / 20 | 29.01 |
| Hausa | 2,370 | 28.86 | **26.16** | -2.70 (-4.57 to -0.98) | 39 / 24 | 27 / 29 | 23.21 |
| Javanese | 1,946 | 26.52 | **22.82** | -3.70 (-5.30 to -2.11) | 38 / 14 | 22 / 23 | 22.10 |
| Khmer (CER) | 13,585 | 17.23 | **16.27** | -0.96 (-1.83 to -0.22) | 40 / 21 | 22 / 24 | 15.43 |
| Luxembourgish | 2,186 | 39.75 | **39.48** | -0.27 (-1.38 to +0.86) | 22 / 19 | 22 / 23 | 39.02 |
| Lingala | 2,219 | 22.94 | **19.65** | -3.29 (-4.67 to -1.96) | 40 / 14 | 52 / 53 | 18.34 |
| Lao (CER) | 11,297 | 27.54 | **25.33** | -2.20 (-3.74 to -0.93) | 44 / 16 | 20 / 21 | 25.03 |
| Maori | 3,072 | 34.99 | **32.45** | -2.54 (-3.98 to -1.30) | 46 / 18 | 36 / 37 | 30.11 |
| Mongolian | 2,008 | 48.31 | **47.21** | -1.10 (-2.24 to +0.06) | 33 / 21 | 23 / 24 | 45.92 |
| Burmese (CER) | 14,024 | 13.61 | **13.55** | -0.06 (-0.45 to +0.28) | 19 / 30 | 29 / 30 | 11.44 |
| Pashto | 2,499 | 42.54 | **42.54** | +0.00 (-0.52 to +0.51) | 11 / 10 | 27 / 28 | 39.70 |
| Sindhi | 2,450 | 44.90 | **27.47** | -17.43 (-21.89 to -13.12) | 67 / 15 | 39 / 22 | 27.55 |
| Shona | 1,641 | 29.25 | **22.73** | -6.52 (-9.67 to -3.80) | 36 / 6 | 41 / 29 | 22.30 |
| Somali | 2,428 | 42.63 | **39.09** | -3.54 (-5.34 to -1.89) | 37 / 13 | 22 / 23 | 38.43 |
| Tajik | 2,329 | 17.09 | **16.40** | -0.69 (-1.50 to +0.08) | 19 / 12 | 24 / 25 | 14.56 |
| Yoruba | 2,474 | 54.97 | **55.62** | +0.65 (-0.70 to +2.06) | 32 / 33 | 37 / 42 | 55.50 |
| All | 68,179 | 26.37 | 24.40 | | | 462 / 452 | |

The FastConformers and IndicConformer, the same clips (they had Parakeet's):

| Language | Words | Before | Now | Now - before | Better / worse | Seconds before / now |
|---|---|---|---|---|---|---|
| Georgian | 1,659 | 18.08 | **16.94** | -1.15 (-1.96 to -0.36) | 23 / 6 | 12 / 14 |
| Uzbek | 2,088 | 13.03 | **13.46** | +0.43 (-0.35 to +1.26) | 9 / 12 | 12 / 11 |
| Arabic | 1,914 | 8.78 | **8.88** | +0.10 (-0.27 to +0.47) | 4 / 7 | 13 / 13 |
| Armenian | 1,863 | 12.56 | **12.45** | -0.11 (-0.66 to +0.40) | 10 / 8 | 12 / 11 |
| Belarusian | 2,083 | 14.45 | **13.54** | -0.91 (-1.69 to -0.23) | 19 / 9 | 22 / 22 |
| Kazakh | 1,693 | 10.51 | **10.63** | +0.12 (-0.35 to +0.58) | 5 / 8 | 13 / 13 |
| Hindi | 2,500 | 11.68 | **11.12** | -0.56 (-0.97 to -0.16) | 14 / 4 | 15 / 15 |
| Bengali | 1,829 | 16.07 | **15.47** | -0.60 (-1.26 to +0.00) | 13 / 6 | 15 / 15 |
| Tamil | 1,715 | 25.83 | **25.01** | -0.82 (-1.73 to +0.12) | 20 / 12 | 15 / 15 |
| Telugu | 1,554 | 24.77 | **24.77** | +0.00 (-0.71 to +0.73) | 11 / 9 | 14 / 14 |
| Marathi | 1,988 | 17.66 | **17.30** | -0.35 (-0.84 to +0.10) | 13 / 7 | 15 / 15 |
| Gujarati | 2,088 | 16.28 | **15.95** | -0.34 (-0.73 to +0.00) | 7 / 2 | 15 / 16 |
| Kannada | 1,535 | 19.41 | **19.48** | +0.07 (-0.54 to +0.77) | 7 / 6 | 15 / 15 |
| Malayalam | 1,457 | 30.20 | **28.41** | -1.78 (-3.11 to -0.54) | 19 / 7 | 16 / 16 |
| Punjabi | 2,410 | 16.85 | **15.81** | -1.04 (-1.90 to -0.17) | 23 / 13 | 14 / 14 |
| Urdu | 2,827 | 14.33 | **14.57** | +0.25 (-0.19 to +0.71) | 11 / 14 | 12 / 12 |
| Nepali | 1,827 | 24.41 | **24.25** | -0.16 (-0.89 to +0.53) | 15 / 11 | 14 / 14 |
| Odia | 1,778 | 22.72 | **22.55** | -0.17 (-0.86 to +0.53) | 12 / 11 | 16 / 15 |
| Assamese | 2,009 | 20.81 | **20.21** | -0.60 (-1.15 to -0.05) | 15 / 5 | 16 / 17 |
| All | 36,817 | 17.32 | 16.93 | | | 276 / 276 |

Hebrew: ivrit.ai's Whisper large-v3 (`ivrit-ai/whisper-large-v3`, Apache-2.0) in Whisper large-v3's place, and as the
language's own model (a Whisper of one language is one since: Bitig and it take the pieces of their file language ID gives
to another language, here Arabic, which the Arabic FastConformer wrote in Arabic letters). Turkish: Bitig as before, with
the same change.

| Language | Words | Before | Now | Now - before | Better / worse | Seconds before / now |
|---|---|---|---|---|---|---|
| Hebrew | 1,736 | 31.16 | **20.97** | -10.20 (-13.49 to -7.13) | 64 / 7 | 209 / 199 |
| Turkish | 6,905 | 8.37 | **8.15** | -0.22 (-0.76 to +0.35) | 39 / 34 | 578 / 574 |

## Every language (2026-11-26, arm new99zm)

The README's "Every language: accuracy %" table: 85 of FLEURS's 102 languages, 100 test utterances each (Icelandic
46), joined into ~10-minute sessions, the MSI. 65 of them are in the two sections above (new99zm's suite and its 19
European languages; new99zk's 34 languages of their own model). The other 20 ran on new99zm on 2026-11-26
(`ops/msi/tests/opt/held400.ps1 -Arm new99zm -Limit 100`, queue lines lang-six-zm, lang-rest-zm and lang-sw-zm;
Swahili fetched first, `fl_fetch5.ps1`; scored by `lang_score.ps1` into `D:\aa-opt\runs\lang_zm100.{txt,json}`). Six
had never been measured (Azerbaijani, Catalan, Cebuano, Welsh, Occitan, Cantonese), Swahili had no data, and 13 had
been measured only on older arms or on 400 utterances (Turkish: 8.15 on 400 with new99zk, above; 6.22 on these 100).
Bootstrap 95 % intervals; "Models": the pieces each model wrote (an utterance can be in several pieces).

| Set | Unit | Error (95 % interval) | Reference words | Models (pieces) |
|---|---|---|---|---|
| af | WER | 22.97 (19.19 to 26.88) | 2,177 | Rumble-2-Flash 99, parakeet-ultra 3, whisper-large-v3 2, (none) 1 |
| az | WER | 21.89 (19.21 to 24.80) | 1,987 | whisper-large-v3 100, Rumble-2-Flash 4 |
| bs | WER | 12.79 (10.62 to 15.11) | 2,064 | parakeet-ultra 98, whisper-large-v3 3 |
| ca | WER | 7.24 (5.10 to 9.75) | 2,638 | whisper-large-v3 100 |
| ceb | WER | 24.98 (22.20 to 27.84) | 2,494 | Rumble-2-Flash 100, whisper-large-v3 2 |
| cy | WER | 36.54 (32.01 to 41.76) | 2,389 | whisper-large-v3 100, parakeet-ultra 5 |
| fa | WER | 17.62 (15.13 to 20.27) | 2,253 | Rumble-2-Flash 100 |
| fil | WER | 13.05 (11.05 to 15.28) | 2,682 | Rumble-2-Flash 100 |
| id | WER | 5.89 (4.34 to 7.68) | 1,850 | Qwen3-ASR-1.7B-hf 100 |
| is (46 utterances) | WER | 22.92 (18.63 to 28.54) | 1,008 | Rumble-2-Flash 46 |
| mk | WER | 12.91 (10.69 to 15.30) | 2,138 | Rumble-2-Flash 100 |
| ms | WER | 9.94 (7.99 to 11.98) | 1,891 | Rumble-2-Flash 100, Qwen3-ASR-1.7B-hf 1 |
| nb | WER | 10.22 (8.47 to 12.17) | 2,143 | norwegian-parakeet 100 |
| oc | WER | 78.83 (75.74 to 81.91) | 2,725 | whisper-large-v3 82, parakeet-ultra 62, omniasr-ctc-1b-v2#ln 19, Rumble-2-Flash 11, Qwen3-ASR-1.7B-hf 8 |
| sr | WER | 11.74 (9.25 to 14.48) | 2,010 | Rumble-2-Flash 100 |
| sw | WER | 42.34 (38.00 to 46.96) | 2,161 | whisper-large-v3 99, (none) 1, parakeet-ultra 1 |
| th | CER | 7.12 (4.76 to 10.29) | 12,498 | Pathumma-parakeet-rnnt-th-0.6b 100 |
| tr | WER | 6.22 (4.63 to 7.98) | 1,769 | bitig-large-v1.0 100 |
| vi | WER | 9.87 (7.73 to 12.46) | 3,119 | Qwen3-ASR-1.7B-hf 100 |
| yue | CER | 19.35 (14.16 to 25.45) | 3,472 | Qwen3-ASR-1.7B-hf 100, Pathumma-parakeet-rnnt-th-0.6b 10, Rumble-2-Flash 1, whisper-large-v3 1 |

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
| GigaSpeech | 100 | 10.51 | 8.03-13.25 | 10.30 | | 10.02 | 8.74 | |
| SPGISpeech | 100 | 4.79 | 3.64-6.01 | 4.79 | | 2.94 | 2.84 | |

GigaSpeech and SPGISpeech ran on 2026-11-10 with the GPU cooled (see Speed) and the VAD
second pass on (see FLEURS). On GigaSpeech one utterance came back empty: the VAD found
no speech in it. Its worst utterances are casual YouTube and podcast speech, and some of
the references are doubtful themselves ("carry a neural network" where the audio and the
output say "recurrent neural network"). SPGISpeech's references are edited, non-verbatim
transcripts of earnings calls. The output is verbatim, so it loses on repeats ("we look
at, we look at"), fillers ("you know") and "gonna": insertions (58) outnumber
substitutions (42).

**The ellipsis costs words.** Granite writes "…" (U+2026) where speech trails off. Every
utterance below that has one went through Granite, and Whisper alone never wrote one.
Whisper's English normaliser, the leaderboard's,
removes an ASCII "...", but it turns "…" into "..." only after its period pass. So one "."
(mid-text) or ".." (at the end) survives as a word and counts as an insertion. With "…"
written as "..." before scoring:

| Set | Utterances with "…" | WER as scored | With "…" as "..." |
|---|---|---|---|
| Earnings-22 | 15 of 100 | 11.55 | 10.76 |
| SPGISpeech | 16 of 100 | 4.79 | 4.26 |
| GigaSpeech | 5 of 100 | 10.51 | 10.30 |
| AMI | 3 of 300 | 12.70 | 12.56 |

LibriSpeech and VoxPopuli outputs have none. The tables keep the leaderboard's scoring.
Writing "..." in the transcript, or patching the scorer, is left to the project owner;
either removes a cost that has nothing to do with recognition.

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

**Three ways on the current code (2026-11-10).** Each set again, the code as it is now,
three times: the default (Granite first for English), Qwen3-ASR first (a config without
Granite, `run_asr.py --config`), and Whisper large-v3 alone. Paired differences (95 % CI),
negative meaning the second is better: Q-G Qwen3-ASR against Granite, W-G Whisper
against Granite.

| Set | Utterances | Granite (default) | Qwen3-ASR first | Whisper large-v3 alone | Q-G | W-G |
|---|---|---|---|---|---|---|
| AMI (IHM) | 278 with words | 12.27 (10.24-14.67) | 15.77 (13.62-18.28) | 21.14 (18.28-24.37) | +3.50 (+1.88 to +5.19) | +8.87 (+6.16 to +11.67) |
| Earnings-22 | 100 | 11.55 (9.57-13.85) | 12.05 (9.95-14.55) | 13.34 (11.04-16.16) | +0.50 (-0.88 to +1.99) | +1.79 (+0.16 to +3.56) |
| LibriSpeech test-other | 200 | 3.45 (2.71-4.23) | 3.78 (2.97-4.68) | 4.95 (3.98-5.99) | +0.33 (-0.27 to +0.91) | +1.49 (+0.67 to +2.38) |
| VoxPopuli | 100 | 8.42 (6.43-10.85) | 8.03 (6.11-10.41) | 8.56 (5.56-13.08) | -0.39 (-1.52 to +0.70) | +0.13 (-2.78 to +4.32) |
| GigaSpeech | 100 | 10.51 (8.03-13.25) | 9.02 (6.78-11.50) | 11.37 (8.26-15.10) | -1.49 (-2.90 to -0.05) | +0.85 (-1.16 to +3.48) |
| SPGISpeech | 100 | 4.79 (3.64-6.01) | 4.87 (3.41-6.52) | 3.36 (2.49-4.22) | +0.08 (-1.10 to +1.65) | -1.43 (-2.34 to -0.57) |
| LibriSpeech test-clean | 200 | 1.14 (0.73-1.56) | 1.51 (1.07-1.98) | 2.08 (1.46-2.82) | +0.37 (+0.03 to +0.70) | +0.94 (+0.39 to +1.57) |

On English, Granite earns its place as the first tier. It is clearly the best on AMI's
meeting speech (3.5 points ahead of Qwen3-ASR, 8.9 ahead of Whisper alone), ahead of
Qwen3-ASR by a little on LibriSpeech test-clean, level with it on Earnings-22,
LibriSpeech test-other and VoxPopuli, and behind it only on GigaSpeech, by 1.5 points. Whisper alone is clearly worse on AMI, Earnings-22 and both LibriSpeech sets, but
clearly better on SPGISpeech, whose edited, non-verbatim references match Whisper's own
habit of leaving out repeats and fillers (30 insertions against Granite's 58). The default's
SPGISpeech rate also pays for the ellipsis described above (4.26 with "..."). Whisper
alone runs at RTFx 1.1-1.4 on AMI, Earnings-22, LibriSpeech and VoxPopuli, against 2.2-2.9
for the routing (the language rescoring, see Caveats). These runs differ from the table
at the top only where the code changed since: AMI 12.70 -> 12.27 with the VAD second pass,
LibriSpeech test-other 5.41 -> 3.45 with the aligner retry.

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
| French | WER | 5.91 | 3.61-8.60 | Granite | 14.41 |
| Spanish | WER | 10.14 | 6.07-15.29 | Granite | 6.21 |
| Portuguese | WER | 12.67 | 7.53-19.14 | Granite | 5.65 |
| Italian | WER | 11.58 | 5.74-19.16 | Qwen3-ASR | 8.36 |

Much of the error is written-form, not hearing: the references write numbers as digits
and Granite spells them out ("2,4 GHz" -> "zwei komma vier gigahertz", "3:2" -> "três
para dois"), Qwen3-ASR does the same in Chinese ("29¾" -> 二十九又四分之三) and Korean
("1~3마리" -> "한 마리에서 세 마리"); the basic rules do not map one onto the other. The
leaderboard's per-language numbers (table at the end: Scribe v2 2.3-3.3 % on German,
French, Italian, Spanish, Portuguese) average FLEURS, Common Voice and MLS; even so,
Scribe v2 is clearly ahead on these languages.

**Whisper large-v3 alone against the routing, 30 utterances.** The same utterances,
`--engine whisper` (paired, bootstrap 95 % CI; the difference is this pipeline minus
Whisper, so a positive one means Whisper is better):

| Language | This pipeline | Whisper large-v3 alone | Difference |
|---|---|---|---|
| Spanish (Granite) | 10.14 | 6.21 | +3.93 (+2.31 to +5.60) |
| German (Granite) | 7.82 | 4.07 | +3.76 (+0.63 to +8.26) |
| Portuguese (Granite) | 12.67 | 5.65 | +7.02 (+4.58 to +9.44) |
| Italian (Qwen3-ASR) | 11.58 | 8.36 | +3.23 (-2.13 to +10.70) |
| French (Granite) | 5.91 | 14.41 | -8.50 (-20.25 to -0.81) |

French goes the other way, on two utterances: Whisper gave one as the single word "Si"
(44 words deleted) and replaced another with a made-up sentence about August 1940. On
Portuguese, Granite spells numbers out ("3:2" -> "três para dois", "6,5" -> "seis
pontos cinco") and drops an utterance's opening name. The 150-utterance runs below
settle which of these hold.

Numbers written out explain only part of it: on the Spanish utterances whose reference
has no digit, Granite still makes about twice Whisper's errors. What is left is Granite
mishearing words ("los felinos" -> "ofinos") and losing an utterance's first word, which
Whisper does not.

**150 utterances per language (2026-11-10).** A new sample (seed 0, 150 per language,
four sessions each), every run with the code as it is now (the VAD second pass on and
the repetition fix described below). Each language through Whisper large-v3 alone, and
the languages the default sends to Granite also through Qwen3-ASR instead (a config with
Granite's languages narrowed to English, `run_asr.py --config`). Paired differences (95 %
CI), a negative one meaning the second model is better: Q-G is Qwen3-ASR against
Granite, W-Q Whisper against Qwen3-ASR.

| Language | Unit | Default first tier | Granite | Qwen3-ASR | Whisper large-v3 alone | Q-G | W-Q |
|---|---|---|---|---|---|---|---|
| Spanish | WER | Granite | 9.48 (6.92-12.44) | 7.24 (4.80-10.17) | 5.34 (3.37-8.02) | -2.23 (-3.38 to -1.27) | -1.91 (-3.65 to -0.56) |
| German | WER | Granite | 9.05 (7.38-10.84) | 8.72 (6.57-11.20) | 5.44 (4.10-6.90) | -0.33 (-2.09 to +1.94) | -3.28 (-5.67 to -1.56) |
| Portuguese | WER | Granite | 12.99 (10.61-15.63) | 7.32 (5.19-9.80) | 6.06 (4.06-8.56) | -5.68 (-7.17 to -4.02) | -1.25 (-2.84 to +0.53) |
| French | WER | Granite | 10.66 (8.43-13.43) | 9.33 (7.12-12.06) | 11.01 (8.49-14.11) | -1.32 (-2.91 to +0.37) | +1.67 (-1.69 to +4.77) |
| Japanese | CER | Granite | 10.63 (8.13-13.55) | 9.10 (6.93-12.05) | 7.89 (5.79-10.45) | -1.53 (-4.82 to +1.99) | -1.21 (-4.59 to +1.84) |
| Italian | WER | Qwen3-ASR | | 7.38 (5.43-9.73) | 5.84 (4.27-7.69) | | -1.54 (-3.14 to -0.24) |
| Korean | CER | Qwen3-ASR | | 4.80 (3.10-7.12) | 3.50 (2.46-4.75) | | -1.30 (-3.53 to +0.51) |
| Chinese | CER | Qwen3-ASR | | 7.12 (5.20-9.13) | 8.46 (6.37-10.82) | | +1.34 (-0.22 to +3.02) |

Whisper against Granite, where Granite is the default: Spanish -4.14 (-6.06 to -2.58),
German -3.61 (-4.76 to -2.48), Portuguese -6.93 (-8.85 to -4.69), French +0.35 (-2.92
to +3.35), Japanese -2.74 (-5.63 to +0.10).

On this read speech Granite is not the best model for any of its languages but English:
Qwen3-ASR is clearly better on Spanish and Portuguese and level on German, French and
Japanese, and Whisper alone is clearly better than both on Spanish and German. Whisper
alone is never clearly worse than either; it leans behind Qwen3-ASR only on Chinese and
French. The 30-utterance French gap came from two Whisper failures.
These runs, checked against parliament speech, set the default routing described in "The
default routing by language" below; the "Default first tier" column is the routing before
it. The speed is about the same: RTFx 2.6-3.2 with Granite, 3.0-4.7 with Qwen3-ASR, 2.2-3.1 with Whisper alone,
except German with Whisper alone, at 1.4 (see Caveats). FLEURS is read speech and one
corpus; on the English spontaneous speech above (AMI, Earnings-22) the routing beats
Whisper alone.

**Speech said twice was dropped as a decoding loop; now it is kept.** A FLEURS sentence
is read by several speakers, and a session can hold two recordings of the same sentence
one after the other. Every model's transcript of such a chunk repeats itself enough
(compression ratio 2.4 to 2.8) to pass for a decoding loop (over 2.4), so it went to the
next model, and after the last one the chunk, two or three utterances, was left
untranscribed. In the first Japanese run on the 150 utterances, 7 utterances came back
empty, 4 of them for that reason. The fix: when every model's output for a chunk only
repeats itself, and mildly (`stt_models.REPEAT_KEEP_MAX_COMPRESSION`, 4.0; a real loop
compresses to 10 and more), the least repetitive output is kept, with a BACKEND_FALLBACK
warning naming the model. In the runs above it kept 9 chunks that would otherwise have
been lost. With it, Japanese on the Granite route went from 13.96 to 10.63, on the Qwen3-ASR
route from 10.02 to 9.10, so the earlier Granite-against-Qwen3-ASR gap on this sample (-3.95,
-6.97 to -1.36) was mostly chunks Granite had lost this way. Whisper's sampling at
temperatures above 0 is not seeded, so a chunk that fails on one run can pass on the
next; a re-run of the first Japanese run, in which the fix never came into play, scored
11.68 instead of 13.96 by that luck alone. The three Japanese utterances
still empty on the Granite route are Granite's own: inside a 30-second chunk it left out a
whole sentence that Qwen3-ASR and Whisper both transcribe.

**Parentheses in the references.** The basic rules (Whisper's) delete words between
parentheses, from the reference too. In the Latin-script languages FLEURS puts spoken
words there ("(ver ejemplo)", "(pero no demasiado bien)", "(50 mi)"; 13 to 17 of the 150
references), which every model then writes without the parentheses: each word counts as
an insertion. Scored with those words kept, the error rates drop for every system and
the differences stay put: Spanish 7.91 / 3.77, German 7.91 / 4.15, Portuguese 10.53 /
3.68, French 9.15 / 9.23, Italian 5.68 / 3.66 (this pipeline / Whisper alone; Qwen3-ASR
instead of Granite: Spanish 5.42, German 7.53, Portuguese 4.61, French 7.68), Japanese
9.45 (Granite) / 7.97 (Qwen3-ASR) / 6.85 (Whisper). Kept that way, Whisper alone lands
close to its published averages for these languages (table at the end: German 4.26,
Spanish 3.65, Italian 4.69, Portuguese 4.96). In Korean and Chinese, though, the
parentheses mostly hold the Latin-script original of a name already written in Hangul or
Hanzi ("(SWAPO)", "(Recep Tayyip Erdoğan)"), probably not read aloud, and keeping them
raises the error rates (Korean 7.00 / 5.76, Chinese 10.92 / 11.90). No one rule fits every
language; the tables keep Whisper's rule, and changing it is left to the project owner
(FLEURS's own normalised column keeps the words in parentheses).

**Japanese: Granite against Qwen3-ASR.** The same 30 utterances with Japanese routed to
Qwen3-ASR instead of Granite (a config with Granite's languages narrowed to en fr de es pt,
`run_asr.py --config`): CER 14.39 -> 11.02, paired difference -3.37 (95 % CI -7.42 to
-0.48). Both runs lost the quiet recordings described next; with the VAD second pass on
in both, Granite 9.70 against Qwen3-ASR 6.40, difference -3.30 (-7.39 to -0.39). Qwen3-ASR
is the better Japanese model on these 30 either way. With both changes Japanese goes from
14.39 to 6.40. On the 150 utterances, with the repetition fix, the gap is smaller and not
clear (10.63 against 9.10, above), so the default keeps Japanese on Granite (see "The
default routing by language").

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
and almost no false alarms (1.4 s on IS1009a). Re-run with the pass on (2026-11-10), the
meetings' WER is unchanged within a few words: ES2004a 0.1825 -> 0.1829 (4 more
substitutions, 3 fewer deletions), IS1009a 0.2248 -> 0.2258 (2 more insertions). DER is
the same. On the noise runs it changes nothing either (see Noise).

Runs from 2026-11-09 were made with the second pass off, except the rows marked "VAD
second pass". Runs from 2026-11-10 have it on: GigaSpeech, SPGISpeech, the noise table,
the meeting re-runs, the Whisper-alone French, Portuguese and Italian runs, and the
150-utterance FLEURS runs. The 150-utterance runs also have the repetition fix; no other
run in this file met a chunk it changes (the 30-utterance and English runs have no
BACKEND_FALLBACK for a repeating output).

## The default routing by language (2026-11-10 evening to 2026-11-11)

The 150-utterance runs above led to a new default (`stt.tiers`): Whisper large-v3 for
Spanish, Qwen3-ASR for Portuguese, then Granite (English, French, German, Japanese), then
Qwen3-ASR (Italian, Korean, Chinese and its other languages), then Whisper for anything
else. Italian has since moved to the Whisper tier, once Whisper's sparse chunks are decoded
again ("Whisper skipping sentences" below); the rest of this section is as measured
before that. A language moved only where the paired interval excluded 0 and no other set said
the opposite. On FLEURS, Whisper was also clearly better on German and Italian; on
parliament speech (VoxPopuli, below) it is clearly worse on both, because it drops whole
utterances, so German stays on Granite and Italian on Qwen3-ASR. Portuguese went to the
Whisper tier first ("the first new default" below, with Spanish, German and Italian), and
then to Qwen3-ASR, after Whisper dropped whole Portuguese utterances in a session mixed
with English ("Portuguese: Whisper, then Qwen3-ASR"). The narrowed tiers come first and
take a piece only when 80 % of its posterior is on their languages, so mixed Spanish or
Portuguese with English still reaches Granite. Routes that share a model run back to
back, so Whisper and Qwen3-ASR each load once for both of their routes.

**Repeated readings in the FLEURS sample.** FLEURS has several recordings of each
sentence, and the sample keeps them in the tsv's order, so 25 to 28 % of the sampled
utterances are a sentence read again right after itself in the same session. When both
readings fall in one 30-second chunk, a model writes the sentence once, and whichever
utterance the aligner gives no words to loses them all. Which system that hits depends on
where its chunks are cut, not on how well it hears. `score_asr.py --read-once` scores only
the sentences read once in their session (104 to 118 of the 150 per language). The decisions
below use both views.

**FLEURS, the final default against the old one.** The same 150 utterances per language,
both defaults on the same code (the old one from a config, `tiers_old.yaml`: Granite for
German, Spanish and Portuguese, Qwen3-ASR for Italian). WER; paired differences, 95 % CI,
a negative one meaning the final default is better ("Whisper tier": Portuguese in the
first new default; "Qwen3-ASR": the morning run with Qwen3-ASR as the language's model).
The Portuguese and Italian final runs came last and also have the chunk split described
below, which acts only on Qwen3-ASR chunks:

| Language | Old default | Final default | Whisper alone | Qwen3-ASR | Final - old | Final - Whisper alone |
|---|---|---|---|---|---|---|
| Spanish | 9.42 | 6.18 | 5.34 | 7.24 | -3.24 (-4.38 to -2.25) | +0.84 (-0.26 to +2.48) |
| Portuguese | 14.01 | 6.78 | 6.06 | 7.32 | -7.23 (-9.42 to -5.44) | +0.72 (-0.95 to +1.96) |
| Portuguese, Whisper tier | 14.01 | 6.90 | 6.06 | 7.32 | -7.11 (-8.79 to -5.63) | +0.84 (+0.15 to +1.65) |
| German | 9.20 | 9.20 | 5.44 | 8.72 | 0.00 | +3.76 (+2.44 to +5.21) |
| Italian | 7.83 | 7.85 | 5.84 | (the old default) | +0.03 (0.00 to +0.09) | +2.01 (+0.51 to +3.97) |
| Spanish, read once (111) | 8.26 | 5.29 | 4.76 | 6.59 | -2.97 (-4.02 to -1.95) | +0.53 (-0.04 to +1.21) |
| Portuguese, read once (104) | 13.20 | 6.35 | 4.73 | 7.09 | -6.84 (-8.77 to -5.08) | +1.63 (+0.75 to +2.75) |
| Portuguese, Whisper tier, read once | 13.20 | 5.62 | 4.73 | 7.09 | -7.58 (-9.61 to -5.79) | +0.90 (+0.04 to +1.99) |
| German, read once (108) | 9.82 | 9.82 | 6.57 | 7.96 | 0.00 | +3.24 (+1.69 to +4.89) |
| Italian, read once (106) | 6.88 | 6.92 | 5.59 | | +0.04 (0.00 to +0.12) | +1.33 (+0.31 to +2.43) |

German and Italian come out as before: they still go to Granite and Qwen3-ASR, and on this
read speech Whisper alone stays clearly better on both (see VoxPopuli below for why they
stay). The old default on the current code against the morning runs above (the same tiers,
before the routing fixes of this section): -0.05 to +1.02 per language, no difference
clear (on the sentences read once -0.15 to +0.13).

Spanish and Portuguese on the Whisper tier stay a little behind Whisper alone, and the
second language-merge fix below costs a little on both (against the first version of the
new default: Spanish +0.14, 0.00 to +0.34; Portuguese +0.18, -0.30 to +0.76). A piece
of a second or two that the classifier cannot place is now checked by Whisper alone
instead of with its neighbour, and Whisper sometimes hears it as another language: "Com a
Ioga Kundalini" came back as Chinese, "houve um problema" as Polish ("owym problemem"). A
name the classifier hears as Italian went to Qwen3-ASR ("Giancarlo Fisichella" ->
"Jean Carlo fisicela"). This is the same problem as the English backchannels in the
Portuguese mix: how to place a piece too short for either detector.

**Three bugs the first runs of the new default found.**

- *Speech said twice lost to noise.* When every temperature of a Whisper decoding fails
  the loop checks, the most probable non-repetitive attempt was kept. On a sentence read
  twice in one chunk the only non-repetitive attempts were high-temperature noise
  ("따라 essentials ist. Er die Ed COVID ..."), kept without a warning. Now attempts that
  compress to no more than `REPEAT_KEEP_MAX_COMPRESSION` (4.0) count as non-repetitive, so
  the probable decoding of speech said twice (compression about 2.5) wins.
- *Fragments.* German pieces that the classifier gives some Luxembourgish or Yiddish went
  to the catch-all Whisper, between pieces on the German tier. That was 49 chunks where
  Whisper alone makes 22, with catch-all chunks of 7 s on average. The short ones were
  decoded in Swedish, hallucinated ("Das war's"), or written in Chinese by Qwen3-ASR. Now
  neighbouring chunks one model transcribes alike are merged again after Whisper's check
  (`coalesce_chunks`), up to 30 s.
- *One model asked twice.* A chunk Whisper failed on in the German tier was handed to the
  catch-all, the same Whisper. A chunk is now never given again to a model that already
  failed on it.

With these fixes, German on the new default went from 9.05 to 7.10 and Spanish from 6.51
to 6.05 (both 150 utterances, before the language-merge fixes below).

**Languages switching every utterance.** `run_asr.py mix:<fleurs language>+<set>`
alternates the utterances of two sets in each session, 40 of each, so the language
switches every 5 to 20 seconds. English comes from VoxPopuli (MEPs, many of them
non-native) or AMI. These runs found two more bugs, in both the old and the new default.

- *Merging by span language.* The language-ID spans run from a span's first to its last
  trusted window, over the unclassified speech between. The classifier often cannot place
  VoxPopuli's accented English (Welsh, Luxembourgish, Latin), so English between two Spanish
  utterances sat in a Spanish span. Chunks were merged when their span languages agreed:
  merged with the Spanish, the English was written in Spanish or dropped.
- *Checking unplaced speech together with its neighbour.* Pieces only the catch-all takes
  were merged into one chunk before Whisper's check. These were English the classifier
  cannot place and, beside it, Spanish it was not sure enough of (es 0.53 to 0.80 with
  stray Bengali or Catalan). Whisper heard the Spanish in the merged chunk, and all of it
  went to the Spanish Whisper tier.

The fix for both: pieces and chunks share a decoding only when their language evidence
overlaps (the sum over languages of the smaller probability, at least 0.3; for a checked
chunk, Whisper's detection). Before Whisper's check, unplaced pieces are no longer merged
with their neighbours. On the cached language ID of the English and FLEURS sets the rule
splits almost none of the merges on Granite, Qwen3-ASR or the Whisper tier (0 to 2 of 55 to
261 per set). It splits most merges between catch-all pieces, which Whisper then hears one
by one, and those it hears alike are merged again. Whisper alone is unchanged.

Both sides of each mix (WER; old default, the first new default, which also sent German
and Italian to Whisper, and the final one; paired difference final minus old, 95 % CI;
the same code for all three; the final runs, but German's, with the chunk split described
below):

| Mix | English: old / first new / final | Final - old | Other language: old / first new / final | Final - old |
|---|---|---|---|---|
| Spanish + VoxPopuli English | 7.41 / 7.76 / 7.76 | +0.35 (-0.58 to +1.30) | 8.37 / 5.87 / 5.87 | -2.50 (-4.09 to -1.06) |
| German + VoxPopuli English | 9.41 / 7.76 / 9.41 | 0.00 | 7.63 / 4.67 / 7.63 | 0.00 |
| Italian + AMI English | 20.58 / 20.16 / 20.58 | 0.00 | 7.81 / 6.77 / 7.81 | 0.00 |
| Portuguese + AMI English | 21.81 / 25.10 / 24.69 | +2.88 (+0.63 to +6.86) | 11.35 / 11.11 / 7.33 | -4.02 (-7.21 to -1.42) |

With only the first of the two fixes the English side was 12.47 / 24.94 (old / first new)
on the Spanish mix and 18.82 / 26.12 on the German one; with neither, the first new
default's was 31.18 on the Spanish mix. The first new default was better on both sides
of the German mix (German -2.96, -6.37 to -0.43; English -1.65, -5.13 to +0.44), as on
FLEURS; VoxPopuli, below, says the opposite, and German stays on Granite. AMI's English
utterances in these mixes are 2 seconds on average, and 11 to 18 of the 37 come back
empty under every default.

**Portuguese: Whisper, then Qwen3-ASR.** The mixes were the check for English, and on
the Portuguese one the first new default (Portuguese on the Whisper tier) was clearly
worse on English: +3.29 (+0.87 to +7.51), 8 more errors in six utterances of 0.3 to 4.5 s,
short English between Portuguese utterances ("Yeah." -> "Sim. Sim.", "Okay." -> "Os";
"Go ahead." and "pretty" lost). Too short for language-ID windows of their own, they
borrow the Portuguese of their neighbours; the Whisper tier, forced to Portuguese, writes
them in it or not at all, while Granite, the old route, decodes unforced and writes them in
English. The Portuguese side was no better than the old default's (11.35 both): better on
23 utterances, but Whisper dropped two whole ones, a 10-second utterance returned as "Harn"
and a 12-second one as nothing, the failure VoxPopuli shows below.

Qwen3-ASR for Portuguese instead (`tiers_ptq.yaml`; on the cached language ID it routes
every piece of these two sets as the final default does, but 7 s of FLEURS):

| | Old default (Granite) | Whisper tier | Qwen3-ASR | Qwen3-ASR - old | Qwen3-ASR - Whisper tier |
|---|---|---|---|---|---|
| Mix, Portuguese side | 11.35 | 11.35 | 7.33 | -4.02 (-7.21 to -1.42) | -4.02 (-11.87 to +1.73) |
| Mix, English side | 21.81 | 25.10 | 24.69 | +2.88 (+0.63 to +6.86) | -0.41 (-1.55 to 0.00) |
| FLEURS Portuguese | 14.01 | 6.90 | 7.08 | -6.93 (-8.96 to -5.26) | +0.18 (-1.41 to +1.27) |
| FLEURS Portuguese, read once (104) | 13.20 | 5.62 | 6.60 | -6.60 (-8.40 to -4.95) | +0.98 (+0.30 to +1.69) |

Qwen3-ASR writes both utterances Whisper dropped. It is clearly better than the old
default on Portuguese in both sets; against the Whisper tier it is level on the 150 FLEURS
utterances, behind on the sentences read once, and ahead on the mix (not clearly). So
Portuguese goes to Qwen3-ASR, as Italian does: Whisper is ahead on read speech and drops
whole utterances elsewhere. The English backchannels are lost with Qwen3-ASR too (they
come back empty): the cost comes from the language a piece too short to classify borrows,
not from the model, and goes with any route for Portuguese but Granite's. It is 7 to 8
words of AMI English in a session that switches language every utterance, against 34
words of the 846 on the Portuguese side and 6.9 points on FLEURS. The Qwen3-ASR tier for
Portuguese comes before Granite and Granite keeps its languages, so outside Portuguese
nothing changes route (on the cached language ID 3 s of LibriSpeech test-other and 2 s
of FLEURS Italian), and mixed Portuguese / English still reaches Granite. The final
default gives the same output as `tiers_ptq.yaml` on the mix, and on FLEURS 6.78 (-0.30,
-0.62 to -0.03, the 7 s it routes differently): against the Whisper tier -0.12 (-1.84 to
+1.00), on the sentences read once +0.73 (+0.16 to +1.33).

**Parliament speech: VoxPopuli.** FLEURS is read speech; the analyzer's input is people
talking. VoxPopuli's test set (European Parliament speeches) has German, Spanish, French
and Italian: 150 utterances each, four sessions, the same harness. WER; the old default is
Granite for German, Spanish and French and Qwen3-ASR for Italian; the first new default
had the Whisper tier for Spanish, German, Italian and Portuguese (Spanish routes the same
in both new defaults):

| Language | Old default | Qwen3-ASR | Whisper alone | First new default | Final default |
|---|---|---|---|---|---|
| Spanish | 13.87 (12.05-16.02) | 8.39 | 8.93 | | 8.31 (6.59-10.13) |
| German | 12.44 (10.70-14.41) | 14.46 | 13.23 | 14.01 | 12.44 |
| French | 16.33 (10.73-23.45) | 14.50 | 17.66 | | (old) |
| Italian | 20.15 (17.10-23.62) | (old) | 24.04 | 24.83 | 20.20 |

Paired differences (95 % CI):

- Spanish: final - old -5.57 (-7.14 to -4.17); final - Whisper alone -0.63 (-2.33 to
  +1.11); Qwen3-ASR - Whisper alone -0.54 (-2.24 to +1.25). As on FLEURS, Granite is
  clearly the weakest.
- German: first new - old +1.56 (+0.17 to +3.21); Whisper alone - Granite +0.78 (-1.03
  to +2.75); Qwen3-ASR - Granite +2.01 (+0.44 to +3.71).
- Italian: first new - old +4.68 (+2.25 to +7.51); Whisper alone - Qwen3-ASR +3.88 (+1.78
  to +6.41).
- French: Qwen3-ASR - Granite -1.83 (-4.65 to +0.43); Whisper alone - Granite +1.33 (not
  clear); Whisper alone - Qwen3-ASR +3.16 (+0.46 to +6.60).

On this speech Whisper drops whole utterances. Utterances whose output has fewer than 60 %
of the reference's words: Italian, Whisper alone 18 (238 of 4,509 words) against Qwen3-ASR
2 (14); French 11 (290) against 2 (99); German 9 (62) against Granite 2 (5); Spanish 3 (43)
against none for Granite, Qwen3-ASR and the final default. The first new default dropped
17 Italian (258 words) and 8 German (49). Whisper's output for them is empty, a few words,
or other words ("Grazie a tutti." for a 22-word sentence). On FLEURS it drops 0 or 1 per
language. Forced to Spanish on the Whisper tier it drops none.

So FLEURS and VoxPopuli agree on Spanish, and disagree on German and Italian: Whisper is
clearly better on read speech and clearly worse on speeches. With clear evidence both ways
a language keeps its route, so German stays on Granite and Italian on Qwen3-ASR. VoxPopuli
has no Portuguese; whether a model drops Portuguese speeches the way Whisper drops
Italian, French and German ones is not measured (Portuguese in a mixed session, above:
Whisper dropped two utterances, Qwen3-ASR none). French stays on Granite;
Qwen3-ASR leans better on both sets (FLEURS -1.32, VoxPopuli -1.83), clearly on neither.
In the final default German and Italian come out as in the old one (12.44 and 20.20,
against 12.44 and 20.15).

**English: the routing changes nothing; the merge fixes cost a little.** Both defaults on
the same code: AMI 13.28 and 13.28 (the same output), VoxPopuli English 8.77 and 8.82
(+0.04, 0.00 to +0.14). Granite and Qwen3-ASR take only their languages, so Whisper's
route check runs under both defaults, and no AMI or VoxPopuli English piece reaches the
Spanish or the Portuguese tier. Against the morning runs ("Three ways on the current code" above, the old
default before this section's fixes), English is a little worse and slower under both
defaults, not clearly: AMI 12.27 -> 13.28 (+1.01, -0.16 to +2.22), VoxPopuli 8.42 -> 8.82
(+0.39, -1.51 to +2.32); RTFx 2.2-2.3 -> 1.5-1.8. With the chunk split (below) both come
out the same again (AMI 13.28, VoxPopuli 8.82).

The cost is the second merge fix. Speech the classifier cannot place is now checked piece
by piece, and those pieces are short (median 1.8 to 3.2 s on the English sets). Whisper is
less sure of a short piece, so more of them stay on the catch-all Whisper route
(utterances with words from Whisper: AMI 19 -> 41 of 278, VoxPopuli 12 -> 40 of 100), where Whisper writes AMI's disfluencies
cleaned up and decodes some chunks twice for the language rescoring; a few get another
language ("in the European Union" -> "W Unii Europejskiej"). On the cached language ID,
most of the splits the rule makes have a piece shorter than 2 s on one side (AMI 39 of
55, VoxPopuli 61 of 113, the Spanish mix 29 of 40), so leaving short pieces with their
neighbour would undo most of the fix, in the mixes too. Not tried: it needs the English
sets, the mixes and FLEURS measured again.

**Korean and Japanese with English, and Korean with Japanese.** The same kind of mix:
FLEURS Korean or Japanese with VoxPopuli English, and FLEURS Korean with FLEURS Japanese,
40 utterances each, alternating. CER for Korean and Japanese, WER for English; Whisper
large-v3 alone on the same sessions for reference (the final default with the split
described next):

| Mix | Side | Final default | Whisper alone |
|---|---|---|---|
| Korean + VoxPopuli English | Korean | 2.59 (1.45-3.92) | 20.32 |
| | English | 7.41 (4.81-11.36) | 53.76 |
| Japanese + VoxPopuli English | Japanese | 6.73 (4.18-10.30) | 24.05 |
| | English | 7.65 (5.32-10.21) | 57.53 |
| Korean + Japanese (before the split) | Korean | 3.00 (1.56-4.75) | 6.20 |
| | Japanese | 6.73 (4.06-10.07) | 11.55 |

Every Korean utterance went to Qwen3-ASR and every Japanese one to Granite; the English
went to Granite, Qwen3-ASR or Whisper piece by piece. Whisper alone decodes a chunk in one
language, so across a switch it writes English in Hangul or kana, or leaves it out (18 of
the 40 English utterances in Hangul on the Korean mix, 12 empty on the Japanese one).
Paired, final default minus Whisper alone: Korean + English, Korean -17.74 (-26.31 to
-9.90), English -46.35 (-63.60 to -30.70); Japanese + English, Japanese -17.32 (-27.21
to -8.61), English -49.88 (-66.80 to -35.09); Korean + Japanese, Japanese -4.82 (-9.32 to -0.80), Korean
-3.21 (-9.09 to +0.27). Speed: RTFx 1.9 to 3.0 for the default, 1.0 to 2.3 for Whisper
alone, which decodes many chunks twice for its language rescoring.

**Qwen3-ASR translated Korean when a second of English came with it.** The first run of
the Korean mix gave Korean 10.81: three Korean utterances came back in English, one
translated ("마다가스카르는 야생 동물에 관해서는 ..." -> "Madagascar is the largest and most
unique continent in terms of wildlife."), two as a few unrelated words ("We can. We
can.", "To hell."). Each of those Korean chunks held 0.4 to 1 s of the neighbouring
English utterance: pieces too short for a language-ID window of their own, which borrow
a posterior from their language span (Korean: a span runs over the unplaced English) or
from the nearest piece (Korean), and so join the Korean chunk. Qwen3-ASR names one
language per call; it named English (0.99 of its language-token probability) and wrote
everything in it. Forced to Korean, the same chunks come out right.

Forcing the classifier's language is not the fix: the classifier is confidently wrong on
some pieces that go to Qwen3-ASR (English heard as Dutch, Polish, Greek or Malay at 0.8 to
1.0, 0 to 6 pieces per English set; German FLEURS heard as Romanian, 7), and on those
Qwen3-ASR names the right language. Nor is multiplying the two opinions: on AMI English
the classifier hears as Dutch, Qwen3-ASR gives Dutch 0.10 to 0.29, more than it gave
Korean (0.003 to 0.008) in the failures. The fix: when Qwen3-ASR writes a chunk in a
language that has less than 0.3 of the chunk's evidence and the chunk holds borrowed
pieces, the chunk is decoded again in runs of pieces with and without evidence of their
own, nothing forced (`STT_CHUNK_SPLIT`). Korean 10.81 -> 2.59 (-8.22, -18.75 to 0.00),
English 7.76 -> 7.41 (-0.35, -1.01 to 0.00). Elsewhere the split came into play in one
AMI session, one Korean and two Chinese FLEURS sessions (below), and in none of the
Spanish, Portuguese and Italian mixes; AMI and VoxPopuli English, the Italian mix and
Chinese come out the same as without it.

**French, Japanese, Korean and Chinese on the final code.** Their routes are the same in
both defaults (Granite for French and Japanese, Qwen3-ASR for Korean and Chinese), so only
the code changed: the final default, with this section's fixes and the chunk split,
against the morning runs above (the same 150 utterances; CER for Japanese, Korean and
Chinese):

| Language | Morning run | Final default | Difference | Sentences read once: difference (n) |
|---|---|---|---|---|
| French | 10.66 | 9.61 | -1.05 (-1.76 to -0.37) | -0.86 (-1.57 to -0.18) (106) |
| Japanese | 10.63 | 11.93 | +1.31 (-0.27 to +3.23) | +0.52 (-0.10 to +1.36) (105) |
| Korean | 4.80 | 3.90 | -0.90 (-2.43 to -0.03) | -1.15 (-3.14 to -0.04) (118) |
| Chinese | 7.12 | 7.12 | 0.00 (-0.06 to +0.06) | 0.00 (-0.08 to +0.08) (104) |

French and Japanese changed where chunk boundaries moved. A short piece the classifier
cannot place (1.2 to 5.6 s, Japanese 0.32 to 0.67 beside stray languages) is checked by
Whisper on its own, heard as the language, sent to Granite and merged with the next
Granite chunk (`coalesce_chunks`); the morning code decoded it alone. The chunk plan is
the same with the overlap rule off, so the merge after the check, not the rule, makes the
difference. Granite sometimes leaves out the start of a chunk: with the boundaries moved,
French got back the first words of several utterances (24 better, 6 worse), and Japanese
lost them in four, one of them now empty ("テレビの報道によると、原発から白煙が上がっています。").
The rest of the Japanese loss is two sentences read twice in one chunk (one reading now
comes back empty). Korean changed on four utterances, all for the better (names in Hangul
instead of Latin script: "Lakha Singh" -> "라카 싱"). The split came into play in one Korean
and two Chinese sessions; the Chinese output is unchanged. Speed is unchanged too (RTFx
2.6 to 4.6).

**Speed.** RTFx on the MSI, old default -> final default, same code: FLEURS Spanish 3.0 ->
2.7, Portuguese 3.2 -> 3.3 (2.8 on the Whisper tier), German 2.3 -> 2.8, Italian 3.4 ->
3.3; VoxPopuli Spanish 2.2 -> 1.9 (Whisper alone 1.5, Qwen3-ASR 2.2), German 2.5 and 2.5,
Italian 2.9 and 2.9; AMI 1.8 and 1.7, VoxPopuli English 1.5 and 1.7. The mixes run at 1.9
to 3.0 on the final default and 1.0 to 2.3 with Whisper alone. Spanish pays Whisper's
language rescoring (see Caveats); the English sets pay for the merge fix, which checks more
pieces one by one.

**Whole meetings.** ES2004a and IS1009a ("Meetings" below) on the final default, against the
runs there (the old default, before this section's fixes): ES2004a WER 0.1829 -> 0.1888
(19 more substitutions, 4 fewer insertions), cpWER 0.2181 -> 0.2211; IS1009a 0.2258 ->
0.2181 (5 fewer substitutions, 10 fewer deletions), cpWER 0.2727 -> 0.2696. DER is the
same, and so is the run time (9.3 and 5.3 min). Both meetings are English, so only the
merge fixes and the split differ; the meeting table keeps the earlier runs.

## Whisper skipping sentences: sparse chunks decoded again; Italian to Whisper (2026-11-11)

**What Whisper does on parliament speech.** On VoxPopuli Whisper drops whole utterances
(Italian: 18 utterances under 60 % of their reference words, against 2 for Qwen3-ASR).
It does not stop early: in 44 of 47 Italian chunks the last word Whisper writes ends at
the chunk's end. It skips sentences inside the 30-second window, and the cross-attention
timing (DTW) stretches what is left over the chunk. Those chunks hold few words for their
speech: 23 words for 19.9 s of speech, 3 for 9.1 s ("Grazie a tutti." for a 22-word
sentence), against a median of about 2.4 words per second in the same sessions.

**The rule** (`stt.sparse_redecode_ratio` 0.75, `stt.sparse_part_sec` 12). After a
Whisper route has decoded its chunks, with the model still loaded, the words per second
of speech (letters and digits where words are not spaced) of each chunk with 3 s of
speech or more are held against the median of the route's chunks in the same language
(those with 5 s or more, at least five). A chunk under 0.75 of the median is decoded again
in parts of at most 12 s and half the chunk, cut between its pieces of speech, in the
language it was decoded in. The parts replace the one decoding only when they hold at
least 1.15 times its words plus one per part, and three more (`STT_SPARSE_REDECODED`).

Rate alone does not tell a skipped sentence from slow speech: in a first test on two
sessions each, it flagged 6 of 46 VoxPopuli chunks and 5 of 42 FLEURS chunks, the FLEURS
ones at 0.54 to 0.70 of the median. The parts decide: on VoxPopuli they gave back the
skipped sentences (23 -> 31, 34 -> 57, 29 -> 39, 37 -> 51 words), on FLEURS the same text
with other punctuation (+2 words in all), which the gain test rejects.

| Set (150 utterances) | Before | With the rule | Paired difference | Utterances dropped |
|---|---|---|---|---|
| VoxPopuli Italian, Whisper alone | 24.04 | 21.51 | -2.53 (-4.96 to -0.81) | 17 -> 8 |
| VoxPopuli German, Whisper alone | 13.23 | 12.32 | -0.90 (-2.41 to 0.00) | 9 -> 7 |
| VoxPopuli French, Whisper alone | 17.66 | 16.01 | -1.66 (-4.34 to 0.00) | 11 -> 9 |
| VoxPopuli Spanish, default (Whisper tier) | 8.31 | 8.26 | -0.04 (-0.14 to 0.00) | 0 -> 0 |
| FLEURS Italian, Whisper alone | 5.84 | 5.84 | 0.00 | 0 -> 0 |
| FLEURS Spanish, default | 6.18 | 4.63 | -1.55 (-4.03 to 0.00); read once 0.00 | 2 -> 0 |
| Spanish + VoxPopuli mix, default: English / Spanish side | 7.76 / 5.87 | 7.53 / 5.87 | -0.24 (-0.83 to 0.00) / 0.00 | |
| AMI, default | 13.28 | 13.28 | 0.00 | |
| VoxPopuli English (100), default | 8.82 | 8.82 | 0.00 | 1 -> 1 |
| Meetings ES2004a / IS1009a, default (WER) | 18.88 / 21.81 | 18.88 / 21.81 | 0.00 / 0.00 | |

Deletions on Italian 630 -> 492, insertions 239 -> 255; speed the same (RTFx 2.2). On
Spanish VoxPopuli no chunk was replaced: Whisper dropped no utterance there with the
default either. The Spanish FLEURS gain is the repeated-reading artefact (see above): two
sentences read twice in one chunk had come out once, leaving the second reading empty;
decoded in parts, both readings come back (the read-once score is unchanged). On AMI
English (AMI, VoxPopuli and the two whole meetings, cpWER and DER the same too), where
Whisper only takes the pieces no other route takes, nothing was replaced.

**German and Italian on Whisper again.** With the rule, a Whisper tier for Spanish,
German and Italian (`tiers_new.yaml`) against the default of the morning (German on
Granite, Italian on Qwen3-ASR), same utterances:

| Set | Default | Whisper tier with the rule | Paired difference |
|---|---|---|---|
| VoxPopuli Italian | 20.20 | 20.91 | +0.71 (-0.29 to +1.82) |
| FLEURS Italian | 7.85 | 6.61 | -1.24 (-3.35 to +0.75); read once -1.07 (-1.98 to -0.19) |
| Italian + AMI mix, Italian side | 7.81 | 5.83 | -1.98 (-3.73 to -0.42) |
| Italian + AMI mix, English side | 20.58 | 20.16 | -0.41 (-1.50 to 0.00) |
| VoxPopuli German | 12.44 | 13.83 | +1.38 (+0.12 to +2.68) |
| FLEURS German | 9.20 | 7.19 | -2.01 (-3.30 to -0.80); read once -2.21 (-3.88 to -0.70) |
| German + VoxPopuli mix, German side | 7.63 | 5.47 | -2.16 (-5.61 to +0.47) |
| German + VoxPopuli mix, English side | 9.41 | 7.53 | -1.88 (-5.40 to +0.24) |

Without the rule the Whisper tier was clearly worse on VoxPopuli Italian (+4.68); with it
the two are level, and Whisper is clearly ahead on the sentences of FLEURS read once and
on the Italian side of the mix. So **Italian moves to the Whisper tier** (`stt.tiers`:
Whisper for Spanish and Italian first), by the same rule as before: a clear difference on
some set, none clearly the other way. Mixed Italian and English still goes to Qwen3-ASR
(Granite has no Italian). It costs speed: RTFx 2.9 -> 2.1 on VoxPopuli, 3.3 -> 2.4 on
FLEURS, 2.9 -> 2.2 on the mix. German stays on Granite: VoxPopuli is still clearly
against Whisper, and its losses are of another kind, short utterances (1.1 to 2.9 s)
with only their first word written ("bei", "Das", "Diese"), which the rate of a
25-second chunk does not show.

The new default, run again on the three Italian sets: VoxPopuli 20.91 and the mix (Italian
5.83, English 20.16) identical to the Whisper tier above, FLEURS 6.59 (6.61 above, -0.03);
against the default of the morning FLEURS -1.27 (-3.35 to +0.72), read once 6.92 -> 5.86,
-1.07 (-1.98 to -0.19). RTFx 2.1, 2.1 and 2.4.

**The Whisper route loses to Whisper alone.** On German the pipeline's Whisper tier is
clearly worse than Whisper alone on both sets (VoxPopuli 13.83 against 12.32, +1.50, +0.25
to +2.85; FLEURS 7.19 against 5.44, +1.74, +0.82 to +2.73). The utterances it loses are
cut into pieces the classifier places elsewhere, decoded in another language: "Denken Sie
daran" as "Денкен зи даран", "zwischen der Han-" as "Цвешен де хан", "vom bangladeschischen"
as "从 Bangladesh 到 深 圳", "die im Oktober begannen" as "Det är med oktobergården", and
on VoxPopuli Dutch, Czech and Hebrew, or Qwen3-ASR translating a German piece into English.
That is the short-piece language problem of the mixes, inside one language.

Two ways to keep those pieces in their language were measured on German and left off:
the file-level prior (`stt.file_language_prior` 0.5: VoxPopuli -0.51, FLEURS +0.24, both
not clear) and a new option, `stt.span_language_when_unsure`. Taken apart on the CPU,
the lost German is cut into chunks of 1 to 2.5 s the classifier places as Afrikaans,
Bengali, Latin or Croatian, all inside a German language-ID span; Whisper's check on them
is unsure too (top language 0.17 to 0.40), and then the forced-language veto, the
rescoring (Afrikaans kept at -0.68 against German -0.70) or Qwen3-ASR writes them in
another language. The option gives such a chunk its span language when Whisper is unsure
and still gives that language 5 %. German FLEURS -0.24 (-0.52 to -0.03), VoxPopuli -0.36
(not clear), but on the Spanish + VoxPopuli mix an English utterance inside the Spanish
span became Spanish ("so we are not saying ..." -> "En efecto, es muy difícil"; English
side +1.29, Spanish +0.48, neither clear) and English VoxPopuli leans worse (+1.57, not
clear). It was left off, and replaced by the rule of the next section, which asks more
of Whisper's detection. The Russian and Chinese pieces of German FLEURS are not reached
by it: Qwen3-ASR takes them with no check, or Whisper is sure of Russian.

## Short pieces in their span's language; sentences skipped beside others; German to Whisper (2026-11-11)

**Where the German went.** The pieces the previous section lost were traced chunk by chunk
(the classifier's posterior, Whisper's own detection on the chunk, the reference). On
VoxPopuli German 69 of 210 chunks had most of their posterior outside the languages of
the file's language-ID spans, on FLEURS German 136. Many are pieces the classifier is sure
of in a language nobody spoke (Luxembourgish 1.0, Yiddish 1.0, Czech 0.96, Hindi 0.88)
while Whisper is sure of German; on others Whisper is unsure too (Portuguese 0.23, German
0.14). Keeping every chunk to the file's languages is not safe: in one session of the
Spanish + VoxPopuli mix the only span language is Spanish (the English never formed a span
of its own), and its English pieces would become Spanish. Whisper's detection tells them
apart: it gives the span language 0.3 to 1.0 of its top probability on the German pieces,
0.21 or less on English inside a Spanish or Korean span.

**The rule** (`stt.span_language_share` 0.8, on by default). A chunk with 4 s of speech or
less (`language_id.min_dwell_sec`: too short for a span of its own) whose posterior gives
the languages of the file's spans less than 0.5 doubts its span, and Whisper's check runs
on it whatever its route. It takes its span's language when Whisper's detection gives that
language at least 0.8 of its top probability and more than it gives the classifier's top
language; a chunk that takes it is not vetoed or rescored by the same detection. Where the
span language goes to Whisper, the chunk joins the chunks beside it; where it goes to a
speech LLM, Whisper decodes the chunk alone, forced to the span language. On the traces
116 chunks took their span language, all of them rightly by the reference; on 15 of them
the plain product of the two opinions picks another language. (The rule was extended twice
afterwards, to the file's other languages and to longer chunks on the catch-all: see the
three-language file below. The tables up to there are without the extensions.)

Each limit comes from a harm measured on the way:

- Merging a taken piece into the Granite chunk beside it (the first form of the rule) made
  VoxPopuli German on the default clearly worse, 12.44 -> 12.83 (+0.39, +0.11 to +0.71):
  Granite left out or changed the openings of the chunks it grew ("Die Begründung hierzu"
  -> "Begründung hier", "Es ist im Interesse" -> "im Interesse"). With Whisper decoding
  those pieces alone, 12.62 (+0.18, -0.26 to +0.64).
- On the German + VoxPopuli mix an English utterance came out translated into German ("the
  money spent should always achieve the intended result." -> "Der Geldverbrauch sollte
  immer das geplante Ergebnis erreichen."). Doubt is counted against the languages of all
  the file's spans, so a piece the classifier puts in another language of the file keeps
  it; that did not reach this one. The session had a single German span over all of it,
  and the chunk (18.7 s) held a German utterance and the English one, Whisper hearing
  German at 0.97. A chunk longer than the dwell can hold two languages and Whisper hears
  the one that dominates, so the rule now stops there (the taken chunks: median 1.9 s of
  speech, 90 % under 4.6 s). The utterance is back in English.

**Sentences skipped beside well-decoded speech.** `bench/run_asr.py --dump` writes each
session's segments with Whisper's word times. In one VoxPopuli German session three short
utterances follow a long one ("Wie soll über sie entschieden werden?", "Diese ändern sich
...", "Aber wir dürfen nicht wieder bei Null anfangen."). Whisper wrote only the third, and
the aligner stretched it over all three ("Null" from 40.1 to 45.6 s). The chunk (29.4 to
46.4 s) held 27 words for 11.0 s of speech, 2.46 per second, above the session's median of
2.32, so the rate check of the previous section cannot see it. Word by word the skip
shows: a stretch of speech of a second or more with next to none of the chunk's words in
it. The new check (`stt.sparse_hole_ratio` 0.25) decodes again in parts a chunk with such
a stretch (fewer words by Whisper's word times than 0.25 of the median per second), cut
before and after that stretch, and keeps the parts when they hold at least three words
more. Replayed on VoxPopuli German (76 Whisper chunks) it flagged 4: one the rate check
flags too (10 -> 24 words), the skipped sentences above (27 -> 34), and two false flags the
gain test rejects (47 -> 48, 52 -> 54).

**German, with the rule and the hole check.** The Whisper tier is `tiers_new.yaml` again
(the default with German on Whisper); "before" is the code of the previous section:

| Set | Default: before -> now | Whisper tier: before -> now | Whisper tier - default, now | Whisper alone |
|---|---|---|---|---|
| VoxPopuli German | 12.44 -> 12.68 | 13.83 -> 12.86 | +0.18 (-0.86 to +1.24) | 12.32 |
| FLEURS German | 9.20 -> 9.71 | 7.19 -> 6.92 | -2.80 (-4.91 to -1.04); read once -2.21 (-3.95 to -0.65) | 5.44 |
| German + VoxPopuli mix, German side | 7.63 -> 10.02 | 5.47 -> 5.47 | -4.56 (-10.41 to +0.34) | |
| German + VoxPopuli mix, English side | 9.41 -> 7.29 | 7.53 -> 7.65 | +0.35 (-0.53 to +1.09) | |

The Whisper tier gains where its losses were: VoxPopuli -0.96 (-1.85 to -0.18), the
utterances it drops 7 -> 4, the three skipped sentences above back ("über sie entschieden
werden.", "Sie ändern sich leider auch immer wieder. Aber wir", "dürfen nicht wieder bei
Null anfangen."); FLEURS -0.27 (-0.80 to +0.09). One hole was a false one kept: a part
cut at a pause inside "Informationsaustausch" gave "Informationspolitik Austausch". On the
default, with German still on Granite, the two changes move little: VoxPopuli +0.24
(-0.19 to +0.71), FLEURS +0.51 (-0.85 to +2.47; one sentence read twice in one chunk came
out once, the read-once score is level, 9.78 against 9.82). On the mix Granite wrote one
German utterance in English on the moved chunk boundaries ("Die offiziellen Sprachen von
Barcelona ..." -> "The official languages of Barcelona ...") and "330.000" as "3.000",
while the English side gained (-2.12, -5.83 to 0.00).

So **German moves to the Whisper tier** (`stt.tiers`: Whisper for Spanish, German and
Italian first), by the same rule as before: FLEURS is clearly for it, all of it and the
sentences read once, and no set is clearly against (VoxPopuli +0.18, the mix's English
side +0.35). The Whisper tier runs above are the new default. Mixed German and English
(under 80 % German) stays with Granite. It costs speed: RTFx 2.4 -> 2.2 on VoxPopuli, 2.8
-> 2.5 on FLEURS, 2.2 -> 1.6 on the mix. Whisper alone is still ahead on FLEURS (+1.47,
+0.67 to +2.32; read once +0.99, +0.17 to +1.93): the Russian, Chinese and Swedish pieces
remain ("Денкен зи даран", "从 Bangladesh 到 深 圳"), 1 to 2 s on which Whisper is sure of
the wrong language or which Qwen3-ASR takes, and the rule needs Whisper to hear the span
language near its top.

**The other languages with both changes.** Against the default runs of the previous
section (same utterances):

| Set | Before | With both changes | Paired difference |
|---|---|---|---|
| VoxPopuli Italian | 20.91 | 20.54 | -0.36 (-1.28 to +0.31); utterances dropped 5 -> 3 |
| FLEURS Italian | 6.59 | 6.01 | -0.58 (-2.12 to +0.08); read once 0.00 (-0.22 to +0.16) |
| VoxPopuli Spanish | 8.26 | 8.09 | -0.17 (-0.62 to +0.27) |
| FLEURS Spanish | 4.63 | 4.47 | -0.16 (-0.47 to +0.05); read once -0.27 (-0.69 to 0.00) |
| Italian + AMI mix, Italian / English side | 5.83 / 20.16 | 5.83 / 20.16 | 0.00 / 0.00 |
| Spanish + VoxPopuli mix, Spanish / English side | 5.87 / 7.53 | 5.87 / 7.53 | 0.00 / 0.00 |
| Spanish + Italian mix (FLEURS), Spanish / Italian side | 7.31 / 5.52 | 7.40 / 5.52 | +0.10 (0.00 to +0.33) / 0.00 |
| Korean + VoxPopuli mix, Korean / English side | 2.59 / 7.41 | 2.59 / 7.65 | 0.00 / +0.24 (0.00 to +0.83) |
| Japanese + VoxPopuli mix, Japanese / English side | 6.73 / 7.65 | 6.73 / 7.76 | 0.00 / +0.12 (0.00 to +0.42) |
| Portuguese + AMI mix, Portuguese / English side | 7.33 / 24.69 | 7.45 / 24.69 | +0.12 (-0.34 to +0.74) / 0.00 |
| VoxPopuli English (100) | 8.82 | 8.77 | -0.04 (-0.40 to +0.36) |
| AMI (300) | 13.28 | 13.81 | +0.53 (-0.74 to +1.90) |

(The Spanish + Italian "before" is the same code with the rule off; the English sets and
the mixes after the Italian ones ran with German on Whisper too.) No set is clearly
worse. On AMI 17 utterances lost words and 18 gained, at the boundaries between Granite
and Whisper chunks ("XML files" against "x m l files"). With German on the Whisper tier,
no German text came out on the English sets (none before either).

**Three languages in one file.** Korean, Japanese and English (VoxPopuli) in turn, 80
utterances in two sessions of about 9 minutes (40 Korean, then Japanese and English
alternating, 20 each), nothing set per file: Korean CER 2.90 (1.50 to 4.60), all on
Qwen3-ASR; Japanese CER 7.24 (4.05 to 11.91), on Granite; English WER 8.94 (4.28 to
17.49); RTFx 2.9. Against Whisper large-v3 alone on the same file, with the final default (the extensions
below): Korean 8.63 against 2.90 (-5.74, -12.64 to -0.48), Japanese 6.93 against 7.24
(+0.30, -2.58 to +2.69: level), English 41.72 against 6.13 (-35.60, -54.23 to -17.98);
Whisper translates most of the English into Korean ("터키는 경제적 역할을 할 수 있고" for
"Turkey has enormous potential for economic growth") and adds subtitle credits; RTFx 1.0. The number of languages is not bounded: each piece goes
to the route for its own language, and every route's model is loaded in turn.

Most of the English errors were one utterance: Whisper wrote a Romanian video outro
("Nu uitați să dați like, să lăsați un comentariu ...") into "However, the Commission has
shelled on corruption ...". (No other output of the bench holds such a phrase.) The
utterance lies inside a Korean span; the classifier heard its first two pieces (3.2 and
1.7 s) as Albanian and Uzbek, Whisper as English (0.24 and 0.26) with next to no Korean,
so the span language was not taken, and the product of the two opinions came out
Romanian. **The rule now also takes the file's other languages**: failing its span
language, a doubted chunk takes the language of the file's spans that Whisper hears most,
on the same terms. On the earlier traces this takes 62 more chunks, all of them rightly
(English pieces inside German, Spanish, Italian and Portuguese spans), 29 of which the
product placed in Malay, Tagalog, Hindi or Dutch; on FLEURS German and Italian and
VoxPopuli German it takes none. On the three-language file: English 8.94 -> 6.13 (-2.81,
-9.88 to +0.93), the outro gone (22 -> 3 errors on the utterance), Korean and Japanese the
same. On the other mixes, against the same code without it:

| Mix | Side | Without | With | Paired difference |
|---|---|---|---|---|
| Korean, Japanese, English | English | 8.94 | 6.13 | -2.81 (-9.88 to +0.93) |
| Japanese + VoxPopuli | English / Japanese | 7.76 / 6.73 | 6.94 / 6.58 | -0.82 (-2.31 to +0.23) / -0.14 (-0.45 to 0.00) |
| Korean + Japanese (FLEURS) | Japanese | 6.73 | 6.49 | -0.24 (-0.62 to 0.00) |
| Spanish + VoxPopuli | English | 7.53 | 7.29 | -0.24 (-1.50 to +0.70) |
| German + VoxPopuli | English | 7.65 | 7.18 | -0.47 (-1.62 to +0.24) |
| Korean + VoxPopuli | English | 7.65 | 7.88 | +0.24 (0.00 to +0.73) |
| Italian + AMI, Portuguese + AMI, Spanish + Italian | all sides | | | 0.00 |
| VoxPopuli English (100) | | 8.77 | 8.38 | -0.39 (-0.83 to -0.08) |
| AMI (300) | | 13.81 | 14.00 | +0.19 (-0.43 to +0.80) |
| VoxPopuli German | | 12.86 | 12.80 | -0.06 (-0.16 to 0.00) |
| FLEURS German | | 6.92 | 6.76 | -0.15 (-0.42 to 0.00) |

VoxPopuli English gains clearly (English pieces in English spans the classifier misplaces,
now decoded in English); on AMI, 6 utterances worse and 3 better: English pieces now taken
as English and decoded by Whisper alone, where Granite had them before, with Whisper's
style on verbatim speech ("gonna" -> "going to", "uh" and "yeah" left out). No set is
clearly worse, so **both steps are in the default** (the German and English rows above are
the default runs now).

The German + VoxPopuli row needed a second step. With the short pieces taken alone, one
English utterance there lost a stretch to German ("reduce den demokratischen Defizit
zwischen den Menschen ..."): the 2.3 and 2.5 s pieces around it now took English and were
decoded apart, which left a 5.2 s piece between them alone on the catch-all, longer than
the dwell and so not taken; forced to its span's German (the classifier: Japanese 0.36,
Bulgarian, Serbian; Whisper: English 0.27, French 0.20, German 0.12), it passed the veto's
0.1 and came out translated, with no rescoring warning. So a catch-all chunk longer than
the dwell whose span language fails the test while another language of the file passes
it is now forced to that language (not taken outright: the veto and the rescoring still
weigh it, as it can hold two languages). On the traces, of 34 such chunks over 4 s, 16
keep their span language and 18 take another, all of the 18 rightly by the utterance they
mostly lie in. The table is with both steps; elsewhere the second changed a word or two
in two English utterances ("reinforce the authority" -> "reinforced authority", "the new
directive It will"; Spanish + VoxPopuli +0.35, Korean + VoxPopuli +0.24 against the first
step alone).

One Japanese utterance is still cut: its last 2 s ("囲まれた地域です", four pieces of 0.5 s)
went into the Korean chunk after it, and Qwen3-ASR wrote them in Korean ("가려진
지역입니다"). Pieces too short for a language-ID window borrow a posterior: with no
diarization (as in the bench), first their span's language, here a Korean span over the
whole session (the Japanese utterances, with under 4 s of evidence each, form none). With
diarization the same speaker's nearest classified piece comes first. Taking the nearest
classified piece instead of the span was traced on 14 sets (411 pieces, truth from the
references): the span is right on 241, the nearest piece on 219 (on 250 when its posterior
is 0.8 or more). It gains on the mixes with Korean and loses on single-language sets
(FLEURS German 38 -> 36 of 39, 14 of 39 without the 0.8), so the order is unchanged.

## Pieces both detectors misplace: decoded in the span's language as well (2026-11-12)

**What was left on FLEURS German.** Whisper alone was still ahead by 1.32 (6.76 against
5.44). Utterance by utterance against it: 28 worse, 9 better, 44 errors more, about 23 of
them on short pieces decoded in another language ("Денкен зи даран" for "Denken Sie
daran", "Цвешен де хан", "Ден национал пак", Swedish "Det är med oktobergården", Chinese
"从 Bangladesh 到 深 圳"); the rest are words at chunk boundaries. Traced, each such piece
doubts its span (4 s of speech or less, its posterior outside the file's languages) but
takes no language (Whisper gives German far less than its top), and the two detectors
disagree on its top language: Tatar against Russian (0.84), Ukrainian against Russian,
Tajik against English, Nynorsk against Swedish (0.91), Albanian against Bulgarian,
Romanian against Turkish or French. On the catch-all, forced to the span's German, the
veto (`stt.min_forced_language_prob`: German under 0.1 in Whisper's detection) decoded it
in Whisper's language; the two the classifier put in Romanian went to Qwen3-ASR, which
wrote Chinese.

**Both ways.** Decoded forced to German and in Whisper's language, German has the higher
mean log-probability on all 7 vetoed German pieces (-0.09 against -0.34 on "Denken Sie
daran."; -0.22 against -0.44 for the Swedish; -0.20 against -0.30 for the Bulgarian). On
the German + VoxPopuli mix the 11 English pieces the veto sent to English score higher in
English, or forced German writes the same English words, but for one of 0.7 s ("Dann
mal." -0.38 against "Then my." -0.49).

**The rule** (`stt.span_doubt_rescore`, on by default). A chunk that doubts its span, takes
no language, and on which the classifier's top language differs from Whisper's goes to
Whisper alone (the catch-all) whatever its route, forced to its span language, with the
product of the two opinions as its posterior. When the veto sets the span language aside,
that language becomes the rescoring alternative: the chunk is decoded in both, and the
decoding with the higher mean log-probability is kept. A short switch both detectors hear
(their tops agree) stays as it was. The vetoed language is not kept when its decoding holds
the same words as the other, case and punctuation aside (Whisper forced to German writing
the English it hears), so the label stays the detected language; the text does not change.

Against the default of the previous section (the Italian and Spanish single sets against a
default run made alongside):

| Set | Side | Before | With the rule | Paired difference |
|---|---|---|---|---|
| FLEURS German | | 6.76 | 6.64 | -0.12 (-0.50 to +0.24); read once 7.57 -> 7.18, -0.39 (-0.82 to -0.04) |
| VoxPopuli German | | 12.80 | 12.65 | -0.15 (-0.50 to 0.00); utterances dropped 4 -> 5 |
| German + VoxPopuli | German / English | 5.47 / 7.18 | 5.13 / 7.18 | -0.34 (-1.09 to 0.00) / 0.00 (-0.74 to +0.91) |
| Spanish + VoxPopuli | English | 7.29 | 7.53 | +0.24 (-0.53 to +1.21); Spanish 0.00 |
| Korean + VoxPopuli | English | 7.88 | 7.06 | -0.82 (-4.44 to +1.60); Korean 0.00 |
| Japanese + VoxPopuli | English | 6.94 | 7.06 | +0.12 (-0.34 to +0.70); Japanese 0.00 |
| Italian + AMI | Italian | 5.83 | 5.73 | -0.10 (-0.33 to 0.00); English 0.00 |
| Spanish + Italian (FLEURS) | Italian | 5.52 | 5.42 | -0.10; Spanish 0.00 |
| Korean + Japanese, Portuguese + AMI, the three-language file | all sides | | | 0.00 |
| FLEURS Italian | | 6.03 | 6.01 | -0.03 (-0.25 to +0.22); read once -0.04 (-0.37 to +0.31) |
| VoxPopuli Italian | | 20.54 | 20.48 | -0.06 (-0.17 to 0.00) |
| FLEURS Spanish, VoxPopuli Spanish | | 4.47, 8.26 | 4.47, 8.26 | 0.00 |
| VoxPopuli English (100) | | 8.38 | 8.29 | -0.09 (-0.27 to 0.00) |
| AMI (300) | | | | 0.00 (the same output) |

On FLEURS German the pieces came back: "Denken Sie daran.", "Der Nationalpark.", "Zwischen
der Hand.", "von Bangladesh und Schengen." (was Chinese), "dem Oktobergang." (was Swedish,
kept at -0.22 against -0.43). One utterance lost words: a sentence FLEURS has read twice,
by two speakers one after the other, fell into one 29 s chunk holding both readings, every
model's decoding repeated itself (compression ratio 2.5 to 2.6), and Granite's was kept
("muß", "wieder zu erkennendes"); a sentence read twice is outside the read-once score.
Against Whisper alone FLEURS German is now +1.20 (+0.48 to +1.96), read once +0.61 (-0.13
to +1.39, level). On the Spanish + VoxPopuli mix one session has no English span, so its
English pieces doubt the Spanish one: the veto and the rescoring keep them English, now
decoded by Whisper alone where Granite had them, 3 utterances better and 3 worse. Speed is
unchanged (RTFx 2.5 on FLEURS German, 2.1 on VoxPopuli German).

Labels on the German + VoxPopuli mix (segments labelled other than the utterance they lie
in, of 135): 29 with the first step of the extension above (the last run with a dump), 24
with the rule, 21 with the same-words check. Most of those left are English that Whisper,
forced to the German span, writes in English, labelled German; the text is right.

So **the rule is in the default**: FLEURS German read once is clearly better, no set is
clearly worse. The rows above are the default runs now.

### Labels by their words

The 21 left are a label question only: Whisper, forced to a German span, writes the
English it hears in English ("It is a very important achievement.", "We have to
deliver."), and the segment is labelled with the language it was decoded in. Two more are
Welsh and Latin labels on English text, from the classifier's own guesses.

**The rule** (`stt.text_language_check`, on by default). Among English, Spanish, French,
German, Portuguese and Italian, each language's own function words are the entries of
`data/lexicons/stopwords.json` that no other of the six lists ("the", "we", "very" for
English; "und", "nicht" for German; "não", "também" for Portuguese). A segment of at
least 4 words whose hits for another language are at least 2, at least a fifth of its
words, and more than twice its own label's, takes that language's label
(STT_LANGUAGE_RELABELLED); its text stays as it is, and the seconds counted for the model
in `stt_model_used` move with it. Labels outside the six (Welsh, Latin, Dutch) count no
hits of their own.

**Replayed first** on the segment dumps of the German + VoxPopuli and Spanish + VoxPopuli
mixes and FLEURS / VoxPopuli German (150 each): of 783 segments, 44 labelled other than
the utterance they lie in, 29 of them fixed, none broken. On about 1,700 single-language
utterances (FLEURS and VoxPopuli Spanish, Italian, German, French, Portuguese, VoxPopuli
English 100, AMI 300), each hypothesis read under its true language: none moved (a German
sentence with "Meeting" in it stays German; "Hezbollah en Hamas." has too few words).

**End to end** (the default with the rule, segments labelled other than their utterance):

| Set | Before | With the rule | WER, both sides |
|---|---|---|---|
| German + VoxPopuli (135 segments) | 21 | 3 | the same (German 5.13, English 7.18) |
| Spanish + VoxPopuli (127 segments) | 10 | 1 | the same (Spanish 5.87, English 7.53) |

Those left are "Dann mal." (2 words, Whisper's German for "Then my"), "Hezbollah en
Hamas." (labelled Dutch, 3 words; in both mixes) and "Er" (one word): English in the
reference, too short to read by their words. The rule changes no text, so no WER moves; it is in the
default.

## Sentences read twice: speech-LLM chunks decoded again; Japanese to Whisper; short pieces joined (2026-11-12)

**What was left on Japanese.** FLEURS reads most sentences two or three times, by
different speakers, and the harness puts the readings one after the other in a session.
On 650 Japanese utterances (the first 150 were the set so far) the default stood at 15.29
CER with 42 utterances empty. By reading order: first readings 12.14, second 17.29, third
and later 21.94. A chunk holding two readings of one sentence: Granite and Qwen3-ASR write
the sentence once, and the second reading comes out empty with no warning; or they write
both, the compression ratio calls it a loop, and Whisper, the last route, writes it once
too. Korean on Qwen3-ASR shows the same on its 16 second readings (8.46 against Whisper's
2.64). Granite also drops a chunk's start or its second sentence now and then, and writes
some numbers in kanji (十一時三十五分 for 11時35分).

**The rule** (`stt.sparse_redecode_llm`, on by default). The rate check Whisper's chunks
have had since 2026-11-11 now holds the speech LLMs' chunks too: a chunk with fewer units
per second of speech than 0.75 of the median of its route's chunks in its language is
decoded again in parts by the same model, and the parts replace it when they hold clearly
more. There is no hole check for them (their text has no word times before alignment). A
route with fewer than five chunks of its own in a language (the catch-all, given the chunks
the others set aside) is held against the chunks the routes before it decoded in that
language.

| FLEURS Japanese, 650 | CER | Paired against the default | Read once (107) | Readings 1 / 2 / 3+ | Empty |
|---|---|---|---|---|---|
| Default (Granite) | 15.29 | | 12.59 | 12.14 / 17.29 / 21.94 | 42 |
| With the rule | 9.07 | -6.23 (-7.86 to -4.63) | 9.96, -2.62 (-5.24 to -0.73) | 9.06 / 8.83 / 9.61 | 6 |
| Japanese to Qwen3-ASR, without the rule | 10.91 | -4.38 (-5.98 to -2.82) | 9.56 | 8.75 / 10.87 / 18.54 | 20 |
| Japanese to Whisper (the Whisper tier) | 7.15 | | 7.45 | 7.03 / 7.18 / 7.49 | 2 |

With the rule, 51 chunks were decoded again: Granite's 47, every one for the better (the
errors of their utterances 2,336 -> 567), and 4 of the catch-all Whisper's on the file's
rates, 3 better (176 -> 36 errors together) and one worse (below). The 6 utterances still
empty are in chunks holding three readings with one left out: at 0.8 to 0.9 of the median,
above the bound.

**Short chunks.** Every chunk of 6 s or less decoded again on the bench came out worse:
cut in parts of 1 to 3 s, Whisper writes its filler phrases. "Die Feuerwehr konnte das
Feuer schließlich um 23:35 Uhr löschen." became "Die Feuerwehr konnte das Feuerwerk nicht
mehr verhindern. Vorher schließlich um 23 Uhr. 20.35 Uhr löschen." (German + VoxPopuli),
a FLEURS German chunk gained "Vielen Dank.", two Japanese ones "ご視聴ありがとうございまし
た" (the one worse above). The chunks decoded again for the better all spanned 15 s or
more. So a chunk spanning less than 10 s is no longer cut, on every route.

**Japanese to Whisper.** Against Granite with the rule, the Whisper tier is clearly ahead
on FLEURS: -1.91 (-2.75 to -1.11), read once -2.51 (-3.84 to -1.33). On the mixes, with
Japanese on Whisper against the default of the previous section: Japanese + VoxPopuli
Japanese 6.58 -> 6.01 (-0.57, -2.16 to +0.92), English 7.06 -> 7.29 (+0.24, -0.57 to
+0.99); Korean + Japanese, Japanese 6.49 -> 6.39 (-0.10), Korean the same; the
three-language file, Japanese 7.24 -> 6.83 (-0.40), Korean and English the same. So
**Japanese moved to the Whisper tier**; Japanese mixed with English still reaches Granite
(80 % of the posterior). The Qwen3-ASR run with the rule was stopped: its first readings
alone were behind Whisper (8.75 against 7.03).

**Korean stays on Qwen3-ASR.** With the rule, Korean on FLEURS (150) 3.72; on the Whisper
tier 3.66: -0.06 (-0.76 to +0.59), read once -0.02, level. Second readings 8.46 -> 3.74 (one
chunk decoded again, 12 -> 30 words).

**Whisper's subtitle credits.** Whisper writes phrases it learned from the closing captions
of videos over a pause, a noise or speech it does not make out, in the middle of a
sentence too: "ご視聴ありがとうございました" in 8 of the 650 Japanese utterances on the Whisper
tier ("同じように男性はご視聴ありがとうございました本を履く"), "Grazie per la visione!"
inside an Italian sentence, "MBC 뉴스 김성현입니다." and "이 시각 세계였습니다." (a news
sign-off) for 1 s pieces before Korean utterances. They are now removed from every Whisper
decoding with their words (`stt.whisper_drop_fillers`, STT_FILLER_REMOVED): thanks for
watching in seven languages, Korean broadcast sign-offs, a Chinese channel promotion and
the Amara.org captioning credits. "Thank you.", "Vielen Dank." and "ありがとうございました。"
are speech and stay.

**Short pieces cut out of a speech LLM's sentences.** On FLEURS French, against the
11-11 code, the sentences read once were clearly worse (7.98 -> 8.48, +0.50, +0.18 to
+0.87): 11 utterances worse, 2 better, none with a warning. Each lost words where a piece
of 1 to 3 s had been cut out of a Granite sentence and decoded by Whisper alone: "Il peut y
avoir plus de maria sur le côté proche" came out "Maria sur le côté proche", "le front de
mer de Kowloon, situé en face" as "le front de mer de située en face", "celles du meilleur
film, du meilleur réalisateur" as "celle du meilleur film. du meilleur réalisateur". Those
are pieces the classifier misplaces that take the span's French
(`stt.span_language_share`, 2026-11-11), and that were then decoded by Whisper alone
because French goes to Granite: Granite had left out the start of German chunks such a
piece merged into, when German went to Granite. Turned off, rule y
(`stt.span_doubt_rescore`) changed nothing on French: it never fired.

**The change** (`stt.span_piece_alone`, now off by default). Such a piece joins the speech
around it on its language's route, whatever that route is; on, it goes to Whisper alone
as before.

The same code both sides, the option on and off:

| Set | Side | Whisper alone | Joined | Paired difference |
|---|---|---|---|---|
| FLEURS French | | 9.36 | 8.63 | -0.72 (-1.25 to -0.28); read once 8.66 -> 7.98, -0.68 (-1.26 to -0.22) |
| FLEURS Korean | | 3.57 | 3.41 | -0.16 (-0.42 to 0.00); read once 3.77 -> 3.56, -0.21 (-0.54 to 0.00) |
| VoxPopuli French | | 15.88 | 16.08 | +0.20 (-0.24 to +0.66); 10 utterances better, 15 worse |
| FLEURS Chinese | | 7.14 | 7.12 | -0.02 (-0.16 to +0.08) |
| Japanese + VoxPopuli | Japanese / English | 6.01 / 7.29 | 6.01 / 7.18 | 0.00 / -0.12 (-0.70 to +0.34) |
| Korean + Japanese | both | 3.00 / 6.39 | 3.00 / 6.39 | 0.00 |
| The three-language file | Korean / Japanese / English | 2.90 / 6.83 / 6.13 | 2.90 / 6.83 / 6.62 | 0.00 / 0.00 / +0.50 (0.00 to +1.33) |
| Korean + VoxPopuli (against the default before) | Korean / English | 2.59 / 7.06 | 2.59 / 7.06 | 0.00 / 0.00 (-0.70 to +0.81) |

On FLEURS French no Whisper segment is left (21 before), 11 utterances better, none
worse; with them the sentences read once are back to the 11-11 code exactly (7.98). On
VoxPopuli French Granite still leaves out the start of a chunk a piece joined now and
then ("Je crois que la question est tout à fait fondée." -> "La question est,";
"Monsieur le Président, Monsieur le Président de la République" lost its first two
words), and the gains elsewhere balance it. The three-language file: two English
utterances, 3 errors ("the new directive will provide" -> "the new directive It would
provide"). So **the pieces join the speech around them** by default
(`stt.span_piece_alone` false). The 10 s floor for holes cost FLEURS French one chunk with
the pieces decoded alone (+0.12, 0.00 to +0.32: 7.3 s on the catch-all, its first words
then landed in the utterance before); with them joined that chunk is gone.

### All of it against the default before

The default with all of the above (the rate check on the speech LLMs, the 10 s floor,
the subtitle credits removed, Japanese on Whisper, pieces joined) against the default of
the previous section (FLEURS French, Korean and Chinese against the 11-11 code, the
English sets against their last default runs):

| Set | Side | Before | Now | Paired difference |
|---|---|---|---|---|
| FLEURS Japanese (650) | | 15.29 | 6.76 | -8.54 (-10.40 to -6.81); read once 12.59 -> 7.48, -5.10 (-7.99 to -2.72) |
| FLEURS Japanese (150) | | 11.93 | 6.68 | -5.25 (-8.73 to -1.93); read once 11.23 -> 6.68, -4.55 (-7.62 to -2.12) |
| FLEURS French | | 9.61 | 8.63 | -0.97 (-3.10 to +0.10); read once 7.98, the same |
| FLEURS Korean | | 3.90 | 3.41 | -0.49 (-1.82 to +0.27); read once 3.56, the same |
| FLEURS Chinese | | 7.12 | 7.12 | 0.00 |
| FLEURS Portuguese | | 6.78 | 6.54 | -0.24 (-0.49 to -0.03); read once 6.35 -> 6.11, -0.24 (-0.56 to -0.04) |
| FLEURS German | | 6.64 | 6.46 | -0.18 (-0.56 to 0.00); read once 7.18 -> 6.92, -0.26 (-0.81 to 0.00) |
| FLEURS Spanish | | 4.47 | 4.47 | 0.00 |
| FLEURS Italian | | 6.01 | 5.98 | -0.03 (-0.08 to 0.00) |
| VoxPopuli German | | 12.65 | 12.65 | 0.00 |
| VoxPopuli Spanish | | 8.26 | 8.16 | -0.11 (-0.36 to 0.00) |
| VoxPopuli Italian | | 20.48 | 20.54 | +0.06 (0.00 to +0.20) |
| VoxPopuli English (100) | | 8.38 | 8.34 | -0.04 (-0.47 to +0.39) |
| AMI (278 scored) | | 14.00 | 12.56 | -1.44 (-2.69 to -0.29) |
| Korean + VoxPopuli | Korean / English | 2.59 / 7.06 | 2.59 / 7.06 | 0.00 / 0.00 |
| Japanese + VoxPopuli | Japanese / English | 6.58 / 7.06 | 6.01 / 7.18 | -0.57 (-2.16 to +0.92) / +0.12 (-0.68 to +0.82) |
| Korean + Japanese | Korean / Japanese | 3.00 / 6.49 | 3.00 / 6.39 | 0.00 / -0.10 (-1.59 to +1.32) |
| The three-language file | Korean / Japanese / English | 2.90 / 7.24 / 6.13 | 2.90 / 6.83 / 6.62 | 0.00 / -0.40 (-2.29 to +1.24) / +0.50 (0.00 to +1.33) |
| Portuguese + AMI | Portuguese / English | 7.45 / 24.69 | 7.33 / 23.05 | -0.12 (-0.74 to +0.34) / -1.65 (-4.04 to 0.00) |
| Italian + AMI | Italian / English | 5.73 / 20.16 | 5.73 / 18.52 | 0.00 / -1.65 (-4.04 to 0.00) |
| Spanish + VoxPopuli | Spanish / English | 5.87 / 7.53 | 5.87 / 7.29 | 0.00 / -0.24 (-0.81 to +0.25) |
| German + VoxPopuli | German / English | 5.13 / 7.18 | 4.33 / 7.41 | -0.80 (-2.59 to 0.00) / +0.24 (-0.25 to +0.90) |
| Spanish + Italian (FLEURS) | Spanish / Italian | 7.40 / 5.42 | 5.77 / 5.00 | -1.63 (-5.17 to 0.00) / -0.42 (-1.34 to 0.00) |

Clearly better: Japanese, Portuguese, AMI, and FLEURS French and Korean against the same
code with the pieces alone (above); nothing clearly worse. With Japanese on Whisper, the
speech LLMs' rate check decoded again one Qwen3-ASR chunk of FLEURS French (a sentence
read twice: 38 -> 76 words) and one of Korean (12 -> 30 words), and no speech-LLM chunk on
any other set; the chunks decoded again elsewhere are Whisper's own. The 10 s
floor took out what Whisper made up in short parts: "Feuerwerk nicht mehr verhindern" on
German + VoxPopuli (German 5.13 -> 4.33), a sentence about COVID-19 inside a Spanish one on
Spanish + Italian (that utterance 18 -> 1 errors). It also left one VoxPopuli Italian
chunk as it was where its parts had kept a self-correction ("finisco. Se la Commissione
sarà una", 3 errors). On AMI, with no chunk decoded again and no credit removed, the gain
is the pieces joined. The credits: "ご視聴ありがとうございました" in 8 of the 650 Japanese
utterances on the Whisper tier before, none now (with the floor Whisper no longer writes
them in short parts, and on whole chunks the filter removes them); "Grazie per la
visione!" on Spanish + Italian gone.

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
| ES2004a, VAD second pass, cooled GPU (2026-11-10) | 17.5 | 0.183 | 0.218 | 0.188 / 0.113 | 0.256 / 0.169 | 272 of 391 | 9.5 min |
| IS1009a, VAD second pass, cooled GPU (2026-11-10) | 14.0 | 0.226 | 0.273 | 0.196 / 0.116 | 0.230 / 0.139 | 245 of 323 | 4.9 min |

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

## Speaker-attributed STT: DiCoW per diarized speaker (on by default since 2026-11-16)

Stage `speaker_stt` (`stt.target_speaker`): BUT-FIT/DiCoW_v3_3 (Whisper large-v3-turbo
conditioned on the diarization, CC-BY-4.0) transcribes each diarized speaker on its own,
overlapped speech included, where the first pass was English and the diarized speakers
change at least 10 times a minute. The gate was set on AMI and VoxPopuli before ICSI was
run. "Pipeline" is the same code with the stage off; WER after Whisper's English normaliser,
cpWER with the best speaker mapping; MSI, RTX 3060.

AMI test meetings (Mix-Headset; the gate's tuning set), 2026-11-15:

| Meeting | Changes a minute | Pipeline WER / cpWER | DiCoW WER / cpWER | Deletions in overlap |
|---|---|---|---|---|
| ES2004a | 15.9 | 17.95 / 21.29 | 17.43 / 13.98 | 278 -> 136 |
| IS1009a | 16.5 | 21.66 / 26.71 | 22.22 / 20.64 | 241 -> 119 |
| TS3003a | 14.2 | 17.20 / 20.79 | 19.72 / 20.59 | 121 -> 74 |
| EN2002a | 24.4 | 30.52 / 38.44 | 29.20 / 23.36 | 1589 -> 772 |
| All, word-weighted | | 24.88 / 30.87 | 24.59 / 20.86 | 2229 -> 1101 |

ICSI meetings (headset mixes, CC BY 4.0; not in DiCoW's training data and not used to set
the gate), 2026-11-15/16. Untranscribed spans (pre-meeting chatter, digit reading) are
removed from every system's output before scoring.

| Meeting | Minutes | Changes a minute | Pipeline WER / cpWER | DiCoW WER / cpWER | Gated |
|---|---|---|---|---|---|
| Bmr013 | 48.5 | 10.7 | 19.68 / 26.94 | 17.36 / 17.41 | DiCoW |
| Bro021 | 60.5 | 7.9 | 19.08 / 23.56 | 17.45 / 16.49 | pipeline |
| Bmr018 | 57.0 | 14.0 | 22.48 / 28.90 | 21.80 / 18.98 | DiCoW |
| Bns001 | 99.7 | 4.7 | 18.15 / 20.86 | 18.27 / 17.83 | pipeline |
| All, gated | | | 19.87 / 24.88 | 19.20 / 20.10 | |

Speeches: twelve synthetic VoxPopuli English sessions (2-3 speakers, clean and overlapped)
change speaker 2.8-7.0 times a minute, so the gate leaves them to the first pass
(WER 7.47, cpWER 9.66). Run ungated, DiCoW's cpWER there is lower (8.71) but its words
worse (WER 9.71; 8.31 against 6.06 on the clean sessions), which is what the gate is for.
On ICSI the gate leaves cpWER gains unused on Bro021 and Bns001; moving it would need
meetings not used to judge it. DiCoW writes lower case without punctuation: each word takes
the cased, punctuated form of the first-pass word it matches (or of the first-pass word after
the one its previous word matched); a capital the first pass gave only for a sentence's or a
Whisper segment's start is dropped inside a sentence, a word after a sentence end gets one, and
"i" is "I" (2026-11-23; word errors unchanged; on the six AMI meetings 436 words changed case or
punctuation, and on five of them lower-case words after a sentence end fell from 412 to 100). It adds about
4-6 minutes per hour of meeting on the RTX 3060 (294-612 s on the ICSI meetings).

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

On real meetings (`sep_meeting.py` with the analyzer's own speakers, 20 shapes, context 2):
each two-speaker overlap pyannote found was separated, and each voice was transcribed
alone by Whisper large-v3. The words were then put back into the transcript. That is 76
overlaps (65 s) in ES2004a and 65 (62 s) in IS1009a; IS1009a ran on 2026-11-10.

| Meeting | Condition | WER | cpWER | Sub | Del | Ins | Deletions in overlap |
|---|---|---|---|---|---|---|---|
| ES2004a | **baseline** (the analyzer's transcript) | **18.25** | **21.77** | 77 | 394 | 21 | 277 |
| ES2004a | separated, words added where the transcript has none | 19.14 | 22.07 | 142 | 329 | 45 | 219 |
| ES2004a | separated, overlap words replaced | 21.96 | 23.33 | 160 | 388 | 44 | 256 |
| ES2004a | control: overlap re-transcribed from the mixture, no separation | 22.77 | 24.22 | 190 | 331 | 93 | 207 |
| IS1009a | **baseline** | **22.48** | **27.17** | 90 | 323 | 28 | 245 |
| IS1009a | separated, words added | 23.24 | 27.52 | 172 | 229 | 55 | 160 |
| IS1009a | separated, overlap words replaced | 25.64 | 27.73 | 201 | 249 | 53 | 177 |
| IS1009a | control: from the mixture | 26.20 | 29.31 | 241 | 193 | 80 | 123 |

**Negative result, on both meetings.** On ES2004a separation recovers 58 of the 277 words
lost in overlap, and on IS1009a 85 of 245. But each separated stream still carries the
other voice only ~3 dB down. Whisper turns that into 65 more substitutions and 24 more
insertions on ES2004a, and 82 and 27 more on IS1009a. Every condition is worse than the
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
| babble (five other speakers), 10 dB SNR | 4.17 | 2.52-6.07 | +3.17 (+1.42 to +5.05) |
| babble (five other speakers), 5 dB SNR | 8.92 | 5.85-13.07 | +7.91 (+4.72 to +12.07) |

Steady noise at 10 dB does nothing measurable. Other voices hurt already at 10 dB (three
points) and about eight at 5 dB: 19 deletions and 32 substitutions, and the language
routing sent pieces of 9 utterances to Qwen3-ASR instead of 3. This is the
overlapped-speech problem again, in a milder form: other voices together 5 to 10 dB below
the target are already too close for the recogniser, which is consistent with why the
~3 dB that spectral separation gains (above) does not help on a meeting.

The table is the 2026-11-10 run with the VAD second pass on. Clean, pink 10 dB and babble
5 dB had run the day before with it off, and their WER is identical: the rescan of
silent stretches adds no false speech in noise.

## Fine-tuned models (2026-11-14 to 2026-11-16)

**Since 2026-11-25 `configs/finetuned.yaml` holds one language of the fifteen, Galician.** Against the
default of then the other fourteen are worse or level out of domain (FLEURS and VoxPopuli, "The same on
400 utterances" above). What this section says of which language is routed to its fine-tune is as it
stood on the dates it gives; the folders are kept.

On Common Voice, the fine-tunes' own kind of recording, the default of 2026-11-25 (arm new99j) was run
through the whole pipeline on 400 of the 1,000 test clips each fine-tune was scored on (seed 0; speakers
in no training set of ours; `ops/msi/tests/opt/cv400.ps1`). Base and fine-tune are Whisper alone on
each clip, as in the tables below; the pipeline read the clips joined into sessions and writes numbers
as digits, which Common Voice spells (few clips have one; on the clips without a digit in any of the
four texts every row says the same, Turkish with smaller numbers: 8.41 / 6.87 / 10.74 on 358):

| Language | Words | Whisper large-v3 | Fine-tune | Now | Now - fine-tune | Now - Whisper |
|---|---|---|---|---|---|---|
| Italian | 4,019 | 5.50 | 3.63 | 4.23 | +0.60 (-0.15 to +1.31) | -1.27 (-2.13 to -0.43) |
| German | 3,802 | 6.08 | 5.00 | 5.52 | +0.53 (-0.32 to +1.38) | -0.55 (-1.41 to +0.38) |
| Spanish | 3,927 | 3.97 | 3.03 | 3.87 | +0.84 (-0.13 to +2.22) | -0.10 (-1.10 to +1.24) |
| French | 4,243 | 12.00 | 7.97 | 8.72 | +0.75 (-0.60 to +2.21) | -3.28 (-4.90 to -1.82) |
| Dutch | 3,552 | 4.19 | 3.04 | 3.94 | +0.90 (+0.22 to +1.63) | -0.25 (-1.00 to +0.47) |
| Romanian | 2,908 | 13.10 | 9.87 | 13.03 | +3.16 (+1.75 to +4.57) | -0.07 (-1.82 to +1.37) |
| Finnish | 2,567 | 8.73 | 7.64 | 7.25 | -0.39 (-1.65 to +0.90) | -1.48 (-2.70 to -0.27) |
| Danish | 3,466 | 13.36 | 11.63 | 14.66 | +3.03 (+1.48 to +4.65) | +1.30 (-0.17 to +2.79) |
| Japanese (CER) | 7,691 | 19.24 | 14.98 | 9.47 | -5.51 (-6.92 to -4.07) | -9.78 (-11.73 to -8.08) |
| Georgian | 3,014 | 69.38 | 12.14 | 5.28 | -6.87 (-8.48 to -5.23) | -64.10 (-66.72 to -61.57) |
| Macedonian | 3,646 | 22.05 | 14.21 | 13.80 | -0.41 (-1.99 to +1.26) | -8.26 (-10.11 to -6.41) |
| Galician | 3,364 | 13.64 | 2.82 | 10.82 | +8.00 (+6.42 to +9.66) | -2.82 (-4.62 to -0.96) |
| Turkish, Rumble | 2,388 | 12.23 | 6.45 | 14.66 | +8.21 (+6.08 to +10.49) | +2.43 (+1.00 to +3.91) |
| Turkish, Bitig (new99k; 55 clips in its training) | 2,388 | 12.23 | 6.45 | 8.54 | +2.09 (+0.69 to +3.52) | -3.69 (-5.76 to -1.76) |
| Tamil | 2,661 | 51.22 | 34.05 | 37.24 | +3.19 (+1.00 to +5.48) | -13.98 (-16.56 to -11.31) |
| Swedish | 3,050 | 7.70 | 6.66 | 5.11 | -1.54 (-2.71 to -0.38) | -2.59 (-3.76 to -1.47) |

There the fine-tunes are ahead in Galician, Tamil, Romanian, Danish, Dutch and Turkish;
level in Italian, German, Spanish, French, Finnish and Macedonian; the default is ahead in Japanese,
Georgian and Swedish. Some of the models, NVIDIA's at least, were trained on Common Voice of earlier
years, whose training split can hold clips of today's test split: "now" may flatter them. Rumble's Turkish is behind Whisper large-v3 here too (+2.43, +1.00 to +3.91),
which is why a Turkish file does not go to it any more.

Whisper large-v3 with a rank-32 LoRA per language (`scripts/finetune/whisper_lora.py`),
300 h of Common Voice 27 each, one epoch on a Google Cloud A100, number words dropped from
the training text (`--drop-number-words`); folded into a plain model folder by
`lora_export.py`. Common Voice has no digits, so these models write numbers as words; the
pipeline turns spelled numbers back into digits on their routes (`stt.spelled_numbers`,
text2num). Logs: `ops/log/2026-11-14/results.md`.

In domain: Common Voice test, 1,000 clips of speakers in no training set, WER, paired
95 % bootstrap interval of the difference:

| Language | Base | Fine-tuned | Difference |
|---|---|---|---|
| Italian | 5.62 | 3.81 | -1.81 (-2.26 to -1.37) |
| French | 11.29 | 7.53 | -3.75 (-4.55 to -2.96) |
| German | 5.77 | 4.67 | -1.11 (-1.53 to -0.71) |
| Spanish | 4.31 | 3.19 | -1.13 (-1.44 to -0.83) |
| Japanese (CER) | 20.93 | 17.21 | -3.72 (-4.55 to -2.94) |
| English | 11.58 | 10.73 | -0.85 (-1.66 to -0.02) |
| Portuguese (81 h, 2026-11-16) | 7.06 | 5.11 | -1.94 (-2.81 to -0.99) |

Out of domain: FLEURS and VoxPopuli, 400 utterances each, Whisper alone (no routing),
difference fine-tuned minus base. "Raw" scores the hypotheses as written; "digits" turns
spelled numbers into digits in both hypotheses first, as the pipeline does:

| Language | FLEURS raw | FLEURS digits | VoxPopuli raw | VoxPopuli digits |
|---|---|---|---|---|
| Italian | +0.90 (+0.40 to +1.45) | +0.29 (-0.05 to +0.65) | +0.00 (-0.37 to +0.40) | -0.09 (-0.44 to +0.28) |
| French | +0.08 (-0.99 to +0.98) | **-0.89 (-1.94 to -0.04)** | +0.44 (+0.04 to +0.89) | +0.04 (-0.31 to +0.40) |
| German | +0.96 (+0.39 to +1.51) | +0.14 (-0.33 to +0.58) | -0.40 (-0.95 to +0.15) | **-0.79 (-1.29 to -0.31)** |
| Spanish | +1.11 (+0.50 to +1.78) | +0.28 (-0.19 to +0.88) | +0.31 (-0.11 to +0.76) | +0.06 (-0.31 to +0.45) |

The raw losses are number style: on sentences whose reference has no digit the fine-tunes
are even or better (FLEURS: it -0.19, fr -1.22, de -0.47, es +0.09), and nearly all of the
loss sits in the 43-81 sentences per set with a digit ("centocinquanta" for 150). With the digit
step, which is what the pipeline runs, no language is worse out of domain, French FLEURS
and German VoxPopuli are better. What the step does not undo: decimals and large numbers
("due miliardi" for "2,2 miliardi", "veintinueve tres cuartos" for 29¾), and an odd stray
number word at a sentence end. `configs/finetuned.yaml` routes Italian, German, Spanish (and
Japanese, below) to their fine-tunes (they went to Whisper already); French goes to Granite in the default
routing, so its fine-tune was compared through the whole pipeline (`bench_pipe.ps1`: VAD, language ID,
routing, forced alignment, the same 400 utterances, paired): FLEURS fr 9.05 -> 7.49 % (-1.57, -2.25 to
-0.92; with a digit in the reference 14.87 -> 11.53), VoxPopuli fr 12.19 -> 11.68 % (-0.51, -1.09 to
+0.04). Clearly better on one set, no worse on the other: French is routed to its fine-tune too.

Japanese (FLEURS ja, 400 utterances, CER, Whisper alone): the fine-tune writes kanji
numerals ("二十パーセント", "千年") where FLEURS and the base model write digits, and text2num
has no Japanese, so `text.numbers` got its own rules for it (newspaper style: digits for
quantities, dates and times, kanji kept in words such as 一緒, 十分 or 二酸化; set before the
test output was read, except the fraction rule, added after one hypothesis showed "3分の一").
Raw 6.54 -> 8.01 (+1.47, +0.81 to +2.09); with the digit step 6.54 -> 6.95 (+0.40, -0.17 to
+0.95): on sentences without a digit 6.07 -> 5.68, with one 7.40 -> 9.23 (years the model
writes digit by digit with a unit, "一九九十年", are not well-formed numbers and stay). Adopted
like Spanish: clearly better in domain, no worse out of domain. English improves only
marginally in domain (interval up to -0.02) and goes to Granite by default; the whole-pipeline
comparison decides it.

Portuguese (2026-11-16; Common Voice 27 has 81 h of it, all used) goes to Qwen3-ASR by default.
Its rule, written before the results: FLEURS through the pipeline better than Qwen3-ASR (paired
interval below 0), and Whisper alone on FLEURS at most 0.5 points worse than base Whisper. Whisper
alone, 400 FLEURS pt_br utterances: raw +1.82 (+1.17 to +2.49), with the digit step +0.21 (-0.10 to
+0.52); no digit in the reference -0.17. Through the pipeline against Qwen3-ASR: 6.93 -> 6.41 %
(-0.51, -1.12 to +0.12; with a digit in the reference 11.66 -> 9.75). Level or a little better,
but neither condition holds, so Portuguese stays on Qwen3-ASR and the fine-tune is not in
`configs/finetuned.yaml`.

Tamil (2026-11-17; Common Voice 27 ta, 135 h) goes to Whisper in the default routing, so Whisper
alone is the pipeline's route. Its rule, as for Italian, German and Spanish: clearly better on
Common Voice and no worse on FLEURS (paired interval covering 0 or below it). Common Voice ta
(1,000 test clips, unseen speakers, word units with Tamil's vowel signs kept in their words):
51.40 -> 32.89 % (-18.51, -20.03 to -17.03). FLEURS ta_in, 400 utterances: 58.02 -> 45.27 %
(-12.75, -15.74 to -9.77); without a digit in the reference 57.61 -> 42.97, with one 59.31 ->
52.52 (-6.79, -11.97 to -1.73). text2num has no Tamil, so FLEURS is scored raw and the pipeline
keeps the numbers as written. Both conditions hold: `configs/finetuned.yaml` routes Tamil to
its fine-tune.

Georgian (2026-11-17; Common Voice 27 ka, 170 h) goes to Whisper in the default routing too, with
the same rule. Common Voice ka (1,000 test clips, unseen speakers): 70.13 -> 13.02 % (-57.12,
-58.77 to -55.51). FLEURS ka_ge, 400 utterances, Whisper alone: 78.48 -> 46.75 % (-31.73, -34.85
to -28.56); without a digit in the reference 78.21 -> 45.22, with one 79.53 -> 52.74 (-26.78,
-33.68 to -20.01; base wrote a digit in 30 of 400 hypotheses, the fine-tune in none). text2num
has no Georgian, so FLEURS is scored raw. Both conditions hold: `configs/finetuned.yaml` routes
Georgian to its fine-tune.

Whisper writes Georgian in about 36 tokens per second of speech, so a 30 s chunk needs about
1,000 of the decoder's 444 and stops early; 12 of 100 FLEURS utterances kept the shortened text.
Since 2026-11-23 Georgian chunks are held to 12 s (`stt.max_chunk_sec_by_language`). The full
pipeline on the A/B suite's 100 FLEURS ka utterances: the fine-tune config 33.63 -> 26.94 %
(-6.69, -10.67 to -3.20), 954 -> 876 s; the default (base Whisper) 74.80 -> 72.75 % (-2.05,
-4.49 to +0.24), 969 -> 781 s. A 9 s limit cut more utterances and broke words at the cuts
(default 2.77 worse than 12 s, -4.80 to -0.62).

Galician (2026-11-17; Common Voice 27 gl) goes to Whisper in the default routing, with the same
rule. Common Voice gl (1,000 test clips, unseen speakers): 13.19 -> 2.11 % (-11.07, -11.98 to
-10.18). FLEURS gl_es, 400 utterances, Whisper alone: 15.58 -> 9.50 % (-6.08, -7.22 to -4.94);
without a digit in the reference 15.37 -> 6.87 (-8.50, -9.70 to -7.34), with one 16.38 -> 19.38
(+3.00, +0.20 to +5.84): the fine-tune writes numbers as words (base wrote a digit in 75 of 400
hypotheses, the fine-tune in none) and text2num has no Galician. Both conditions of the rule hold
(the whole set): `configs/finetuned.yaml` routes Galician to its fine-tune. Rules of our own
(2026-11-18, `text.numbers.gl_digit_groups`, RAG grammar, written before reading test output; no
dependency) now turn its number words into digits, as text2num does for the other routes:
rescored, the fine-tune comes to 7.94 % on the whole set (base 15.58, -7.64, -8.64 to -6.64),
10.94 % on the sentences with a digit (-5.44 against base, -7.66 to -3.39) and 7.15 % on the
rest (6.87 raw: FLEURS spells some numbers out, "nove persoas", "cinco veces").

Dutch (2026-11-19; Common Voice 27 nl) goes to Qwen3-ASR by default, so it is held to
Portuguese's rule. Common Voice nl (1,000 test clips, unseen speakers): 4.67 -> 3.61 % (-1.06,
-1.48 to -0.66). Through the pipeline against Qwen3-ASR (`bench_pipe.ps1`, the 364 FLEURS nl_nl
test utterances in sessions of about 10 minutes): 25.11 -> 8.04 % per utterance (-17.07, -18.95 to
-15.31). Most of that gap is not the transcript: Qwen3-ASR writes no word timings for Dutch, so
the default's words land in neighbouring utterances and are counted twice, once as deleted and
once as inserted. Scored with each edit charged to the reference utterance it falls in within the
session (`ops/msi/tests/session_paired.py`), it is 10.13 -> 7.58 % (-2.54, -3.71 to -1.52), still
clearly better; since 2026-11-20 the first condition needs both intervals below 0
(`pipe_gate.py`). Whisper alone, 400 FLEURS nl_nl utterances: 6.56 -> 6.53 % (-0.04, -0.53 to
+0.43); with the digit step 6.47 -> 6.31 (-0.16, -0.63 to +0.29); with a digit in the reference
9.12 -> 9.80 (+0.68, -0.75 to +2.20). Both conditions hold: `configs/finetuned.yaml` routes Dutch
to its fine-tune.

Swedish (2026-11-18; Common Voice 27 sv-SE) goes to Qwen3-ASR by default, with Portuguese's rule.
Common Voice sv-SE (1,000 test clips, unseen speakers): 7.66 -> 6.33 % (-1.33, -1.83 to -0.85).
Through the pipeline against Qwen3-ASR (`bench_pipe.ps1`, 400 FLEURS sv_se test utterances in
sessions): 35.54 -> 10.48 % per utterance (-25.05, -26.97 to -23.01); assignment-blind -11.57
(-13.07 to -10.20). Whisper alone, the same 400: 8.68 -> 8.44 % (-0.24, -0.69 to +0.17); without a
digit in the reference 8.24 -> 7.77 (-0.48, -0.88 to -0.07), with one 10.78 -> 11.67 (+0.89, -0.49
to +2.33). text2num has no Swedish, so FLEURS is scored raw. Both conditions hold:
`configs/finetuned.yaml` routes Swedish to its fine-tune.

Romanian (2026-11-19; Common Voice 27 ro) goes to Qwen3-ASR by default, with Portuguese's rule.
Common Voice ro (1,000 test clips, unseen speakers): 12.08 -> 9.95 % (-2.13, -3.07 to -1.15). As
first run, Whisper alone on 400 FLEURS ro_ro utterances came out 9.42 -> 16.09 % (+6.67, +5.84 to
+7.49): the fine-tune writes s and t with the cedilla (ş ţ) in 694 of its 1,105 such letters,
the legacy forms of the comma-below letters (ș ț) that FLEURS and base Whisper write, so each
such word counted as an error. The STT now writes Romanian with the comma-below letters whatever
the model wrote (`stt.standard_letters`, `text.orthography`, on by default; base Whisper's output
is unchanged by it, Qwen3-ASR's 18 cedillas on the set become comma-below). Scored with it: Whisper
alone 9.42 -> 9.23 % (-0.18, -0.66 to +0.28; no digit in the reference 8.50 -> 8.35, with one
12.73 -> 12.43); through the pipeline against Qwen3-ASR (`bench_pipe.ps1`, 400 utterances in
sessions) 32.19 -> 10.97 % per utterance (-21.23, -23.10 to -19.53), assignment-blind -10.98
(-12.51 to -9.60); with the cedillas left the gate passed too (-14.83, -16.76 to -13.06; -4.58,
-6.17 to -3.11). text2num has no Romanian, so FLEURS is scored raw. Both conditions hold:
`configs/finetuned.yaml` routes Romanian to its fine-tune.

Turkish (2026-11-18; Common Voice 27 tr) goes to Qwen3-ASR by default, with Portuguese's rule.
Common Voice tr (1,000 test clips, unseen speakers): 12.15 -> 7.39 % (-4.76, -5.81 to -3.80). As
first run, Whisper alone on 400 FLEURS tr_tr utterances came out 9.23 -> 9.80 % (+0.58, -0.22 to
+1.39), over the limit: better without a digit in the reference (-0.86, -1.63 to -0.14), 6.73
points worse with one (+4.16 to +9.18), as the fine-tune spells numbers out ("bin dokuz yüz
doksanda" where FLEURS writes "1990'da"; hypotheses with a digit: base 99, fine-tune 39; 75
references have one), and text2num has no Turkish. Turkish number rules (`text.numbers`
`tr_digit_groups`, 2026-11-20, set from the grammar and the TDK spelling rules before any Turkish
output was looked at: digits with case endings after an apostrophe, dot groups from 10,000,
"yüzde" as %, small numbers alone and fractions, ordinals and the like left as words) now run on
the fine-tune's route. Scored with them on the stored outputs: Whisper alone 9.23 -> 8.96 % (-0.26,
-0.93 to +0.38; no digit in the reference -0.39, with one +0.31); through the pipeline against
Qwen3-ASR 24.98 -> 9.15 % per utterance (-15.83, -17.24 to -14.48), assignment-blind -3.45 (-4.33
to -2.57). The rules also turn numbers FLEURS keeps as words into digits ("yedi dünya harikası",
"gözünüzü dört açın") and once read "yüz" (face) as 100; on the sentences without a digit the
fine-tune's lead over base drops from -0.86 to -0.39. Both conditions hold: `configs/finetuned.yaml`
routes Turkish to its fine-tune.

Macedonian (2026-11-21; Common Voice 27 mk, Google Cloud run d04) goes to Qwen3-ASR by default, with
Portuguese's rule. Common Voice mk (1,000 test clips, unseen speakers): 21.69 -> 13.91 % (-7.78, -8.66
to -6.96). Through the pipeline against Qwen3-ASR (`bench_pipe.ps1`, 400 FLEURS mk_mk utterances in
sessions): 31.46 -> 18.89 % per utterance (-12.57, -14.36 to -10.78), assignment-blind -5.08 (-6.37
to -3.73). Whisper alone, the same 400: 18.21 -> 15.72 % (-2.49, -3.95 to -0.84; no digit in the
reference 17.73 -> 15.28, with one 19.96 -> 17.29). text2num has no Macedonian, so FLEURS is scored
raw. Both conditions hold: `configs/finetuned.yaml` routes Macedonian to its fine-tune.

Greek (2026-11-21; Common Voice 27 el, run d04) is not routed to its fine-tune. Common Voice el:
14.02 -> 11.03 % (-2.99, -3.76 to -2.20); through the pipeline against Qwen3-ASR 35.46 -> 17.16 % per
utterance (-18.30, -20.10 to -16.52), assignment-blind -11.59 (-12.95 to -10.28); but Whisper alone on
400 FLEURS el_gr 12.50 -> 13.17 % (+0.67, +0.03 to +1.32; no digit in the reference +0.71, with one
+0.53), over the 0.5-point limit. Of the fine-tune's 60 extra errors (1,174 against 1,114 in 8,912
words), 18 are "δυο" for FLEURS's "δύο" and 5 "δε" for "δεν", spellings Greek allows both ways; the rest
is spread thin. Not rewritten to pass the limit: the second condition fails.

**Greek moves to the Whisper tier** (2026-11-21). Greek reached Qwen3-ASR as one of its other
languages; its tier had never been measured. The same 400 FLEURS el_gr utterances through the
whole STT path (`bench_pipe.ps1`, sessions, base Whisper large-v3 in the first Whisper tier,
`cfg_pipe_el_whisper.yaml`): against the default 35.46 -> 15.53 % per utterance (-19.93, -21.83 to
-18.08; no digit in the reference -19.77, with one -20.50), assignment-blind 28.16 -> 14.99 % (-13.17,
-14.74 to -11.75). It also beats the fine-tune's route: 17.16 -> 15.53 % per utterance (-1.63, -2.59
to -0.71), 16.57 -> 14.99 % assignment-blind. Chunks on Qwen3-ASR 327 -> 47 (the rest Whisper's), and
the 400 took 1,765 -> 1,352 s (1.31x). FLEURS is the only Greek set here (VoxPopuli has no Greek).
`_default_tiers` now lists el with es de it ja. The whole A/B suite (33 items) against the arm before
was identical apart from VoxPopuli pieces the language ID hears as Greek, now on Whisper forced to
Greek: French 13.35 -> 13.02 % (the Greek chair's words outside the reference cut from 10 to 2, so
in substance a small loss), Italian 19.56 -> 19.53 % (cleaner sentences), English 7.20 -> 7.20 %
(one piece of Greek-accented English written in Greek letters, "Σπεσίφικα", where Whisper hears
Greek itself; another reads better).

**Dutch, Swedish, Romanian, Turkish and Macedonian were measured for the Whisper tier** (2026-11-21),
the same way (400 FLEURS utterances each, base Whisper large-v3 in the first Whisper tier against the
default's Qwen3-ASR, `cfg_pipe_<l>_whisper.yaml`). Per utterance: nl 25.11 -> 7.92 % (-17.19, -19.13
to -15.38), sv 35.54 -> 10.80 % (-24.74, -26.64 to -22.72), ro 32.26 -> 11.34 % (-20.92, -22.73 to
-19.23), tr 24.98 -> 9.92 % (-15.06, -16.55 to -13.53), mk 31.46 -> 20.11 % (-11.34, -12.99 to
-9.86). Assignment-blind: nl -2.69 (-3.83 to -1.70), sv -11.24 (-12.72 to -9.81), ro -10.99 (-12.48
to -9.59), tr -2.78 (-3.81 to -1.63), mk -3.85 (-5.03 to -2.72). Indonesian stays on Qwen3-ASR:
-7.81 (-8.94 to -6.73) per utterance but -0.13 (-0.87 to +0.62) assignment-blind. With
`configs/finetuned.yaml` the five go to their fine-tunes as before. The whole A/B suite against the
arm before decides (VoxPopuli and the English sets show pieces wrongly heard as one of them).
It did not pass with all five (arm new55 against new54, full suite, 2026-11-21): FLEURS it +0.21
(-0.08 to +0.50), VoxPopuli en +0.17 (+0.00 to +0.41), meetings summed WER 151.97 -> 152.04, de
FLEURS -0.09 and VoxPopuli de -0.05 better, the rest level; 0.99x overall, AMI TS3003a 0.89x.
Language ID hears TS3003a's Dutch-accented English as Dutch (16-710 s and 1108-1400 s at 0.94):
forced to Dutch, Whisper's own check sent 25 chunks back to English, 8 were decoded both ways and
kept Dutch (most then decoded again as the file's minority language), and it left "Al een nieuw blank sheet." in the transcript; its STT went 168 -> 197 s. In VoxPopuli
English a forced-Dutch piece wrote "Hezbollah en Hamas". FLEURS it lost words at session joins
("aria e fuoco" -> "aria. Le", "Lakha Singh" -> "La Kasing") where pieces that had gone to
Qwen3-ASR went to Whisper (likely heard as Romanian; not logged per piece). Dutch goes back to
Qwen3-ASR; arm new56 (sv ro tr mk) tests whether Romanian costs Italian.
With sv ro tr mk (arm new56 against new54, full suite, 2026-11-22) TS3003a, VoxPopuli de and the
meetings' WER came back level (EN2002a 29.08 -> 29.06 stays, a chunk heard as Swedish), 1.00x
overall; still worse: FLEURS it +0.21 (-0.08 to +0.50), its 13 changed utterances word for word the
same as new55's, and VoxPopuli en +0.04 (+0.00 to +0.14, "legislations"); FLEURS de -0.09 stays.
So the Italian cost is in one of sv ro tr mk; Romanian is held back and arm new57 (sv tr mk) tests it.
With sv tr mk (arm new57 against new54, full suite, 2026-11-22) all 23 utterance sets are level to the
hundredth, FLEURS it and de and VoxPopuli en included, and so are the meetings but EN2002a: 29.08 ->
29.06, the chunk at 38-43 s heard as Swedish, decoded as Swedish and as Luxembourgish, kept
Luxembourgish and written in English as before, without an inserted "Yes."; 1.00x overall (5914 ->
5938 s). **Swedish, Turkish and Macedonian move to the Whisper tier; Dutch and Romanian stay on
Qwen3-ASR.** Romanian's own gain on FLEURS ro (-10.99 assignment-blind) is given up because Italian
pieces with part of their posterior on Romanian then went to Whisper instead of Qwen3-ASR and lost
words at session joins (German ones gained a few, FLEURS de -0.09: not equal or better everywhere).

Malay (2026-11-21, run d04) has no fine-tune: Common Voice ms has 34 test clips, on which base and
fine-tune both score 3.68 % (no difference), so the adapter was not exported.

Indonesian (2026-11-20) is not routed to its fine-tune: through the pipeline -8.55 per utterance
(-9.67 to -7.47) but -0.62 (-1.32 to +0.05) assignment-blind, an interval that does not stay below
0.

Finnish (2026-11-23; Common Voice 27 fi, Google Cloud run d04) goes to Qwen3-ASR by default, with
Portuguese's rule. Common Voice fi (1,000 test clips, unseen speakers): 8.40 -> 7.60 % (-0.80, -1.30
to -0.30). Through the pipeline against Qwen3-ASR (`bench_pipe.ps1`, 400 FLEURS fi_fi utterances in
sessions): 37.37 -> 11.62 % per utterance (-25.74, -27.77 to -23.76), assignment-blind -16.91 (-18.46
to -15.37). Whisper alone, the same 400: 9.73 -> 9.59 % (-0.14, -0.57 to +0.26; no digit in the
reference 8.68 -> 8.68, with one 13.78 -> 13.09; hypotheses with a digit 78 and 76, references 73).
text2num has no Finnish, so FLEURS is scored raw. Both conditions hold: `configs/finetuned.yaml`
routes Finnish to its fine-tune.

Danish (2026-11-24; Common Voice 27 da, Google Cloud run d04) goes to Qwen3-ASR by default, with
Portuguese's rule. Common Voice da (1,000 test clips, unseen speakers): 12.94 -> 11.96 % (-0.98, -1.54
to -0.42). Through the pipeline against Qwen3-ASR (`bench_pipe.ps1`, 400 FLEURS da_dk utterances in
sessions): 40.33 -> 18.99 % per utterance (-21.34, -23.28 to -19.46), assignment-blind -7.17 (-8.53
to -5.76). Whisper alone, the same 400: 14.59 -> 14.83 % (+0.25, -0.35 to +0.87; no digit in the
reference 14.11 -> 13.93, with one 16.17 -> 17.84, +1.68, +0.19 to +3.12; hypotheses with a digit 103
and 103, references 86), numbers as digits on both sides 14.35 -> 14.60 %. The second condition allows
0.5 points and holds by 0.25, with an interval that reaches past it: `configs/finetuned.yaml` routes
Danish to its fine-tune.

Hindi (2026-11-23; Common Voice 27 hi, run d04) is not routed to its fine-tune. Common Voice hi:
28.54 -> 21.74 % (-6.80, -7.58 to -5.97); through the pipeline against Qwen3-ASR 28.87 -> 25.43 % per
utterance (-3.45, -4.68 to -2.28) but assignment-blind 20.36 -> 25.39 % (+5.02, +4.28 to +5.80):
Qwen3-ASR writes no word timings for Hindi, so per utterance its words are charged to the
neighbouring utterances, and once that is set aside it is the better of the two. The fine-tune's
extra errors are substitutions (1,525 -> 2,045 of 9,718 reference words; deletions 130 -> 103), most
of them Hindi spelt as it sounds: "है" for FLEURS's "हैं" (23 more), a long ī for a short i
("अग्नी", "हानी", "द्वनी" for "ध्वनि"), स for श ("सामिल"), छ or श for क्ष ("छेत्र", "शेत्रों"),
and no candrabindu or nukta ("हालाकि", "चीज", "ज्यादा"). The first condition fails.

The English accent model (CommonAccent's ECAPA trained whole on Common Voice English
accents, `ecapa_finetune.py`, run f3): on 4,206 test clips of 1,111 held-out speakers, clip
accuracy over 16 accents 0.418 -> 0.472 (+0.055, +0.040 to +0.069), balanced accuracy
0.232 -> 0.297, per speaker 0.509 -> 0.574. Calibrated (temperature 1.085 on dev
speakers), it labels 59 % of the test speakers at a probability of 0.5 or more, 71 % of
them right.

Accent models for French, German and Spanish with label sets made here from Common
Voice's accents field (`ecapa_finetune.py --locale`, the same model trained whole with a
new head; speaker-disjoint splits by `cv_accent_subset.py`). The bar is the frozen
model's embedding with a nearest-class-mean head; accuracy per held-out speaker (windows
pooled), interval by speaker bootstrap; coverage = speakers labelled at a calibrated
probability of 0.5 or more:

| Language | Labels | Test speakers | Bar | Fine-tuned | Difference | Balanced | Coverage, right |
|---|---|---|---|---|---|---|---|
| French | 9 | 212 | 0.274 | 0.453 | +0.179 (+0.104 to +0.259) | 0.243 -> 0.368 | 30 %, 62 % |
| German | 4 | 295 | 0.570 | 0.763 | +0.193 (+0.136 to +0.251) | 0.540 -> 0.713 | 77 %, 83 % |
| Spanish | 10 | 843 | 0.237 | 0.384 | +0.147 (+0.107 to +0.188) | 0.258 -> 0.422 | 18 %, 55 % |

Neighbouring varieties stay hard (Belgian / Swiss French, Mexican / Central American
Spanish, northern / central Spain), so the pipeline reports most Spanish speakers as
`"und"` rather than guess.

## Caveats

- **Small samples.** 30 to 300 utterances per set, two meetings. Every rate has its
  bootstrap interval next to it; on FLEURS they are wide.
- **Speed.** On 2026-11-09 the second PC's GPU ran at 84-91 °C and 210-1050 MHz
  (thermal throttling), so those RTFx are a floor. The 2026-11-10 runs had the laptop's
  fans on full (Cooler Boost). A 5-minute matmul load then held 86-87 °C at about
  1340 MHz and 66 W, against 210-560 MHz and 31-36 W before. The same runs came out
  1.5-2x faster than the day before: LibriSpeech 40 at RTFx 2.5 (was 1.4); ES2004a
  analysed in 9.5 min (was 14.0) and IS1009a in 4.9 (was 9.8).
- **The code changed during the day.** LibriSpeech test-clean and test-other ran before
  the aligner retry (see the alignment note); VoxPopuli "v3" and IS1009a ran with the
  rescoring triggered by the classifier's posterior only, later runs also by Whisper's
  own detection. Every 2026-11-09 run except the rows marked "VAD second pass" ran with
  that pass off (it became the default at the end of the day); every 2026-11-10 run has it
  on. The 150-utterance FLEURS runs also have the repetition fix (see FLEURS). The first
  version of that fix kept the rejected output's exception, whose traceback held the model
  it came from: the model could not be unloaded, the next one spilled out of the 6 GB of
  GPU memory, and the sessions with a rejected output ran three times slower (600 s
  against 200 s). Fixed before any run reported here (one Japanese run with it was
  discarded); a test now checks that the model is freed. The 2026-11-10 evening runs
  ("The default routing by language") have the language-merge fixes described there, and
  the runs from the chunk split on (FLEURS French, Japanese, Korean, Chinese, Italian and
  Portuguese, the English re-runs, the mixes marked so, the meeting re-runs) have that too; every table there compares runs
  on the same code unless it says otherwise. The 2026-11-11 runs of "Whisper skipping
  sentences" add the sparse re-decode; the earlier tables ran without it, so their Whisper
  numbers on parliament speech are those of Whisper skipping sentences.
- **Whisper alone is slow because of the language rescoring.** When language ID gives a
  second language at least 10 % (`stt.rescore_language_mass`), Whisper decodes the chunk
  again in that language and keeps the more probable result. Profiled on one session each:
  - German (10.4 min, 21 chunks): 21 decodes in German took 132 s, and 10 more, in Yiddish
    (5), Armenian, Luxembourgish, Romanian and Breton, took 197 s, 56 % of the
    transcription time. None of them won. A Yiddish decode took 25 s, four times a German one.
  - VoxPopuli, English (10.1 min, 20 chunks): 31 decodes in English or with the language
    detected took 119 s, and 30 more, in Welsh (13), Albanian (2, 103 s between them),
    Latin (3), Afrikaans (2) and nine others, took 296 s, 68 % of the transcription time.
  - Spanish: one (Basque, 35 s).
  That is why Whisper alone runs at RTFx 1.1-1.4 on AMI, Earnings-22, LibriSpeech
  test-other, VoxPopuli and German FLEURS. With the routing only the few chunks that reach
  Whisper pay this. Spanish now goes to Whisper and pays it: RTFx on FLEURS Spanish 3.0 ->
  2.7, on VoxPopuli Spanish 2.2 -> 1.9 (Whisper alone 1.5), and so does Italian since
  2026-11-11 (RTFx 2.9 -> 2.1 on VoxPopuli, 3.3 -> 2.4 on FLEURS). How to bound it (skip an alternative Whisper's own detection gives little,
  cap the second decode at the first one's length) is the owner's call.
- **Whisper is not deterministic on hard chunks.** It samples at temperatures above 0
  when beam search at 0 fails (repetitive or improbable output), unseeded, so the same
  chunk can come out differently on the next run. Most runs never reach that path;
  where they do (the Japanese chunk read twice), a re-run can differ by a few points.
- **Missing sets.** TED-LIUM is not in the mirror used (hf-audio/esb-datasets-test-only-sorted).
- **Two Scribe runs so far.** Except for "Scribe v3 on the same meeting audio" (one 5-minute
  AMI excerpt) and "Scribe v3 on FLEURS Korean" below, every Scribe number here is someone
  else's: the leaderboard paper's per-language averages and a third party's per-dataset
  numbers with its own protocol.
- **Written form counts.** FLEURS is scored after the basic rules only, so "2,4" against
  "zwei komma vier" is two errors; the English sets use Whisper's English normaliser,
  which maps most such differences. The basic rules also delete words in parentheses,
  from the reference too (see FLEURS for what that does).

## Scribe v3 on the same meeting audio (2026-11-16)

EN2002b is an AMI meeting never used to tune anything here (four speakers, natural, not
role-played). Its 5-minute excerpt EN2002b-5m (229.54-523.00 s) is the window with the most
annotated overlap, 52 % of the speech against the meeting's 27 %, chosen by a rule fixed
before any output was seen. Both systems got the same 16 kHz Mix-Headset excerpt and were
scored by `score_meeting.py --window` against the AMI manual annotations (1,144 reference
words). Scribe v3 through `run_scribe.py` (diarize on); this pipeline with
`configs/default.yaml` on an RTX 3060 6 GB.

| Metric | Scribe v3 | This pipeline |
|---|---|---|
| WER | **33.39 %** (100 sub, 256 del, 26 ins) | 36.10 % (192 sub, 169 del, 52 ins) |
| cpWER (who said what) | 34.09 % | **31.73 %** |
| Deleted words in overlap | 234 | 148 |
| DER segments, collar 0.25 s | 60.87 % (see below) | 32.56 % |
| Time for 4.9 min of audio | 11 s (cloud) | 4.4 min (local) |

- Scribe writes slightly more of the words right; this pipeline gets more of them to the
  right speaker, mostly by transcribing overlapped speech that Scribe leaves out (DiCoW per
  diarized speaker, above). A first run of ours without DiCoW (its model was missing from
  the second PC's cache) had WER 34.62 % but cpWER 55.94 %.
- One excerpt of 1,144 words does not rank the two systems: 2-3 points is within what
  another excerpt could reverse. More held-out excerpts would give an interval.
- Scribe's DER is not like for like: its API gives each word one speaker, never two at
  once, so in this excerpt it reports 194 s of speech against a reference where half the
  time two or more people talk. WER and cpWER compare the same thing on both sides.

## Scribe v3 on FLEURS Korean (2026-11-22)

The A/B suite's 100 FLEURS ko_kr utterances (seed 0, the same three sessions of 8.8, 8.6 and
3.5 min with 2 s gaps, bench code of arm new54), uploaded once to Scribe v3 (language
detected, `D:\aa-train\tests\scribe_set.ps1`, answers cached in
`D:\aa-runs\scribe_fleurs_ko_kr\`), against this pipeline's run of the same audio in the
new54 full suite (Qwen3-ASR on every utterance). CER, 4,509 reference characters:

| Metric | Scribe v3 | This pipeline |
|---|---|---|
| CER per utterance | **1.66 %** | 3.42 % (difference -1.75, -2.42 to -1.18) |
| CER assignment-blind (each session's words joined) | **1.66 %** | 2.62 % |
| substitutions / deletions / insertions, assignment-blind | 32 / 4 / 39 | 68 / 11 / 39 |
| utterances better / level / worse than the other | 40 / 57 / 3 | 3 / 57 / 40 |

- About 0.8 of the 1.75 points is assignment, not hearing: in five places the first word of
  an utterance ("스펙트럼의", "여행자들은", "시골길", "누가", "대학") is written at the end of the
  utterance before it, across the 2 s gap, so its timing puts it in the wrong utterance.
  Scribe's word times put every word in its own utterance.
- The rest is hearing and written form: names (리셴룽 -> 리셸룬, 코차모 -> 푸차무; both
  wrote 웡칸셍 as 원칸생), words (휘저은 -> 회전, 진눈깨비 -> 짖는 개비, 화재 -> 화대,
  내리쬠 -> 뇌리째밀, 비시 -> B.C.), and numbers spelled out (30마리 -> 삼십 마리;
  Scribe spells out 1~3 too).
- One set of read speech; no Korean conversation or meeting audio was compared.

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
