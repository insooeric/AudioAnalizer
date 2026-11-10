# Benchmarks

How the STT + diarization layer compares with published systems (ElevenLabs Scribe
among them), on public test sets, with numbers anyone can reproduce on the second PC.
Results: [RESULTS.md](RESULTS.md).

Nothing here is used by the analyzer. The scoring code is `audioanalizer.evaluation`
(tested in `tests/test_evaluation.py`); these scripts fetch data, run the pipeline and
score it. They run on the MSI (`ssh msi`, venv `D:\AudioAnalizer\.venv`, data in
`D:\aa-bench`), never on the laptop. They need the `bench` extra (pyarrow):
`pip install -e ".[ml,bench]"`.

## Scripts

| Script | What it does |
|---|---|
| `fetch.py` | downloads the test sets below to `D:\aa-bench` |
| `run_asr.py` | transcribes test utterances the way the analyzer runs (joined into ~10-minute sessions, VAD, language ID, routed STT, forced alignment), one JSON line per utterance |
| `score_asr.py` | WER / CER per output, bootstrap 95 % interval, sub / del / ins |
| `score_meeting.py` | one AMI meeting's analyzer JSON against the manual annotations: WER, cpWER, DER, deletions in overlapped speech, word timing |
| `noise.py` | white / pink / babble noise at an SNR (`run_asr.py --noise`) |
| `sep_synth.py` | overlap separation (`audioanalizer.separation`) on synthetic two-speaker LibriSpeech mixtures: SI-SDR of the mixture and of each separated voice |
| `sep_meeting.py` | overlap separation on a real AMI meeting: every two-speaker overlap pyannote found is separated, each voice transcribed alone, and the transcript rescored |
| `route_sim.py` | where the STT router sends each language's speech (VAD + language ID only, no ASR), under the current rule and alternatives |
| `run_scribe.py` | ElevenLabs Scribe on exactly the same sessions (or AMI meeting), output in `run_asr.py`'s format; run with your own `ELEVENLABS_API_KEY` |

```
python bench/fetch.py
python bench/run_asr.py esb:librispeech:test.clean --limit 200 -o out/ls_clean_pipeline.jsonl
python bench/run_asr.py esb:librispeech:test.clean --limit 200 --engine whisper -o out/ls_clean_whisper.jsonl
python bench/score_asr.py out/*.jsonl --models-dir D:\aa-models
audioanalizer analyze ES2004a.Mix-Headset.wav -o out/ES2004a.json
python bench/score_meeting.py ES2004a out/ES2004a.json
python bench/sep_meeting.py ES2004a out/ES2004a.json
```

Scribe, by whoever holds an ElevenLabs key (the audio is uploaded to ElevenLabs and billed
per hour; the key is read from the environment and sent only to api.elevenlabs.io):

```
set ELEVENLABS_API_KEY=...
python bench/run_scribe.py esb:librispeech:test.clean --limit 200 -o out/ls_clean_scribe.jsonl
python bench/run_scribe.py meeting:ES2004a -o out/ES2004a_scribe.json
python bench/score_asr.py out/ls_clean_pipeline.jsonl out/ls_clean_scribe.jsonl --models-dir D:\aa-models
python bench/score_meeting.py ES2004a out/ES2004a_scribe.json
```

The Open ASR Leaderboard's own API runner (`api/` in github.com/huggingface/open_asr_leaderboard,
with `ELEVENLABS_API_KEY` set) does the same under the leaderboard's protocol (one request
per utterance, the full test sets).

## Protocol

- Utterance sets are the Open ASR Leaderboard's test sets (`hf-audio/esb-datasets-test-only-sorted`)
  and FLEURS test. A random sample (`--limit`, seed 0) of each, the same sample for every
  engine.
- `--engine pipeline` is the default config, exactly as `audioanalizer analyze` runs it.
  `--engine whisper` is Whisper large-v3 alone in the same harness: the anchor. Its
  published leaderboard numbers on the same sets tell how far this harness and sample are
  from the leaderboard's (a harness that scored Whisper 10 % worse than published would
  also score us about 10 % worse).
- English is scored after Whisper's English normaliser (the leaderboard's is derived from
  it), other languages after the basic rules (lower case, punctuation dropped); Japanese,
  Chinese and Korean per character.
- Long-form meetings (AMI Mix-Headset, one mixed channel, the real use case) are scored
  with `score_meeting.py`, diarization included.

## Data and licenses

The data stays on the MSI and is not redistributed. Evaluation use only.

| Set | License |
|---|---|
| LibriSpeech | CC-BY-4.0 |
| AMI | CC-BY-4.0 |
| Earnings-22 | CC-BY-SA-4.0 |
| VoxPopuli | CC0 |
| GigaSpeech | Apache-2.0 (with the GigaSpeech terms of access) |
| SPGISpeech | Kensho user agreement (non-commercial; evaluation only) |
| FLEURS | CC-BY-4.0 |
