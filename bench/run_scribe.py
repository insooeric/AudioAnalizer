"""ElevenLabs Scribe on the same benchmark audio, for a head-to-head comparison.

Run by the key holder, with their own key in the environment (the key is read from
ELEVENLABS_API_KEY and sent only to api.elevenlabs.io; it is never written anywhere):

    set ELEVENLABS_API_KEY=...
    python bench/run_scribe.py esb:librispeech:test.clean --limit 200 -o out/ls_clean_scribe.jsonl
    python bench/run_scribe.py fleurs:de_de --limit 100 -o out/fleurs_de_de_scribe.jsonl
    python bench/run_scribe.py meeting:ES2004a -o out/ES2004a_scribe.json

Utterance sets: the same random sample (--limit, --seed) as bench/run_asr.py, joined into
the same ~10-minute sessions with the same 2 s gaps, so Scribe hears exactly the audio the
pipeline heard; each session is one upload, and every word Scribe times is given back to
the utterance it falls in. The output lines have run_asr.py's format: score them with
bench/score_asr.py next to the pipeline's.

Meetings (meeting:<AMI id>): the Mix-Headset recording is uploaded with diarize=true and
the answer is written in the parts of the analyzer's JSON that bench/score_meeting.py
reads (transcript segments with words and speakers; each speaker's active segments are
its words merged across gaps under 0.5 s): score it with score_meeting.py.

Uploading the audio sends it to ElevenLabs and is billed per hour of audio (a 200-utterance
LibriSpeech sample is about 0.4 h). Responses are cached next to the output
(<output>.raw/), so a rerun does not upload again.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_asr import SR, assign, join, load_esb, load_fleurs, sessions

API = "https://api.elevenlabs.io/v1/speech-to-text"
MERGE_GAP_SEC = 0.5


def wav_bytes(audio: np.ndarray, sr: int = SR) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def _multipart(fields: dict[str, str], file_bytes: bytes, filename: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
              "Content-Type: audio/wav\r\n\r\n".encode())
    out.write(file_bytes)
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def scribe(audio_wav: bytes, *, key: str, model: str, diarize: bool, language: str | None,
           cache: Path) -> dict:
    """Scribe's JSON answer for one upload (cached in `cache`)."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    fields = {"model_id": model, "timestamps_granularity": "word", "tag_audio_events": "false",
              "diarize": "true" if diarize else "false"}
    if language:
        fields["language_code"] = language
    body, ctype = _multipart(fields, audio_wav, "audio.wav")
    for attempt in range(4):
        req = urllib.request.Request(API, data=body, method="POST",
                                     headers={"xi-api-key": key, "Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                res = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            raise SystemExit(f"Scribe HTTP {exc.code}: {detail}") from None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def words_of(res: dict) -> list[dict]:
    return [w for w in res.get("words", []) if w.get("type", "word") == "word" and w.get("text", "").strip()]


def as_segments(res: dict, model: str) -> list[SimpleNamespace]:
    """Scribe's words in the shape run_asr.assign takes (one segment per word)."""
    return [SimpleNamespace(start_sec=float(w["start"]), end_sec=float(w["end"]), text=w["text"],
                            model=model,
                            words=[SimpleNamespace(text=w["text"], start_sec=float(w["start"]),
                                                   end_sec=float(w["end"]))])
            for w in words_of(res)]


def meeting_json(res: dict, duration_sec: float, processing_sec: float) -> dict:
    """The parts of the analyzer's JSON that score_meeting.py reads."""
    segs, by_spk = [], {}
    for w in words_of(res):
        spk = str(w.get("speaker_id") or "speaker_0")
        word = {"start_sec": float(w["start"]), "end_sec": float(w["end"]), "text": w["text"]}
        segs.append({"start_sec": word["start_sec"], "end_sec": word["end_sec"], "text": w["text"],
                     "speaker_id": spk, "words": [word]})
        runs = by_spk.setdefault(spk, [])
        if runs and word["start_sec"] - runs[-1][1] < MERGE_GAP_SEC:
            runs[-1][1] = max(runs[-1][1], word["end_sec"])
        else:
            runs.append([word["start_sec"], word["end_sec"]])
    return {
        "input": {"duration_sec": duration_sec},
        "analysis": {"processing_time_sec": processing_sec, "engine": "elevenlabs-scribe"},
        "speakers": [{"id": spk, "active_segments": [{"start_sec": s, "end_sec": e} for s, e in runs]}
                     for spk, runs in sorted(by_spk.items())],
        "transcript": {"segments": segs, "language": res.get("language_code")},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", help="esb:<config>:<split> | fleurs:<lang_dir> | meeting:<AMI id>")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--model", default="scribe_v3", help="Scribe model_id (scribe_v3, the newest batch model; scribe_v2)")
    ap.add_argument("--data", type=Path, default=Path(r"D:\aa-bench"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session-sec", type=float, default=600.0)
    ap.add_argument("--language", default=None, help="language_code to force (default: detect)")
    args = ap.parse_args(argv)
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("set ELEVENLABS_API_KEY to your own key first")
    raw = args.output.with_name(args.output.name + ".raw")
    kind, _, rest = args.dataset.partition(":")

    if kind == "meeting":
        from audioanalizer import media

        audio = media.decode(args.data / "ami" / f"{rest}.Mix-Headset.wav", SR)
        t = time.perf_counter()
        res = scribe(wav_bytes(audio), key=key, model=args.model, diarize=True,
                     language=args.language, cache=raw / f"{rest}.json")
        out = meeting_json(res, len(audio) / SR, time.perf_counter() - t)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"{rest}: {len(out['transcript']['segments'])} words, {len(out['speakers'])} speakers")
        return 0

    if kind == "esb":
        config, _, split = rest.partition(":")
        items = load_esb(args.data, config, split or "test", args.limit, args.seed)
    elif kind == "fleurs":
        items = load_fleurs(args.data, rest, args.limit, args.seed)
    else:
        raise SystemExit(f"unknown dataset {args.dataset!r}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    label = f"elevenlabs:{args.model}"
    with args.output.open("w", encoding="utf-8") as out:
        for k, group in enumerate(sessions(items, args.session_sec)):
            audio, spans = join(group)
            t = time.perf_counter()
            res = scribe(wav_bytes(audio), key=key, model=args.model, diarize=False,
                         language=args.language, cache=raw / f"session{k}.json")
            sec = time.perf_counter() - t
            speech = sum(e - s for s, e in spans)
            for (uid, lang, ref, _), (s, e), got in zip(group, spans, assign(as_segments(res, label), spans),
                                                        strict=True):
                rec = {"id": uid, "language": lang, "duration_sec": round(e - s, 3), "reference": ref,
                       "hypothesis": " ".join(text for text, _ in got), "models": [label] if got else [],
                       "session": k, "session_warnings": [], "error": None,
                       "sec": round(sec * (e - s) / max(speech, 1e-9), 3)}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"session {k}: {len(group)} utterances, {speech / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
