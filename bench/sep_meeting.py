"""Does overlap separation help transcription on a real meeting? An AMI meeting's analyzer
JSON (pyannote speakers, transcript of the mixture) is taken as the baseline; every
two-speaker overlap it found is separated (audioanalizer.separation, NMF dictionaries
learned from each speaker's solo speech in this recording) and each speaker's stream over
the overlap (with a second of context either side) is transcribed on its own by Whisper
large-v3. The streams' words inside the overlap then go into the transcript and the
result is scored like score_meeting.py.

    python bench/sep_meeting.py ES2004a D:\\aa-bench\\out2\\ES2004a.json [--pitch]

Conditions (all scored with score_meeting.score; DER is the baseline's in all of them):

- baseline: the analyzer JSON as it is
- separated / replace: inside each separated overlap the transcript's words are replaced
  by the two streams' words
- separated / add: the transcript's words stay; a stream word is added when no transcript
  word with the same (normalised) text lies within 0.6 s of it
- mixture / replace (control): the same as separated / replace, with the unseparated
  mixture as both streams: what re-transcribing overlaps alone does, without separation

A speaker's stream: inside the overlap, the separated estimate (or the mixture); outside
it, the mixture where that speaker talks or nobody does, silence where only others talk;
10 ms ramps at every switch. Stream transcripts are cached in <json>.sep-<settings>.json,
the scores written to <json>.sep-<settings>-scores.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_meeting import score

from audioanalizer.evaluation import english_normalizer
from audioanalizer.separation import SeparationConfig, Separator, overlap_spans

SR = 16000
CONTEXT_SEC = 1.0
RAMP_SEC = 0.01
DUP_SEC = 0.6


def diar_segments(out: dict) -> list[tuple[float, float, str]]:
    return [(a["start_sec"], a["end_sec"], sp["id"]) for sp in out["speakers"] for a in sp["active_segments"]]


def _indicator(t: np.ndarray, spans) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for a, b in spans:
        m |= (t >= a) & (t < b)
    return m


def _smooth(g: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return g.astype(np.float32)
    k = np.ones(n, np.float32) / n
    padded = np.pad(g.astype(np.float32), (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(padded, k, mode="valid")


def stream(audio: np.ndarray, segments, spk: str, s: float, e: float, inside: np.ndarray) -> tuple[float, np.ndarray]:
    """(window start, `spk`'s stream over [s - CONTEXT_SEC, e + CONTEXT_SEC]); `inside` is
    its audio over [s, e) (round((e - s) * SR) samples from round(s * SR))."""
    w0 = max(0.0, s - CONTEXT_SEC)
    i0, i1 = round(w0 * SR), min(len(audio), round((e + CONTEXT_SEC) * SR))
    t = np.arange(i0, i1) / SR
    near = [(a, b, x) for a, b, x in segments if b > w0 and a < t[-1]]
    own = _indicator(t, [(a, b) for a, b, x in near if x == spk])
    other = _indicator(t, [(a, b) for a, b, x in near if x != spk])
    ramp = round(RAMP_SEC * SR)
    gain = _smooth(own | ~other, ramp)
    ov = np.zeros(len(t), np.float32)
    j0 = round(s * SR) - i0
    j1 = min(len(t), j0 + len(inside))
    ov[j0:j1] = 1.0
    ov = _smooth(ov, ramp)
    est = np.zeros(len(t), np.float32)
    est[j0:j1] = inside[: j1 - j0]
    y = audio[i0:i1] * gain * (1 - ov) + est * ov
    return w0, y.astype(np.float32)


def transcribe_overlaps(audio, out, cfg: SeparationConfig, models_dir: Path, device: str,
                        min_sec: float, cache: Path) -> dict:
    """Per overlap: its speakers and, per condition, each speaker's timed words."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from audioanalizer.pipeline.stages import stt_models as M

    segments = diar_segments(out)
    t = time.perf_counter()
    sep = Separator(audio, SR, segments, cfg=cfg)
    print(f"dictionaries for {sorted(sep.dictionaries)} in {time.perf_counter() - t:.0f} s", flush=True)
    whisper = M.Whisper.load("openai/whisper-large-v3", device=device, cache_dir=models_dir / "hub",
                             offline=True)
    spans = [o for o in overlap_spans(segments, min_sec=min_sec) if len(o[2]) == 2]
    res = {"overlaps": [], "skipped": 0}
    for k, (s, e, spks) in enumerate(spans):
        if not sep.can_separate(spks):
            res["skipped"] += 1
            continue
        n = round((e - s) * SR)
        mix = audio[round(s * SR) : round(s * SR) + n]
        est = sep.separate(s, e, spks)
        item = {"start": s, "end": e, "speakers": list(spks), "separated": {}, "mixture": {}}
        for cond, inside in (("separated", est), ("mixture", {x: mix for x in spks})):
            for x in spks:
                w0, y = stream(audio, segments, x, s, e, inside[x])
                tr = whisper.transcribe(y, SR, language="en", beam_size=5, keywords=[], word_timestamps=True)
                item[cond][x] = [(w0 + w.start, w0 + w.end, w.text) for w in tr.words]
        res["overlaps"].append(item)
        if k % 20 == 0:
            print(f"overlap {k + 1}/{len(spans)} at {s:.1f} s", flush=True)
    cache.write_text(json.dumps(res), encoding="utf-8")
    return res


def _words(out: dict):
    """(start, end, text, speaker) of every timed word; untimed segments kept apart."""
    timed, untimed = [], []
    for seg in out["transcript"]["segments"]:
        if seg["words"]:
            timed.extend((w["start_sec"], w["end_sec"], w["text"], seg["speaker_id"]) for w in seg["words"])
        elif seg["text"].strip():
            untimed.append(seg)
    return timed, untimed


def merged(out: dict, res: dict, cond: str, mode: str, norm) -> dict:
    timed, untimed = _words(out)
    spans = [(o["start"], o["end"]) for o in res["overlaps"]]

    def inside(w, spans=spans) -> bool:
        mid = (w[0] + w[1]) / 2
        return any(a <= mid < b for a, b in spans)

    keep = [w for w in timed if not inside(w)] if mode == "replace" else list(timed)
    added = []
    for o in res["overlaps"]:
        for spk, words in o[cond].items():
            for s, e, text in words:
                mid = (s + e) / 2
                if not (o["start"] <= mid < o["end"]) or not norm(text).strip():
                    continue
                if mode == "add" and any(
                    norm(w[2]).strip() == norm(text).strip() and abs((w[0] + w[1]) / 2 - mid) < DUP_SEC
                    for w in timed
                ):
                    continue
                added.append((s, e, text, spk))
    new = copy.deepcopy(out)
    segs = [{"start_sec": s, "end_sec": e, "text": text, "speaker_id": spk,
             "words": [{"start_sec": s, "end_sec": e, "text": text}]}
            for s, e, text, spk in sorted(keep + added)]
    new["transcript"]["segments"] = sorted(segs + untimed, key=lambda g: g["start_sec"])
    return new


def main(argv: list[str] | None = None) -> int:
    from audioanalizer import media

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("meeting")
    ap.add_argument("json", type=Path)
    ap.add_argument("--data", type=Path, default=Path(r"D:\aa-bench"))
    ap.add_argument("--models-dir", type=Path, default=Path(r"D:\aa-models"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pitch", action="store_true")
    ap.add_argument("--context", type=int, default=2, help="frames stacked either side (sep_synth's best)")
    ap.add_argument("--atoms", type=int, default=20)
    ap.add_argument("--min-sec", type=float, default=0.3, help="shortest overlap separated")
    args = ap.parse_args(argv)
    out = json.loads(args.json.read_text(encoding="utf-8"))
    audio = media.decode(args.data / "ami" / f"{args.meeting}.Mix-Headset.wav", SR)
    cfg = SeparationConfig(atoms=args.atoms, pitch=args.pitch, context=args.context)
    tag = f"a{args.atoms}-c{args.context}" + ("-pitch" if args.pitch else "")
    cache = args.json.with_name(f"{args.json.stem}.sep-{tag}.json")
    res = transcribe_overlaps(audio, out, cfg, args.models_dir, args.device, args.min_sec, cache)
    norm = english_normalizer(args.models_dir)
    ann = args.data / "ami" / "manual"
    rows = {"baseline": score(args.meeting, out, ann, norm)}
    for cond, mode in (("separated", "replace"), ("separated", "add"), ("mixture", "replace")):
        rows[f"{cond}/{mode}"] = score(args.meeting, merged(out, res, cond, mode, norm), ann, norm)
    ov_sec = sum(o["end"] - o["start"] for o in res["overlaps"])
    print(f"{args.meeting}: {len(res['overlaps'])} overlaps separated ({ov_sec:.0f} s), "
          f"{res['skipped']} skipped (a speaker without enough solo speech)")
    print(f"{'condition':22} {'WER':>7} {'cpWER':>7} {'sub':>6} {'del':>6} {'ins':>6} {'del in overlap':>15}")
    for name, r in rows.items():
        c = r["wer_counts"]
        print(f"{name:22} {100 * r['wer']:6.2f}% {100 * r['cpwer']:6.2f}% {c['sub']:6d} {c['dele']:6d} "
              f"{c['ins']:6d} {r['overlap_deletions']:15d}")
    summary = args.json.with_name(f"{args.json.stem}.sep-{tag}-scores.json")
    summary.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
