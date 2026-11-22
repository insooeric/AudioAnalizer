"""Score an analyzer JSON of one AMI meeting (Mix-Headset audio) against the AMI manual
annotations: WER, cpWER, DER, where the deletions are, word timing.

    python bench/score_meeting.py ES2004a out/ES2004a.json [--ami D:\\aa-bench\\ami\\manual]

- WER: the time-ordered reference words against every transcript word (untimed segment
  text included), after Whisper's English normaliser.
- cpWER: per-speaker word streams, best speaker mapping.
- DER: 10 ms frames, overlap scored, collar 0 and 0.25 s; against the reference
  segments and against the reference words (one speaker's words < 0.2 s apart joined:
  the "only_words" reference of the pyannote AMI benchmark).
- Deletions in overlap: a deleted reference word another speaker's word overlaps in time.

An excerpt of a meeting (its audio cut from START to END seconds, so its times start at 0)
is scored with `--window START END`: the reference words whose middle lies in the window and
the segments clipped to it, all moved back by START.
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from audioanalizer.evaluation import (
    align,
    cp_word_errors,
    diarization_errors,
    english_normalizer,
    merge_word_segments,
    word_errors,
)


def reference(ann: Path, meeting: str):
    """(timed words [(start, end, token, speaker)], segments [(start, end, speaker)])."""
    words, segs = [], []
    for path in sorted((ann / "words").glob(f"{meeting}.*.words.xml")):
        spk = path.name.split(".")[1]
        for el in ET.parse(path).getroot():
            if el.tag != "w" or el.get("punc") == "true" or not (el.text or "").strip():
                continue
            s, e = el.get("starttime"), el.get("endtime")
            if s is not None:
                words.append((float(s), float(e or s), el.text.strip(), spk))
    for path in sorted((ann / "segments").glob(f"{meeting}.*.segments.xml")):
        spk = path.name.split(".")[1]
        for el in ET.parse(path).getroot():
            s, e = el.get("transcriber_start"), el.get("transcriber_end")
            if s and e and float(e) > float(s):
                segs.append((float(s), float(e), spk))
    return sorted(words), sorted(segs)


def window(words, segs, start: float, end: float):
    """The reference of the excerpt [start, end): words by their middle, segments clipped, times from 0."""
    w = [(s - start, e - start, tok, spk) for s, e, tok, spk in words if start <= (s + e) / 2 < end]
    g = [(max(s, start) - start, min(e, end) - start, spk) for s, e, spk in segs if s < end and e > start]
    return w, [x for x in g if x[1] > x[0]]


def hypothesis(out: dict):
    """(start, end, text, speaker) per transcript word; untimed segments as one item."""
    items = []
    for seg in out["transcript"]["segments"]:
        if seg["words"]:
            items.extend((w["start_sec"], w["end_sec"], w["text"], seg["speaker_id"]) for w in seg["words"])
        elif seg["text"].strip():
            items.append((seg["start_sec"], seg["end_sec"], seg["text"], seg["speaker_id"]))
    return sorted(items, key=lambda x: (x[0], x[1]))


def tokens(items, norm):
    """Normalised tokens, each with its item's (start, end, speaker)."""
    out = []
    for s, e, text, spk in items:
        out.extend((s, e, tok, spk) for tok in norm(text).split())
    return out


def score(meeting: str, out: dict, ann: Path, norm, win: tuple[float, float] | None = None) -> dict:
    ref_words, ref_segs = reference(ann, meeting)
    if win:
        ref_words, ref_segs = window(ref_words, ref_segs, *win)
    R, H = tokens(ref_words, norm), tokens(hypothesis(out), norm)
    wer = word_errors([t[2] for t in R], [t[2] for t in H])
    ref_streams: dict[str, list[str]] = {}
    hyp_streams: dict[str, list[str]] = {}
    for _, _, tok, spk in R:
        ref_streams.setdefault(spk, []).append(tok)
    for _, _, tok, spk in H:
        hyp_streams.setdefault(spk or "?", []).append(tok)
    cp, _ = cp_word_errors(ref_streams, hyp_streams)

    hyp_segs = [(a["start_sec"], a["end_sec"], sp["id"]) for sp in out["speakers"]
                for a in sp["active_segments"]]
    word_ref = merge_word_segments([(s, e, spk) for s, e, _, spk in ref_words if e > s])
    ders = {f"{name}_c{c:g}": diarization_errors(ref, hyp_segs, collar=c)
            for name, ref in (("segments", ref_segs), ("words", word_ref)) for c in (0.0, 0.25)}

    ops = align([t[2] for t in R], [t[2] for t in H])
    starts = [t[0] for t in R]  # R is in time order

    def overlapped(k: int) -> bool:
        s, e, _, spk = R[k]
        lo, hi = bisect.bisect_left(starts, s - 15), bisect.bisect_right(starts, e)
        return any(R[j][3] != spk and R[j][0] < e and s < R[j][1] for j in range(lo, hi))

    dels = [i for op, i, _ in ops if op == "del"]
    errs = [H[j][0] - R[i][0] for op, i, j in ops if op == "ok"]
    abs_err = sorted(abs(x) for x in errs)
    return {
        "meeting": meeting,
        "window_sec": list(win) if win else None,
        "minutes": out["input"]["duration_sec"] / 60,
        "processing_min": out["analysis"]["processing_time_sec"] / 60,
        "wer": wer.rate, "wer_counts": wer.__dict__, "cpwer": cp.rate,
        "ref_speakers": len(ref_streams), "hyp_speakers": len(out["speakers"]),
        "der": {k: round(v.der, 4) for k, v in ders.items()},
        "der_parts_segments_c0.25": {"miss": ders["segments_c0.25"].miss / ders["segments_c0.25"].total,
                                     "false_alarm": ders["segments_c0.25"].false_alarm / ders["segments_c0.25"].total,
                                     "confusion": ders["segments_c0.25"].confusion / ders["segments_c0.25"].total},
        "deletions_in_overlap": sum(map(overlapped, dels)) / max(1, len(dels)),
        "overlap_deletions": sum(map(overlapped, dels)),
        "ref_words_in_overlap": sum(map(overlapped, range(len(R)))) / max(1, len(R)),
        "word_start_error_ms": {"median": 1000 * abs_err[len(abs_err) // 2] if abs_err else None,
                                "mean_signed": 1000 * statistics.mean(errs) if errs else None},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("meeting")
    ap.add_argument("json", type=Path)
    ap.add_argument("--ami", type=Path, default=Path(r"D:\aa-bench\ami\manual"))
    ap.add_argument("--models-dir", type=Path, default=Path(r"D:\aa-models"))
    ap.add_argument("--window", type=float, nargs=2, metavar=("START", "END"),
                    help="the JSON is of the excerpt START-END s of the meeting")
    args = ap.parse_args(argv)
    out = json.loads(args.json.read_text(encoding="utf-8"))
    res = score(args.meeting, out, args.ami, english_normalizer(args.models_dir),
                tuple(args.window) if args.window else None)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
