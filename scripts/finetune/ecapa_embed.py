"""ECAPA embeddings of Common Voice clips (cv_prepare.py folders), for training language-ID and
accent heads (ecapa_head.py). Runs on the MSI; never on the laptop.

For every selected clip, leading and trailing silence is trimmed (frame energy more than
--trim-db below the clip's loudest frame), then one or more crops are cut, as --crops says:

- "3"     a fixed 3 s crop at a random place (the whole clip when it is shorter);
- "1-2"   a crop of random length between 1 and 2 s;
- "full"  the whole trimmed clip, at most --max-sec.

Crop lengths are rounded down to a multiple of --quantum seconds and crops of one length are
batched together, so a batch never holds padding: every embedding is what the pipeline would
get for that piece of audio on its own (language_id classifies windows of at most 3 s,
accent ID windows of up to 10 s).

Output, per locale and split, in OUT/<locale>/:
- <split>.npz: emb (float16 [N, D], the embedding model's output), out (float16 [N, C], the
  model's own classifier output for the crop: log-posteriors or cosine scores), crop (int8,
  index into --crops), sec (float32, crop length);
- <split>.jsonl: one line per row, {"path", "spk", "gender", "age", "accents", "variant",
  "locale", "crop"} (spk: cv_prepare's shortened client_id, used only to keep splits
  speaker-disjoint and to pool per speaker);
- info.json: model, labels, settings, counts.
A (locale, split) whose npz exists is skipped (--force to redo).

Rows: the first --max-<split> clips of each split file (cv_prepare writes train in speaker
round-robin order, so a prefix spreads over speakers). --require-field accents keeps only
clips whose accents field is filled.

    python scripts/finetune/ecapa_embed.py --data D:/aa-train/data/cv27/ko --out D:/aa-train/emb/vox \
        --model speechbrain/lang-id-voxlingua107-ecapa --crops 3,1-2
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SR = 16000


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def decode(path: Path) -> np.ndarray:
    import miniaudio
    d = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32,
                              nchannels=1, sample_rate=SR)
    return np.frombuffer(d.samples, dtype=np.float32).copy()


def trim(x: np.ndarray, db: float, frame: int = 400) -> np.ndarray:
    """x without its leading and trailing frames (25 ms) quieter than `db` below the loudest."""
    n = len(x) // frame
    if n < 2:
        return x
    e = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12
    lvl = 10 * np.log10(e)
    keep = np.nonzero(lvl >= lvl.max() - db)[0]
    if not len(keep):
        return x
    return x[keep[0] * frame: (keep[-1] + 1) * frame]


def parse_crops(spec: str) -> list[tuple[str, float, float]]:
    out = []
    for s in spec.split(","):
        s = s.strip()
        if s == "full":
            out.append(("full", 0.0, 0.0))
        elif "-" in s:
            lo, hi = (float(v) for v in s.split("-"))
            out.append(("range", lo, hi))
        else:
            out.append(("fixed", float(s), float(s)))
    return out


def cut(x: np.ndarray, kind: str, lo: float, hi: float, max_sec: float, quantum: float,
        min_sec: float, rng: random.Random) -> np.ndarray | None:
    have = len(x) / SR
    want = {"full": min(have, max_sec), "fixed": min(have, lo),
            "range": min(have, rng.uniform(lo, hi))}[kind]
    want = np.floor(want / quantum + 1e-6) * quantum
    if want < min_sec:
        return None
    n = int(round(want * SR))
    start = rng.randint(0, len(x) - n) if len(x) > n else 0
    return x[start: start + n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, action="append", required=True,
                    help="a cv_prepare.py locale folder (repeat)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="speechbrain/lang-id-voxlingua107-ecapa")
    ap.add_argument("--models-dir", type=Path, default=Path("D:/aa-models"))
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--max-dev", type=int, default=400)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--crops", default="3,1-2")
    ap.add_argument("--max-sec", type=float, default=10.0)
    ap.add_argument("--min-sec", type=float, default=0.75)
    ap.add_argument("--quantum", type=float, default=0.25)
    ap.add_argument("--trim-db", type=float, default=35.0)
    ap.add_argument("--require-field", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=2000, help="clips decoded at a time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch

    from audioanalizer.ecapa import load_classifier

    crops = parse_crops(args.crops)
    t0 = time.time()
    clf = load_classifier(args.model, args.models_dir, args.device)
    labels = [str(lab) for lab in clf.labels]
    log(f"{args.model}: {len(labels)} classes, output {clf.output_kind}, loaded in {time.time() - t0:.0f} s")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.json").write_text(json.dumps({"model": args.model, "labels": labels,
                                                      "output_kind": clf.output_kind}, ensure_ascii=False,
                                                     indent=0), encoding="utf-8")

    for data in args.data:
        stats = json.loads((data / "stats.json").read_text(encoding="utf-8"))
        locale = stats["locale"]
        dest = args.out / locale
        dest.mkdir(parents=True, exist_ok=True)
        info_path = dest / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        info.update({"model": args.model, "data": str(data), "crops": args.crops, "max_sec": args.max_sec,
                     "quantum": args.quantum, "trim_db": args.trim_db, "seed": args.seed,
                     "require_field": args.require_field})
        info.setdefault("splits", {})
        for split in args.splits.split(","):
            if (dest / f"{split}.npz").is_file() and not args.force:
                log(f"{locale} {split}: exists, skipped")
                continue
            path = data / f"{split}.jsonl"
            with open(path, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f if line.strip()]
            if args.require_field:
                recs = [r for r in recs if (r.get(args.require_field) or "").strip()]
            cap = {"train": args.max_train, "dev": args.max_dev, "test": args.max_test}.get(split, 0)
            if cap:
                recs = recs[:cap]
            if not recs:
                log(f"{locale} {split}: no clips, skipped")
                continue
            rng = random.Random(f"{args.seed}-{locale}-{split}")
            rows: list[tuple[int, int, float]] = []  # (record, crop index, seconds), in output order
            embs: list[np.ndarray] = []
            outs: list[np.ndarray] = []
            dec_s = enc_s = 0.0
            # chunks of records, so memory stays bounded however many clips are asked for
            with ThreadPoolExecutor(args.workers) as pool:
                for c0 in range(0, len(recs), args.chunk):
                    chunk = list(range(c0, min(c0 + args.chunk, len(recs))))
                    t1 = time.time()
                    audio = list(pool.map(lambda i: decode(data / recs[i]["path"]), chunk))
                    dec_s += time.time() - t1
                    pieces: list[tuple[int, int, np.ndarray]] = []  # (record, crop index, samples)
                    for i, x in zip(chunk, audio):
                        x = trim(x, args.trim_db)
                        for c, (kind, lo, hi) in enumerate(crops):
                            y = cut(x, kind, lo, hi, args.max_sec, args.quantum, args.min_sec, rng)
                            if y is not None:
                                pieces.append((i, c, y))
                    del audio
                    by_len: dict[int, list[int]] = defaultdict(list)
                    for k, (_i, _c, y) in enumerate(pieces):
                        by_len[len(y)].append(k)
                    t2 = time.time()
                    with torch.no_grad():
                        for _n, ks in sorted(by_len.items()):
                            for b in range(0, len(ks), args.batch):
                                kk = ks[b: b + args.batch]
                                wav = torch.from_numpy(np.stack([pieces[k][2] for k in kk]))
                                e = clf.encode_batch(wav)
                                o = clf.mods["classifier"](e).squeeze(1)
                                embs.append(e.squeeze(1).float().cpu().numpy().astype(np.float16))
                                outs.append(o.float().cpu().numpy().astype(np.float16))
                                rows += [(pieces[k][0], pieces[k][1], len(pieces[k][2]) / SR) for k in kk]
                    enc_s += time.time() - t2
                    if len(recs) > args.chunk:
                        log(f"{locale} {split}: {chunk[-1] + 1}/{len(recs)} clips")
            secs = np.array([r[2] for r in rows], dtype=np.float32)
            np.savez(dest / f"{split}.npz.part.npz", emb=np.concatenate(embs), out=np.concatenate(outs),
                     crop=np.array([r[1] for r in rows], dtype=np.int8), sec=secs)
            with open(dest / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for i, c, _s in rows:
                    r = recs[i]
                    f.write(json.dumps({"path": r["path"], "spk": r["spk"], "gender": r.get("gender", ""),
                                        "age": r.get("age", ""), "accents": r.get("accents", ""),
                                        "variant": r.get("variant", ""), "locale": r.get("locale", locale),
                                        "crop": c}, ensure_ascii=False) + "\n")
            (dest / f"{split}.npz.part.npz").replace(dest / f"{split}.npz")
            pieces = rows
            info["splits"][split] = {"clips": len(recs), "rows": len(pieces), "audio_hours": round(float(secs.sum()) / 3600, 3),
                                     "decode_s": round(dec_s, 1), "encode_s": round(enc_s, 1),
                                     "speakers": len({r["spk"] for r in recs}), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            info_path.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
            log(f"{locale} {split}: {len(recs)} clips -> {len(pieces)} crops, decode {dec_s:.0f} s, "
                f"encode {enc_s:.0f} s ({secs.sum() / max(enc_s, 1e-6):.0f}x realtime)")


if __name__ == "__main__":
    main()
