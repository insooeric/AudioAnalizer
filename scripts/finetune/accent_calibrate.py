"""Temperature calibration of an accent classifier folder, as the pipeline uses it (docs/ACCENT_AFFECT_PLAN.md part A:
"calibration error before and after temperature scaling; below a confidence threshold the output abstains").
Runs on the second PC (GPU, or CPU); never on the laptop.

The pipeline classifies up to text.accent_max_windows windows of a speaker and averages softmax(30 x cosine / T)
(an x-vector head: softmax(log p / T)) over them. Here a speaker's dev / test clips (whole clips, cut as
ecapa_embed.py --crops full) stand in for the windows, so T is fitted on what the pipeline reports: the speaker's
pooled posterior. T is the value on a log grid (0.2 to 10) with the lowest negative log-likelihood of the
speakers' own labels on the dev split.

Report (test split, per speaker): accuracy, balanced accuracy, expected calibration error (15 equal-width bins of
the top probability) and the negative log-likelihood at T = 1 and at the fitted T; with --abstain p, the share of
speakers whose top probability reaches p (coverage) and the accuracy among them.

--write puts calibration.json into the model folder: {"temperature", "abstain_below", "source", "test"}; the
pipeline (audioanalizer.ecapa.read_calibration) then reports calibrated probabilities and "und" below the
threshold (text.accent_min_confidence overrides it).

    python scripts/finetune/accent_calibrate.py --model D:/aa-models/finetuned/accent-en-f3 \\
        --data D:/aa-train/data/cv27acc-all/en --locale en --write
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecapa_finetune import load_full, read_split
from ecapa_head import balanced_accuracy, log

AAM_SCALE = 30.0  # text_metrics._ACCENT_AAM_SCALE


def pooled(z: np.ndarray, groups: list[np.ndarray], temperature: float) -> np.ndarray:
    """Per speaker: the mean over their clips of softmax(z / T)."""
    out = np.zeros((len(groups), z.shape[1]))
    for k, ii in enumerate(groups):
        zz = z[ii] / temperature
        p = np.exp(zz - zz.max(axis=1, keepdims=True))
        out[k] = (p / p.sum(axis=1, keepdims=True)).mean(axis=0)
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(float((pred[m] == y[m]).mean()) - float(conf[m].mean()))
    return float(total)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def block(p: np.ndarray, y: np.ndarray, abstain: float) -> dict:
    pred, conf = p.argmax(axis=1), p.max(axis=1)
    kept = conf >= abstain
    return {"speakers": len(y), "accuracy": round(float((pred == y).mean()), 4),
            "balanced_accuracy": round(balanced_accuracy(y, pred), 4), "ece": round(ece(p, y), 4),
            "nll": round(nll(p, y), 4), "mean_top_probability": round(float(conf.mean()), 4),
            "abstain_below": abstain, "coverage": round(float(kept.mean()), 4),
            "accuracy_kept": round(float((pred[kept] == y[kept]).mean()), 4) if kept.any() else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="an accent model folder (an export)")
    ap.add_argument("--data", type=Path, required=True, help="its cv_accent_subset.py folder (dev and test)")
    ap.add_argument("--locale", default="en")
    ap.add_argument("--models-dir", type=Path, default=Path("D:/aa-models"))
    ap.add_argument("--abstain", type=float, default=0.5, help="abstain_below written with --write")
    ap.add_argument("--max-sec", type=float, default=10.0)
    ap.add_argument("--min-sec", type=float, default=0.75)
    ap.add_argument("--quantum", type=float, default=0.25)
    ap.add_argument("--trim-db", type=float, default=35.0)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write", action="store_true", help="write calibration.json into --model")
    args = ap.parse_args()

    import torch

    from audioanalizer.ecapa import CALIBRATION_FILE, load_classifier

    t0 = time.time()
    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    clf = load_classifier(str(args.model), args.models_dir, dev)
    labels = [str(lab) for lab in clf.labels]
    cosine = clf.output_kind == "cosine"
    out: dict = {"model": str(args.model), "data": str(args.data), "locale": args.locale, "labels": labels}
    z_by, y_by, groups_by = {}, {}, {}
    for split in ("dev", "test"):
        recs, y = read_split(args.data, split, labels, None, args.locale)
        wavs = load_full(args.data, recs, args.max_sec, args.quantum, args.min_sec, args.trim_db, args.workers)
        z = np.zeros((len(wavs), len(labels)))
        by_len: dict[int, list[int]] = defaultdict(list)
        for i, w in enumerate(wavs):
            by_len[len(w)].append(i)
        with torch.no_grad():
            for _n, ii in sorted(by_len.items()):
                for b in range(0, len(ii), args.eval_batch):
                    kk = ii[b: b + args.eval_batch]
                    o, _s, _i, _l = clf.classify_batch(torch.from_numpy(np.stack([wavs[k] for k in kk])))
                    z[kk] = o.float().cpu().numpy().reshape(len(kk), -1)
        if cosine:
            z = AAM_SCALE * z
        spk: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(recs):
            spk[r["spk"]].append(i)
        groups = [np.array(v) for v in spk.values()]
        z_by[split], groups_by[split] = z, groups
        y_by[split] = np.array([int(y[g[0]]) for g in groups])
        log(f"{split}: {len(recs)} clips, {len(groups)} speakers ({time.time() - t0:.0f} s)")

    grid = np.exp(np.linspace(np.log(0.2), np.log(10.0), 200))
    dev_nll = [nll(pooled(z_by["dev"], groups_by["dev"], t), y_by["dev"]) for t in grid]
    temperature = float(grid[int(np.argmin(dev_nll))])
    log(f"temperature {temperature:.3f} (dev NLL {min(dev_nll):.4f}; at T = 1 "
        f"{nll(pooled(z_by['dev'], groups_by['dev'], 1.0), y_by['dev']):.4f})")
    for split in ("dev", "test"):
        out[split] = {
            "uncalibrated": block(pooled(z_by[split], groups_by[split], 1.0), y_by[split], args.abstain),
            "calibrated": block(pooled(z_by[split], groups_by[split], temperature), y_by[split], args.abstain),
        }
        log(f"{split} per speaker: {json.dumps(out[split])}")
    out["temperature"] = round(temperature, 4)
    out["seconds"] = round(time.time() - t0)
    rep = args.model / "calibration_report.json"
    rep.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.write:
        cal = {"temperature": round(temperature, 4), "abstain_below": args.abstain,
               "source": f"Common Voice 27 {args.locale} held-out speakers, {args.data.name} dev split "
                         f"({len(y_by['dev'])} speakers)",
               "test": out["test"]["calibrated"], "created": time.strftime("%Y-%m-%d")}
        (args.model / CALIBRATION_FILE).write_text(json.dumps(cal, indent=1), encoding="utf-8")
        chk = load_classifier(str(args.model), args.models_dir, "cpu")
        log(f"wrote {args.model / CALIBRATION_FILE}; reloads with {chk.calibration}")
    log(f"report: {rep}")


if __name__ == "__main__":
    main()
