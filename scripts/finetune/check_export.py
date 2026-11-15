"""Check that an exported ECAPA head folder loads the way the pipeline loads it, and compare it with the
original model on a few test clips (written 2026-11-13).

The pipeline takes a local folder as language_id.model (or text.accent_model): audioanalizer.ecapa.load_classifier
resolves a directory with hyperparams.yaml directly. This script loads both models with that function and prints
the top label of each for N clips per locale of a cv_prepare test split.

  python scripts/finetune/check_export.py --export D:/aa-models/finetuned/lid-a4 --models-dir D:/aa-models
      --data D:/aa-train/data/cv27/it --data D:/aa-train/data/cv27/ko -n 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import miniaudio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from audioanalizer.ecapa import load_classifier  # noqa: E402


def decode(path: Path, max_sec: float) -> np.ndarray:
    d = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=16000)
    a = np.frombuffer(d.samples, dtype=np.float32)
    return a[: int(max_sec * 16000)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--original", default="speechbrain/lang-id-voxlingua107-ecapa")
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, action="append", required=True)
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--max-sec", type=float, default=3.0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    new = load_classifier(str(args.export), args.models_dir, device=dev)
    old = load_classifier(args.original, args.models_dir, device=dev)
    res = {}
    for d in args.data:
        rows = [json.loads(x) for x in (d / "test.jsonl").read_text(encoding="utf-8").splitlines()[: args.n]]
        hit = {"original": 0, "export": 0}
        for r in rows:
            wav = torch.from_numpy(decode(d / r["path"], args.max_sec))[None].to(dev)
            for name, m in (("original", old), ("export", new)):
                lab = m.classify_batch(wav)[3][0]
                hit[name] += str(lab).split(":")[0].strip() == r["locale"].split("-")[0]
        res[d.name] = {k: f"{v}/{len(rows)}" for k, v in hit.items()}
    print(json.dumps({"export": str(args.export), "device": dev, "top1_by_locale": res}, indent=1))


if __name__ == "__main__":
    main()
