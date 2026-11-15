"""Fold a LoRA adapter (whisper_lora.py's adapter_final.pt) into Whisper and save a plain Hugging Face model
folder that the pipeline can use as stt.per_language_models[<lang>] (written 2026-11-13).

The folder holds config.json, generation_config.json, model.safetensors (float16 by default), the tokenizer
and feature-extractor files of the base, and FINETUNED.md (adapter, its config, the training run's numbers).

    python scripts/finetune/lora_export.py --adapter D:/aa-train/runs/pilot-ka-r32/adapter_final.pt
        --out D:/aa-models/finetuned/whisper-large-v3-ka-pilot --models-dir D:/aa-models

Then, in the pipeline config:  stt: {per_language_models: {ka: D:/aa-models/finetuned/whisper-large-v3-ka-pilot}}
--check N decodes N test clips with the saved folder and with base + adapter, and fails if any text differs.
--if-better FILE (a whisper_eval.py --compare output, base vs this adapter) exports only when the adapter is
significantly better: the upper end of the 95 % interval of (adapter - base) error rate is below 0. Otherwise it
prints why and exits 0, so no 3 GB folder is written for an adapter that is not used (2026-11-13).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora  # noqa: E402


def load(base: str, kw: dict, dtype) -> WhisperForConditionalGeneration:
    return WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="openai/whisper-large-v3")
    ap.add_argument("--models-dir", type=Path, default=None, help="folder with hub/ (HF cache)")
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--check", type=int, default=0, help="decode this many test clips both ways")
    ap.add_argument("--data", type=Path, help="cv_prepare locale folder for --check")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--if-better", type=Path, help="compare JSON; export only if significantly better")
    args = ap.parse_args()
    if args.if_better:
        c = json.loads(args.if_better.read_text(encoding="utf-8"))
        hi = c["ci95"][1]
        print(f"compare {args.if_better}: base {c['rate_a']}, adapter {c['rate_b']}, diff {c['diff_b_minus_a']}, "
              f"95 % CI {c['ci95']}")
        if not hi < 0:
            print("not significantly better than the base: no export")
            return
    if (args.out / "model.safetensors").exists() and not args.force:
        print(f"{args.out} exists (use --force)")
        return
    kw = {"cache_dir": str(args.models_dir / "hub"), "local_files_only": True} if args.models_dir else {}
    t0 = time.time()
    model = load(args.base, kw, torch.float32)            # merge in float32, then cast
    cfg = lora.merge_adapter_file(model, args.adapter)   # the ForConditionalGeneration (inject uses .model)
    model = model.to(getattr(torch, args.dtype))
    tmp = args.out.with_name(args.out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    WhisperFeatureExtractor.from_pretrained(args.base, **kw).save_pretrained(tmp)
    WhisperTokenizer.from_pretrained(args.base, **kw).save_pretrained(tmp)
    run = args.adapter.parent
    extra = {}
    for name in ("metrics.jsonl",):
        p = run / name
        if p.exists():
            finals = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if '"final"' in x]
            if finals:
                extra["final"] = finals[-1]
    (tmp / "FINETUNED.md").write_text(
        "# Whisper fine-tune (LoRA folded in)\n\n"
        f"- base: {args.base}\n- adapter: {args.adapter}\n- adapter config: {json.dumps(cfg)}\n"
        f"- training final: {json.dumps(extra.get('final'))}\n- dtype: {args.dtype}\n"
        f"- written: {time.strftime('%Y-%m-%d %H:%M:%S')} by scripts/finetune/lora_export.py\n",
        encoding="utf-8")
    if args.out.exists():
        shutil.rmtree(args.out)
    tmp.rename(args.out)
    print(f"saved {args.out} in {time.time() - t0:.0f} s")
    if args.check:
        check(args, kw)


def check(args, kw) -> None:
    import miniaudio
    import numpy as np

    rows = [json.loads(x) for x in (args.data / "test.jsonl").read_text(encoding="utf-8").splitlines()[: args.check]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    fe = WhisperFeatureExtractor.from_pretrained(args.base, **kw)
    tok = WhisperTokenizer.from_pretrained(args.base, **kw)
    lang = rows[0]["locale"].split("-")[0]

    def decode_all(model) -> list[str]:
        out = []
        for r in rows:
            d = miniaudio.decode_file(str(args.data / r["path"]), output_format=miniaudio.SampleFormat.FLOAT32,
                                      nchannels=1, sample_rate=16000)
            a = np.frombuffer(d.samples, dtype=np.float32)
            x = fe(a, sampling_rate=16000, return_tensors="pt").input_features.to(dev, dt)
            with torch.no_grad():
                ids = model.generate(x, language=lang, task="transcribe", num_beams=1, max_new_tokens=200)
            out.append(tok.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return out

    # the pipeline's own loader (stt.per_language_models): processor + model from the folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from audioanalizer.pipeline.stages import stt_models as M
    w = M.Whisper.load(str(args.out), device=dev, cache_dir=(args.models_dir or Path(".")) / "hub", offline=True)
    print("pipeline loader: ok,", type(w.model).__name__)
    del w
    if dev == "cuda":
        torch.cuda.empty_cache()
    a = WhisperForConditionalGeneration.from_pretrained(str(args.out), dtype=dt).to(dev).eval()
    ta = decode_all(a)
    del a
    if dev == "cuda":
        torch.cuda.empty_cache()
    b = load(args.base, kw, torch.float32)
    lora.merge_adapter_file(b, args.adapter)
    b = b.to(dev, dt).eval()
    tb = decode_all(b)
    same = sum(x == y for x, y in zip(ta, tb))
    print(json.dumps({"check_clips": len(rows), "identical": same, "examples": list(zip(ta, tb))[:3]},
                     ensure_ascii=False, indent=1))
    if same != len(rows):
        sys.exit(f"check failed: {len(rows) - same} of {len(rows)} decodings differ")


if __name__ == "__main__":
    main()
