"""Score Whisper (optionally with a LoRA adapter folded in) on a cv_prepare.py test set, with
the pipeline's own decoder (stt_models.Whisper: beam search, temperature fallback, the
subtitle-credit filter), so the numbers are what AudioAnalizer would produce for these clips.

Units: words, or characters for ja / zh / ko / th and the like (evaluation.text.scoring_units);
English uses Whisper's English normaliser.

Output folder: utts.tsv (path, ref, hyp, units, sub, del, ins), summary.json (error rate with a
95 % bootstrap interval, clips, seconds, decode speed, model, adapter).

    python scripts/finetune/whisper_eval.py --data D:/aa-train/data/cv27/ka --out D:/aa-train/eval/ka-base \
        --models-dir D:/aa-models [--adapter D:/aa-train/runs/ka-r32/adapter_final.pt] [--limit 500]

Compare two outputs on the same clips (paired bootstrap of the difference):

    python scripts/finetune/whisper_eval.py --compare D:/aa-train/eval/ka-base D:/aa-train/eval/ka-r32

Score an output again from its stored ref / hyp with the current scoring units (after a scoring
change; no decoding). The old counts stay in utts.before_rescore.tsv and summary["before_rescore"];
rescored.json says what changed:

    python scripts/finetune/whisper_eval.py --rescore D:/aa-train/eval/ta-base
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def compare(a: Path, b: Path) -> None:
    from audioanalizer.evaluation.metrics import Errors, paired_rate_difference_ci

    def load(p: Path) -> dict[str, Errors]:
        with open(p / "utts.tsv", encoding="utf-8") as f:
            return {r["path"]: Errors(int(r["units"]), int(r["sub"]), int(r["del"]), int(r["ins"]))
                    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}

    ea, eb = load(a), load(b)
    keys = sorted(set(ea) & set(eb))
    diff, lo, hi = paired_rate_difference_ci([ea[k] for k in keys], [eb[k] for k in keys])
    ra = Errors.sum([ea[k] for k in keys]).rate
    rb = Errors.sum([eb[k] for k in keys]).rate
    out = {"a": str(a), "b": str(b), "clips": len(keys), "rate_a": round(ra, 4), "rate_b": round(rb, 4),
           "diff_b_minus_a": round(diff, 4), "ci95": [round(lo, 4), round(hi, 4)],
           "relative_change": round((rb - ra) / ra, 4) if ra else None}
    print(json.dumps(out, indent=1))
    (b / f"compare_vs_{a.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def write_utts(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", quoting=csv.QUOTE_NONE,
                           escapechar="\\")
        w.writeheader()
        for row in rows:
            row = {k: (str(v).replace("\t", " ").replace("\n", " ") if isinstance(v, str) else v)
                   for k, v in row.items()}
            w.writerow(row)


def rescore(out: Path, models_dir: Path) -> dict:
    """out's utts.tsv and summary.json scored again from the stored ref / hyp (see the module doc)."""
    from audioanalizer.evaluation.metrics import Errors, bootstrap_rate_ci, word_errors
    from audioanalizer.evaluation.text import english_normalizer, scoring_units

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    lang = summary["whisper_lang"]
    eng = english_normalizer(models_dir) if lang == "en" else None
    with open(out / "utts.tsv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
    errs, changed = [], 0
    for r in rows:
        e = word_errors(scoring_units(r["ref"], lang, eng), scoring_units(r["hyp"], lang, eng))
        new = {"units": e.ref, "sub": e.sub, "del": e.dele, "ins": e.ins}
        changed += any(int(r[k]) != v for k, v in new.items())
        r.update(new)
        errs.append(e)
    keys = ("rate", "ci95", "sub", "del", "ins", "ref_units")
    before = summary.get("before_rescore") or {k: summary[k] for k in keys}
    if not (out / "utts.before_rescore.tsv").exists():
        (out / "utts.tsv").replace(out / "utts.before_rescore.tsv")
    write_utts(out / "utts.tsv", rows)
    tot = Errors.sum(errs)
    lo, hi = bootstrap_rate_ci(errs)
    summary.update({"rate": round(tot.rate, 4), "ci95": [round(lo, 4), round(hi, 4)], "sub": tot.sub,
                    "del": tot.dele, "ins": tot.ins, "ref_units": tot.ref, "before_rescore": before})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "clips": len(rows), "clips_changed": changed,
              "before": before, "after": {k: summary[k] for k in keys}}
    (out / "rescored.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BASE_OUT", "NEW_OUT"))
    ap.add_argument("--rescore", type=Path, metavar="OUT")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--base", default="openai/whisper-large-v3")
    ap.add_argument("--models-dir", type=Path, default=Path("D:/aa-models"))
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if args.rescore:
        rescore(args.rescore, args.models_dir)
        return
    if not (args.data and args.out):
        ap.error("--data and --out are needed (or --compare, --rescore)")

    from whisper_lora import decode_mp3, read_manifest, whisper_lang

    from audioanalizer.evaluation.metrics import Errors, bootstrap_rate_ci, word_errors
    from audioanalizer.evaluation.text import english_normalizer, scoring_units
    from audioanalizer.pipeline.stages import stt_models as M

    stats = json.loads((args.data / "stats.json").read_text(encoding="utf-8"))
    lang = whisper_lang(stats["locale"])
    recs = read_manifest(args.data / f"{args.split}.jsonl")
    if args.limit:
        recs = recs[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = M.Whisper.load(args.base, device=args.device, cache_dir=args.models_dir / "hub", offline=True)
    adapter_cfg = None
    if args.adapter:
        import lora
        adapter_cfg = lora.merge_adapter_file(model.model, args.adapter)
        model.model.eval()
    load_s = time.time() - t0
    eng = english_normalizer(args.models_dir) if lang == "en" else None

    rows, errs = [], []
    secs = 0.0
    t1 = time.time()
    for i, r in enumerate(recs):
        audio = decode_mp3(args.data / r["path"])
        secs += len(audio) / 16000
        out = model.transcribe(audio, 16000, language=lang, beam_size=args.beam, keywords=[],
                               word_timestamps=False)
        out = M.strip_whisper_fillers(out)
        ref_u = scoring_units(r["text"], lang, eng)
        hyp_u = scoring_units(out.text, lang, eng)
        e = word_errors(ref_u, hyp_u)
        errs.append(e)
        rows.append({"path": r["path"], "ref": r["text"], "hyp": out.text.strip(), "units": e.ref,
                     "sub": e.sub, "del": e.dele, "ins": e.ins})
        if (i + 1) % 50 == 0:
            print(f"{time.strftime('%H:%M:%S')} {i + 1}/{len(recs)} running rate {Errors.sum(errs).rate:.4f}", flush=True)
    dec_s = time.time() - t1
    write_utts(args.out / "utts.tsv", rows)
    tot = Errors.sum(errs)
    lo, hi = bootstrap_rate_ci(errs)
    unit = "cer" if lang in {"ja", "zh", "ko", "th", "yue", "lo", "my", "km"} else "wer"
    summary = {"locale": stats["locale"], "whisper_lang": lang, "split": args.split, "clips": len(recs),
               "audio_hours": round(secs / 3600, 3), "unit": unit, "rate": round(tot.rate, 4),
               "ci95": [round(lo, 4), round(hi, 4)], "sub": tot.sub, "del": tot.dele, "ins": tot.ins,
               "ref_units": tot.ref, "base": args.base, "adapter": str(args.adapter) if args.adapter else None,
               "adapter_config": adapter_cfg, "beam": args.beam, "load_s": round(load_s, 1),
               "decode_x_realtime": round(secs / dec_s, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "data": str(args.data)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
