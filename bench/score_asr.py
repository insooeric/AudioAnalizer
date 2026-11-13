"""Score bench/run_asr.py outputs: corpus WER (CER for ja / zh / ko / th) with a bootstrap
95 % interval, substitutions / deletions / insertions, failures.

    python bench/score_asr.py out/*.jsonl [--models-dir D:\\aa-models] [--worst 5]

    python bench/score_asr.py out/ls_clean_pipeline.jsonl out/ls_clean_scribe.jsonl --paired
    python bench/score_asr.py out/mix_es_vox_pipeline.jsonl --language en

--paired: every file against the first, on the utterances both have, with a bootstrap
interval of the difference (the utterances resampled together). A noisy copy
(run_asr --noise) is paired with its clean original. --language: only the utterances in
that language (one side of a run_asr mix: file). --read-once: only the utterances whose
sentence is read once in their session. FLEURS has several recordings of each sentence and
the sample keeps them in order, so about a quarter of the utterances are a sentence read
again right after itself; a model given both readings in one 30 s window writes it once,
and which utterances lose their text depends on where the chunks are cut.

"session" is the corpus rate over each session's utterances joined in order: blind to
which utterance a word was given to (a chunk the aligner could not time goes to one
utterance whole), so it measures the transcript alone. A large gap between the two
columns means words were misassigned, not misrecognised.

English uses Whisper's English normaliser (needs transformers and, for the spelling
table, the Whisper large-v3 snapshot in the models dir); other languages the basic rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from audioanalizer.evaluation import (
    Errors,
    bootstrap_rate_ci,
    paired_rate_difference_ci,
    scoring_units,
    word_errors,
)
from audioanalizer.evaluation.text import CHARACTER_LANGUAGES


def read_records(path: Path, language: str | None = None, read_once: bool = False) -> list[dict]:
    """The file's utterance records, in file order; only `language`'s when given; with
    `read_once`, only those whose sentence (a FLEURS id's part before ":") no other
    utterance of their session reads."""
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in recs if language is None or r["language"] == language]
    if read_once:
        n = Counter((r.get("session"), sentence_id(r["id"])) for r in recs)
        recs = [r for r in recs if n[(r.get("session"), sentence_id(r["id"]))] == 1]
    return recs


def sentence_id(uid: str) -> str:
    """The sentence an utterance reads: FLEURS ids are <sentence id>:<file>; others are their own."""
    head, sep, _rest = clean_id(uid).partition(":")
    return head if sep else uid


def per_utterance(path: Path, english, language: str | None = None,
                  read_once: bool = False) -> dict[str, Errors]:
    """id -> Errors of every utterance with a non-empty reference."""
    out = {}
    for r in read_records(path, language, read_once):
        ref = scoring_units(r["reference"], r["language"], english)
        if ref:
            out[r["id"]] = word_errors(ref, scoring_units(r["hypothesis"], r["language"], english))
    return out


def clean_id(uid: str) -> str:
    """The utterance a noisy copy was made from (run_asr --noise ids end in @<noise><snr>)."""
    return uid.split("@")[0]


def paired(paths: list[Path], english, language: str | None = None,
           read_once: bool = False) -> None:
    base = {clean_id(k): v for k, v in per_utterance(paths[0], english, language, read_once).items()}
    print(f"against {paths[0].name}:")
    for path in paths[1:]:
        other = {clean_id(k): v
                 for k, v in per_utterance(path, english, language, read_once).items()}
        ids = sorted(set(base) & set(other))
        a, b = [base[i] for i in ids], [other[i] for i in ids]
        diff, lo, hi = paired_rate_difference_ci(a, b)
        print(f"  {path.name:40s} n={len(ids):4d}  {100 * Errors.sum(a).rate:6.2f}% -> "
              f"{100 * Errors.sum(b).rate:6.2f}%  difference {100 * diff:+6.2f} "
              f"[{100 * lo:+6.2f}, {100 * hi:+6.2f}]")


def session_errors(recs: list[dict], english) -> Errors:
    """Errors of each session's references and hypotheses joined in file order (the order
    run_asr.py writes them, the order they were spoken), summed over the sessions."""
    by: dict[object, list[dict]] = {}
    for r in recs:
        by.setdefault(r.get("session"), []).append(r)
    errs = []
    for rs in by.values():
        ref, hyp = [], []
        for r in rs:
            units = scoring_units(r["reference"], r["language"], english)
            if units:  # as in the per-utterance rate, utterances without a reference drop out
                ref.extend(units)
                hyp.extend(scoring_units(r["hypothesis"], r["language"], english))
        errs.append(word_errors(ref, hyp))
    return Errors.sum(errs)


def score_file(path: Path, english, language: str | None = None, read_once: bool = False) -> dict:
    recs = read_records(path, language, read_once)
    errs, worst = [], []
    for r in recs:
        ref = scoring_units(r["reference"], r["language"], english)
        if not ref:  # nothing to say (the leaderboard drops empty references too)
            continue
        e = word_errors(ref, scoring_units(r["hypothesis"], r["language"], english))
        errs.append(e)
        worst.append((e.total, r["id"], r["reference"], r["hypothesis"]))
    total = Errors.sum(errs)
    lo, hi = bootstrap_rate_ci(errs)
    langs = sorted({r["language"] for r in recs})
    models: dict[str, int] = {}
    for r in recs:
        for m in r["models"] or ["(none)"]:
            models[m] = models.get(m, 0) + 1
    return {
        "file": path.name, "n": len(errs), "unit": "CER" if set(langs) <= CHARACTER_LANGUAGES else "WER",
        "rate": total.rate, "ci": (lo, hi), "errors": total,
        "session_rate": session_errors(recs, english).rate,
        "hours": sum(r["duration_sec"] for r in recs) / 3600,
        "rtfx": sum(r["duration_sec"] for r in recs) / max(sum(r["sec"] for r in recs), 1e-9),
        "failed": sum(1 for r in recs if r["error"]), "empty": sum(1 for r in recs if not r["hypothesis"]),
        "models": models, "worst": sorted(worst, reverse=True),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--worst", type=int, default=0, help="print the N worst utterances")
    ap.add_argument("--json", type=Path, default=None, help="also write the table as JSON")
    ap.add_argument("--paired", action="store_true", help="compare every file with the first")
    ap.add_argument("--language", default=None, help="score only the utterances in this language")
    ap.add_argument("--read-once", action="store_true",
                    help="score only the utterances whose sentence is read once in their session")
    args = ap.parse_args(argv)
    try:
        from audioanalizer.evaluation import english_normalizer

        english = english_normalizer(args.models_dir)
    except ImportError:
        english = None
        print("transformers missing: English scored with the basic rules", file=sys.stderr)
    if args.paired:
        paired(args.files, english, args.language, args.read_once)
        return 0
    rows = [score_file(f, english, args.language, args.read_once) for f in args.files]
    print(f"{'file':40s} {'n':>5s} {'unit':4s} {'rate':>7s} {'95% CI':>15s} {'session':>7s} {'sub':>6s} "
          f"{'del':>6s} {'ins':>6s} {'hours':>6s} {'RTFx':>6s} fail empty")
    for r in rows:
        e = r["errors"]
        print(f"{r['file']:40s} {r['n']:5d} {r['unit']:4s} {100 * r['rate']:6.2f}% "
              f"[{100 * r['ci'][0]:5.2f}, {100 * r['ci'][1]:5.2f}] {100 * r['session_rate']:6.2f}% "
              f"{e.sub:6d} {e.dele:6d} {e.ins:6d} "
              f"{r['hours']:6.2f} {r['rtfx']:6.1f} {r['failed']:4d} {r['empty']:5d}  {r['models']}")
        for tot, uid, ref, hyp in r["worst"][: args.worst]:
            print(f"    {tot:3d} {uid}\n        ref: {ref}\n        hyp: {hyp}")
    if args.json:
        args.json.write_text(json.dumps([
            {k: (v.__dict__ if isinstance(v, Errors) else v) for k, v in r.items() if k != "worst"}
            for r in rows], indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
