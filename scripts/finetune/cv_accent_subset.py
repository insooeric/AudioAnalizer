"""Accent subset of one Common Voice locale for the accent classifiers (ecapa_finetune.py; for English also
ecapa_embed.py, then ecapa_head.py --task accent).

Why: the cv_prepare.py subset of English (150 h, official dev/test) has few clips with an accents field
(2026-11-13: train 25,254 of 95,841, dev 299 of 3000, test 733 of 8000), and not all of those map to one of the 16
CommonAccent labels, so most accents would get a handful of test clips. This script draws its own speaker-disjoint
split from every validated clip whose accents field maps to exactly one label (ecapa_head.accent_label; --locale
fr / de / es use that locale's new label set, ecapa_head.ACCENT_RULES_BY_LOCALE, docs/ACCENT_AFFECT_PLAN.md part A):

- each speaker gets the label most of their clips have; their clips with another label are dropped;
- per label, speakers are shuffled (seed); speakers of the official dev/test sets come first, because they may not
  go to train (no speaker of any Common Voice test set is in a train set here or in cv_prepare.py). Speakers are
  taken for test until it has --test-per-label clips or a fifth of the label's speakers, then for dev
  (--dev-per-label, a tenth); the rest go to train, at most --train-per-label clips per label. Official dev/test
  speakers left over are dropped. A label with fewer than 3 speakers gets no test, fewer than 5 no dev; a label with
  fewer than --min-speakers speakers is left out altogether;
- at most --per-speaker clips per speaker in train and a third of that in dev and test, so heavy contributors do
  not dominate;
- the split files are in speaker round-robin order (cv_prepare.round_robin).

--eval-from DIR takes dev and test from an earlier run's DIR/dev.jsonl and DIR/test.jsonl (the same clips, in the
same order), so results stay comparable with that run; every other speaker may go to train (still never an
official dev/test speaker), at most --train-per-label clips per label (a large value: every speaker).

Output, in OUT/ (same format as cv_prepare.py, so ecapa_embed.py reads it; stats.json says locale "en", so the
embeddings land in <emb>/<locale>/): clips/*.mp3, train.jsonl, dev.jsonl, test.jsonl, stats.json (clips and
speakers per label and split).

    python scripts/finetune/cv_accent_subset.py E:/commonvoice/_partial/cv-corpus-27.0-2026-09-11-en.partial-66GB.tar.gz \
        --present D:/aa-train/data/cv27/en/present_clips.txt --out D:/aa-train/data/cv27acc/en
    python scripts/finetune/cv_accent_subset.py <same archive> --present <same> --out D:/aa-train/data/cv27acc-all/en \
        --eval-from D:/aa-train/data/cv27acc/en --train-per-label 1000000
    python scripts/finetune/cv_accent_subset.py E:/commonvoice/cv-corpus-27.0-2026-09-11-fr.tar.gz --locale fr \
        --min-speakers 25 --out D:/aa-train/data/cv27acc/fr
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv_prepare as cvp  # noqa: E402
from ecapa_head import accent_label  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--present", type=Path, help="present_clips.txt of a partial archive (cv_prepare.py --partial)")
    ap.add_argument("--test-per-label", type=int, default=600)
    ap.add_argument("--dev-per-label", type=int, default=200)
    ap.add_argument("--train-per-label", type=int, default=6000)
    ap.add_argument("--per-speaker", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--locale", default="en", help="en (CommonAccent labels) or fr / de / es (new label sets)")
    ap.add_argument("--min-speakers", type=int, default=1, help="labels with fewer speakers are left out")
    ap.add_argument("--eval-from", type=Path, help="reuse dev.jsonl and test.jsonl of this earlier output folder")
    args = ap.parse_args()

    t0 = time.time()
    tables, top = cvp.read_tables(args.archive)
    if top.rsplit("/", 1)[-1] != args.locale:
        raise SystemExit(f"{args.archive.name}: locale {top} is not {args.locale}")
    present = set(args.present.read_text(encoding="utf-8").split()) if args.present else None
    dur_ms = {r["clip"]: int(r["duration[ms]"]) for r in cvp.rows(tables["clip_durations.tsv"])}
    official = {r["client_id"] for r in cvp.rows(tables["test.tsv"]) + cvp.rows(tables["dev.tsv"])}
    by_spk: dict[str, list[tuple[dict, str]]] = defaultdict(list)
    for r in cvp.rows(tables["validated.tsv"]):
        lab = accent_label(r.get("accents") or "", args.locale)
        d = dur_ms.get(r["path"], 0)
        if lab and 0 < d <= 30000 and r["sentence"].strip() and (present is None or r["path"] in present):
            by_spk[r["client_id"]].append((r, lab))
    cvp.log(f"{sum(len(v) for v in by_spk.values())} clips with one accent label, {len(by_spk)} speakers "
            f"({time.time() - t0:.0f} s)")

    rng = random.Random(args.seed)
    spk_label: dict[str, str] = {}
    label_spks: dict[str, list[str]] = defaultdict(list)
    for s in sorted(by_spk):
        lab = Counter(lab for _, lab in by_spk[s]).most_common(1)[0][0]
        spk_label[s] = lab
        label_spks[lab].append(s)
    small = {lab: len(v) for lab, v in label_spks.items() if len(v) < args.min_speakers}
    if small:
        cvp.log(f"labels left out (fewer than {args.min_speakers} speakers): {small}")
        for lab in small:
            del label_spks[lab]
    cap = {"train": args.per_speaker, "dev": max(1, args.per_speaker // 3), "test": max(1, args.per_speaker // 3)}
    want = {"test": args.test_per_label, "dev": args.dev_per_label}
    share = {"test": 0.2, "dev": 0.1}
    min_spk = {"test": 3, "dev": 5}
    parts: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    per_label: dict[str, dict] = {}

    def clips_of(s: str, split: str) -> list[dict]:
        rs = [r for r, lab in by_spk[s] if lab == spk_label[s]]
        rng.shuffle(rs)
        return rs[: cap[split]]

    fixed: dict[str, dict[str, list[dict]]] = {}  # --eval-from: split -> label -> rows, in the earlier order
    fixed_spk: set[str] = set()
    fixed_order: dict[str, list[dict]] = {}
    if args.eval_from:
        by_path = {r["path"]: (r, lab) for s in by_spk for r, lab in by_spk[s]}
        for split in ("dev", "test"):
            fixed[split] = defaultdict(list)
            with open(args.eval_from / f"{split}.jsonl", encoding="utf-8") as f:
                paths = [json.loads(line)["path"].rsplit("/", 1)[-1] for line in f if line.strip()]
            missing = [p for p in paths if p not in by_path]
            if missing:
                raise SystemExit(f"--eval-from {split}: {len(missing)} clips not in this pool, e.g. {missing[0]}")
            for p in paths:
                r, _lab = by_path[p]
                fixed[split][spk_label[r["client_id"]]].append(r)
                fixed_spk.add(r["client_id"])
            fixed_order[split] = [by_path[p][0] for p in paths]
        cvp.log(f"--eval-from {args.eval_from}: dev {sum(map(len, fixed['dev'].values()))} and test "
                f"{sum(map(len, fixed['test'].values()))} clips kept, {len(fixed_spk)} speakers")

    for lab in sorted(label_spks):
        spks = label_spks[lab]
        rng.shuffle(spks)
        spks.sort(key=lambda s: s not in official)  # stable: official dev/test speakers first, still shuffled
        got = {"train": [], "dev": [], "test": []}
        nspk = {"train": 0, "dev": 0, "test": 0}
        i = 0
        if args.eval_from:
            for split in ("test", "dev"):
                got[split] = list(fixed[split].get(lab, []))
                nspk[split] = len({r["client_id"] for r in got[split]})
            spks = [s for s in spks if s not in fixed_spk]
        for split in ("test", "dev"):
            if args.eval_from or len(spks) < min_spk[split]:
                continue
            max_spk = max(1, round(len(spks) * share[split]))
            while i < len(spks) and len(got[split]) < want[split] and nspk[split] < max_spk:
                got[split] += clips_of(spks[i], split)
                nspk[split] += 1
                i += 1
        dropped = 0
        for s in spks[i:]:
            if s in official:
                dropped += 1
                continue
            if len(got["train"]) >= args.train_per_label:
                break
            got["train"] += clips_of(s, "train")[: args.train_per_label - len(got["train"])]
            nspk["train"] += 1
        for split in parts:
            parts[split] += got[split]
        per_label[lab] = {split: {"clips": len(got[split]), "speakers": nspk[split]} for split in got}
        per_label[lab]["official_speakers_dropped"] = dropped
    for split in parts:
        parts[split] = fixed_order[split] if split in fixed_order else cvp.round_robin(parts[split], rng)
    cvp.log("per label (train/dev/test clips): " + ", ".join(
        f"{lab} {v['train']['clips']}/{v['dev']['clips']}/{v['test']['clips']}" for lab, v in per_label.items()))

    clips = args.out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    wanted = {r["path"] for p in parts.values() for r in p}
    have = {p.name for p in clips.iterdir()}
    todo = wanted - have
    t1 = time.time()
    written = 0
    if todo:
        try:
            with tarfile.open(args.archive, "r|gz") as tar:
                for m in tar:
                    base = m.name.rsplit("/", 1)[-1]
                    if m.isfile() and base in todo:
                        tmp = clips / (base + ".part")
                        tmp.write_bytes(tar.extractfile(m).read())
                        tmp.replace(clips / base)
                        todo.discard(base)
                        written += 1
                        if not todo:
                            break
        except cvp.TRUNCATED as e:
            if present is None:
                raise
            cvp.log(f"archive ends early during extraction: {type(e).__name__}: {e}")
    if todo:
        cvp.log(f"WARNING: {len(todo)} selected clips not found in the archive; dropped")
    cvp.log(f"clips written {written} (kept {len(have & wanted)} from an earlier run) in {time.time() - t1:.0f} s")

    stats = {"archive": args.archive.name, "locale": args.locale, "kind": "accent subset (cv_accent_subset.py)",
             "seed": args.seed, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
             "settings": {k: getattr(args, k) for k in ("test_per_label", "dev_per_label", "train_per_label",
                                                        "per_speaker", "min_speakers")},
             "partial_archive": present is not None, "per_label": per_label,
             "eval_from": str(args.eval_from) if args.eval_from else None}
    spk_sets = {}
    for split, part in parts.items():
        recs = [cvp.record(r, dur_ms) for r in part if r["path"] not in todo]
        with open(args.out / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[split] = cvp.split_stats(recs)
        spk_sets[split] = {r["spk"] for r in recs}
    overlap = len(spk_sets["train"] & (spk_sets["dev"] | spk_sets["test"])) + len(spk_sets["dev"] & spk_sets["test"])
    stats["speaker_overlap_between_splits"] = overlap
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    cvp.log(f"done in {time.time() - t0:.0f} s: {json.dumps({k: stats[k] for k in ('train', 'dev', 'test')})}")
    if overlap:
        sys.exit("speaker overlap between splits: a bug")


if __name__ == "__main__":
    main()
