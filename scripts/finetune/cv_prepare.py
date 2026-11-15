"""Common Voice archive (Mozilla Data Collective .tar.gz) -> one language's fine-tuning subset.

The subset is split by speaker and by sentence, so no speaker and no sentence of dev / test
appears in train:

- test: the official test.tsv (at most --max-test-clips, random);
- dev:  the official dev.tsv (at most --max-dev-clips, random);
- train: validated.tsv minus every clip whose speaker or sentence is in dev or test (the
  official train.tsv is a small subset of that pool, because Common Voice keeps one clip per
  sentence there). Capped at --max-train-hours, taken round-robin over speakers so a few heavy
  contributors do not fill the cap.

Output, in OUT/<locale>/:
- clips/*.mp3: only the selected clips;
- train.jsonl, dev.jsonl, test.jsonl: one clip per line,
  {"path": "clips/x.mp3", "text", "dur", "spk", "gender", "age", "accents", "variant", "locale"}.
  spk is Common Voice's opaque client_id hash shortened to 16 hex digits (used only to keep
  splits speaker-disjoint; Common Voice terms forbid any attempt to identify speakers);
- stats.json: hours, clips and speakers per split, archive name, settings.

Two streaming passes over the archive (the TSVs first, then the selected clips). Nothing is
extracted beyond the selected clips.

--partial: the archive is a download that ended early (English, 2026-11-13: Chrome stopped twice,
at 66.0 and 39.7 of 95.0 GB). The TSVs sit at the start of every archive, so they are complete;
one extra pass lists the clips whose data is complete (cached in OUT/<locale>/present_clips.txt),
and test, dev and train are drawn only from those. Speakers and sentences of the whole official
dev/test are still kept out of train.

    python scripts/finetune/cv_prepare.py E:/commonvoice/cv-corpus-27.0-2026-09-11-ka.tar.gz --out D:/aa-train/data/cv27
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import tarfile
import time
import zlib
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(1 << 30)
WANT = ("train.tsv", "dev.tsv", "test.tsv", "validated.tsv", "clip_durations.tsv")
FIELDS = ("gender", "age", "accents", "variant", "locale")


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def read_tables(archive: Path) -> tuple[dict[str, str], str]:
    """The TSVs this script needs, and the archive's top folder (corpus/locale)."""
    found: dict[str, str] = {}
    top = ""
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            base = m.name.rsplit("/", 1)[-1]
            if m.isfile() and base in WANT:
                found[base] = tar.extractfile(m).read().decode("utf-8")
                top = m.name.rsplit("/", 1)[0]
                if len(found) == len(WANT):
                    break
    missing = [w for w in WANT if w not in found]
    if missing:
        raise SystemExit(f"{archive.name}: missing {missing}")
    return found, top


TRUNCATED = (EOFError, tarfile.ReadError, zlib.error, OSError)


def present_clips(archive: Path, cache: Path) -> set[str]:
    """Clip file names whose data is complete in a truncated archive. A stream that ends early may
    end the member loop silently, so the last clip seen is always dropped."""
    if cache.exists():
        return set(cache.read_text(encoding="utf-8").split())
    t0 = time.time()
    names: list[str] = []
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for m in tar:
                if m.isfile() and m.name.rsplit("/", 2)[-2:-1] == ["clips"]:
                    names.append(m.name.rsplit("/", 1)[-1])
    except TRUNCATED as e:
        log(f"archive ends early: {type(e).__name__}: {e}")
    names = names[:-1]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(names) + "\n", encoding="utf-8")
    log(f"{len(names)} complete clips in the partial archive (scan {time.time() - t0:.0f} s)")
    return set(names)


def rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))


def round_robin(pool: list[dict], rng: random.Random) -> list[dict]:
    """Clips ordered so that every speaker gives one clip per round (speakers and their
    clips shuffled), so any prefix of the list is spread over speakers."""
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        by_spk[r["client_id"]].append(r)
    spks = list(by_spk)
    rng.shuffle(spks)
    for s in spks:
        rng.shuffle(by_spk[s])
    out: list[dict] = []
    depth = 0
    while True:
        layer = [by_spk[s][depth] for s in spks if depth < len(by_spk[s])]
        if not layer:
            return out
        out.extend(layer)
        depth += 1


def record(r: dict[str, str], dur_ms: dict[str, int]) -> dict:
    rec = {"path": f"clips/{r['path']}", "text": r["sentence"].strip(),
           "dur": round(dur_ms.get(r["path"], 0) / 1000, 3), "spk": r["client_id"][:16]}
    for f in FIELDS:
        rec[f] = (r.get(f) or "").strip()
    return rec


def split_stats(recs: list[dict]) -> dict:
    return {"clips": len(recs), "hours": round(sum(r["dur"] for r in recs) / 3600, 3),
            "speakers": len({r["spk"] for r in recs})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-train-hours", type=float, default=300.0)
    ap.add_argument("--max-dev-clips", type=int, default=400)
    ap.add_argument("--max-test-clips", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial", action="store_true", help="the archive is a truncated download (see above)")
    args = ap.parse_args()

    t0 = time.time()
    tables, top = read_tables(args.archive)
    locale = top.rsplit("/", 1)[-1]
    log(f"{args.archive.name}: tables read in {time.time() - t0:.0f} s, locale {locale}")
    present = present_clips(args.archive, args.out / locale / "present_clips.txt") if args.partial else None
    have_clip = (lambda p: p in present) if present is not None else (lambda p: True)
    dur_ms = {r["clip"]: int(r["duration[ms]"]) for r in rows(tables["clip_durations.tsv"])}
    test_all, dev_all = rows(tables["test.tsv"]), rows(tables["dev.tsv"])
    validated = rows(tables["validated.tsv"])
    test_ok = [r for r in test_all if have_clip(r["path"])]
    dev_ok = [r for r in dev_all if have_clip(r["path"])]
    rng = random.Random(args.seed)
    test = rng.sample(test_ok, min(args.max_test_clips, len(test_ok)))
    dev = rng.sample(dev_ok, min(args.max_dev_clips, len(dev_ok)))
    held_spk = {r["client_id"] for r in test_all + dev_all}
    held_sent = {r["sentence_id"] for r in test_all + dev_all}
    pool = [r for r in validated
            if r["client_id"] not in held_spk and r["sentence_id"] not in held_sent
            and r["sentence"].strip() and dur_ms.get(r["path"], 0) > 0 and have_clip(r["path"])]
    cap = args.max_train_hours * 3600
    train, total = [], 0.0
    for r in round_robin(pool, rng):
        d = dur_ms[r["path"]] / 1000
        if d > 30.0:
            continue
        if total + d > cap:
            break
        train.append(r)
        total += d
    log(f"validated {len(validated)} clips; train pool {len(pool)} after removing dev/test speakers "
        f"and sentences; selected train {len(train)} ({total / 3600:.1f} h), dev {len(dev)}, test {len(test)}")

    dest = args.out / locale
    clips = dest / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    wanted = {r["path"] for r in train + dev + test}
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
                        data = tar.extractfile(m).read()
                        tmp = clips / (base + ".part")
                        tmp.write_bytes(data)
                        tmp.replace(clips / base)
                        todo.discard(base)
                        written += 1
                        if not todo:
                            break
        except TRUNCATED as e:
            if not args.partial:
                raise
            log(f"archive ends early during extraction: {type(e).__name__}: {e}")
    if todo:
        log(f"WARNING: {len(todo)} selected clips not found in the archive; dropped")
    log(f"clips written {written} (kept {len(have & wanted)} from an earlier run) in {time.time() - t1:.0f} s")

    stats = {"archive": args.archive.name, "locale": locale, "seed": args.seed,
             "max_train_hours": args.max_train_hours, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
             "validated_clips": len(validated), "train_pool_clips": len(pool),
             "official_test_clips": len(test_all), "official_dev_clips": len(dev_all)}
    if present is not None:
        stats["partial_archive"] = {"bytes": args.archive.stat().st_size, "complete_clips": len(present),
                                    "test_clips_present": len(test_ok), "dev_clips_present": len(dev_ok)}
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        recs = [record(r, dur_ms) for r in part if r["path"] not in todo]
        with open(dest / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[name] = split_stats(recs)
    spk_overlap = ({r["spk"] for r in (record(x, dur_ms) for x in train)}
                   & {r["spk"] for r in (record(x, dur_ms) for x in test + dev)})
    stats["train_dev_test_speaker_overlap"] = len(spk_overlap)
    (dest / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"done in {time.time() - t0:.0f} s: {json.dumps({k: stats[k] for k in ('train', 'dev', 'test')})}")
    if spk_overlap:
        sys.exit("speaker overlap between train and dev/test: a bug")


if __name__ == "__main__":
    main()
