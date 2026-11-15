"""Prosody norms per accent group, and whether the speaker-relative affect is fair across them
(docs/ACCENT_AFFECT_PLAN.md, part B: statistics, no training). Runs on the second PC, where the
Common Voice clips are; never on the laptop.

For each speaker of a cv_accent_subset.py / cv_prepare.py folder whose clips carry one accent label
(scripts/finetune/ecapa_head.accent_label, of --locale: the CommonAccent labels for English, the new
label sets for fr / de / es; or the free-text field itself, normalised, with --raw-labels), up to
--max-clips of their clips are decoded and joined in file
order into one recording (their own leading and trailing silence keeps them apart), Silero VAD finds
the speech, all of it is given to one speaker, and the pipeline's own Prosody stage runs on it. So
every number is what `audioanalizer analyze` reports for that speaker (read speech, one speaker, no
diarization).

Per speaker: voice.f0_range_semitones (p5-p95), voice.intensity_range_db, voice.monotony_index,
affect.baseline.rate_median_syl_per_sec (syllable nuclei per second of the speaker's speech),
affect.baseline.f0_mad_semitones / intensity_mad_db (spread around the speaker's own median),
affect.high_arousal_ratio and arousal_index_std (the speaker-relative arousal block). Level in dBFS
is left out: Common Voice microphones and gains differ far more than voices do.

Per accent group: speakers, median across speakers with a bootstrap 95 % interval (2,000
resamples of speakers), the spread (1.4826 x MAD across speakers), and the median minus the pooled
median of the other groups with its interval. Across groups: Kruskal-Wallis H, its p-value and epsilon^2 (share of rank variance the
groups explain). The question of part B: the raw delivery numbers may differ between groups (that is
what a listener from another group misreads); the speaker-relative high_arousal_ratio should not.

    python scripts/accent_norms.py --data D:/aa-train/data/cv27acc-all/en --splits test,dev,train \
        --max-speakers 120 --max-clips 20 --workers 6 --out D:/aa-train/norms/en_accent.json

--table OUT builds the pipeline's norms table (data/norms/prosody_by_accent.json, read by
text_metrics for speakers[].affect.group_relative) from earlier runs' speaker rows, no audio:
--rows en=D:/aa-train/norms/en_accent.speakers.jsonl,fr=... (a run with --raw-labels has its labels
mapped with that locale's label set). Groups with fewer than --min-group speakers are left out.

    python scripts/accent_norms.py --table data/norms/prosody_by_accent.json \
        --rows en=D:/aa-train/norms/en_accent.speakers.jsonl,fr=D:/aa-train/norms/fr_acc.speakers.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SR = 16000
FEATURES = [
    ("f0_range_st", "voice", "f0_range_semitones"),
    ("intensity_range_db", "voice", "intensity_range_db"),
    ("monotony_index", "voice", "monotony_index"),
    ("rate_syl_per_sec", "baseline", "rate_median_syl_per_sec"),
    ("f0_mad_st", "baseline", "f0_mad_semitones"),
    ("intensity_mad_db", "baseline", "intensity_mad_db"),
    ("high_arousal_ratio", "affect", "high_arousal_ratio"),
    ("arousal_index_std", "affect", "arousal_index_std"),
]


# the features of the pipeline's norms table (text_metrics._NORM_FEATURES). Spreads, not ranges:
# the same speakers' clips with their leading and trailing quiet frames trimmed moved
# voice.intensity_range_db by up to -10.8 dB and voice.f0_range_semitones by up to +7.4 st, the
# syllable-peak / f0 MADs by at most 0.4 dB / 0.1 st (ops/log/2026-11-15/results.md, "e2e-acc");
# voice.monotony_index is 0 for 58-69 % of the speakers, so its spread across a group says nothing.
TABLE_FEATURES = ("f0_mad_st", "intensity_mad_db", "rate_syl_per_sec")


def _accent_label(field: str, locale: str) -> str | None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "finetune"))
    from ecapa_head import accent_label
    return accent_label(field, locale)


def _label_fn(raw: bool, locale: str = "en"):
    if raw:
        def norm(field: str) -> str | None:
            s = unicodedata.normalize("NFC", field).strip().lower()
            return s or None
        return norm
    return lambda field: _accent_label(field, locale)


def spread(x: np.ndarray) -> float:
    """1.4826 x the median absolute deviation (the standard deviation of a normal sample)."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def pick_speakers(data: Path, splits: list[str], raw: bool, max_speakers: int, min_clips: int,
                  max_clips: int, seed: int, locale: str = "en") -> dict[str, list[dict]]:
    """label -> speakers (each a list of up to max_clips records), at most max_speakers per label."""
    label_of = _label_fn(raw, locale)
    clips: dict[str, list[dict]] = defaultdict(list)
    for split in splits:
        f = data / f"{split}.jsonl"
        if not f.is_file():
            continue
        for line in f.open(encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("accents"):
                rec["_label"] = label_of(rec["accents"])
                if rec["_label"]:
                    clips[rec["spk"]].append(rec)
    by_label: dict[str, list[list[dict]]] = defaultdict(list)
    for recs in clips.values():
        lab, _n = Counter(r["_label"] for r in recs).most_common(1)[0]
        own = [r for r in recs if r["_label"] == lab][:max_clips]
        if len(own) >= min_clips:
            by_label[lab].append(own)
    rng = np.random.default_rng(seed)
    out = {}
    for lab, spks in sorted(by_label.items()):
        order = rng.permutation(len(spks))
        out[lab] = [spks[i] for i in order[:max_speakers]]
    return out


def speaker_features(job: tuple[str, str, list[dict], str]) -> dict | None:
    """The Prosody stage's numbers for one speaker's clips joined into one recording."""
    data, label, recs, models_dir = job
    from audioanalizer.config import Config
    from audioanalizer.media import decode
    from audioanalizer.pipeline.base import Context, DiarSegment
    from audioanalizer.pipeline.stages.prosody import Prosody
    from audioanalizer.pipeline.stages.vad import Vad

    parts = []
    for r in recs:
        try:
            parts.append(decode(Path(data) / r["path"], SR).astype(np.float32))
        except Exception:  # noqa: BLE001, S112 - a clip that does not decode is left out
            continue
    if not parts:
        return None
    cfg = Config()
    cfg.models_dir = Path(models_dir)
    cfg.device = "cpu"
    ctx = Context(config=cfg, input_path=Path(recs[0]["path"]))
    ctx.audio = np.concatenate(parts)
    ctx.sample_rate = SR
    Vad()(ctx)
    ctx.diar_segments = [DiarSegment(r.start_sec, r.end_sec, "S1") for r in ctx.speech_regions]
    if not ctx.diar_segments:
        return None
    Prosody()(ctx)
    voice, affect = ctx.voice_by_speaker.get("S1"), ctx.affect_by_speaker.get("S1")
    src = {"voice": voice, "affect": affect, "baseline": getattr(affect, "baseline", None)}
    feats = {name: getattr(src[obj], field, None) if src[obj] is not None else None
             for name, obj, field in FEATURES}
    genders = Counter(r.get("gender") or "" for r in recs).most_common(1)[0][0]
    return {"label": label, "spk": recs[0]["spk"], "clips": len(parts), "gender": genders,
            "speech_sec": round(sum(r.end_sec - r.start_sec for r in ctx.speech_regions), 2),
            "vad": cfg.vad.backend, **feats}


def boot_median(x: np.ndarray, rng, n: int = 2000) -> tuple[float, float, float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    meds = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def boot_diff(a: np.ndarray, b: np.ndarray, rng, n: int = 2000) -> tuple[float, float, float]:
    ia = rng.integers(0, len(a), size=(n, len(a)))
    ib = rng.integers(0, len(b), size=(n, len(b)))
    d = np.median(a[ia], axis=1) - np.median(b[ib], axis=1)
    return (float(np.median(a) - np.median(b)), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)))


def summarise(rows: list[dict], min_group: int, seed: int) -> dict:
    from scipy.stats import kruskal

    rng = np.random.default_rng(seed)
    labels = sorted({r["label"] for r in rows})
    out: dict = {"groups": {}, "tests": {}}
    for name, _o, _f in FEATURES:
        vals = {lab: np.array([r[name] for r in rows if r["label"] == lab and r[name] is not None],
                              dtype=float) for lab in labels}
        vals = {k: v for k, v in vals.items() if len(v) >= min_group}
        if len(vals) < 2:
            continue
        h, p = kruskal(*vals.values())
        n = sum(len(v) for v in vals.values())
        out["tests"][name] = {"kruskal_h": round(float(h), 3), "p": float(p),
                              "epsilon2": round(float(h / (n - 1)), 4), "speakers": n,
                              "groups": len(vals)}
        for lab, v in vals.items():
            rest = np.concatenate([w for k, w in vals.items() if k != lab])
            med, lo, hi = boot_median(v, rng)
            d, dlo, dhi = boot_diff(v, rest, rng)
            g = out["groups"].setdefault(lab, {"speakers": len(v)})
            g[name] = {"median": round(med, 4), "ci": [round(lo, 4), round(hi, 4)],
                       "spread": round(spread(v), 4),
                       "vs_rest": round(d, 4), "vs_rest_ci": [round(dlo, 4), round(dhi, 4)]}
    return out


def norms_table(rows_by_locale: dict[str, list[dict]], min_group: int) -> dict:
    """The pipeline's norms table: groups "<locale>:<label>" with the speaker count and, per
    feature, the median and spread across the group's speakers."""
    groups: dict[str, dict] = {}
    for loc, rows in sorted(rows_by_locale.items()):
        by: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            lab = r["label"]
            if loc != "en" and lab not in set(_accent_labels(loc)):
                lab = _accent_label(lab, loc)  # a --raw-labels run: the free text
            if lab:
                by[lab].append(r)
        for lab, rs in sorted(by.items()):
            if len(rs) < min_group:
                continue
            feats = {}
            for name in TABLE_FEATURES:
                v = np.array([r[name] for r in rs if r.get(name) is not None], dtype=float)
                if len(v) >= min_group and spread(v) > 0:
                    feats[name] = {"median": round(float(np.median(v)), 4), "spread": round(spread(v), 4),
                                   "speakers": len(v)}
            if feats:
                groups[f"{loc}:{lab}"] = {"speakers": len(rs), "features": feats}
    return {
        "note": ("Common Voice 27 read speech (CC0-1.0), one speaker per recording; norms are for "
                 "relative positions only, spontaneous speech varies more"),
        "source": "scripts/accent_norms.py --table",
        "created": time.strftime("%Y-%m-%d"),
        "min_group": min_group,
        "features": {"f0_mad_st": "affect.baseline.f0_mad_semitones",
                     "intensity_mad_db": "affect.baseline.intensity_mad_db",
                     "rate_syl_per_sec": "affect.baseline.rate_median_syl_per_sec"},
        "groups": groups,
    }


def _accent_labels(locale: str) -> list[str]:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "finetune"))
    from ecapa_head import accent_labels
    return accent_labels(locale)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--splits", default="test,dev,train")
    ap.add_argument("--raw-labels", action="store_true", help="the accents field as the label")
    ap.add_argument("--locale", default="en", help="label set of ecapa_head.accent_label (en, fr, de, es)")
    ap.add_argument("--table", type=Path, help="write the pipeline's norms table from --rows (no audio)")
    ap.add_argument("--rows", default="", help="with --table: locale=speakers.jsonl,...")
    ap.add_argument("--max-speakers", type=int, default=120, help="per label")
    ap.add_argument("--min-clips", type=int, default=5, help="a speaker needs this many clips")
    ap.add_argument("--max-clips", type=int, default=20, help="per speaker")
    ap.add_argument("--min-group", type=int, default=15, help="speakers a group needs to be compared")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models-dir", default=os.environ.get("AUDIOANALIZER_MODELS_DIR", "D:/aa-models"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.table:
        rows_by_locale = {}
        for item in filter(None, args.rows.split(",")):
            loc, _, path = item.partition("=")
            with open(path, encoding="utf-8") as f:
                rows_by_locale[loc] = [json.loads(line) for line in f if line.strip()]
        table = norms_table(rows_by_locale, args.min_group)
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{len(table['groups'])} groups: " + ", ".join(f"{k} {g['speakers']}" for k, g in table["groups"].items()))
        return
    if args.data is None or args.out is None:
        ap.error("--data and --out are required (or --table with --rows)")

    t0 = time.time()
    speakers = pick_speakers(args.data, args.splits.split(","), args.raw_labels, args.max_speakers,
                             args.min_clips, args.max_clips, args.seed, args.locale)
    jobs = [(str(args.data), lab, recs, args.models_dir) for lab, spks in speakers.items() for recs in spks]
    print(f"{len(jobs)} speakers in {len(speakers)} groups: "
          + ", ".join(f"{k} {len(v)}" for k, v in speakers.items()), flush=True)
    rows_path = args.out.with_suffix(".speakers.jsonl")
    done = {}
    if rows_path.is_file():  # resume
        for line in rows_path.open(encoding="utf-8"):
            r = json.loads(line)
            done[(r["label"], r["spk"])] = r
    todo = [j for j in jobs if (j[1], j[2][0]["spk"]) not in done]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open("a", encoding="utf-8") as fout:
        if args.workers > 1:
            from multiprocessing import Pool
            with Pool(args.workers) as pool:
                for i, r in enumerate(pool.imap_unordered(speaker_features, todo, chunksize=2)):
                    if r is not None:
                        fout.write(json.dumps(r) + "\n")
                        fout.flush()
                        done[(r["label"], r["spk"])] = r
                    if (i + 1) % 50 == 0:
                        print(f"{i + 1}/{len(todo)} speakers, {time.time() - t0:.0f} s", flush=True)
        else:
            for i, j in enumerate(todo):
                r = speaker_features(j)
                if r is not None:
                    fout.write(json.dumps(r) + "\n")
                    fout.flush()
                    done[(r["label"], r["spk"])] = r
    rows = list(done.values())
    summary = summarise(rows, args.min_group, args.seed)
    summary.update({"data": str(args.data), "splits": args.splits, "speakers": len(rows),
                    "settings": {k: v for k, v in vars(args).items() if k not in ("data", "out")},
                    "source": "Common Voice 27 read speech, one speaker per recording, Silero VAD, "
                              "audioanalizer Prosody stage", "seconds": round(time.time() - t0)})
    args.out.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary["tests"], indent=1))
    for lab, g in summary["groups"].items():
        print(lab, g["speakers"], "  ".join(
            f"{n} {g[n]['median']:.3g} ({g[n]['vs_rest']:+.3g} [{g[n]['vs_rest_ci'][0]:+.3g}, {g[n]['vs_rest_ci'][1]:+.3g}])"
            for n, _o, _f in FEATURES if n in g))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main()
