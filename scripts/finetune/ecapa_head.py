"""Fine-tune the classifier head of an ECAPA model (language ID or accent ID) on stored
embeddings (ecapa_embed.py output), keeping the embedding model frozen and the label set
unchanged, so the result is a drop-in replacement for the pipeline's model. Runs on the MSI.

Tasks:
- lid: speechbrain/lang-id-voxlingua107-ecapa (107 languages, x-vector head with
  log-softmax). Target: the Common Voice locale's language. Locales outside the label set
  (Cantonese zh-HK / yue, Irish, ...) are reported, never trained on.
- accent: Jzuluaga/accent-id-commonaccent_ecapa (16 English accents, cosine head). Target:
  the clip's Common Voice accents field mapped to one of the 16 labels (ACCENT_RULES); a clip
  whose field names no label, or more than one, is left out.

Training: the head starts from the model's own weights. Loss: cross-entropy on the target,
plus --kd times the KL divergence from the original head's posterior (learning without
forgetting: languages without training data keep their behaviour), plus --l2sp times the
squared distance to the original weights. Batches draw classes uniformly, then clips. The
model's batch-norm statistics stay as they are. The dev split picks the best step (balanced
accuracy, the mean of per-class recall); the original head's dev score is the bar.

Report (test split, every crop of ecapa_embed.py separately): accuracy and balanced
accuracy of the original and the new head, a speaker-cluster bootstrap 95 % interval of the
difference, per-class recall, top confusions; for accent also per speaker (the mean
posterior over a speaker's clips, as the pipeline pools a speaker's windows); for lid the
--holdout locales (left out of training) show what fine-tuning does to languages it never saw.

Output folder: head.pt, report.json, report.md, train.jsonl. --export DIR also writes a model
folder (the original snapshot's files with the new classifier checkpoint) that
config.language_id.model or config.text.accent_model can name directly.

    python scripts/finetune/ecapa_head.py --task lid --emb D:/aa-train/emb/vox --out D:/aa-train/heads/lid-v1
    python scripts/finetune/ecapa_head.py --task accent --emb D:/aa-train/emb/accent --locales en \
        --out D:/aa-train/heads/accent-v1 --export D:/aa-models/finetuned/accent-v1
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Common Voice locale -> language code where its first part is not the code (zh-HK is
# mostly Cantonese; VoxLingua107's zh is Mandarin).
LOCALE_TO_CODE = {"zh-HK": "yue", "nb-NO": "no", "nb": "no"}
# Common Voice English accents field (free text, the predefined choices) -> CommonAccent label.
ACCENT_RULES = [
    ("united states", "us"), ("england", "england"), ("india and south asia", "indian"),
    ("canadian", "canada"), ("australian", "australia"), ("scottish", "scotland"),
    ("irish", "ireland"), ("southern african", "african"), ("malaysian", "malaysia"),
    ("new zealand", "newzealand"), ("south atlantic", "southatlandtic"),
    ("west indies and bermuda", "bermuda"), ("filipino", "philippines"),
    ("hong kong", "hongkong"), ("welsh", "wales"), ("singapore", "singapore"),
]


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def lid_code(locale: str) -> str:
    from audioanalizer.pipeline.stages.language_id import canonical_lang
    return canonical_lang(LOCALE_TO_CODE.get(locale, LOCALE_TO_CODE.get(locale.split("-")[0],
                                                                      locale.split("-")[0])))


# Other languages (docs/ACCENT_AFFECT_PLAN.md part A): the Common Voice 27 accents field of the locale (free text
# or the locale's predefined choices; counts of 2026-11-15 in ops/log/2026-11-15/results.md) -> a new label set,
# for a classifier trained with a new head (ecapa_finetune.py --locale). Regular expressions, searched in each
# "|"-separated part of the lower-cased field. Groups with too few speakers to test are merged by region, or left
# out; "non_native" is French / German spoken by people of another first language (Common Voice's own choices,
# e.g. "Français d'Allemagne", "Russisch Deutsch").
ACCENT_RULES_BY_LOCALE: dict[str, list[tuple[str, str]]] = {
    "fr": [
        (r"canada|qu[ée]b[ée]c", "canada"), (r"belgique", "belgium"), (r"suisse", "switzerland"),
        (r"de la france|du sud-ouest|^sud[ -]ouest$|^sud de la france$|parisien|^paris$|[iî]le-de-france|"
         r"alsac|^fran[cç]ais de france$|de paris$|de marseille|lyonnais|savoie", "france"),
        (r"maroc|alg[ée]rie|tunisie", "maghreb"),
        (r"c[ôo]te d.ivoire|cameroun|s[ée]n[ée]gal|b[ée]nin|congo|mali\b|burkina|gabon|togo|guin[ée]e|niger\b|"
         r"tchad|rwanda|burundi|centrafrique|djibouti", "west_central_africa"),
        (r"guadeloupe|martinique|ha[ïi]ti|guyane", "caribbean"),
        (r"r[ée]union|madagascar|maurice|mayotte|comores", "indian_ocean"),
        (r"[ée]tats-unis|allemagne|royaume-uni|italie|roumanie|pays-bas|espagne|russie|chine|br[ée]sil|pologne|"
         r"portugal|japon|cor[ée]e|inde\b|turquie|ukraine|vietnam|liban|iran|gr[èe]ce|su[èe]de|norv[èe]ge|"
         r"danemark|finlande|hongrie|tch[èe]que|autriche|irlande|australie|mexique|argentine|colombie", "non_native"),
    ],
    "de": [
        (r"^deutschland deutsch$|hochdeutsch|norddeutsch|s[üu]ddeutsch|schw[äa]bisch|fr[äa]nkisch|bayerisch|"
         r"s[äa]chsisch|berlinerisch|bayrisch|rheinisch|rheinl[äa]nd|ruhrdeutsch|westf[äa]lisch|hessisch|"
         r"pf[äa]lzisch|plattdeutsch", "germany"),
        (r"[öo]sterreich", "austria"), (r"schweizerdeutsch|liechtenstein", "switzerland"),
        (r"amerikanisch|franz[öo]sisch|russisch|britisch|niederl[äa]ndisch|polnisch|italienisch|tschechisch|"
         r"ungarisch|slowakisch|kanadisch|t[üu]rkisch|griechisch|spanisch|portugiesisch|brasilianisch|"
         r"chinesisch|japanisch|koreanisch|indisch|ukrainisch|rum[äa]nisch|bulgarisch|kroatisch|serbisch|"
         r"schwedisch|norwegisch|d[äa]nisch|finnisch|arabisch|persisch|australisch|irisch|"
         r"lateinamerikanisch|mexikanisch|vietnamesisch", "non_native"),
    ],
    "es": [
        (r"^m[ée]xic(o|ano)$", "mexico"), (r"^andino-pac[íi]fico", "andean"),
        (r"^espa[ñn]a: norte peninsular", "spain_north"), (r"^caribe:", "caribbean"),
        (r"^rioplatense", "rioplatense"), (r"^espa[ñn]a: centro-sur peninsular", "spain_centre_south"),
        (r"^am[ée]rica central", "central_america"), (r"^chileno", "chile"),
        (r"^espa[ñn]a: sur peninsular", "spain_south"), (r"^espa[ñn]a: islas canarias", "canary_islands"),
    ],
}
_LOCALE_RULES_RE = {loc: [(re.compile(p), lab) for p, lab in rules] for loc, rules in ACCENT_RULES_BY_LOCALE.items()}


def accent_labels(locale: str = "en") -> list[str]:
    """The label set of a locale, in rule order."""
    rules = ACCENT_RULES if locale == "en" else ACCENT_RULES_BY_LOCALE[locale]
    return list(dict.fromkeys(lab for _k, lab in rules))


def accent_label(field: str, locale: str = "en") -> str | None:
    """The one label the accents field names, or None (none, or more than one)."""
    s = unicodedata.normalize("NFC", field).lower().replace("’", "'")
    if locale == "en":
        hits = {lab for key, lab in ACCENT_RULES if key in s}
    elif locale in _LOCALE_RULES_RE:
        hits = {lab for part in s.split("|") if part.strip()
                for rx, lab in _LOCALE_RULES_RE[locale] if rx.search(part.strip())}
    else:
        return None
    return hits.pop() if len(hits) == 1 else None


def load_split(emb_dir: Path, locales: list[str], split: str) -> tuple[dict, list[dict]]:
    arrays: dict[str, list] = defaultdict(list)
    meta: list[dict] = []
    for loc in locales:
        f = emb_dir / loc / f"{split}.npz"
        if not f.is_file():
            continue
        z = np.load(f)
        for k in ("emb", "out", "crop", "sec"):
            arrays[k].append(z[k])
        with open(emb_dir / loc / f"{split}.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if len(rows) != len(z["emb"]):
            raise SystemExit(f"{f}: {len(z['emb'])} rows but {len(rows)} meta lines")
        for r in rows:
            r["_dir"] = loc
        meta += rows
    if not meta:
        return {}, []
    return {k: np.concatenate(v) for k, v in arrays.items()}, meta


def targets(task: str, meta: list[dict], labels: list[str]) -> np.ndarray:
    if task == "lid":
        from audioanalizer.pipeline.stages.language_id import canonical_lang
        codes = [canonical_lang(lab.split(":")[0]) for lab in labels]
        idx = {c: i for i, c in enumerate(codes)}
        return np.array([idx.get(lid_code(r["locale"] or r["_dir"]), -1) for r in meta], dtype=np.int64)
    idx = {lab.strip("'"): i for i, lab in enumerate(labels)}
    out = []
    for r in meta:
        lab = accent_label(r.get("accents") or "", r.get("_dir") or "en")
        out.append(idx.get(lab, -1) if lab else -1)
    return np.array(out, dtype=np.int64)


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    rec = [float((p[y == c] == c).mean()) for c in np.unique(y)]
    return float(np.mean(rec)) if rec else float("nan")


def cluster_bootstrap(y, pa, pb, groups, n=1000, seed=0) -> tuple[float, float, float]:
    """Accuracy difference b - a, with a 95 % interval from resampling whole speakers."""
    rng = np.random.default_rng(seed)
    g_ids, inv = np.unique(groups, return_inverse=True)
    ca = np.bincount(inv, weights=(pa == y).astype(float), minlength=len(g_ids))
    cb = np.bincount(inv, weights=(pb == y).astype(float), minlength=len(g_ids))
    cn = np.bincount(inv, minlength=len(g_ids)).astype(float)
    diffs = []
    for _ in range(n):
        s = rng.integers(0, len(g_ids), len(g_ids))
        diffs.append((cb[s].sum() - ca[s].sum()) / cn[s].sum())
    d = (cb.sum() - ca.sum()) / cn.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(d), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("lid", "accent"), required=True)
    ap.add_argument("--emb", type=Path, required=True, help="ecapa_embed.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--locales", default="", help="comma-separated; default: every folder in --emb")
    ap.add_argument("--holdout", default="", help="lid: locales kept out of training, still tested")
    ap.add_argument("--models-dir", type=Path, default=Path("D:/aa-models"))
    ap.add_argument("--train-params", choices=("all", "out", "bias"), default="all")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kd", type=float, default=None, help="default 1.0 for lid, 0 for accent")
    ap.add_argument("--l2sp", type=float, default=1e-2)
    ap.add_argument("--cos-scale", type=float, default=30.0, help="accent: logit scale of the cosine head")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--export", type=Path)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from audioanalizer.ecapa import _loadables, load_classifier, load_hparams, resolve_snapshot

    torch.manual_seed(args.seed)
    info = json.loads((args.emb / "labels.json").read_text(encoding="utf-8"))
    labels: list[str] = info["labels"]
    kd = args.kd if args.kd is not None else (1.0 if args.task == "lid" else 0.0)
    locales = [s for s in args.locales.split(",") if s] or sorted(
        p.name for p in args.emb.iterdir() if p.is_dir() and (p / "test.npz").is_file())
    holdout = {s for s in args.holdout.split(",") if s}
    args.out.mkdir(parents=True, exist_ok=True)
    log(f"task {args.task}, model {info['model']}, {len(labels)} labels, locales {locales}, holdout {sorted(holdout)}")

    data = {}
    for split in ("train", "dev", "test"):
        locs = [l for l in locales if not (split != "test" and l in holdout)]
        arr, meta = load_split(args.emb, locs, split)
        if not meta:
            raise SystemExit(f"no {split} embeddings for {locs}")
        y = targets(args.task, meta, labels)
        data[split] = (arr, meta, y)
        log(f"{split}: {len(meta)} rows, {int((y >= 0).sum())} with a target in the label set, "
            f"{len(set(y[y >= 0].tolist()))} classes")

    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    clf = load_classifier(info["model"], args.models_dir, "cpu")
    base = copy.deepcopy(clf.mods["classifier"]).float().to(dev).eval()
    head = copy.deepcopy(clf.mods["classifier"]).float().to(dev).eval()  # eval: batch-norm stats fixed
    for p in base.parameters():
        p.requires_grad_(False)
    named = dict(head.named_parameters())
    if args.train_params == "all":
        train_names = list(named)
    elif args.train_params == "out":
        train_names = [n for n in named if n.startswith("out.") or n == "weight"]
    else:
        train_names = [n for n in named if n.startswith("out.") and n.endswith("bias")]
    if not train_names:
        raise SystemExit(f"--train-params {args.train_params}: nothing to train in this head")
    for n, p in named.items():
        p.requires_grad_(n in train_names)
    init = {n: named[n].detach().clone() for n in train_names}
    cosine = info["output_kind"] == "cosine"
    log(f"training {train_names} ({sum(named[n].numel() for n in train_names)} parameters), kd {kd}, l2sp {args.l2sp}")

    def logits(m, x: torch.Tensor) -> torch.Tensor:
        o = m(x[:, None, :]).squeeze(1)
        return o * args.cos_scale if cosine else o  # x-vector head: already log-softmax

    def predict(m, x: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for b in range(0, len(x), 4096):
                t = torch.from_numpy(x[b: b + 4096].astype(np.float32)).to(dev)
                out.append(F.log_softmax(logits(m, t), dim=-1).cpu().numpy())
        return np.concatenate(out)

    tr_arr, tr_meta, tr_y = data["train"]
    keep = tr_y >= 0
    x_tr = torch.from_numpy(tr_arr["emb"][keep].astype(np.float32)).to(dev)
    y_tr = torch.from_numpy(tr_y[keep]).to(dev)
    by_class = defaultdict(list)
    for i, c in enumerate(tr_y[keep].tolist()):
        by_class[c].append(i)
    classes = sorted(by_class)
    all_idx = torch.tensor([i for c in classes for i in by_class[c]], dtype=torch.long)
    counts = torch.tensor([len(by_class[c]) for c in classes], dtype=torch.long)
    offsets = torch.cumsum(counts, 0) - counts
    with torch.no_grad():
        base_logp_tr = torch.cat([F.log_softmax(logits(base, x_tr[b: b + 4096]), dim=-1)
                                  for b in range(0, len(x_tr), 4096)])

    dv_arr, _dv_meta, dv_y = data["dev"]
    dv_keep = dv_y >= 0
    x_dv, y_dv = dv_arr["emb"][dv_keep], dv_y[dv_keep]
    base_dev = balanced_accuracy(y_dv, predict(base, x_dv).argmax(1))
    log(f"original head dev balanced accuracy {base_dev:.4f} ({len(y_dv)} rows)")

    opt = torch.optim.AdamW([named[n] for n in train_names], lr=args.lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    best = (base_dev, 0, copy.deepcopy(head.state_dict()))
    hist = open(args.out / "train.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        cls = torch.randint(0, len(classes), (args.batch,), generator=gen)  # classes uniformly, then a clip
        pick = (torch.rand(args.batch, generator=gen) * counts[cls]).long().clamp(max=counts[cls] - 1)
        idx = all_idx[offsets[cls] + pick].to(dev)
        lp = F.log_softmax(logits(head, x_tr[idx]), dim=-1)
        ce = F.nll_loss(lp, y_tr[idx])
        loss = ce
        kl = torch.zeros((), device=dev)
        if kd > 0:
            kl = F.kl_div(lp, base_logp_tr[idx], log_target=True, reduction="batchmean")
            loss = loss + kd * kl
        sp = sum(((named[n] - init[n]) ** 2).sum() for n in train_names)
        loss = loss + args.l2sp * sp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            score = balanced_accuracy(y_dv, predict(head, x_dv).argmax(1))
            rec = {"step": step, "ce": round(ce.item(), 4), "kl": round(kl.item(), 4), "l2sp": round(sp.item(), 4),
                   "dev_bal_acc": round(score, 4), "s": round(time.time() - t0, 1)}
            hist.write(json.dumps(rec) + "\n")
            hist.flush()
            if score > best[0]:
                best = (score, step, copy.deepcopy(head.state_dict()))
            if step % (args.eval_every * 5) == 0 or step == args.steps:
                log(json.dumps(rec))
    hist.close()
    head.load_state_dict(best[2])
    log(f"best dev balanced accuracy {best[0]:.4f} at step {best[1]} (original {base_dev:.4f})"
        + ("; no step beat the original head, which is kept" if best[1] == 0 else ""))

    # ------------------------------------------------------------------ test report
    te_arr, te_meta, te_y = data["test"]
    lp_base, lp_new = predict(base, te_arr["emb"]), predict(head, te_arr["emb"])
    pb, pn = lp_base.argmax(1), lp_new.argmax(1)
    crops = te_arr["crop"]
    spk = np.array([r["_dir"] + ":" + r["spk"] for r in te_meta])
    held = np.array([r["_dir"] in holdout for r in te_meta])
    present = sorted(set(te_y[te_y >= 0].tolist()))
    short = [lab.split(":")[0].strip("'") for lab in labels]
    report: dict = {"task": args.task, "model": info["model"], "locales": locales, "holdout": sorted(holdout),
                    "train_rows": int(keep.sum()), "classes_trained": [short[c] for c in classes],
                    "best_step": best[1], "dev_bal_acc": {"original": round(base_dev, 4), "new": round(best[0], 4)},
                    "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                    "kd": kd, "out_of_label_set_test_rows": int((te_y < 0).sum()), "by_crop": {}}

    def block(mask: np.ndarray) -> dict:
        y, a, b = te_y[mask], pb[mask], pn[mask]
        if not len(y):
            return {}
        d, lo, hi = cluster_bootstrap(y, a, b, spk[mask])
        mask_present = np.full(len(labels), -np.inf)
        mask_present[present] = 0.0
        ra = (lp_base[mask] + mask_present).argmax(1)
        rb = (lp_new[mask] + mask_present).argmax(1)
        per = {}
        for c in sorted(set(y.tolist())):
            m = y == c
            per[short[c]] = {"n": int(m.sum()), "original": round(float((a[m] == c).mean()), 4),
                             "new": round(float((b[m] == c).mean()), 4)}
        conf_a = Counter((short[t], short[p]) for t, p in zip(y, a) if t != p).most_common(10)
        conf_b = Counter((short[t], short[p]) for t, p in zip(y, b) if t != p).most_common(10)
        return {"rows": int(len(y)), "speakers": int(len(set(spk[mask]))),
                "accuracy": {"original": round(float((a == y).mean()), 4), "new": round(float((b == y).mean()), 4),
                             "diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)]},
                "accuracy_within_test_languages": {"original": round(float((ra == y).mean()), 4),
                                                   "new": round(float((rb == y).mean()), 4)},
                "balanced_accuracy": {"original": round(balanced_accuracy(y, a), 4),
                                      "new": round(balanced_accuracy(y, b), 4)},
                "per_class_recall": per,
                "top_confusions_original": [[f"{t}->{p}", n] for (t, p), n in conf_a],
                "top_confusions_new": [[f"{t}->{p}", n] for (t, p), n in conf_b]}

    for c in sorted(set(crops.tolist())):
        m = (crops == c) & (te_y >= 0)
        secs = te_arr["sec"][crops == c]
        entry = {"mean_sec": round(float(secs.mean()), 2), "trained_languages": block(m & ~held)}
        if holdout:
            entry["holdout_languages"] = block(m & held)
        if args.task == "accent":  # per speaker: the mean posterior over the speaker's clips
            sp_rows = defaultdict(list)
            for i in np.nonzero(m)[0]:
                sp_rows[spk[i]].append(i)
            ys, a_s, b_s = [], [], []
            for _s, ii in sp_rows.items():
                ii = np.array(ii)
                ys.append(int(te_y[ii[0]]))
                a_s.append(int(np.exp(lp_base[ii]).mean(0).argmax()))
                b_s.append(int(np.exp(lp_new[ii]).mean(0).argmax()))
            ys, a_s, b_s = np.array(ys), np.array(a_s), np.array(b_s)
            entry["per_speaker"] = {"speakers": int(len(ys)),
                                    "accuracy": {"original": round(float((a_s == ys).mean()), 4),
                                                 "new": round(float((b_s == ys).mean()), 4)},
                                    "balanced_accuracy": {"original": round(balanced_accuracy(ys, a_s), 4),
                                                          "new": round(balanced_accuracy(ys, b_s), 4)}}
        report["by_crop"][str(c)] = entry
    torch.save({"task": args.task, "model": info["model"], "labels": labels, "state": head.state_dict(),
                "report": report}, args.out / "head.pt")
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_markdown(report, args.out / "report.md")
    log(f"report: {args.out / 'report.md'}")

    if args.export:
        export(args, info["model"], head, resolve_snapshot, load_hparams, _loadables, load_classifier, te_arr, report)


def write_markdown(rep: dict, path: Path) -> None:
    lines = [f"# {rep['task']} head fine-tune of {rep['model']}", "",
             f"- locales: {', '.join(rep['locales'])}; holdout: {', '.join(rep['holdout']) or 'none'}",
             f"- training rows {rep['train_rows']}, classes {len(rep['classes_trained'])}; best step {rep['best_step']}",
             f"- dev balanced accuracy: original {rep['dev_bal_acc']['original']}, new {rep['dev_bal_acc']['new']}",
             f"- test rows outside the label set: {rep['out_of_label_set_test_rows']}", ""]
    for c, e in rep["by_crop"].items():
        lines.append(f"## crop {c} (mean {e['mean_sec']} s)")
        for part in ("trained_languages", "holdout_languages"):
            b = e.get(part)
            if not b:
                continue
            a = b["accuracy"]
            lines += [f"### {part.replace('_', ' ')}: {b['rows']} rows, {b['speakers']} speakers",
                      f"- accuracy {a['original']} -> {a['new']} (diff {a['diff']}, 95 % CI {a['ci95']}, speaker bootstrap)",
                      f"- balanced accuracy {b['balanced_accuracy']['original']} -> {b['balanced_accuracy']['new']}",
                      f"- within the test languages only: {b['accuracy_within_test_languages']['original']} -> "
                      f"{b['accuracy_within_test_languages']['new']}",
                      "", "| class | n | original | new |", "|---|---:|---:|---:|"]
            lines += [f"| {k} | {v['n']} | {v['original']} | {v['new']} |" for k, v in b["per_class_recall"].items()]
            lines += ["", "top confusions, original: " + ", ".join(f"{k} {n}" for k, n in b["top_confusions_original"]),
                      "", "top confusions, new: " + ", ".join(f"{k} {n}" for k, n in b["top_confusions_new"]), ""]
        if "per_speaker" in e:
            ps = e["per_speaker"]
            lines += [f"- per speaker ({ps['speakers']}): accuracy {ps['accuracy']['original']} -> {ps['accuracy']['new']}, "
                      f"balanced {ps['balanced_accuracy']['original']} -> {ps['balanced_accuracy']['new']}", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export(args, model_id, head, resolve_snapshot, load_hparams, loadables, load_classifier, te_arr, report) -> None:
    import torch

    snap = resolve_snapshot(model_id, args.models_dir)
    dest = args.export
    dest.mkdir(parents=True, exist_ok=True)
    for f in snap.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)  # follows the HF cache symlinks
    ckpt = next(fn for name, _e, fn in loadables(load_hparams(snap / "hyperparams.yaml")) if name == "classifier")
    state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save(state, dest / ckpt)
    (dest / "FINETUNED.md").write_text(
        f"Classifier head of {model_id} fine-tuned by scripts/finetune/ecapa_head.py on "
        f"{time.strftime('%Y-%m-%d')} (AudioAnalizer).\n"
        f"Embedding model unchanged; label set unchanged. Training data: Common Voice 27.0 (CC0-1.0), "
        f"locales {', '.join(report['locales'])}.\nThe original model's license applies "
        f"(see README.md).\nReport: {args.out / 'report.md'}\n", encoding="utf-8")
    # check: the exported folder loads and gives the head's output
    clf = load_classifier(str(dest), args.models_dir, "cpu")
    x = torch.from_numpy(te_arr["emb"][:64].astype(np.float32))
    with torch.no_grad():
        a = clf.mods["classifier"](x[:, None, :]).squeeze(1)
        b = head.cpu()(x[:, None, :]).squeeze(1)
    err = float((a - b).abs().max())
    log(f"exported to {dest}; reload check max abs difference {err:.2e}")
    if err > 1e-4:
        raise SystemExit("export check failed")


if __name__ == "__main__":
    main()
