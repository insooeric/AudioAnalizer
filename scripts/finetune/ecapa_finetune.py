"""Fine-tune a whole ECAPA accent classifier (embedding model and head) on Common Voice clips, keeping the label
set, so the result is a drop-in replacement for config.text.accent_model. Runs on the MSI; never on the laptop.

ecapa_head.py trains only the head on frozen embeddings, so accents the embedding model does not separate stay
mixed up (2026-11-13: Jzuluaga/accent-id-commonaccent_ecapa test accuracy 0.423 -> 0.445 with the head alone).
This script also trains the embedding model, on audio.

Data: a cv_accent_subset.py folder (--data): train.jsonl, dev.jsonl, test.jsonl, clips/. Target: the clip's
accents field mapped to one of the model's labels (ecapa_head.accent_label); other clips are left out.

--locale fr / de / es (docs/ACCENT_AFFECT_PLAN.md part A): a new label set (ecapa_head.ACCENT_RULES_BY_LOCALE, the
labels with train clips) in place of the model's 16 English accents. The head is then a new cosine classifier whose
class vectors start at the mean embedding of up to --init-clips train clips of the class (the frozen model's),
--kd is 0, and "original" in the report is that nearest-class-mean head on the frozen embedding model: what the head
alone gives before any training. The export writes the new label file and the head size into the hyperparams.

Training:
- starts from the model's own weights; the modules stay in eval mode, so batch-norm statistics are fixed (their
  scale and shift still train); the first --freeze-blocks blocks of the embedding model do not train;
- each batch draws classes with probability proportional to (clips of the class) ** --class-power (0: uniform,
  1: as in the data), then a speaker of that class uniformly, then one of the speaker's clips;
- every batch has one crop length, drawn between --crop-min and --crop-max seconds; a crop is cut at a random
  place of the silence-trimmed clip (ecapa_embed.trim); a shorter clip is repeated to the length;
- loss: cross-entropy of the cosine scores times --cos-scale, plus --kd times the KL divergence from the frozen
  original model's posterior on the same crop (it keeps what the original model knew);
- AdamW: --lr for the embedding model, --head-lr for the head; linear warm-up for --warmup steps, then cosine
  decay to zero at --steps.
- Every --eval-every steps the dev split is scored (whole clips, as ecapa_embed.py --crops full: trimmed, at most
  --max-sec). The step with the best mean of accuracy and balanced accuracy is kept; the original model's dev
  score is the bar (if no step beats it, the original weights are kept and reported).

Report (test split, whole clips), in the format of ecapa_head.py (report.json, report.md; ecapa_head.write_markdown):
accuracy of the original and the new model with a speaker-cluster bootstrap 95 % interval of the difference,
balanced accuracy, per-class recall, top confusions, per speaker (the mean posterior over a speaker's clips, as the
pipeline pools a speaker's windows).

GPU memory (2026-11-14): the MSI's RTX 3060 has 6 GB, and the Windows driver silently moves what does not fit into
shared system memory, which makes a step about 100 times slower (batch 32 of 2-6 s crops in fp32 needed about 23 GB:
no evaluation after 70 min). --mem-fraction caps PyTorch's allocator (default 0.9 of the card), so a setting that does
not fit stops with an out-of-memory error at once; --amp runs the forward passes of training in bfloat16 (about half
the activation memory); --log-every prints speed and peak memory between evaluations.

Output folder: model.pt (the kept state), train.jsonl (one line per evaluation), report.json, report.md.
--export DIR writes a model folder (the original snapshot's files with the new embedding_model and classifier
checkpoints) that config.text.accent_model can name, and checks that it loads and gives the same scores.

    python scripts/finetune/ecapa_finetune.py --data D:/aa-train/data/cv27acc-all/en --out D:/aa-train/ft/accent-en-f1 \
        --export D:/aa-models/finetuned/accent-en-f1
    python scripts/finetune/ecapa_finetune.py --locale fr --data D:/aa-train/data/cv27acc/fr \
        --out D:/aa-train/ft/accent-fr-n1 --export D:/aa-models/finetuned/accent-fr-n1
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecapa_embed import SR, cut, decode, trim  # noqa: E402
from ecapa_head import (  # noqa: E402
    accent_labels,
    balanced_accuracy,
    cluster_bootstrap,
    log,
    targets,
    write_markdown,
)


def read_split(data: Path, split: str, labels: list[str], limit: int | None,
               locale: str = "en") -> tuple[list[dict], np.ndarray]:
    with open(data / f"{split}.jsonl", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    if limit:
        recs = recs[:limit]
    for r in recs:
        r["_dir"] = locale
    y = targets("accent", recs, labels)
    keep = [i for i in range(len(recs)) if y[i] >= 0]
    return [recs[i] for i in keep], y[keep]


class CropSet:
    """Map-style dataset: item (record index, samples, seed) -> (a crop of that many samples, record index)."""

    def __init__(self, data: Path, paths: list[str], trim_db: float):
        self.data, self.paths, self.trim_db = str(data), paths, trim_db

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, item):
        i, n, seed = item
        x = trim(decode(Path(self.data) / self.paths[i]), self.trim_db)
        if len(x) == 0:
            x = np.zeros(n, dtype=np.float32)
        if len(x) < n:
            x = np.tile(x, n // len(x) + 1)
        start = random.Random(seed).randint(0, len(x) - n)
        return x[start: start + n].astype(np.float32), i


def collate(items):
    """(crops [B, T], record indices [B]); a top-level function, so Windows worker processes can pickle it."""
    import torch
    return torch.from_numpy(np.stack([x for x, _i in items])), torch.tensor([i for _x, i in items], dtype=torch.long)


class Batches:
    """Batch sampler: --steps batches of (record index, crop samples, seed); one crop length per batch."""

    def __init__(self, y: np.ndarray, spk: list[str], steps: int, batch: int, power: float, crop: tuple[float, float],
                 quantum: float, seed: int):
        self.steps, self.batch, self.crop, self.quantum, self.seed = steps, batch, crop, quantum, seed
        by: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, (c, s) in enumerate(zip(y.tolist(), spk)):
            by[c][s].append(i)
        self.classes = sorted(by)
        self.spk_lists = [[by[c][s] for s in sorted(by[c])] for c in self.classes]
        n = np.array([sum(len(v) for v in by[c].values()) for c in self.classes], dtype=np.float64)
        p = n ** power
        self.p = p / p.sum()

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for step in range(self.steps):
            sec = math.floor(rng.uniform(*self.crop) / self.quantum) * self.quantum
            n = int(round(max(sec, self.quantum) * SR))
            cls = rng.choice(len(self.classes), size=self.batch, p=self.p)
            out = []
            for k, c in enumerate(cls):
                spks = self.spk_lists[c]
                clips = spks[rng.integers(len(spks))]
                out.append((clips[rng.integers(len(clips))], n, int(self.seed * 1_000_003 + step * 1009 + k)))
            yield out


def load_full(data: Path, recs: list[dict], max_sec: float, quantum: float, min_sec: float, trim_db: float,
              workers: int) -> list[np.ndarray]:
    """Whole clips as ecapa_embed.py --crops full cuts them (seeded per clip, so every run cuts the same piece)."""
    def one(i: int) -> np.ndarray:
        x = trim(decode(data / recs[i]["path"]), trim_db)
        y = cut(x, "full", 0.0, 0.0, max_sec, quantum, min_sec, random.Random(i))
        return y if y is not None else x[: int(min_sec * SR)]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, range(len(recs))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="cv_accent_subset.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Jzuluaga/accent-id-commonaccent_ecapa")
    ap.add_argument("--locale", default="en", help="en: the model's labels; fr / de / es: a new label set and head")
    ap.add_argument("--init-clips", type=int, default=200,
                    help="with a new label set: clips per class for the class-mean start of the head")
    ap.add_argument("--models-dir", type=Path, default=Path("D:/aa-models"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5, help="embedding model")
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--kd", type=float, default=None, help="default 1.0; 0 with a new label set")
    ap.add_argument("--class-power", type=float, default=0.5)
    ap.add_argument("--crop-min", type=float, default=2.0)
    ap.add_argument("--crop-max", type=float, default=6.0)
    ap.add_argument("--freeze-blocks", type=int, default=0)
    ap.add_argument("--cos-scale", type=float, default=30.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--max-sec", type=float, default=10.0)
    ap.add_argument("--min-sec", type=float, default=0.75)
    ap.add_argument("--quantum", type=float, default=0.25)
    ap.add_argument("--trim-db", type=float, default=35.0)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-train", type=int, default=None, help="first N train clips only (smoke tests)")
    ap.add_argument("--max-eval", type=int, default=None, help="first N dev and test clips only (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--export", type=Path)
    ap.add_argument("--mem-fraction", type=float, default=0.9,
                    help="cap of PyTorch's GPU memory, share of the card (0: no cap)")
    ap.add_argument("--amp", action="store_true", help="training forward passes in bfloat16 autocast")
    ap.add_argument("--log-every", type=int, default=50, help="log speed and peak GPU memory every N steps (0: off)")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from audioanalizer.ecapa import CosineClassifier, _loadables, load_classifier, load_hparams, resolve_snapshot

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    if dev.startswith("cuda") and args.mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    clf = load_classifier(args.model, args.models_dir, "cpu")
    if clf.output_kind != "cosine":
        raise SystemExit(f"{args.model}: output {clf.output_kind}; this script handles cosine (accent) heads only")
    new_labels = args.locale != "en"
    kd = args.kd if args.kd is not None else (0.0 if new_labels else 1.0)
    if new_labels:  # the locale's labels that have train clips, in rule order; a new cosine head of that size
        cand = accent_labels(args.locale)
        _recs, y_all = read_split(args.data, "train", cand, args.max_train, args.locale)
        labels = [cand[c] for c in sorted(set(y_all.tolist()))]
        if len(labels) < 2:
            raise SystemExit(f"--locale {args.locale}: train clips for {labels} only")
        emb_dim = int(clf.mods["classifier"].weight.shape[1])
        clf.mods["classifier"] = CosineClassifier(input_size=emb_dim, out_neurons=len(labels))
    else:
        labels = [str(lab) for lab in clf.labels]
    short = [lab.split(":")[0].strip("'") for lab in labels]
    feats_mod = torch.nn.ModuleDict({k: clf.mods[k] for k in ("compute_features", "mean_var_norm")}).to(dev).eval()
    new = torch.nn.ModuleDict({k: clf.mods[k] for k in ("embedding_model", "classifier")}).float().to(dev).eval()
    base = copy.deepcopy(new).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    emb_params, head_params = [], []
    for i, blk in enumerate(new["embedding_model"].blocks):
        for p in blk.parameters():
            p.requires_grad_(i >= args.freeze_blocks)
    for name, p in new["embedding_model"].named_parameters():
        if not name.startswith("blocks."):
            p.requires_grad_(True)
        if p.requires_grad:
            emb_params.append(p)
    for p in new["classifier"].parameters():
        p.requires_grad_(True)
        head_params.append(p)
    new_note = f" (new: {', '.join(labels)})" if new_labels else ""
    log(f"{args.model}: {len(labels)} labels{new_note}; training {sum(p.numel() for p in emb_params)} embedding "
        f"and {sum(p.numel() for p in head_params)} head parameters on {dev}; kd {kd}")

    tr, y_tr = read_split(args.data, "train", labels, args.max_train, args.locale)
    dv, y_dv = read_split(args.data, "dev", labels, args.max_eval, args.locale)
    te, y_te = read_split(args.data, "test", labels, args.max_eval, args.locale)
    log(f"clips with a target: train {len(tr)} ({len({r['spk'] for r in tr})} speakers), dev {len(dv)}, test {len(te)}")
    t0 = time.time()
    dv_wav = load_full(args.data, dv, args.max_sec, args.quantum, args.min_sec, args.trim_db, args.workers)
    te_wav = load_full(args.data, te, args.max_sec, args.quantum, args.min_sec, args.trim_db, args.workers)
    log(f"dev and test audio decoded in {time.time() - t0:.0f} s")

    def feats(wav: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            lens = torch.ones(wav.shape[0], device=wav.device)
            return feats_mod["mean_var_norm"](feats_mod["compute_features"](wav), lens)

    def logits(m, f: torch.Tensor) -> torch.Tensor:
        return m["classifier"](m["embedding_model"](f)).squeeze(1) * args.cos_scale

    def score(m, wavs: list[np.ndarray]) -> np.ndarray:
        """Log-posteriors [N, C] of whole clips; clips of one length are batched (no padding)."""
        out = np.zeros((len(wavs), len(labels)), dtype=np.float32)
        by_len: dict[int, list[int]] = defaultdict(list)
        for i, w in enumerate(wavs):
            by_len[len(w)].append(i)
        with torch.no_grad():
            for _n, ii in sorted(by_len.items()):
                for b in range(0, len(ii), args.eval_batch):
                    kk = ii[b: b + args.eval_batch]
                    w = torch.from_numpy(np.stack([wavs[k] for k in kk])).to(dev)
                    out[kk] = F.log_softmax(logits(m, feats(w)), dim=-1).float().cpu().numpy()
        return out

    def embed(m, wavs: list[np.ndarray]) -> np.ndarray:
        """Unit-length embeddings [N, D] of whole clips (batched by length, as score)."""
        out: np.ndarray | None = None
        by_len: dict[int, list[int]] = defaultdict(list)
        for i, w in enumerate(wavs):
            by_len[len(w)].append(i)
        with torch.no_grad():
            for _n, ii in sorted(by_len.items()):
                for b in range(0, len(ii), args.eval_batch):
                    kk = ii[b: b + args.eval_batch]
                    w = torch.from_numpy(np.stack([wavs[k] for k in kk])).to(dev)
                    v = F.normalize(m["embedding_model"](feats(w)).squeeze(1).float(), dim=-1).cpu().numpy()
                    if out is None:
                        out = np.zeros((len(wavs), v.shape[1]), dtype=np.float32)
                    out[kk] = v
        return out

    def dev_score(lp: np.ndarray) -> dict:
        p = lp.argmax(1)
        acc, bal = float((p == y_dv).mean()), balanced_accuracy(y_dv, p)
        return {"acc": round(acc, 4), "bal_acc": round(bal, 4), "mean": round((acc + bal) / 2, 4)}

    if new_labels:  # class vectors: the mean unit embedding of up to --init-clips train clips per class
        pick = [int(i) for c in range(len(labels)) for i in np.nonzero(y_tr == c)[0][: args.init_clips]]
        wavs = load_full(args.data, [tr[i] for i in pick], args.max_sec, args.quantum, args.min_sec, args.trim_db,
                         args.workers)
        e = embed(new, wavs)
        yy = y_tr[pick]
        means = np.stack([e[yy == c].mean(0) for c in range(len(labels))])
        with torch.no_grad():
            w = torch.from_numpy(means / np.linalg.norm(means, axis=1, keepdims=True)).to(dev)
            new["classifier"].weight.copy_(w)
            base["classifier"].weight.copy_(w)
        log(f"new head: class means of {len(pick)} train clips")
    base_dev = dev_score(score(base, dv_wav))
    log(f"original model dev: {base_dev}" + (" (nearest class mean on the frozen embedding)" if new_labels else ""))

    loader = torch.utils.data.DataLoader(
        CropSet(args.data, [r["path"] for r in tr], args.trim_db),
        batch_sampler=Batches(y_tr, [r["spk"] for r in tr], args.steps, args.batch, args.class_power,
                              (args.crop_min, args.crop_max), args.quantum, args.seed),
        num_workers=args.workers, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
        collate_fn=collate)
    item_y = torch.from_numpy(y_tr).long()
    opt = torch.optim.AdamW([{"params": emb_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
                            weight_decay=0.0)
    lr0 = [g["lr"] for g in opt.param_groups]
    best = (base_dev["mean"], 0, None, base_dev)
    hist = open(args.out / "train.jsonl", "w", encoding="utf-8")
    hist.write(json.dumps({"step": 0, "dev": base_dev}) + "\n")
    amp = args.amp and dev.startswith("cuda")
    t0 = time.time()
    ce_sum = kl_sum = 0.0
    n_sum = 0
    for step, (wav, idx) in enumerate(loader, start=1):
        yb = item_y[idx].to(dev)
        f = feats(wav.to(dev, non_blocking=True))
        frac = step / max(1, args.warmup) if step <= args.warmup else \
            0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g, l0 in zip(opt.param_groups, lr0):
            g["lr"] = l0 * frac
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z = logits(new, f)
        lp = F.log_softmax(z.float(), dim=-1)
        ce = F.nll_loss(lp, yb)
        loss = ce
        kl = torch.zeros((), device=dev)
        if kd > 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                zb = logits(base, f)
            lp_base = F.log_softmax(zb.float(), dim=-1)
            kl = F.kl_div(lp, lp_base, log_target=True, reduction="batchmean")
            loss = loss + kd * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(emb_params + head_params, 5.0)
        opt.step()
        ce_sum += ce.item()
        kl_sum += kl.item()
        n_sum += 1
        if args.log_every and step % args.log_every == 0:
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.startswith("cuda") else 0.0
            log(f"step {step}/{args.steps}: {step / (time.time() - t0):.2f} steps/s, ce {ce_sum / n_sum:.4f}, "
                f"kl {kl_sum / n_sum:.4f}, crop {wav.shape[1] / SR:.2f} s, peak GPU memory {peak:.2f} GB")
        if step % args.eval_every == 0 or step == args.steps:
            d = dev_score(score(new, dv_wav))
            rec = {"step": step, "ce": round(ce_sum / n_sum, 4), "kl": round(kl_sum / n_sum, 4), "dev": d,
                   "lr": round(opt.param_groups[0]["lr"], 8), "s": round(time.time() - t0, 1),
                   "steps_per_s": round(step / (time.time() - t0), 2)}
            ce_sum = kl_sum = 0.0
            n_sum = 0
            hist.write(json.dumps(rec) + "\n")
            hist.flush()
            log(json.dumps(rec))
            if d["mean"] > best[0]:
                best = (d["mean"], step, {k: v.detach().cpu().clone() for k, v in new.state_dict().items()}, d)
                torch.save({"step": step, "state": best[2]}, args.out / "model.pt")
    hist.close()
    if best[2] is not None:
        new.load_state_dict(best[2])
    else:
        new.load_state_dict(base.state_dict())
        torch.save({"step": 0, "state": {k: v.cpu() for k, v in new.state_dict().items()}}, args.out / "model.pt")
    log(f"best dev {best[3]} at step {best[1]} (original {base_dev})"
        + ("; no step beat the original model, which is kept" if best[1] == 0 else ""))

    # ------------------------------------------------------------------ test report (format of ecapa_head.py)
    lp_a, lp_b = score(base, te_wav), score(new, te_wav)
    pa, pb = lp_a.argmax(1), lp_b.argmax(1)
    spk = np.array([f"{args.locale}:" + r["spk"] for r in te])
    d, lo, hi = cluster_bootstrap(y_te, pa, pb, spk)
    present = sorted(set(y_te.tolist()))
    mask_present = np.full(len(labels), -np.inf)
    mask_present[present] = 0.0
    ra, rb = (lp_a + mask_present).argmax(1), (lp_b + mask_present).argmax(1)
    per = {short[c]: {"n": int((y_te == c).sum()), "original": round(float((pa[y_te == c] == c).mean()), 4),
                      "new": round(float((pb[y_te == c] == c).mean()), 4)} for c in present}
    conf_a = Counter((short[t], short[p]) for t, p in zip(y_te, pa) if t != p).most_common(10)
    conf_b = Counter((short[t], short[p]) for t, p in zip(y_te, pb) if t != p).most_common(10)
    block = {"rows": int(len(y_te)), "speakers": int(len(set(spk))),
             "accuracy": {"original": round(float((pa == y_te).mean()), 4), "new": round(float((pb == y_te).mean()), 4),
                          "diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)]},
             "accuracy_within_test_languages": {"original": round(float((ra == y_te).mean()), 4),
                                                "new": round(float((rb == y_te).mean()), 4)},
             "balanced_accuracy": {"original": round(balanced_accuracy(y_te, pa), 4),
                                   "new": round(balanced_accuracy(y_te, pb), 4)},
             "per_class_recall": per,
             "top_confusions_original": [[f"{t}->{p}", n] for (t, p), n in conf_a],
             "top_confusions_new": [[f"{t}->{p}", n] for (t, p), n in conf_b]}
    sp_rows = defaultdict(list)
    for i, s in enumerate(spk):
        sp_rows[s].append(i)
    ys, a_s, b_s = [], [], []
    for ii in sp_rows.values():
        ii = np.array(ii)
        ys.append(int(y_te[ii[0]]))
        a_s.append(int(np.exp(lp_a[ii]).mean(0).argmax()))
        b_s.append(int(np.exp(lp_b[ii]).mean(0).argmax()))
    ys, a_s, b_s = np.array(ys), np.array(a_s), np.array(b_s)
    sd, slo, shi = cluster_bootstrap(ys, a_s, b_s, np.arange(len(ys)))
    per_speaker = {"speakers": int(len(ys)),
                   "accuracy": {"original": round(float((a_s == ys).mean()), 4), "new": round(float((b_s == ys).mean()), 4),
                                "diff": round(sd, 4), "ci95": [round(slo, 4), round(shi, 4)]},
                   "balanced_accuracy": {"original": round(balanced_accuracy(ys, a_s), 4),
                                         "new": round(balanced_accuracy(ys, b_s), 4)}}
    secs = np.array([len(w) / SR for w in te_wav])
    report = {"task": "accent (whole model, ecapa_finetune.py)" + (", new label set" if new_labels else ""),
              "model": args.model, "locales": [args.locale], "holdout": [], "labels": labels, "kd": kd,
              "train_rows": len(tr), "classes_trained": [short[c] for c in sorted(set(y_tr.tolist()))],
              "best_step": best[1], "dev_bal_acc": {"original": base_dev["bal_acc"], "new": best[3]["bal_acc"]},
              "dev": {"original": base_dev, "new": best[3]},
              "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "out_of_label_set_test_rows": 0,
              "by_crop": {"0": {"mean_sec": round(float(secs.mean()), 2), "trained_languages": block,
                                "per_speaker": per_speaker}}}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_markdown(report, args.out / "report.md")
    with open(args.out / "report.md", "a", encoding="utf-8") as f:
        f.write(f"- per speaker accuracy diff {per_speaker['accuracy']['diff']}, 95 % CI {per_speaker['accuracy']['ci95']} "
                f"(speaker bootstrap)\n- dev: original {base_dev}, new {best[3]}\n")
    log(f"report: {args.out / 'report.md'}; test accuracy {block['accuracy']}, balanced {block['balanced_accuracy']}")

    if args.export:
        snap = resolve_snapshot(args.model, args.models_dir)
        dest = args.export
        dest.mkdir(parents=True, exist_ok=True)
        for fp in snap.iterdir():
            if fp.is_file():
                shutil.copy2(fp, dest / fp.name)  # follows the HF cache symlinks
        files = {name: fn for name, _e, fn in _loadables(load_hparams(snap / "hyperparams.yaml"))}
        for name in ("embedding_model", "classifier"):
            torch.save({k: v.detach().cpu() for k, v in new[name].state_dict().items()}, dest / files[name])
        if new_labels:
            write_new_labels(dest, files["label_encoder"], labels)
        label_note = f"New label set ({args.locale}): {', '.join(labels)}" if new_labels else "Label set unchanged"
        (dest / "FINETUNED.md").write_text(
            f"{args.model} (embedding model and classifier) fine-tuned by scripts/finetune/ecapa_finetune.py on "
            f"{time.strftime('%Y-%m-%d')} (AudioAnalizer). {label_note}. Training data: Common Voice 27.0 "
            f"{args.locale} (CC0-1.0), {args.data}.\nThe original model's license applies (see README.md).\n"
            f"Report: {args.out / 'report.md'}\n", encoding="utf-8")
        chk = load_classifier(str(dest), args.models_dir, dev)
        n = int(args.min_sec * SR)
        w = torch.from_numpy(np.stack([x[:n] for x in te_wav if len(x) >= n][:16])).to(dev)
        with torch.no_grad():
            a = chk.mods["classifier"](chk.encode_batch(w)).squeeze(1)
            b = new["classifier"](new["embedding_model"](feats(w))).squeeze(1)
        err = float((a - b).abs().max())
        log(f"exported to {dest}; reload check max abs difference {err:.2e}")
        if err > 1e-3:
            raise SystemExit("export check failed")


def write_new_labels(dest: Path, label_file: str, labels: list[str]) -> None:
    """A new label set in an exported snapshot: the label file (SpeechBrain CategoricalEncoder format) and the head
    size in hyperparams.yaml (CommonAccent's n_languages, VoxLingua107's out_n_neurons)."""
    hp = dest / "hyperparams.yaml"
    text = hp.read_text(encoding="utf-8")
    text, n = re.subn(r"(?m)^(n_languages|out_n_neurons):\s*\d+", lambda m: f"{m.group(1)}: {len(labels)}", text)
    if n != 1:
        raise SystemExit(f"{hp}: {n} head-size lines (n_languages / out_n_neurons), expected 1")
    hp.write_text(text, encoding="utf-8")
    lines = [f"{lab!r} => {i}" for i, lab in enumerate(labels)] + ["================", "'starting_index' => 0"]
    (dest / label_file).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
