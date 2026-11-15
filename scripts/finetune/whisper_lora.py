"""LoRA fine-tuning of Whisper large-v3 on Common Voice subsets (cv_prepare.py output).

Runs on the MSI (RTX 3060 6 GB: --batch 1 or 2 with --accum) or a GCP A100 (--batch 16).
Never on the laptop.

Data: clips from one or more languages (each `--data DIR`, a cv_prepare.py locale folder) are
packed into Whisper windows: clips joined in random order with 0.2-0.6 s of silence until a
random target length between --min-window and 30 s, the transcripts joined with a space
(nothing for languages written without spaces). Decoder sequence:
<|startoftranscript|><|lang|><|transcribe|><|notimestamps|> text <|endoftext|>; the language
and task tokens are inputs only (no loss), so training cannot shift Whisper's language guess.

--drop-number-words (2026-11-14) leaves out the train clips whose sentence spells out a number from 10 up
(number_words.json, made by number_words.py): Common Voice has no digits, and the Italian pilot trained on all
clips wrote "duemila e venti" for "2020", which lost on FLEURS. Dev clips are kept, so dev loss stays comparable.

Resumable: every --ckpt-every steps the run folder gets ckpt/step_NNNNNN/ (adapter, optimizer,
scheduler, state); --resume picks up the newest. SIGTERM / SIGINT (Spot preemption, Ctrl-C)
saves a checkpoint before exiting. --sync-cmd runs after each checkpoint (e.g. gsutil rsync).

Run folder: config.json, env.json, train.log, metrics.jsonl (one JSON per log step / eval),
ckpt/, adapter_final.pt.

    python scripts/finetune/whisper_lora.py --data D:/aa-train/data/cv27/ka --run D:/aa-train/runs/ka-r32 \
        --models-dir D:/aa-models --batch 2 --accum 8 --epochs 2
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import os
import platform
import random
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora  # noqa: E402

SR = 16000
WINDOW = 30.0
NO_SPACE = {"ja", "zh", "th", "yue", "lo", "my", "km"}
LOCALE_TO_WHISPER = {"nb": "no", "nn": "nn", "jv": "jw"}


def whisper_lang(locale: str) -> str:
    base = locale.split("-")[0].lower()
    return LOCALE_TO_WHISPER.get(base, base)


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def decode_mp3(path: Path) -> np.ndarray:
    import miniaudio
    d = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32,
                              nchannels=1, sample_rate=SR)
    return np.frombuffer(d.samples, dtype=np.float32).copy()


class Clips:
    """All clips of the given language folders: path, text token ids, duration, language. `numbers`
    (locale -> number_words.matcher) drops the clips whose sentence has a spelled-out number."""

    def __init__(self, dirs: list[Path], split: str, tokenizer, max_tokens: int, numbers: dict | None = None):
        self.items: list[tuple[str, list[int], float, str]] = []
        self.number_dropped: dict[str, int] = {}
        dropped = 0
        for d in dirs:
            stats = json.loads((d / "stats.json").read_text(encoding="utf-8"))
            lang = whisper_lang(stats["locale"])
            has_number = numbers[stats["locale"]] if numbers else None
            self.number_dropped[stats["locale"]] = 0
            for r in read_manifest(d / f"{split}.jsonl"):
                if has_number and has_number(r["text"]):
                    self.number_dropped[stats["locale"]] += 1
                    continue
                ids = tokenizer.encode(" " + r["text"] if lang not in NO_SPACE else r["text"],
                                       add_special_tokens=False)
                if not ids or len(ids) > max_tokens or r["dur"] <= 0 or r["dur"] > WINDOW:
                    dropped += 1
                    continue
                self.items.append((str(d / r["path"]), ids, float(r["dur"]), lang))
        self.dropped = dropped


def pack(clips: Clips, seed: int, max_tokens: int, min_window: float) -> list[list[int]]:
    """Windows (lists of clip indices) of one language each, for one epoch."""
    rng = random.Random(seed)
    by_lang: dict[str, list[int]] = {}
    for i, (_p, _ids, _d, lang) in enumerate(clips.items):
        by_lang.setdefault(lang, []).append(i)
    windows: list[list[int]] = []
    for idx in by_lang.values():
        rng.shuffle(idx)
        cur: list[int] = []
        dur = tok = 0.0
        target = rng.uniform(min_window, WINDOW)
        for i in idx:
            _p, ids, d, _l = clips.items[i]
            gap = 0.6 if cur else 0.0
            if cur and (dur + gap + d > target or tok + len(ids) + 1 > max_tokens):
                windows.append(cur)
                cur, dur, tok = [], 0.0, 0.0
                target = rng.uniform(min_window, WINDOW)
                gap = 0.0
            cur.append(i)
            dur += gap + d
            tok += len(ids) + 1
        if cur:
            windows.append(cur)
    rng.shuffle(windows)
    return windows


class WindowSet(torch.utils.data.Dataset):
    def __init__(self, clips: Clips, windows: list[list[int]], fe, special: dict, seed: int):
        self.clips, self.windows, self.fe, self.special, self.seed = clips, windows, fe, special, seed

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, k: int):
        rng = random.Random(self.seed * 1_000_003 + k)
        parts, ids = [], []
        lang = self.clips.items[self.windows[k][0]][3]
        for n, i in enumerate(self.windows[k]):
            path, tids, _d, _l = self.clips.items[i]
            if n:
                parts.append(np.zeros(int(rng.uniform(0.2, 0.6) * SR), dtype=np.float32))
            parts.append(decode_mp3(Path(path)))
            ids += tids
        audio = np.concatenate(parts)[: int(WINDOW * SR)]
        feats = self.fe(audio, sampling_rate=SR, return_tensors="np").input_features[0]
        s = self.special
        full = [s["sot"], s["lang"][lang], s["transcribe"], s["notimestamps"]] + ids + [s["eot"]]
        dec_in = full[:-1]
        labels = full[1:]
        labels[:3] = [-100, -100, -100]  # language, task, notimestamps: inputs only
        return feats.astype(np.float16), dec_in, labels, len(audio) / SR


def collate(batch, pad_id: int):
    feats = torch.from_numpy(np.stack([b[0] for b in batch]))
    n = max(len(b[1]) for b in batch)
    dec = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        dec[i, : len(b[1])] = torch.tensor(b[1])
        lab[i, : len(b[2])] = torch.tensor(b[2])
    secs = sum(b[3] for b in batch)
    return feats, dec, lab, secs


def special_ids(tok, gen) -> dict:
    lang = {str(k).strip("<|>"): int(v) for k, v in gen.lang_to_id.items()}
    return {"sot": int(gen.decoder_start_token_id), "eot": int(tok.eos_token_id),
            "transcribe": int(gen.task_to_id["transcribe"]),
            "notimestamps": int(gen.no_timestamps_token_id), "lang": lang}


def latest_ckpt(run: Path) -> Path | None:
    c = sorted((run / "ckpt").glob("step_*"))
    c = [p for p in c if (p / "state.json").exists()]
    return c[-1] if c else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, action="append", required=True, help="cv_prepare locale folder (repeat)")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--base", default="openai/whisper-large-v3")
    ap.add_argument("--models-dir", type=Path, default=None, help="folder with hub/ (HF cache)")
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default=",".join(lora.DEFAULT_TARGETS))
    ap.add_argument("--skip", default=",".join(lora.DEFAULT_SKIP))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0: epochs)")
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop and save after this wall time")
    ap.add_argument("--min-window", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-windows", type=int, default=120)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--sync-cmd", default="", help="shell command run after each checkpoint, {run} = run folder")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    ap.add_argument("--drop-number-words", action="store_true",
                    help="leave out the train clips whose sentence spells out a number from 10 up "
                         "(number_words.py), so the LoRA keeps Whisper's digits")
    ap.add_argument("--number-words", type=Path, default=Path(__file__).resolve().parent / "number_words.json")
    args = ap.parse_args()

    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(run / "train.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("whisper_lora")
    metrics = open(run / "metrics.jsonl", "a", encoding="utf-8")

    def emit(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        metrics.write(json.dumps(kw) + "\n")
        metrics.flush()

    torch.manual_seed(args.seed)
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

    kw = {}
    if args.models_dir:
        kw = {"cache_dir": str(args.models_dir / "hub"), "local_files_only": True}
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    fe = WhisperFeatureExtractor.from_pretrained(args.base, **kw)
    tok = WhisperTokenizer.from_pretrained(args.base, **kw)
    model = WhisperForConditionalGeneration.from_pretrained(args.base, dtype=dtype,
                                                            attn_implementation="sdpa", **kw)
    model.config.use_cache = False
    targets = tuple(t for t in args.targets.split(",") if t)
    skip = tuple(s for s in args.skip.split(",") if s)
    names = lora.inject(model, r=args.r, alpha=args.alpha, dropout=args.dropout, targets=targets, skip=skip)
    model.cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = lora.trainable_parameters(model)
    n_train = sum(p.numel() for p in params)
    adapter_cfg = {"base": args.base, "r": args.r, "alpha": args.alpha, "targets": list(targets),
                   "skip": list(skip), "data": [str(d) for d in args.data]}

    special = special_ids(tok, model.generation_config)
    max_tokens = int(model.config.max_target_positions) - 6
    numbers = None
    if args.drop_number_words:
        import number_words

        locales = [json.loads((d / "stats.json").read_text(encoding="utf-8"))["locale"] for d in args.data]
        numbers = number_words.load_matchers(args.number_words, locales)
    train_clips = Clips(args.data, "train", tok, max_tokens, numbers)
    dev_clips = Clips(args.data, "dev", tok, max_tokens)
    if numbers:
        log.info("--drop-number-words: train clips left out per locale %s", json.dumps(train_clips.number_dropped))
    langs = sorted({c[3] for c in train_clips.items})
    train_hours = sum(c[2] for c in train_clips.items) / 3600
    win0 = pack(train_clips, args.seed, max_tokens, args.min_window)
    steps_per_epoch = math.ceil(len(win0) / (args.batch * args.accum))
    total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)

    cfg = vars(args).copy()
    cfg = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
           for k, v in cfg.items()}
    cfg.update({"languages": langs, "train_clips": len(train_clips.items), "train_hours": round(train_hours, 2),
                "dropped_clips": train_clips.dropped, "number_word_clips_dropped": train_clips.number_dropped,
                "windows_per_epoch": len(win0),
                "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                "lora_layers": len(names), "trainable_params": n_train})
    if not (run / "config.json").exists():
        (run / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    env = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
           "host": platform.node()}
    import transformers
    env["transformers"] = transformers.__version__
    (run / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    log.info("languages %s; train %d clips %.1f h (%d dropped); %d windows/epoch; %d steps/epoch; "
             "total %d steps; LoRA %d layers, %.1f M params; %s", langs, len(train_clips.items), train_hours,
             train_clips.dropped, len(win0), steps_per_epoch, total_steps, len(names), n_train / 1e6, env["gpu"])

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    # warmup at most a tenth of the run (a 2 h language has about 20 steps; 2026-11-13)
    warmup = max(1, min(args.warmup, total_steps // 10))

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, epoch, pos = 0, 0, 0
    if args.resume:
        ck = latest_ckpt(run)
        if ck:
            st = json.loads((ck / "state.json").read_text(encoding="utf-8"))
            blob = torch.load(ck / "adapter.pt", map_location="cpu", weights_only=True)
            mods = lora.lora_modules(model)
            with torch.no_grad():
                for n, m in mods.items():
                    m.lora_a.copy_(blob["state"][n]["a"])
                    m.lora_b.copy_(blob["state"][n]["b"])
            opt.load_state_dict(torch.load(ck / "optim.pt", map_location="cuda", weights_only=True))
            sched.load_state_dict(torch.load(ck / "sched.pt", weights_only=True))
            step, epoch, pos = st["step"], st["epoch"], st["pos"]
            log.info("resumed from %s: step %d, epoch %d, window %d", ck.name, step, epoch, pos)
            emit(event="resume", ckpt=ck.name, step=step)
        else:
            log.info("--resume: no checkpoint yet, starting fresh")

    def save_ckpt(reason: str) -> None:
        d = run / "ckpt" / f"step_{step:06d}"
        d.mkdir(parents=True, exist_ok=True)
        lora.save(model, adapter_cfg, d / "adapter.pt")
        torch.save(opt.state_dict(), d / "optim.pt")
        torch.save(sched.state_dict(), d / "sched.pt")
        (d / "state.json").write_text(json.dumps({"step": step, "epoch": epoch, "pos": pos, "reason": reason,
                                                  "time": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
        for old in sorted((run / "ckpt").glob("step_*"))[: -args.keep_ckpts]:
            for f in old.iterdir():
                f.unlink()
            old.rmdir()
        log.info("checkpoint %s (%s)", d.name, reason)
        emit(event="ckpt", step=step, reason=reason)
        if args.sync_cmd:
            cmd = args.sync_cmd.replace("{run}", str(run))
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            log.info("sync rc %d %s", r.returncode, (r.stderr or "").strip()[-300:])

    stop = {"flag": None}

    def on_signal(signum, _frame):
        stop["flag"] = signal.Signals(signum).name

    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_signal)

    dev_windows = pack(dev_clips, 12345, max_tokens, args.min_window)[: args.eval_windows]
    dev_set = WindowSet(dev_clips, dev_windows, fe, special, 12345)

    def evaluate() -> float:
        model.eval()
        tot, n = 0.0, 0
        dl = torch.utils.data.DataLoader(dev_set, batch_size=args.batch, num_workers=min(2, args.workers),
                                         collate_fn=functools.partial(collate, pad_id=special["eot"]))
        with torch.no_grad():
            for feats, dec, lab, _s in dl:
                with torch.autocast("cuda", dtype=dtype):
                    out = model(input_features=feats.cuda().to(dtype), decoder_input_ids=dec.cuda())
                logits = out.logits.float()
                loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab.cuda(),
                                                         ignore_index=-100, reduction="sum")
                tot += loss.item()
                n += int((lab != -100).sum())
        model.train()
        return tot / max(1, n)

    if step == 0:
        dl0 = evaluate()
        log.info("dev loss before training %.4f (%d windows)", dl0, len(dev_windows))
        emit(event="eval", step=0, dev_loss=dl0)

    t_start = time.time()
    t_log, secs_log, tok_log = time.time(), 0.0, 0
    loss_acc, n_acc = 0.0, 0
    done = False
    while not done:
        windows = pack(train_clips, args.seed + epoch, max_tokens, args.min_window)
        ds = WindowSet(train_clips, windows[pos:], fe, special, args.seed + epoch * 7919 + pos)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                         collate_fn=functools.partial(collate, pad_id=special["eot"]),
                                         persistent_workers=False, prefetch_factor=4 if args.workers else None)
        micro = 0
        for feats, dec, lab, secs in dl:
            with torch.autocast("cuda", dtype=dtype):
                out = model(input_features=feats.cuda().to(dtype), decoder_input_ids=dec.cuda())
            logits = out.logits.float()
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab.cuda(), ignore_index=-100)
            (loss / args.accum).backward()
            loss_acc += loss.item()
            n_acc += 1
            secs_log += secs
            tok_log += int((lab != -100).sum())
            micro += 1
            pos += feats.shape[0]
            if micro % args.accum:
                continue
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                dt = time.time() - t_log
                rec = {"event": "train", "step": step, "epoch": epoch, "loss": round(loss_acc / n_acc, 4),
                       "lr": sched.get_last_lr()[0], "grad_norm": round(gn, 3),
                       "audio_x_realtime": round(secs_log / dt, 1), "tokens_per_s": round(tok_log / dt, 1),
                       "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
                log.info("step %d/%d %s", step, total_steps, json.dumps(rec))
                emit(**rec)
                t_log, secs_log, tok_log, loss_acc, n_acc = time.time(), 0.0, 0, 0.0, 0
            if step % args.eval_every == 0:
                dl_ = evaluate()
                log.info("step %d dev loss %.4f", step, dl_)
                emit(event="eval", step=step, dev_loss=dl_)
            over_time = args.max_hours and (time.time() - t_start) / 3600 >= args.max_hours
            if step >= total_steps or stop["flag"] or over_time:
                done = True
                save_ckpt("final" if step >= total_steps else (stop["flag"] or "max_hours"))
                break
            if step % args.ckpt_every == 0:
                save_ckpt("periodic")
        else:
            epoch += 1
            pos = 0
            log.info("epoch %d done", epoch)
        if stop["flag"]:
            log.info("stopped by %s at step %d", stop["flag"], step)
            break
    if step >= total_steps:
        lora.save(model, adapter_cfg, run / "adapter_final.pt")
        dlf = evaluate()
        log.info("finished: %d steps in %.2f h; final dev loss %.4f", step, (time.time() - t_start) / 3600, dlf)
        emit(event="final", step=step, dev_loss=dlf, hours=round((time.time() - t_start) / 3600, 3))
        if args.sync_cmd:
            subprocess.run(args.sync_cmd.replace("{run}", str(run)), shell=True)
    metrics.close()


if __name__ == "__main__":
    main()
