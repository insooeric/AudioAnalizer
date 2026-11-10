"""ASR benchmark on test utterances, run the way the analyzer runs: utterances are joined
into ~10-minute sessions with 2 s of silence between them, each session goes through
VAD -> language ID -> routed STT -> forced alignment with the default settings, and every
timed word is given back to the utterance it falls in. Scoring is per utterance.

    python bench/run_asr.py esb:librispeech:test.clean --limit 400 -o out/ls_clean.jsonl
    python bench/run_asr.py fleurs:de_de --engine whisper -o out/fleurs_de_whisper.jsonl

Datasets (see bench/README.md for where they come from):
  esb:<config>:<split>   the Open ASR Leaderboard test sets (hf-audio/esb-datasets-test-only-sorted
                         parquet under <data>/esb/<config>/)
  fleurs:<lang_dir>      FLEURS test (<data>/fleurs/data/<lang>/test.tsv, audio in
                         <data>/fleurs/<lang>_test/)
Engines:
  pipeline   the default config (Granite Speech -> Qwen3-ASR -> Whisper by language)
  whisper    Whisper large-v3 alone (stt.backend whisper): the anchor that ties these
             numbers to published Whisper results on the same sets
Options --noise / --snr mix noise into every utterance first (bench/noise.py).
Writes one JSON line per utterance (id, language, duration, reference, hypothesis, models,
session warnings); an existing output is resumed session by session. Score with
bench/score_asr.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.stages.language_id import LanguageId
from audioanalizer.pipeline.stages.stt import Stt
from audioanalizer.pipeline.stages.vad import Vad

SR = 16000
GAP_SEC = 2.0  # silence between joined utterances
SESSION_SEC = 600.0


def _decode_bytes(data: bytes) -> np.ndarray:
    import miniaudio

    snd = miniaudio.decode(data, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1,
                           sample_rate=SR)
    return np.frombuffer(snd.samples, dtype=np.float32).copy()


def _sample(n: int, limit: int | None, seed: int) -> list[int]:
    if limit and limit < n:
        return sorted(random.Random(seed).sample(range(n), limit))
    return list(range(n))


def load_esb(root: Path, config: str, split: str, limit: int | None, seed: int):
    """(id, language, reference, audio) of a random sample (`limit`) of an ESB test set."""
    import pyarrow.parquet as pq

    files = sorted((root / "esb" / config).glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(f"no {config}/{split}-*.parquet under {root / 'esb'}")
    index = []
    for fi, f in enumerate(files):
        n = pq.ParquetFile(f).metadata.num_rows
        index.extend((fi, row) for row in range(n))
    picks = _sample(len(index), limit, seed)
    print(f"{config}/{split}: {len(picks)} of {len(index)} utterances", flush=True)
    by_file: dict[int, list[int]] = {}
    for p in picks:
        by_file.setdefault(index[p][0], []).append(index[p][1])
    for fi, rows in sorted(by_file.items()):
        table = pq.ParquetFile(files[fi]).read(columns=["id", "text", "audio"])
        for row in rows:
            rec = table.slice(row, 1).to_pylist()[0]
            yield rec["id"], "en", rec["text"], _decode_bytes(rec["audio"]["bytes"])


def load_fleurs(root: Path, lang_dir: str, limit: int | None, seed: int):
    from audioanalizer import media

    base = root / "fleurs"
    rows, seen = [], set()
    for line in (base / "data" / lang_dir / "test.tsv").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 3 and cols[1] not in seen:  # one row per recording
            seen.add(cols[1])
            rows.append((cols[0], cols[1], cols[2]))
    picks = _sample(len(rows), limit, seed)
    print(f"fleurs {lang_dir}: {len(picks)} of {len(rows)} utterances", flush=True)
    audio_dir = base / f"{lang_dir}_test"
    if not audio_dir.is_dir():  # an older extraction: <lang>_test (ko_test for ko_kr)
        audio_dir = base / f"{lang_dir.split('_')[0]}_test"
    found = {p.name: p for p in audio_dir.rglob("*.wav")}
    lang = lang_dir.split("_")[0].replace("cmn", "zh")
    for k in picks:
        uid, fname, text = rows[k]
        if fname in found:
            yield f"{uid}:{fname}", lang, text, media.decode(found[fname], SR)


def make_config(engine: str, models_dir: Path | None, device: str,
                config: Path | None = None) -> Config:
    """The analyzer's config (`config`, a YAML like configs/default.yaml, else the defaults)
    with the models dir, the device and, for --engine whisper, Whisper alone."""
    cfg = Config.load(config)
    if models_dir is not None:
        cfg.models_dir = models_dir
    cfg.device = device
    if engine == "whisper":
        cfg.stt.backend = "whisper"
    return cfg


def sessions(items, session_sec: float = SESSION_SEC):
    """Utterances in groups of about `session_sec` seconds (one language per group)."""
    group: list = []
    total = 0.0
    for item in items:
        if group and (total >= session_sec or item[1] != group[-1][1]):
            yield group
            group, total = [], 0.0
        group.append(item)
        total += len(item[3]) / SR + GAP_SEC
    if group:
        yield group


def join(group) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """The session's audio and each utterance's [start, end) in it."""
    gap = np.zeros(round(GAP_SEC * SR), dtype=np.float32)
    parts, spans, t = [gap], [], GAP_SEC
    for *_, audio in group:
        parts.extend([audio.astype(np.float32), gap])
        spans.append((t, t + len(audio) / SR))
        t += len(audio) / SR + GAP_SEC
    return np.concatenate(parts), spans


def assign(segments, spans: list[tuple[float, float]]) -> list[list[tuple[str, str]]]:
    """(text, model) pieces per utterance: timed words by their midpoint (the utterance it
    falls in, else the nearest one). A segment without word timings (the aligner failed on
    it) has its words spread evenly over its span, each placed by its share of the time: a
    30-second chunk across three utterances is not given to one of them whole."""
    out: list[list[tuple[str, str]]] = [[] for _ in spans]
    mids = np.array([(s + e) / 2 for s, e in spans])

    def owner(t: float) -> int:
        for k, (s, e) in enumerate(spans):
            if s - GAP_SEC / 2 <= t < e + GAP_SEC / 2:
                return k
        return int(np.argmin(np.abs(mids - t)))

    for seg in sorted(segments, key=lambda s: s.start_sec):
        if seg.words:
            for w in seg.words:
                out[owner((w.start_sec + w.end_sec) / 2)].append((w.text.strip(), seg.model or ""))
        elif seg.text.strip():
            words = seg.text.split()
            step = (seg.end_sec - seg.start_sec) / len(words)
            for k, w in enumerate(words):
                out[owner(seg.start_sec + (k + 0.5) * step)].append((w, seg.model or ""))
    return out


def main(argv: list[str] | None = None) -> int:
    from audioanalizer.cli import _quiet_libraries

    _quiet_libraries()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--engine", choices=("pipeline", "whisper"), default="pipeline")
    ap.add_argument("--data", type=Path, default=Path(r"D:\aa-bench"))
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="random sample of this many")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--session-sec", type=float, default=SESSION_SEC)
    ap.add_argument("--noise", default=None, help="white | pink | babble (bench/noise.py)")
    ap.add_argument("--snr", type=float, default=10.0, help="dB, with --noise")
    ap.add_argument("--config", type=Path, default=None,
                    help="analyzer config YAML to run instead of the defaults (e.g. other tiers)")
    args = ap.parse_args(argv)

    kind, _, rest = args.dataset.partition(":")
    if kind == "esb":
        config, _, split = rest.partition(":")
        items = load_esb(args.data, config, split or "test", args.limit, args.seed)
    elif kind == "fleurs":
        items = load_fleurs(args.data, rest, args.limit, args.seed)
    else:
        raise SystemExit(f"unknown dataset {args.dataset!r}")
    if args.noise:
        sys.path.insert(0, str(Path(__file__).parent))
        from noise import add_noise

        items = add_noise(items, args.noise, args.snr, args.seed)

    cfg = make_config(args.engine, args.models_dir, args.device, args.config)
    cfg.apply_env()
    stages = [Vad(), LanguageId(), Stt()]
    done: set[str] = set()
    if args.output.exists():
        done = {json.loads(line)["id"] for line in args.output.read_text(encoding="utf-8").splitlines()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0, audio_sec, n = time.perf_counter(), 0.0, 0
    with args.output.open("a", encoding="utf-8") as out:
        for k, group in enumerate(sessions(items, args.session_sec)):
            if all(g[0] in done for g in group):
                continue
            audio, spans = join(group)
            ctx = Context(config=cfg, input_path=Path(f"session{k}.wav"))
            ctx.audio, ctx.sample_rate, ctx.device = audio, SR, args.device
            err = None
            t = time.perf_counter()
            for st in stages:
                try:
                    st(ctx)
                except Exception as exc:  # noqa: BLE001 - a failed session is scored empty
                    err = f"{st.name}: {type(exc).__name__}: {exc}"
                    break
            sec = time.perf_counter() - t
            speech = sum(e - s for s, e in spans)
            warnings = sorted({w.code for w in ctx.warnings})
            for (uid, lang, ref, _), (s, e), got in zip(group, spans, assign(ctx.stt_segments, spans),
                                                        strict=True):
                if uid in done:
                    continue
                rec = {
                    "id": uid, "language": lang, "duration_sec": round(e - s, 3),
                    "reference": ref, "hypothesis": " ".join(text for text, _ in got),
                    "models": sorted({m for _, m in got if m}), "session": k,
                    "session_warnings": warnings, "error": err,
                    "sec": round(sec * (e - s) / max(speech, 1e-9), 3),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            n += len(group)
            audio_sec += speech
            el = time.perf_counter() - t0
            print(f"session {k}: {len(group)} utterances, {speech / 60:.1f} min in {sec:.0f} s; "
                  f"total {n}, RTFx {audio_sec / el:.1f}" + (f"; {err}" if err else ""), flush=True)
    el = time.perf_counter() - t0
    print(f"finished {n} in {el:.0f} s, RTFx {audio_sec / max(el, 1e-9):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
