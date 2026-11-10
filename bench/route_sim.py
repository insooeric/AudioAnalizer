"""Where the STT router sends each utterance, without running any ASR: VAD and language
ID only, on the same samples and sessions as bench/run_asr.py, then the routing rule
(and alternatives to it) applied to the cached language-ID windows.

    python bench/route_sim.py esb:librispeech:test.clean --limit 200 -o out/route_ls_clean.json
    python bench/route_sim.py mix:ko_kr+esb:librispeech:test.clean --limit 30 -o out/route_mix_ko.json
    python bench/route_sim.py --score out/route_*.json

mix:<fleurs lang>+<dataset> alternates utterances of the two in each session (a file in
which the language switches every utterance). The score is the share of each language's
speech time that reaches each route; a route without the language loses it (Korean on
Granite), the wrong route among those that have it only costs some accuracy.

Rules: current (overlap-weighted mean of the window posteriors, the router's rule);
geometric (normalised geometric mean of the windows: languages the windows agree on add
up, a language one window alone gives is not enough); file-prior (the piece's mean
posterior times the file's mean posterior, tempered).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_asr import SR, join, load_esb, load_fleurs, make_config, sessions

from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages.language_id import LanguageId
from audioanalizer.pipeline.stages.vad import Vad

FLOOR = 1e-4


def load(spec: str, data: Path, limit: int | None, seed: int, mix: tuple[int, int] = (1, 1)):
    kind, _, rest = spec.partition(":")
    if kind == "esb":
        config, _, split = rest.partition(":")
        return list(load_esb(data, config, split or "test", limit, seed))
    if kind == "fleurs":
        return list(load_fleurs(data, rest, limit, seed))
    if kind == "mix":
        a, _, b = rest.partition("+")
        na, nb = mix  # na of the first, then nb of the second, repeated
        xs = load(f"fleurs:{a}", data, limit * na if limit else None, seed)
        ys = load(b, data, limit * nb if limit else None, seed)
        items, langs = [], {}
        for k in range(min(len(xs) // na, len(ys) // nb)):
            for it in xs[k * na : (k + 1) * na] + ys[k * nb : (k + 1) * nb]:
                items.append((it[0], "mix", it[2], it[3]))  # one session language: kept together
                langs[it[0]] = it[1]
        return items, langs
    raise SystemExit(f"unknown dataset {spec!r}")


def collect(items, langs: dict[str, str] | None, device: str, models_dir: Path | None) -> list[dict]:
    cfg = make_config("pipeline", models_dir, device)
    cfg.apply_env()
    vad, lid = Vad(), LanguageId()
    out = []
    for k, group in enumerate(sessions(items)):
        audio, spans = join(group)
        ctx = Context(config=cfg, input_path=Path(f"session{k}.wav"))
        ctx.audio, ctx.sample_rate, ctx.device = audio, SR, device
        vad(ctx)
        lid(ctx)
        pieces = []
        for start, end in stt_mod.union_spans([(r.start_sec, r.end_sec) for r in ctx.speech_regions]):
            pieces.extend(stt_mod.split_long_region(start, end, audio, SR, cfg.stt.max_chunk_sec))
        out.append({
            "utterances": [{"id": g[0], "language": (langs or {}).get(g[0], g[1]), "start": s, "end": e}
                           for g, (s, e) in zip(group, spans, strict=True)],
            "pieces": pieces,
            "windows": [(w.start_sec, w.end_sec, w.posterior) for w in ctx.language_windows],
        })
        print(f"session {k}: {len(group)} utterances, {len(pieces)} pieces", flush=True)
    return out


VARIANTS = {  # --stt: the real router (Stt stage, transcription stubbed out) under these settings
    "no-check": {"whisper_route_check": False},
    "check": {"whisper_route_check": True},
    "check+prior": {"whisper_route_check": True, "file_language_prior": 0.5},
}


def collect_stt(items, langs, device: str, models_dir: Path | None) -> list[dict]:
    """Per session: utterances and, per variant, the routed chunks (start, end, route kind)."""
    from audioanalizer.pipeline.stages.stt import Stt

    cfg = make_config("pipeline", models_dir, device)
    cfg.apply_env()
    cfg.stt.unload_between_tiers = False  # keep Whisper loaded for the checks across sessions
    vad, lid = Vad(), LanguageId()
    routed: list[tuple[float, float, str]] = []

    def record(self, ctx, cfg_, chunks, routes, audio, state):
        routed.extend((c.start_sec, c.end_sec, c.route.kind) for c in chunks)
        return []

    Stt._run_routes = record  # no transcription: only where each chunk would go
    from audioanalizer.pipeline.stages import stt_models as M

    detect, seen = M.Whisper.detect_language, {}

    def cached(self, clip, sr):  # the variants check the same chunks: detect each once
        key = (len(clip), float(np.asarray(clip[::401], dtype=np.float64).sum()))
        if key not in seen:
            seen[key] = detect(self, clip, sr)
        return seen[key]

    M.Whisper.detect_language = cached
    stt = Stt()
    out = []
    for k, group in enumerate(sessions(items)):
        audio, spans = join(group)
        ctx = Context(config=cfg, input_path=Path(f"session{k}.wav"))
        ctx.audio, ctx.sample_rate, ctx.device = audio, SR, device
        vad(ctx)
        lid(ctx)
        rec = {"utterances": [{"id": g[0], "language": (langs or {}).get(g[0], g[1]), "start": s, "end": e}
                              for g, (s, e) in zip(group, spans, strict=True)], "variants": {}}
        for name, over in VARIANTS.items():
            for key, val in {"whisper_route_check": False, "file_language_prior": 0.0, **over}.items():
                setattr(ctx.config.stt, key, val)
            routed.clear()
            stt(ctx)
            rec["variants"][name] = list(routed)
        out.append(rec)
        print(f"session {k}: {len(group)} utterances", flush=True)
    return out


def score_stt(paths: list[Path]) -> None:
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        print()
        print(path.name)
        for name in VARIANTS:
            share: dict[str, dict[str, float]] = {}
            for session in data:
                for u in session["utterances"]:
                    acc = share.setdefault(u["language"], {})
                    for s, e, kind in session["variants"][name]:
                        ov = min(e, u["end"]) - max(s, u["start"])
                        if ov > 0:
                            acc[kind] = acc.get(kind, 0.0) + ov
            cells = []
            for lang, acc in sorted(share.items()):
                tot = sum(acc.values()) or 1.0
                cells.append(f"{lang}: " + " ".join(f"{k} {100 * v / tot:5.1f}%" for k, v in sorted(acc.items())))
            print(f"  {name:12} " + " | ".join(cells))


def _overlapping(s: float, e: float, windows):
    for ws, we, post in windows:
        ov = min(e, we) - max(s, ws)
        if ov > 0:
            yield ov, post


def posterior(rule: str, s: float, e: float, windows, file_prior: dict[str, float]) -> dict[str, float] | None:
    ws = list(_overlapping(s, e, windows))
    if not ws:
        return None
    total = sum(ov for ov, _ in ws)
    langs = {lang for _, p in ws for lang in p}
    if rule in ("geometric", "geo+prior"):
        logp = {lang: sum(ov * math.log(max(p.get(lang, 0.0), FLOOR)) for ov, p in ws) / total for lang in langs}
        m = max(logp.values())
        raw = {lang: math.exp(v - m) for lang, v in logp.items()}
        if rule == "geo+prior":
            raw = {lang: v * max(file_prior.get(lang, 0.0), FLOOR) ** 0.5 for lang, v in raw.items()}
    else:
        raw = {lang: sum(ov * p.get(lang, 0.0) for ov, p in ws) / total for lang in langs}
        if rule == "file-prior":
            raw = {lang: v * max(file_prior.get(lang, 0.0), FLOOR) ** 0.5 for lang, v in raw.items()}
    z = sum(raw.values()) or 1.0
    return {lang: v / z for lang, v in raw.items()}


def route_of(post, routes, max_unsupported: float) -> str:
    r = next((r for r in routes if r.takes(post, max_unsupported)), routes[-1])
    return r.kind


def simulate(session: dict, rule: str, routes, max_unsupported: float) -> list[tuple[float, float, str]]:
    windows = session["windows"]
    total = sum(we - ws for ws, we, _ in windows) or 1.0
    prior: dict[str, float] = {}
    for ws, we, p in windows:
        for lang, v in p.items():
            prior[lang] = prior.get(lang, 0.0) + (we - ws) * v / total
    posts = [posterior(rule, s, e, windows, prior) for s, e in session["pieces"]]
    known = [i for i, p in enumerate(posts) if p is not None]
    out = []
    for i, ((s, e), p) in enumerate(zip(session["pieces"], posts, strict=True)):
        if p is None and known:  # no window of its own: the nearest classified piece's
            p = posts[min(known, key=lambda j: abs(j - i))]
        out.append((s, e, route_of(p, routes, max_unsupported)))
    return out


def score(paths: list[Path], max_unsupported: float) -> None:
    from audioanalizer.config import Config

    routes = stt_mod.resolve_routes(Config().stt)
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{path.name}")
        for rule in ("current", "geometric", "file-prior", "geo+prior"):
            share: dict[str, dict[str, float]] = {}
            for session in data:
                routed = simulate(session, rule, routes, max_unsupported)
                for u in session["utterances"]:
                    acc = share.setdefault(u["language"], {})
                    for s, e, kind in routed:
                        ov = min(e, u["end"]) - max(s, u["start"])
                        if ov > 0:
                            acc[kind] = acc.get(kind, 0.0) + ov
            cells = []
            for lang, acc in sorted(share.items()):
                tot = sum(acc.values()) or 1.0
                cells.append(f"{lang}: " + " ".join(f"{k} {100 * v / tot:5.1f}%" for k, v in sorted(acc.items())))
            print(f"  {rule:11} " + " | ".join(cells))


def main(argv: list[str] | None = None) -> int:
    from audioanalizer.cli import _quiet_libraries

    _quiet_libraries()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--score", nargs="*", type=Path)
    ap.add_argument("--stt", action="store_true", help="route with the real Stt stage (Whisper checks)")
    ap.add_argument("--data", type=Path, default=Path(r"D:\aa-bench"))
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-unsupported", type=float, default=0.2)
    ap.add_argument("--mix", type=int, nargs=2, default=(1, 1), metavar=("A", "B"),
                    help="mix:A+B sessions repeat A utterances of the first, then B of the second")
    args = ap.parse_args(argv)
    if args.score:
        (score_stt if args.stt else lambda p: score(p, args.max_unsupported))(args.score)
        return 0
    loaded = load(args.dataset, args.data, args.limit, args.seed, tuple(args.mix))
    items, langs = loaded if isinstance(loaded, tuple) else (loaded, None)
    if args.stt:
        data = collect_stt(items, langs, args.device, args.models_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data), encoding="utf-8")
        score_stt([args.output])
        return 0
    data = collect(items, langs, args.device, args.models_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data), encoding="utf-8")
    score([args.output], args.max_unsupported)
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
