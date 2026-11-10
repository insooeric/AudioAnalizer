"""Overlap separation on synthetic two-speaker mixtures with known sources.

For each pair of LibriSpeech test-clean speakers: a "recording" of each speaker's own
utterances (solo speech, as a meeting has), then one utterance of each mixed with a
partial overlap at a given level difference. The separator learns both voices from the
solo part (oracle speaker turns) and splits the overlap; reported is SI-SDR of each
speaker's estimate against the true source over the overlap, and of the plain mixture
(the baseline). With --asr, the overlapped utterances are also transcribed from the
mixture and from the separated streams (GPU).

    python bench/sep_synth.py --pairs 20 [--level-db -6] [--atoms 40] [--asr]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_asr import SR, _decode_bytes

from audioanalizer.separation import SeparationConfig, Separator


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = est - est.mean(), ref - ref.mean()
    alpha = float(est @ ref) / (float(ref @ ref) + 1e-12)
    target = alpha * ref
    noise = est - target
    return float(10 * np.log10((target @ target + 1e-12) / (noise @ noise + 1e-12)))


def load_by_speaker(root: Path):
    import pyarrow.parquet as pq

    f = root / "esb" / "librispeech" / "test.clean-00000-of-00001.parquet"
    t = pq.read_table(f, columns=["id", "text", "audio"]).to_pylist()
    by: dict[str, list] = {}
    for r in t:
        by.setdefault(r["id"].split("-")[0], []).append(r)
    return by


def build(by, a: str, b: str, rng: random.Random, level_db: float, overlap: float):
    """Recording, oracle segments, the overlapped pair's span and sources and texts."""
    ua, ub = rng.sample(by[a], len(by[a])), rng.sample(by[b], len(by[b]))
    test_a, test_b = ua.pop(), ub.pop()
    parts, segs, t = [], [], 0.0
    gap = np.zeros(int(0.5 * SR), np.float32)

    def put(x, spk):
        nonlocal t
        parts.extend([x, gap])
        segs.append((t, t + len(x) / SR, spk))
        t += len(x) / SR + 0.5

    solo = 0.0
    for ra, rb in zip(ua, ub, strict=False):
        if solo > 40:
            break
        xa, xb = _decode_bytes(ra["audio"]["bytes"]), _decode_bytes(rb["audio"]["bytes"])
        put(xa, a)
        put(xb, b)
        solo += len(xa) / SR
    sa, sb = _decode_bytes(test_a["audio"]["bytes"]), _decode_bytes(test_b["audio"]["bytes"])
    sa /= np.sqrt(np.mean(sa**2)) + 1e-9
    sb /= np.sqrt(np.mean(sb**2)) + 1e-9
    sb *= 10 ** (level_db / 20)
    start_b = int(len(sa) * (1 - overlap))
    n = max(len(sa), start_b + len(sb))
    src_a, src_b = np.zeros(n, np.float32), np.zeros(n, np.float32)
    src_a[: len(sa)] = sa * 0.05
    src_b[start_b : start_b + len(sb)] = sb * 0.05
    t0 = t
    segs.append((t0, t0 + len(sa) / SR, a))
    segs.append((t0 + start_b / SR, t0 + (start_b + len(sb)) / SR, b))
    parts.append(src_a + src_b)
    parts.append(gap)
    audio = np.concatenate(parts)
    ov = (t0 + start_b / SR, t0 + min(len(sa), start_b + len(sb)) / SR)
    return audio, segs, ov, t0, src_a, src_b, test_a["text"], test_b["text"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(r"D:\aa-bench"))
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--level-db", type=float, default=0.0, help="second speaker's level")
    ap.add_argument("--overlap", type=float, default=0.5, help="share of the first utterance")
    ap.add_argument("--atoms", type=int, default=40)
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--noise-atoms", type=int, default=8)
    ap.add_argument("--pitch", action="store_true")
    ap.add_argument("--context", type=int, default=0)
    ap.add_argument("--mask-power", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None, help="folder for wavs of the first pairs")
    args = ap.parse_args(argv)
    cfg = SeparationConfig(atoms=args.atoms, separate_iters=args.iters,
                           mask_power=args.mask_power, noise_atoms=args.noise_atoms,
                           pitch=args.pitch, context=args.context)
    by = load_by_speaker(args.data)
    spk = sorted(s for s, rs in by.items() if len(rs) >= 8)
    rng = random.Random(args.seed)
    rows = []
    for k in range(args.pairs):
        a, b = rng.sample(spk, 2)
        audio, segs, (os_, oe), t0, src_a, src_b, _ta, _tb = build(by, a, b, rng, args.level_db, args.overlap)
        sep = Separator(audio, SR, segs, cfg=cfg)
        est = sep.separate(os_, oe, (a, b))
        i0, i1 = round((os_ - t0) * SR), round((oe - t0) * SR)
        mix = (src_a + src_b)[i0:i1]
        ra, rb = src_a[i0:i1], src_b[i0:i1]
        ea, eb = est[a][: i1 - i0], est[b][: i1 - i0]
        row = {"pair": f"{a}-{b}", "overlap_sec": round(oe - os_, 2),
               "mix_a": si_sdr(mix, ra), "sep_a": si_sdr(ea, ra),
               "mix_b": si_sdr(mix, rb), "sep_b": si_sdr(eb, rb)}
        rows.append(row)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if args.save and k < 3:
            import wave

            args.save.mkdir(parents=True, exist_ok=True)
            for name, x in (("mix", mix), ("sep_a", ea), ("sep_b", eb), ("ref_a", ra), ("ref_b", rb)):
                with wave.open(str(args.save / f"pair{k}_{name}.wav"), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR)
                    y = x / (np.max(np.abs(x)) + 1e-9) * 0.9
                    w.writeframes((y * 32767).astype(np.int16).tobytes())
    m = {k: float(np.mean([r[k] for r in rows])) for k in ("mix_a", "sep_a", "mix_b", "sep_b")}
    print(f"mean SI-SDR  A: mixture {m['mix_a']:.2f} -> separated {m['sep_a']:.2f} dB "
          f"(+{m['sep_a'] - m['mix_a']:.2f});  B: {m['mix_b']:.2f} -> {m['sep_b']:.2f} dB "
          f"(+{m['sep_b'] - m['mix_b']:.2f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
