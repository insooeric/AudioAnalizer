"""Numerical parity of audioanalizer.ecapa with SpeechBrain's EncoderClassifier.

audioanalizer.ecapa ports SpeechBrain's ECAPA-TDNN inference (Fbank, sentence mean norm,
ECAPA_TDNN, the cosine and x-vector heads, the label file) so that the project needs no
speechbrain package. This script checks the port against the original for both models the
analyzer uses, on the machine where torch runs (the second PC).

Run it in a THROWAWAY venv, never the project venv: speechbrain pulls in soundfile, whose
wheels bundle libsndfile (LGPL-2.1). The models must already be cached
(scripts/download_models.py); nothing is downloaded (HF_HUB_OFFLINE=1).

    py -3 -m venv %TEMP%\\ecapa-parity
    %TEMP%\\ecapa-parity\\Scripts\\python -m pip install torch "speechbrain>=1.1" pyyaml scipy
    %TEMP%\\ecapa-parity\\Scripts\\python scripts\\check_ecapa_parity.py
    %TEMP%\\ecapa-parity\\Scripts\\python scripts\\check_ecapa_parity.py --models-dir D:\\models
        --device cuda --atol 1e-3

Both sides read the same snapshot folder in <models_dir>/hub: ours in place, SpeechBrain
through from_hparams with that folder as the source (files copied into a temporary folder,
deleted at exit). For each model and input it prints max |ours - SpeechBrain| of

    fbank     compute_features on the same waveforms
    norm      mean_var_norm on SpeechBrain's features
    embed     embedding_model on SpeechBrain's normalised features
    head      classifier on SpeechBrain's embeddings
    encode    encode_batch, end to end
    out_prob  classify_batch, end to end (log-posteriors or cosines)

and whether classify_batch's index and text labels agree; before that, the largest
difference between the loaded weights (expected 0) and whether the label maps agree.
Inputs: the audio bundled with each model repo, synthetic signals (each a batch of one, no
wav_lens), and one zero-padded batch of all of them (wav_lens < 1).

The port follows SpeechBrain 1.1's InputNormalization. On a padded batch SpeechBrain 1.0.x
counts a sequence's valid frames with round() where 1.1 effectively uses ceil(), so with
speechbrain 1.0.x the padded batch can differ; it is then reported but not counted.

Exit status: 0 when every counted difference is within --atol and every label agrees, else 1.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

REPOS = ("speechbrain/lang-id-voxlingua107-ecapa", "Jzuluaga/accent-id-commonaccent_ecapa")
ROOT = Path(__file__).resolve().parents[1]
SR = 16000
STAGES = ("fbank", "norm", "embed", "head", "encode", "out_prob")


def _default_models_dir() -> Path:
    env = os.environ.get("AUDIOANALIZER_MODELS_DIR")  # as audioanalizer.config
    return Path(env).expanduser() if env else Path.home() / ".cache" / "audioanalizer" / "models"


def _import_ecapa():
    """src/audioanalizer/ecapa.py by path: the package's __init__ needs pydantic, this
    module only torch, numpy and pyyaml."""
    path = ROOT / "src" / "audioanalizer" / "ecapa.py"
    spec = importlib.util.spec_from_file_location("audioanalizer_ecapa_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def _load_speechbrain(snapshot: Path, device: str, savedir: Path):
    from speechbrain.inference.classifiers import EncoderClassifier

    kwargs = {}
    try:
        from speechbrain.utils.fetching import LocalStrategy

        kwargs["local_strategy"] = LocalStrategy.COPY  # Windows symlinks need admin rights
    except ImportError:
        pass
    # speechbrain 1.0.x also fetches an optional custom.py, and copying a missing local file
    # raises FileNotFoundError there; a file already in savedir is used as is.
    (savedir / "custom.py").write_text("", encoding="utf-8")
    return EncoderClassifier.from_hparams(
        source=snapshot.as_posix(),
        savedir=str(savedir),
        run_opts={"device": device},
        # the yaml's paths point at the HF repo id; read the same local snapshot instead
        overrides={"pretrained_path": snapshot.as_posix()},
        **kwargs,
    )


def _read_wav(path: Path) -> np.ndarray:
    """A PCM-16 wav as float32 at 16 kHz (mono mixdown, polyphase resampling)."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: only 16-bit PCM is read here")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
        x = x.reshape(-1, w.getnchannels()).mean(axis=1) / 32768.0
        sr = w.getframerate()
    if sr != SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def _synthetic() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    t = np.arange(int(3.0 * SR)) / SR
    f0 = 120.0 + 100.0 * t / t[-1]  # a rising "voice": 12 harmonics with a slow envelope
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voiced = sum(np.sin(k * phase) / k for k in range(1, 13))
    voiced *= 0.3 * (0.6 + 0.4 * np.sin(2 * np.pi * 1.5 * t))
    voiced += 0.01 * rng.standard_normal(t.size)
    burst = np.concatenate(
        [0.2 * rng.standard_normal(int(0.7 * SR)), 1e-3 * rng.standard_normal(int(1.3 * SR))]
    )
    long = 0.05 * rng.standard_normal(int(12.0 * SR)) + 0.1 * np.sin(2 * np.pi * 440 * (
        np.arange(int(12.0 * SR)) / SR))
    return [
        ("noise 0.8 s", 0.1 * rng.standard_normal(int(0.8 * SR))),
        ("voiced 3 s", voiced),
        ("burst+quiet 2 s", burst),
        ("noise+tone 12 s", long),
    ]


def _inputs(snapshot: Path, max_files: int) -> list[tuple[str, np.ndarray]]:
    files = sorted(p for p in snapshot.rglob("*.wav"))[:max_files]
    real = [(p.name, _read_wav(p)) for p in files]
    return [(name, x.astype(np.float32)) for name, x in real + _synthetic()]


def _pad(signals: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    longest = max(len(x) for x in signals)
    batch = np.zeros((len(signals), longest), dtype=np.float32)
    for k, x in enumerate(signals):
        batch[k, : len(x)] = x
    return batch, np.array([len(x) / longest for x in signals], dtype=np.float32)


def _maxdiff(a, b) -> float:
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    if a.shape != b.shape:
        return float("inf")
    return float((a - b).abs().max()) if a.numel() else 0.0


def _compare(torch, ours, sb, wavs: np.ndarray, lens: np.ndarray | None, device: str) -> dict:
    """Max abs difference per stage, each stage fed SpeechBrain's input to it, plus the
    end-to-end encode / classify results."""
    w = torch.from_numpy(wavs).to(device)
    lens_t = torch.ones(w.shape[0], device=device) if lens is None else (
        torch.from_numpy(lens).to(device))
    out: dict = {}
    with torch.no_grad():
        sb_feats = sb.mods.compute_features(w)
        out["fbank"] = _maxdiff(ours.mods["compute_features"](w), sb_feats)
        sb_norm = sb.mods.mean_var_norm(sb_feats.clone(), lens_t)
        out["norm"] = _maxdiff(ours.mods["mean_var_norm"](sb_feats.clone(), lens_t), sb_norm)
        sb_emb = sb.mods.embedding_model(sb_norm.clone(), lens_t)
        out["embed"] = _maxdiff(ours.mods["embedding_model"](sb_norm.clone(), lens_t), sb_emb)
        out["head"] = _maxdiff(ours.mods["classifier"](sb_emb.clone()), sb.mods.classifier(sb_emb))
        lens_arg = None if lens is None else torch.from_numpy(lens)
        out["encode"] = _maxdiff(ours.encode_batch(w, lens_arg), sb.encode_batch(w, lens_arg))
        o_prob, o_score, o_index, o_lab = ours.classify_batch(w, lens_arg)
        s_prob, s_score, s_index, s_lab = sb.classify_batch(w, lens_arg)
    out["out_prob"] = _maxdiff(o_prob, s_prob)
    out["score"] = _maxdiff(o_score, s_score)
    out["labels_ok"] = bool(torch.equal(o_index.cpu(), s_index.cpu())) and list(o_lab) == list(
        s_lab
    )
    out["labels"] = list(s_lab)
    return out


def _check_model(ecapa, torch, repo: str, models_dir: Path, device: str, atol: float,
                 max_files: int, sb_is_1_0: bool) -> bool:
    snapshot = ecapa.resolve_snapshot(repo, models_dir, offline=True)
    print(f"\n== {repo}\n   snapshot {snapshot}")
    ours = ecapa.load_classifier(repo, models_dir, device, offline=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        sb = _load_speechbrain(snapshot, device, Path(tmp))
        ok = True

        sb_labels = dict(sb.hparams.label_encoder.ind2lab)
        labels_ok = dict(ours.hparams.label_encoder.ind2lab) == sb_labels
        ok &= labels_ok
        print(f"   label map: {len(sb_labels)} labels, {'same' if labels_ok else 'DIFFERENT'}")
        print(f"   out_prob holds {ours.output_kind}")
        for name in ("embedding_model", "classifier"):
            a, b = ours.mods[name].state_dict(), sb.mods[name].state_dict()
            if set(a) != set(b):
                print(f"   weights {name}: KEY SETS DIFFER ({len(set(a) ^ set(b))} keys)")
                ok = False
                continue
            d = max((_maxdiff(a[k].float(), b[k].float()) for k in a), default=0.0)
            ok &= d <= atol
            print(f"   weights {name}: {len(a)} tensors, max |d| = {d:.3g}")

        cases = [(name, x[None, :], None) for name, x in _inputs(snapshot, max_files)]
        batch, lens = _pad([x[0] for _name, x, _lens in cases])
        cases.append((f"padded batch of {len(lens)}", batch, lens))

        print("   " + f"{'input':<28}" + "".join(f"{s:>10}" for s in STAGES) + "  labels")
        for name, wavs, case_lens in cases:
            r = _compare(torch, ours, sb, wavs, case_lens, device)
            within = all(r[s] <= atol for s in STAGES) and r["score"] <= atol
            counted = not (sb_is_1_0 and case_lens is not None)
            verdict = "ok" if within and r["labels_ok"] else "FAIL"
            if not counted and verdict == "FAIL":
                verdict = "differs (speechbrain 1.0.x, not counted)"
            elif counted:
                ok &= within and r["labels_ok"]
            shown = r["labels"][0] if len(r["labels"]) == 1 else f"{len(r['labels'])} labels"
            print(
                "   " + f"{name[:27]:<28}" + "".join(f"{r[s]:>10.2e}" for s in STAGES)
                + f"  {'same' if r['labels_ok'] else 'DIFFER'} ({shown}) {verdict}"
            )
    print(f"   {repo}: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models-dir", type=Path, default=_default_models_dir())
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--atol", type=float, default=1e-3,
                    help="max allowed abs difference at every stage (default 1e-3)")
    ap.add_argument("--max-files", type=int, default=4,
                    help="bundled audio files per model (default 4)")
    ap.add_argument("--only", choices=REPOS, help="check one model")
    args = ap.parse_args(argv)

    # Both sides read the HF cache under the models dir, offline.
    os.environ["HF_HUB_CACHE"] = str(args.models_dir / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"

    import speechbrain
    import torch

    ecapa = _import_ecapa()
    version = getattr(speechbrain, "__version__", "unknown")
    sb_is_1_0 = version.startswith(("1.0.", "0."))
    print(f"torch {torch.__version__}, speechbrain {version}, device {args.device}, "
          f"atol {args.atol:g}, models dir {args.models_dir}")
    results = []
    for repo in (args.only,) if args.only else REPOS:
        results.append(_check_model(ecapa, torch, repo, args.models_dir, args.device,
                                    args.atol, args.max_files, sb_is_1_0))
    print(f"\n{'PASS' if all(results) else 'FAIL'}: {sum(results)} of {len(results)} models")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
