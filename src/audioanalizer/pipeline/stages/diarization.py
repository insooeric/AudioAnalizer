"""Who spoke when. Backend-swappable.

Backends (``config.diarization.backend``):

- ``pyannote``: ``config.diarization.model`` (default
  ``pyannote/speaker-diarization-community-1``) via ``pyannote.audio`` 4.x
  (``pyannote/speaker-diarization-3.1`` with 3.x also loads). Lazy import; weights
  come from the HF cache in ``models_dir/hub``, the token from ``$<hf_token_env>``.
  Telemetry is switched off. A missing package, missing / partial / gated weights or
  a failing device move fall back to ``simple`` with a ``BACKEND_FALLBACK`` warning.
- ``nemo``: not implemented. Falls back to ``simple`` with a warning.
- ``simple``: model-free MFCC(+log-f0) windows over the VAD regions, Ward
  agglomerative clustering, speaker count by a separation test (see
  :func:`simple_diarization`). One label per window, so it cannot represent
  overlapping speech: ``ctx.overlap_measurable`` is False and ``OVERLAP_NOT_MEASURED``
  is warned. Used by tests and ``Config.model_free()``.

Speaker ids are opaque ``SPK_00``, ``SPK_01``... ordered by first appearance.
"""

from __future__ import annotations

import inspect
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from audioanalizer.config import DiarizationConfig
from audioanalizer.pipeline.base import Context, DiarSegment, SpeechRegion
from audioanalizer.schema import output as S

# "simple" backend knobs (not language- or speaker-specific, so they live here)
_WIN_SEC = 0.5
_HOP_SEC = 0.25
_N_MFCC = 20
_N_MELS = 40
_F0_MIN_HZ = 60.0
_F0_MAX_HZ = 500.0
# log-f0 is one feature against 20 MFCCs; weight it so pitch can still split speakers.
_F0_WEIGHT = 3.0
# Speaker-count test. Two clusters are two speakers when their windows are at least this
# many pooled within-cluster standard deviations apart along the line joining their
# centroids (Fisher d'). Cutting ONE Gaussian cluster in two with a hyperplane already
# gives d' = 2.65 (3.46 for a uniform cluster); Ward cuts of one synthetic voice measured
# 2.6-3.5 and distinct synthetic voices >= 5.5. Not yet calibrated on real speech.
_MIN_SPEAKER_DPRIME = 4.5
# A cluster with less speech than this is a fragment (overlap, cough, transition), not a
# speaker: it never counts towards the speaker count and its windows join the nearest speaker.
_MIN_SPEAKER_SEC = 1.0
# The speaker count is chosen on at most this many evenly spaced windows (Ward linkage
# needs O(n^2) memory); every window is then assigned to the nearest speaker centroid.
_MAX_SELECTION_WINDOWS = 3000
# Fragments peel off between speaker splits; this many Ward cuts per candidate speaker
# bound the search.
_CUTS_PER_SPEAKER = 4


class Diarization:
    name = "diarization"
    requires = ("audio", "speech_regions")
    provides = ("diar_segments",)

    def __init__(self) -> None:
        self._pyannote_pipeline: Any = None
        self._pyannote_key: tuple[str, str] | None = None
        self._pyannote_device: str | None = None  # where the loaded pipeline runs

    def __call__(self, ctx: Context) -> None:
        assert ctx.audio is not None, "diarization requires ctx.audio"
        cfg = ctx.config.diarization
        backend = cfg.backend

        if backend == "nemo":
            # NeMo's diarization API (ClusteringDiarizer / NeuralDiarizer with an
            # OmegaConf manifest) is not wired here on purpose: we do not want to
            # guess its call signature. Fall back rather than fail the run.
            ctx.warn(
                "BACKEND_FALLBACK",
                "diarization: nemo backend is not implemented; falling back to simple",
            )
            backend = "simple"

        if backend == "pyannote":
            try:
                pipeline = self._load_pyannote(ctx, cfg)
            except (ImportError, OSError, RuntimeError, AssertionError) as exc:
                ctx.warn(
                    "BACKEND_FALLBACK",
                    f"diarization: pyannote unavailable ({exc}); falling back to simple",
                )
                backend = "simple"
            else:
                result = self._run_pyannote_or_retry(ctx, cfg, pipeline)
                if result is None:
                    backend = "simple"
                else:
                    segments, conf = result
                    ctx.overlap_measurable = True
                    ctx.pipeline_info.diarization = S.ModelInfo(
                        name="pyannote.audio", version=_pyannote_version(), model=cfg.model
                    )

        if backend == "simple":
            segments, conf = simple_diarization(
                ctx.audio, ctx.sample_rate, ctx.speech_regions, cfg, warn=ctx.warn
            )
            ctx.overlap_measurable = False
            if not any(w.code == "OVERLAP_NOT_MEASURED" for w in ctx.warnings):
                ctx.warn(
                    "OVERLAP_NOT_MEASURED",
                    "diarization: the simple backend gives every moment one speaker, so "
                    "overlap and interruption metrics are not measured",
                )
            ctx.pipeline_info.diarization = S.ModelInfo(name="simple-mfcc-agglomerative")

        ctx.diar_segments = relabel_by_first_appearance(segments)
        ctx.speaker_count_confidence = conf
        if not ctx.diar_segments:
            ctx.warn("NO_SPEAKERS", "diarization: no speaker segments produced")

    # ---------------------------------------------------------------- pyannote

    def _run_pyannote_or_retry(self, ctx: Context, cfg: DiarizationConfig, pipeline: Any):
        """(segments, confidence) from pyannote; on a failure on the GPU (out of memory,
        a driver error) once more on the CPU; None (warned) when that fails too."""
        try:
            return _run_pyannote(pipeline, ctx, cfg)
        except Exception as exc:  # noqa: BLE001 - CUDA OOM, a pyannote bug: not the run
            first = f"{type(exc).__name__}: {exc}"
        _empty_cuda_cache()
        if self._pyannote_device not in (None, "cpu"):
            try:
                import torch

                pipeline.to(torch.device("cpu"))
                self._pyannote_device = "cpu"
                result = _run_pyannote(pipeline, ctx, cfg)
            except Exception as exc:  # noqa: BLE001
                first += f"; on the CPU: {type(exc).__name__}: {exc}"
            else:
                ctx.warn("BACKEND_FALLBACK",
                         f"diarization: pyannote failed on {ctx.device} ({first}); ran on the CPU")
                return result
        ctx.warn("BACKEND_FALLBACK", f"diarization: pyannote failed ({first}); falling back to simple")
        return None

    def _load_pyannote(self, ctx: Context, cfg: DiarizationConfig) -> Any:
        """The pyannote pipeline for (model, device), loaded once per stage instance.

        Raises ImportError (package missing or unusable) or OSError (weights missing,
        partial or gated; huggingface_hub's errors subclass OSError); the caller falls
        back on these. A device the pipeline cannot move to (CUDA asked for with a CPU
        build of torch: AssertionError; a driver error: RuntimeError) leaves it on the
        CPU with a warning.
        """
        key = (cfg.model, ctx.device)
        if self._pyannote_pipeline is not None and self._pyannote_key == key:
            return self._pyannote_pipeline
        cache_dir = ctx.config.models_dir / "hub"  # where scripts/download_models.py writes
        _prepare_pyannote(cache_dir)
        import torch
        from pyannote.audio import Pipeline

        token = os.environ.get(ctx.config.hf_token_env)
        if "token" in inspect.signature(Pipeline.from_pretrained).parameters:  # >= 4.0
            pipeline = Pipeline.from_pretrained(cfg.model, token=token, cache_dir=cache_dir)
        else:  # 3.x: its default cache_dir is ~/.cache/torch/pyannote, not the HF cache
            try:
                pipeline = Pipeline.from_pretrained(
                    cfg.model, use_auth_token=token, cache_dir=cache_dir
                )
            except TypeError as exc:  # 3.x forwards use_auth_token, which hub >= 1.0 removed
                raise ImportError(
                    "pyannote.audio 3.x does not work with huggingface_hub >= 1.0; "
                    "install pyannote.audio >= 4"
                ) from exc
        if pipeline is None:
            raise FileNotFoundError(
                f"pyannote pipeline '{cfg.model}' not found in {cache_dir} "
                f"(download it with scripts/download_models.py; gated: set ${ctx.config.hf_token_env})"
            )
        try:
            pipeline.to(torch.device(ctx.device))
        except (RuntimeError, AssertionError) as exc:
            if ctx.device == "cpu":
                raise
            ctx.warn("BACKEND_FALLBACK",
                     f"diarization: pyannote cannot run on {ctx.device} ({exc}); running on the CPU")
            pipeline.to(torch.device("cpu"))
            device = "cpu"
        else:
            device = ctx.device
        self._pyannote_pipeline = pipeline
        self._pyannote_key = key
        self._pyannote_device = device
        return pipeline


def _prepare_pyannote(cache_dir: Path) -> None:
    """Environment for pyannote.audio, set before it is imported.

    - PYANNOTE_CACHE: 3.x loads a pipeline's sub-models (segmentation, embedding) from
      here, read at import (default ~/.cache/torch/pyannote); 4.x ignores it.
    - telemetry: 4.x exports usage traces to otel.pyannote.ai unless switched off. The
      variable is read at import and on every call; set_telemetry_metrics (4.x only)
      is the documented switch.
    """
    os.environ["PYANNOTE_CACHE"] = str(cache_dir)
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    try:
        from pyannote.audio.telemetry import set_telemetry_metrics
    except ImportError:
        return
    set_telemetry_metrics(False)


def _pyannote_version() -> str | None:
    import pyannote.audio

    return getattr(pyannote.audio, "__version__", None)


def _run_pyannote(
    pipeline: Any, ctx: Context, cfg: DiarizationConfig
) -> tuple[list[DiarSegment], float | None]:
    """Diarize ctx.audio with a loaded pipeline. Errors here are not caught (no fallback
    hides an inference failure)."""
    import torch

    assert ctx.audio is not None
    waveform = torch.from_numpy(np.ascontiguousarray(ctx.audio, dtype=np.float32))[None]
    kwargs: dict[str, int] = {}
    if cfg.min_speakers is not None and cfg.min_speakers == cfg.max_speakers:
        kwargs["num_speakers"] = cfg.min_speakers
    else:
        if cfg.min_speakers is not None:
            kwargs["min_speakers"] = cfg.min_speakers
        if cfg.max_speakers is not None:
            kwargs["max_speakers"] = cfg.max_speakers

    result = pipeline({"waveform": waveform, "sample_rate": ctx.sample_rate}, **kwargs)
    # 4.x returns a DiarizeOutput whose .speaker_diarization keeps overlapping speech
    # (.exclusive_speaker_diarization would drop it); 3.x returns the Annotation itself.
    annotation = getattr(result, "speaker_diarization", result)

    segments = [
        DiarSegment(start_sec=float(turn.start), end_sec=float(turn.end), speaker_id=str(label))
        for turn, _, label in annotation.itertracks(yield_label=True)
    ]
    segments.sort(key=lambda d: (d.start_sec, d.end_sec))
    # pyannote does not expose a speaker-count confidence (its clustering
    # threshold is internal). Report None ("not computed") rather than a number
    # that would read like a measurement.
    return segments, None


# ---------------------------------------------------------------------- helpers


def relabel_by_first_appearance(segments: list[DiarSegment]) -> list[DiarSegment]:
    """Map arbitrary labels to SPK_00, SPK_01... in order of first start time."""
    ordered = sorted(segments, key=lambda d: (d.start_sec, d.end_sec))
    mapping: dict[str, str] = {}
    for d in ordered:
        if d.speaker_id not in mapping:
            mapping[d.speaker_id] = f"SPK_{len(mapping):02d}"
    return [
        DiarSegment(start_sec=d.start_sec, end_sec=d.end_sec, speaker_id=mapping[d.speaker_id])
        for d in ordered
    ]


# ---------------------------------------------------------------- simple backend


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 20.0, fmax: float | None = None):
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1). Cached and read-only."""
    fmax = fmax or sr / 2.0
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        lo, c, hi = bins[m - 1], bins[m], bins[m + 1]
        if c == lo:
            c += 1
        if hi == c:
            hi += 1
        hi = min(hi, fb.shape[1] - 1)
        for k in range(lo, c):
            fb[m - 1, k] = (k - lo) / (c - lo)
        for k in range(c, hi):
            fb[m - 1, k] = (hi - k) / (hi - c)
    fb.setflags(write=False)
    return fb


def _dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Orthonormal DCT-II basis, rows 0..n_out-1."""
    n = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    basis = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))
    basis[0] *= 1.0 / np.sqrt(2.0)
    return basis * np.sqrt(2.0 / n_in)


def mfcc(
    x: np.ndarray,
    sr: int,
    n_mfcc: int = _N_MFCC,
    n_mels: int = _N_MELS,
    frame_sec: float = 0.025,
    hop_sec: float = 0.010,
    n_fft: int = 512,
) -> np.ndarray:
    """MFCC frames, shape (n_frames, n_mfcc). Coefficient 0 (energy) is excluded so
    the features are loudness-invariant."""
    x = np.asarray(x, dtype=np.float64)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    frame = round(frame_sec * sr)
    hop = round(hop_sec * sr)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n_frames = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hamming(frame)[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
    fb = mel_filterbank(sr, n_fft, n_mels)
    mel = np.log(spec @ fb.T + 1e-10)
    dct = _dct_matrix(n_mfcc + 1, n_mels)
    return (mel @ dct.T)[:, 1:]


def estimate_f0_hz(
    x: np.ndarray,
    sr: int,
    fmin: float = _F0_MIN_HZ,
    fmax: float = _F0_MAX_HZ,
    frame_sec: float = 0.04,
    hop_sec: float = 0.02,
    voicing_threshold: float = 0.3,
) -> float:
    """Median autocorrelation f0 over voiced frames; NaN if nothing is voiced."""
    x = np.asarray(x, dtype=np.float64)
    frame = round(frame_sec * sr)
    hop = round(hop_sec * sr)
    lag_min = int(sr / fmax)
    lag_max = min(int(sr / fmin), frame - 1)
    if len(x) < frame or lag_max <= lag_min:
        return float("nan")
    n_frames = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(2 * frame)))
    spec = np.fft.rfft(frames, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:, :frame]
    r0 = ac[:, 0] + 1e-12
    ac = ac / r0[:, None]
    # ignore frames that are essentially silent
    energy_ok = r0 > np.max(r0) * 1e-3
    seg = ac[:, lag_min : lag_max + 1]
    peak_lag = np.argmax(seg, axis=1) + lag_min
    peak_val = seg[np.arange(len(seg)), peak_lag - lag_min]
    voiced = (peak_val > voicing_threshold) & energy_ok
    if not np.any(voiced):
        return float("nan")
    return float(np.median(sr / peak_lag[voiced]))


def _windows_for_region(r: SpeechRegion, win: float, hop: float) -> list[tuple[float, float]]:
    length = r.end_sec - r.start_sec
    if length <= win:
        return [(r.start_sec, r.end_sec)]
    starts = np.arange(r.start_sec, r.end_sec - win + 1e-9, hop)
    out = [(float(s), float(s + win)) for s in starts]
    if out[-1][1] < r.end_sec - 1e-6:  # tail window flush with region end
        out.append((r.end_sec - win, r.end_sec))
    return out


def _window_features(
    audio: np.ndarray, sr: int, regions: list[SpeechRegion]
) -> tuple[list[tuple[int, float, float]], np.ndarray]:
    """(region index, start, end) of every analysis window and its standardised
    features: mean MFCC and, when anything is voiced, weighted log-f0."""
    windows: list[tuple[int, float, float]] = []
    feats: list[np.ndarray] = []
    for ri, r in enumerate(regions):
        for ws, we in _windows_for_region(r, _WIN_SEC, _HOP_SEC):
            x = audio[int(ws * sr) : int(we * sr)]
            if len(x) < int(0.1 * sr):
                continue
            f0 = estimate_f0_hz(x, sr)
            feats.append(np.append(mfcc(x, sr).mean(axis=0), np.log(f0) if np.isfinite(f0) else np.nan))
            windows.append((ri, ws, we))
    if not windows:
        return [], np.zeros((0, _N_MFCC))
    X = np.vstack(feats)
    # unvoiced windows: fill log-f0 with the median so they do not distort clustering
    f0_col = X[:, -1]
    if np.all(np.isnan(f0_col)):
        X = X[:, :-1]
    else:
        f0_col[np.isnan(f0_col)] = np.nanmedian(f0_col)
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    if Z.shape[1] == _N_MFCC + 1:
        Z[:, -1] *= _F0_WEIGHT
    return windows, Z


def separation_dprime(P: np.ndarray, Q: np.ndarray) -> float:
    """Fisher d' of two clusters (rows = windows): the distance between their means
    projected on the line joining the centroids, in pooled within-cluster standard
    deviations along that line. Scale-free; needs >= 2 rows per cluster."""
    u = P.mean(axis=0) - Q.mean(axis=0)
    norm = float(np.linalg.norm(u))
    if norm == 0.0:
        return 0.0
    p, q = P @ (u / norm), Q @ (u / norm)
    pooled_var = (((p - p.mean()) ** 2).sum() + ((q - q.mean()) ** 2).sum()) / (len(p) + len(q) - 2)
    return float((p.mean() - q.mean()) / math.sqrt(max(pooled_var, 1e-12)))


def _prob_separated(d: float, n_p: float, n_q: float) -> float:
    """P(true d' >= _MIN_SPEAKER_DPRIME) given the measured d' and effective sample
    sizes, with the normal approximation of d's standard error."""
    se = math.sqrt(1.0 / n_p + 1.0 / n_q + d * d / (2.0 * (n_p + n_q)))
    return 0.5 * (1.0 + math.erf((d - _MIN_SPEAKER_DPRIME) / (se * math.sqrt(2.0))))


@dataclass
class _Cut:
    """One Ward cut seen as a speaker hypothesis: its speaker-sized clusters only."""

    centroids: np.ndarray  # (m, n_features)
    support: float  # P(every pair of speakers is separated); 1.0 for one speaker


def _evaluate_cut(Z: np.ndarray, labels: np.ndarray, min_windows: int, n_scale: float) -> _Cut:
    ids = [c for c in np.unique(labels) if (labels == c).sum() >= min_windows]
    members = [Z[labels == c] for c in ids]
    support = 1.0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            P, Q = members[i], members[j]
            d = separation_dprime(P, Q)
            support = min(support, _prob_separated(d, len(P) * n_scale, len(Q) * n_scale))
    centroids = np.vstack([m.mean(axis=0) for m in members]) if members else Z[:0]
    return _Cut(centroids=centroids, support=support)


@dataclass
class SpeakerCount:
    """Result of choose_speaker_count."""

    centroids: np.ndarray  # (k, n_features), one per speaker, standardised feature space
    confidence: float  # P(chosen k is supported) x P(k + 1 is not)
    cap_binds: bool  # k sits at the search cap although k + 1 speakers are supported


def choose_speaker_count(
    Z: np.ndarray, k_lo: int, k_hi: int, *, min_windows: int, n_scale: float
) -> SpeakerCount:
    """Pick the number of speakers among Ward cuts of Z (<= _MAX_SELECTION_WINDOWS rows).

    A cut with m speaker-sized clusters (>= min_windows; smaller ones are fragments) is
    supported when every pair of them is separated (d' >= _MIN_SPEAKER_DPRIME). The
    result is the largest supported m in [k_lo, k_hi] (k_lo when the user forces more
    than the audio supports). Confidence = P(that m is supported) x P(m + 1 is not),
    from the first cut reaching each m; n_scale turns window counts into effective
    sample sizes (overlapping windows are not independent).
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    link = linkage(Z, method="ward")
    first: dict[int, _Cut] = {}  # first Ward cut reaching each speaker count
    for k in range(1, min(len(Z), _CUTS_PER_SPEAKER * (k_hi + 1)) + 1):
        cut = _evaluate_cut(Z, fcluster(link, k, criterion="maxclust") - 1, min_windows, n_scale)
        m = len(cut.centroids)
        if m > k_hi + 1:
            break
        first.setdefault(m, cut)
    supported = [m for m, c in first.items() if k_lo <= m <= k_hi and c.support >= 0.5]
    if supported:
        m = max(supported)
    else:  # min_speakers asks for more than the audio supports
        m = min((c for c in first if c >= k_lo), default=max(first))
    above = first.get(m + 1)
    not_more = 1.0 - above.support if above is not None else 1.0
    return SpeakerCount(
        centroids=first[m].centroids,
        confidence=float(np.clip(first[m].support * not_more, 0.0, 1.0)),
        cap_binds=m == k_hi and above is not None and above.support >= 0.5,
    )


def _mode_filter_labels(labels: np.ndarray, width: int = 3) -> np.ndarray:
    """Replace each label by the majority of its `width` neighbours (ties keep it)."""
    if len(labels) < width:
        return labels
    half = width // 2
    out = labels.copy()
    for i in range(half, len(labels) - half):
        vals, counts = np.unique(labels[i - half : i + half + 1], return_counts=True)
        if counts.max() * 2 > width:
            out[i] = vals[np.argmax(counts)]
    return out


def simple_diarization(
    audio: np.ndarray,
    sr: int,
    regions: list[SpeechRegion],
    cfg: DiarizationConfig,
    *,
    warn: Callable[[str, str], None] | None = None,
) -> tuple[list[DiarSegment], float | None]:
    """MFCC + log-f0 per 0.5 s window, Ward clustering, speaker count by separation test.

    The count is searched in [min_speakers or 1, max_speakers or simple_max_speakers]
    on at most _MAX_SELECTION_WINDOWS evenly spaced windows (see
    choose_speaker_count); every window then goes to the nearest speaker centroid.
    `warn(code, message)` receives SPEAKER_CAP_REACHED when the cap stops a count the
    audio supports. Returns (segments with provisional labels, speaker_count_confidence);
    the confidence is None when there is too little speech to test (< 2 speakers' worth).

    Limitation: the features describe a voice, not a person. A turn held at a clearly
    different pitch (an excited stretch) can be reported as another speaker, exactly as
    two voices that far apart would be; nothing here folds clusters back by pitch.
    """
    windows, Z = _window_features(audio, sr, regions)
    if not windows:
        return [], None

    # 1. speaker count and centroids on (a subsample of) the windows
    n = len(Z)
    sel = np.unique(np.linspace(0, n - 1, min(n, _MAX_SELECTION_WINDOWS)).round().astype(int))
    spacing = n / len(sel)  # windows per selected window (1.0 = every window)
    min_windows = max(2, math.ceil(_MIN_SPEAKER_SEC / (_HOP_SEC * spacing)))
    k_lo = cfg.min_speakers or 1
    k_hi = max(cfg.max_speakers or cfg.simple_max_speakers, k_lo)
    if len(sel) < 2 * min_windows:
        labels = np.zeros(n, dtype=int)
        conf: float | None = None
    else:
        # half-overlapping windows carry half a window of new audio each; spaced-out ones all
        n_scale = min(1.0, spacing * _HOP_SEC / _WIN_SEC)
        count = choose_speaker_count(Z[sel], k_lo, k_hi, min_windows=min_windows, n_scale=n_scale)
        C = count.centroids
        sq_dist = (Z**2).sum(axis=1)[:, None] - 2.0 * Z @ C.T + (C**2).sum(axis=1)[None, :]
        labels = np.argmin(sq_dist, axis=1)
        conf = count.confidence
        if count.cap_binds and warn is not None:
            warn(
                "SPEAKER_CAP_REACHED",
                f"diarization: the speaker search stopped at its cap of {k_hi} "
                "(diarization.max_speakers, else simple_max_speakers) although the audio "
                "supports more speakers; raise diarization.max_speakers",
            )

    # 2. temporal smoothing within each region
    smoothed = labels.copy()
    region_ids = np.array([w[0] for w in windows])
    for ri in np.unique(region_ids):
        idx = np.where(region_ids == ri)[0]
        smoothed[idx] = _mode_filter_labels(labels[idx], width=3)

    # 3. merge consecutive same-label windows into segments (per region)
    segments: list[DiarSegment] = []
    half_overlap = (_WIN_SEC - _HOP_SEC) / 2.0
    for ri in np.unique(region_ids):
        idx = np.where(region_ids == ri)[0]
        run_start = windows[idx[0]][1]
        run_label = smoothed[idx[0]]
        for j in range(1, len(idx)):
            if smoothed[idx[j]] != run_label:
                # boundary in the middle of the overlap between window j-1 and j
                boundary = min(windows[idx[j]][1] + half_overlap, windows[idx[j - 1]][2])
                segments.append(DiarSegment(run_start, float(boundary), f"c{run_label}"))
                run_start, run_label = float(boundary), smoothed[idx[j]]
        segments.append(DiarSegment(run_start, windows[idx[-1]][2], f"c{run_label}"))

    return segments, conf


def _empty_cuda_cache() -> None:
    torch = sys.modules.get("torch")  # only when something already imported it
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        cuda.empty_cache()
