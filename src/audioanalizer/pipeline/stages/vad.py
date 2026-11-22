"""Voice activity detection -> speech regions.

Backends (``config.vad.backend``):

- ``silero``: Silero VAD (pip ``silero-vad``; weights ship inside the wheel, no
  download). Imported and loaded lazily; if loading fails (package or torch missing,
  missing or corrupt weights file) we warn and fall back to ``energy``. Errors raised
  while the loaded model runs are not caught: they are bugs, not a missing model.
  Stretches it calls silence (``vad.rescan_gap_sec`` or longer) get a second pass on
  their own, which finds a quiet voice that follows a loud one. The model's probabilities
  come from ``audioanalizer._silero_batch`` (its stateless part on many windows at once, the
  LSTM steps inside TorchScript: the values of its ``audio_forward``, 2.2 times as fast), or
  from one ``audio_forward`` call per stretch where that does not hold; both leave Python to
  other threads meanwhile (the diarization stage's background load).
- ``energy``: model-free frame-energy detector with an adaptive threshold and
  hysteresis. Always available; this is what tests and ``Config.model_free()`` use.
"""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np

from audioanalizer.config import VadConfig
from audioanalizer.pipeline.base import Context, SpeechRegion
from audioanalizer.schema import output as S

_SILERO_SR = 16000
_SILERO_NATIVE_RATES_HZ = (8000, 16000)  # other rates are resampled to _SILERO_SR
# What loading Silero raises when the install or its bundled weights are broken:
# ImportError (silero-vad or torch missing), OSError (unreadable file), RuntimeError
# (corrupt TorchScript archive) and ValueError (torch.jit.load: the file does not exist).
# Only load_silero_vad() runs under this catch, so it cannot hide an inference bug.
_SILERO_LOAD_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
# Silero models whose audio_forward has run at a rate (a tiny warm-up): TorchScript profiles
# a graph on its first call, which on a 5 min meeting took 4.5 s against 3.0 s for the
# Python loop (opt-vad-fast2); after a first call it ran 6-17 % faster than the loop.
_WARMED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_WARM_CALLS = 2
_WARM_WINDOWS = 2

# Energy VAD. Frames at or below this level are digital silence (exact zeros, 16-bit
# dither, a closed noise gate): never speech, and left out of the level statistics so a
# muted stretch cannot drag the noise floor, and the threshold with it, below the hiss.
_DIGITAL_SILENCE_DBFS = -90.0
# Steady background noise: audible frames at most this far above the audible 10th
# percentile, in runs at least _NOISE_RUN_MIN_SEC long. Speech rarely stays that low for
# that long: syllables swing its level by tens of dB at 4-6 Hz, so a dip lasts < 0.1 s.
_NOISE_BAND_DB = 6.0
_NOISE_RUN_MIN_SEC = 0.2
# A background (steady noise, or digital silence) counts once it lasts this long in total.
_BACKGROUND_MIN_SEC = 1.0
# Speech must rise at least this far above the noise floor; the margin grows with the
# spread of frame levels when speech fills much of the file.
_MIN_MARGIN_DB = 10.0
_SPREAD_MARGIN_FRACTION = 0.4


class Vad:
    name = "vad"
    requires = ("audio",)
    provides = ("speech_regions",)

    def __init__(self) -> None:
        self._silero_model: Any = None  # cached across calls

    def __call__(self, ctx: Context) -> None:
        assert ctx.audio is not None, "vad requires ctx.audio"
        cfg = ctx.config.vad

        model = None
        if cfg.backend == "silero":
            try:
                model = self._load_silero()
            except _SILERO_LOAD_ERRORS as exc:
                ctx.warn(
                    "BACKEND_FALLBACK",
                    f"vad: silero backend unavailable ({type(exc).__name__}: {exc}); "
                    "falling back to energy VAD",
                )

        if model is not None:
            regions = silero_regions(ctx.audio, ctx.sample_rate, cfg, model)
            ctx.pipeline_info.vad = S.ModelInfo(name="silero-vad")
        else:
            regions = energy_vad(ctx.audio, ctx.sample_rate, cfg)
            ctx.pipeline_info.vad = S.ModelInfo(name="energy-vad")

        ctx.speech_regions = regions
        if not regions:
            ctx.warn("NO_SPEECH", "vad: no speech regions detected")

    def _load_silero(self) -> Any:
        """Import silero-vad and load its bundled model, once per stage instance."""
        if self._silero_model is None:
            from silero_vad import load_silero_vad

            self._silero_model = load_silero_vad()
        return self._silero_model


# ---------------------------------------------------------------------- silero


def silero_regions(audio: np.ndarray, sr: int, cfg: VadConfig, model: Any) -> list[SpeechRegion]:
    """Speech regions from a loaded Silero model, at sample precision.

    ``get_speech_timestamps`` is asked for sample indices, which are divided by the rate
    the model ran at: its seconds output is rounded to ``time_resolution`` decimals
    (0.1 s by default).
    """
    import torch

    if sr not in _SILERO_NATIVE_RATES_HZ:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, _SILERO_SR, sr).astype(np.float32)
        sr = _SILERO_SR

    wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    options = {
        "threshold": cfg.threshold,
        "sampling_rate": sr,
        "min_speech_duration_ms": cfg.min_speech_ms,
        "min_silence_duration_ms": cfg.min_silence_ms,
        "speech_pad_ms": cfg.speech_pad_ms,
        "return_seconds": False,
    }
    # inference_mode on top of silero's own no_grad: the same probabilities (checked on 2 min
    # of a meeting, spans identical) about 13 % faster, because no autograd bookkeeping is
    # kept for the ~190 model calls per minute.
    with torch.inference_mode():
        spans = _silero_spans(wav, model, options)
        if cfg.rescan_gap_sec > 0:
            spans = sorted(spans + _rescan_gaps(wav, model, spans,
                                                round(cfg.rescan_gap_sec * sr), options))
    duration = len(audio) / sr
    return [
        SpeechRegion(start_sec=max(0.0, s / sr), end_sec=min(duration, e / sr))
        for s, e in spans
        if e > s
    ]


def _silero_spans(wav: Any, model: Any, options: dict) -> list[tuple[int, int]]:
    """Silero's speech spans in `wav` (sample indices), as ``get_speech_timestamps(wav, model,
    **options)`` gives them: its probability of each window from one call into the model
    (``_one_call_probs``), turned into spans by silero-vad's own second half of
    get_speech_timestamps (``get_speech_timestamps_from_probs``, silero-vad 6.2); the whole
    get_speech_timestamps (one Python call per window) when either is missing."""
    import silero_vad

    from_probs = getattr(silero_vad, "get_speech_timestamps_from_probs", None)
    probs = _one_call_probs(model, wav, options["sampling_rate"]) if from_probs else None
    if probs is None:
        found = silero_vad.get_speech_timestamps(wav, model, **options)
    else:
        found = from_probs(probs, audio_length_samples=len(wav), **options)
    return [(s["start"], s["end"]) for s in found]


def _one_call_probs(model: Any, wav: Any, sr: int) -> list[float] | None:
    """The model's speech probability of every window of `wav` (512 samples at 16 kHz, 256 at
    8 kHz; the last zero-padded), from its ``audio_forward``: the same values, bit for bit,
    as get_speech_timestamps' loop of one call per window, which resets the recurrent state
    first as audio_forward does (opt-vad-fast2: 7 recordings and their 129 rescan stretches).
    At 16 kHz the same values again from ``_silero_batch`` (opt-vad-batch). None when the model
    has no audio_forward."""
    forward = getattr(model, "audio_forward", None)
    if forward is None:
        return None
    if len(wav) == 0:
        return []
    import torch

    # silero's TorchScript model (it has _model); under 512 samples its own call, which refuses it
    if sr == 16000 and len(wav) >= 512 and hasattr(model, "_model"):
        from audioanalizer._silero_batch import batched

        fast = batched(model)  # None: another network, or values not its own (checked once)
        if fast is not None:
            return fast.probs(wav).tolist()
    rates = _WARMED.setdefault(model, set())
    if sr not in rates:
        window = 512 if sr == 16000 else 256
        for _ in range(_WARM_CALLS):
            forward(torch.zeros(_WARM_WINDOWS * window), sr)
        rates.add(sr)
    return forward(wav, sr).squeeze(0).tolist()


def _rescan_gaps(wav: Any, model: Any, spans: list[tuple[int, int]], min_gap: int,
                 options: dict) -> list[tuple[int, int]]:
    """Speech in the stretches the first pass left out, at least ``min_gap`` samples long,
    each run through the model on its own (sample spans in the whole file).

    Silero carries its recurrent state through the whole file, and after loud speech it
    can stay deaf to a voice 40 dB quieter (a participant far from the microphone): a
    FLEURS recording at -64 dBFS is 12 s of speech on its own and 0 s after a loud one.
    ``get_speech_timestamps`` (and ``audio_forward``) reset the state on every call, so each
    stretch is heard fresh; what it finds stays inside the stretch.
    """
    edges = [0] + [x for s, e in sorted(spans) for x in (s, e)] + [len(wav)]
    found: list[tuple[int, int]] = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a >= min_gap:
            found.extend((a + s, a + e) for s, e in _silero_spans(wav[a:b], model, options))
    return found


# ---------------------------------------------------------------------- energy VAD

_RMS_CHUNK_FRAMES = 8192


def frame_rms_db(audio: np.ndarray, sr: int, frame_sec: float = 0.02, hop_sec: float = 0.01):
    """Per-frame RMS in dBFS. Returns (db, frame_start_times_sec). Frames are read as a
    strided view and squared _RMS_CHUNK_FRAMES at a time, so memory stays flat (an hour
    used to take 3 GB)."""
    frame = max(1, round(frame_sec * sr))
    hop = max(1, round(hop_sec * sr))
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    n_frames = len(frames)
    rms = np.empty(n_frames)
    for a in range(0, n_frames, _RMS_CHUNK_FRAMES):
        f = frames[a : a + _RMS_CHUNK_FRAMES].astype(np.float64)
        rms[a : a + len(f)] = np.sqrt(np.mean(f * f, axis=1))
    db = 20.0 * np.log10(rms + 1e-10)
    times = np.arange(n_frames) * hop / sr
    return db, times


def noise_floor_db(db: np.ndarray, hop_sec: float) -> float | None:
    """Level (dBFS) of the background speech must rise above; None if nothing is audible.

    Digital-silence frames (at or below ``_DIGITAL_SILENCE_DBFS``) never enter the level
    statistics. Of the remaining (audible) frames:

    - when they include steady background noise (at least ``_BACKGROUND_MIN_SEC`` in runs
      of ``_NOISE_RUN_MIN_SEC`` or longer at most ``_NOISE_BAND_DB`` above their 10th
      percentile), the floor is that 10th percentile;
    - otherwise, when the file holds at least ``_BACKGROUND_MIN_SEC`` of digital silence,
      the background is that silence (a noise gate or a muted mix that only opens for
      speech), so every audible frame is foreground: the floor is ``_DIGITAL_SILENCE_DBFS``;
    - otherwise (speech with no pause long enough to measure the noise) the floor is the
      10th percentile of the audible frames.
    """
    audible = db > _DIGITAL_SILENCE_DBFS
    if not audible.any():
        return None
    p10 = float(np.percentile(db[audible], 10))
    near_floor = audible & (db <= p10 + _NOISE_BAND_DB)
    runs = _run_lengths(near_floor)
    steady_sec = float(runs[runs * hop_sec >= _NOISE_RUN_MIN_SEC].sum()) * hop_sec
    if steady_sec >= _BACKGROUND_MIN_SEC:
        return p10
    if float(np.count_nonzero(~audible)) * hop_sec >= _BACKGROUND_MIN_SEC:
        return _DIGITAL_SILENCE_DBFS
    return p10


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths (in elements) of the runs of True in a 1-D boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return edges[1::2] - edges[::2]


def energy_vad(
    audio: np.ndarray,
    sr: int,
    cfg: VadConfig,
    frame_sec: float = 0.02,
    hop_sec: float = 0.01,
    hysteresis_db: float = 6.0,
) -> list[SpeechRegion]:
    """Adaptive-threshold energy VAD.

    threshold = noise_floor + max(10 dB, 0.4 * (p90 - noise_floor)), where p90 is the 90th
    percentile of the audible frames (those above ``_DIGITAL_SILENCE_DBFS``) and
    noise_floor comes from ``noise_floor_db``. A frame opens a region when it exceeds the
    threshold and the region stays open until a frame drops ``hysteresis_db`` below it.
    Gaps shorter than ``min_silence_ms`` are merged, regions shorter than ``min_speech_ms``
    dropped, and the survivors padded by ``speech_pad_ms`` on both sides.

    Speech is only reported where the level rises at least 10 dB over the noise floor, so
    digital silence and steady noise give no regions, while sparse speech (under 10 % of
    the frames, when the 90th percentile is still noise) is found all the same.
    """
    if len(audio) == 0:
        return []
    duration = len(audio) / sr
    db, times = frame_rms_db(audio, sr, frame_sec, hop_sec)
    floor = noise_floor_db(db, hop_sec)
    if floor is None:
        return []  # digital silence throughout

    p90 = float(np.percentile(db[db > _DIGITAL_SILENCE_DBFS], 90))
    threshold = floor + max(_MIN_MARGIN_DB, _SPREAD_MARGIN_FRACTION * (p90 - floor))
    low = threshold - hysteresis_db

    # hysteresis state machine over frames
    regions: list[list[float]] = []
    in_speech = False
    start = 0.0
    for i, d in enumerate(db):
        t = times[i]
        if not in_speech and d > threshold:
            in_speech = True
            start = t
        elif in_speech and d < low:
            in_speech = False
            regions.append([start, t])
    if in_speech:
        regions.append([start, duration])

    # merge short gaps
    min_sil = cfg.min_silence_ms / 1000.0
    merged: list[list[float]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < min_sil:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    # drop short regions
    min_speech = cfg.min_speech_ms / 1000.0
    kept = [r for r in merged if (r[1] - r[0]) >= min_speech]

    # pad and clamp, then re-merge anything the padding made overlap
    pad = cfg.speech_pad_ms / 1000.0
    padded: list[list[float]] = []
    for r in kept:
        a, b = max(0.0, r[0] - pad), min(duration, r[1] + pad)
        if padded and a <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], b)
        else:
            padded.append([a, b])

    return [SpeechRegion(start_sec=float(a), end_sec=float(b)) for a, b in padded]
