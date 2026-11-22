"""Acoustic / prosodic features per speaker, whole-file f0 / intensity / syllable
tracks, per-speaker f0 timeline, and the speaker-relative arousal block (`affect`).

Everything here is Tier A (language independent) and pure numpy / scipy: the tracks
come from ``audioanalizer.dsp``, voice quality (jitter, shimmer, HNR, formants) from
``audioanalizer.voice_quality``.

Definitions:
- frames: every ``prosody.frame_sec`` rounded to whole samples (``ctx.frame_sec``).
- f0: NCCF pitch (``dsp.f0_track``) of the DC-blocked signal with the detected mains
  hum notched out (fundamental, plus the harmonics that stand out in the undiarized
  background, ``dsp.hum_harmonics_hz``). A frame is voiced when its NCCF peak is >= 0.6 and
  its level is >= the noise floor + 10 dB (floor: ``dsp.noise_floor`` over the frames
  outside every diarized segment).
- intensity: RMS level in dBFS of 30 ms frames without the DC offset
  (``dsp.ac_level_db_track``).
- overlap: frames inside ``ctx.overlap_spans()`` (two or more speakers at once) hold a
  mix and belong to nobody. Every per-speaker number uses the speaker's own
  non-overlapped frames only, and stays None when none are left.
- syllable nuclei (de Jong & Wempe 2009): voiced intensity peaks with a >= 2 dB dip on
  both sides, at or above the speaker's own threshold (their 99th-percentile intensity
  - 25 dB), so a quiet or distant speaker is not judged against the loudest one.
  Overlapped and undiarized frames use the whole-file threshold.
- affect (schema/SCHEMA.md "Affect without a trained model"): f0 in semitones,
  syllable-peak intensity and local syllable rate -> per-speaker median / MAD baselines
  (``baseline.intensity_*`` describe the syllable-peak level) -> robust z ->
  ``arousal_index`` = mean of the available z's per voiced frame (rate is left out when
  the speaker has no nuclei). Syllable-peak intensity: the highest 30 ms intensity of
  the speaker's own voiced, non-overlapped frames within a centred
  INTENSITY_ENVELOPE_SEC window, so ``intensity_z_global`` follows turn and phrase
  loudness rather than the >10 dB swing between a syllable's nucleus and its edges.
  ``voice.intensity_*`` stay frame-level. Local rate: the speaker's nuclei within
  +-RATE_WINDOW_SEC / 2 over their active time there. ``f0_z_ema`` compares f0 with a
  time-aware EMA of the
  speaker's earlier f0 (``dsp.ema_time_aware``: ``alpha_i = 1 - exp(-dt_i / tau)``,
  tau = ``ema_window_sec`` of wall-clock time, each value held until the next voiced
  frame, seeded with the speaker's median), in the global z's units (1.4826 x MAD).
  High arousal: ``arousal_index`` smoothed by a running median over
  AROUSAL_SMOOTH_SEC of the speaker's voiced frames; frames at or above the threshold
  are hot; hot stretches closer than HIGH_AROUSAL_MERGE_GAP_SEC are bridged, and a
  bridged span is a segment when it holds >= HIGH_AROUSAL_MIN_SEC of hot frames.
  ``high_arousal_ratio`` = hot frames inside segments / the speaker's voiced frames.
"""

from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from audioanalizer import dsp
from audioanalizer.pipeline.base import Context, subtract_spans
from audioanalizer.schema import output as S
from audioanalizer.voice_quality import VoiceQuality, analyze_voice

INTENSITY_FRAME_SEC = 0.03
# Affect intensity: syllable-peak envelope, a centred running max over about one
# syllable period (0.2 s at 5 syl/s), so the within-syllable swing (often > 10 dB) does
# not hide turn and phrase loudness.
INTENSITY_ENVELOPE_SEC = 0.3
RATE_WINDOW_SEC = 2.0
RATE_MIN_ACTIVE_SEC = 0.5  # floor on the active time a local rate is divided by
AROUSAL_SMOOTH_SEC = 0.75
HIGH_AROUSAL_MIN_SEC = 1.0
HIGH_AROUSAL_MERGE_GAP_SEC = 1.0
MIN_AFFECT_FRAMES = 10
MIN_STAT_SEC = 0.5  # own voiced time behind the f0 and intensity statistics
MIN_TILT_SEC = 0.5
# Floors on the MAD so a near-constant track (a very steady speaker, or a synthetic
# signal) does not turn measurement noise into huge z-scores.
MAD_FLOOR_F0_ST = 0.5
MAD_FLOOR_INTENSITY_DB = 1.0
MAD_FLOOR_RATE = 0.25
_NO_TILT = object()  # _piece_measures: too little audio for a spectral tilt (field left unset)
# Audio shorter than this is measured in the run's own process (Prosody.child_worth): a
# minute's measures cost about what the child's start does.
CHILD_MIN_SEC = 60.0


def _opt(v: float | None, nd: int = 3) -> float | None:
    if v is None:
        return None
    v = float(v)
    return None if not math.isfinite(v) else round(v, nd)


def _bin_slices(bins: np.ndarray) -> list[tuple[int, slice]]:
    """(bin, slice) per distinct value of a non-decreasing integer array, in order: the same
    elements, in the same order, as ``bins == b`` selects, without a scan per bin."""
    if len(bins) == 0:
        return []
    values, starts = np.unique(bins, return_index=True)
    ends = np.append(starts[1:], len(bins))
    return [(int(b), slice(int(a), int(z))) for b, a, z in zip(values, starts, ends)]


def _mean(v: np.ndarray) -> float | None:
    """Mean of the finite values, None when there are none."""
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else None


@dataclass
class _Tracks:
    """Whole-file frame tracks; frame i is centred at ``times[i] = i * hop``."""

    hop: float  # effective hop: prosody.frame_sec rounded to whole samples, s
    times: np.ndarray
    f0_hz: np.ndarray  # NaN unvoiced
    voiced: np.ndarray
    intensity_db: np.ndarray
    nuclei: np.ndarray  # frame indices of syllable nuclei, ascending


class Prosody:
    name = "prosody"
    requires = ("audio", "diar_segments")
    # Computed in a child process from the STT stage's start (runner._IN_CHILD, _child_stage):
    # every context field it reads (config and input_path go too), every one it writes, and
    # its pipeline_info field.
    child_reads = ("audio", "sample_rate", "audio_quality", "diar_segments")
    child_writes = ("frame_sec", "f0_track_hz", "intensity_track_db", "syllable_nuclei_sec",
                    "voice_by_speaker", "affect_by_speaker", "f0_tracks")
    child_info = "prosody"
    provides = (
        "voice_by_speaker",
        "affect_by_speaker",
        "f0_tracks",
        "f0_track_hz",
        "intensity_track_db",
        "syllable_nuclei_sec",
    )

    @staticmethod
    def child_worth(ctx: Context) -> bool:
        """Whether a child process pays for itself: diarized speech, audio long enough that
        the measures take longer than the child's start (about a second of one core), and a
        model stage for it to run beside (STT, the audio-event model or the laughter
        detector). Without one (the model-free run) the stages before prosody's join take
        next to no time, so the run would only wait for the child's start (1.75 s on the
        MSI); the stage then runs on its thread, as below a minute."""
        cfg = ctx.config
        beside = (cfg.stt.backend != "none" or cfg.audio_events.backend != "none"
                  or cfg.audio_events.laughter_backend != "none")
        return beside and bool(ctx.diar_segments) and ctx.duration_sec >= CHILD_MIN_SEC

    def __call__(self, ctx: Context) -> None:
        assert ctx.audio is not None
        cfg = ctx.config.prosody
        res_sec = ctx.config.thresholds.timeline_resolution_sec
        sr = ctx.sample_rate
        # without audio_quality, the tracks look for hum themselves
        hum = ctx.audio_quality.hum_detected_hz if ctx.audio_quality is not None else None
        diarized = [(d.start_sec, d.end_sec) for d in ctx.diar_segments]
        # Each speaker's own-audio measures (voice quality: Python-heavy) run on threads
        # beside the whole-file tracks (numpy, GIL released); read in speaker order below.
        with ThreadPoolExecutor(dsp.cpu_threads(), thread_name_prefix="prosody") as pool:
            measures = {spk: pool.submit(self._piece_measures, ctx, spk, cfg)
                        for spk in ctx.speaker_ids}
            tr = self._whole_file_tracks(
                ctx.audio, sr, cfg, hum, diarized, find_hum=ctx.audio_quality is None
            )
            overlap = dsp.mask_from_spans(ctx.overlap_spans(), tr.times)
            masks = {
                spk: dsp.mask_from_spans(ctx.speaker_spans(spk), tr.times) & ~overlap
                for spk in ctx.speaker_ids
            }
            tr.nuclei = self._nuclei(tr, masks)

            ctx.frame_sec = tr.hop
            ctx.f0_track_hz = [None if math.isnan(v) else round(float(v), 2) for v in tr.f0_hz]
            ctx.intensity_track_db = [round(float(v), 2) for v in tr.intensity_db]
            ctx.syllable_nuclei_sec = [round(float(t), 3) for t in tr.times[tr.nuclei]]

            n_bins = math.ceil(ctx.duration_sec / res_sec) if ctx.duration_sec > 0 else 0
            for spk, mask in masks.items():
                ctx.voice_by_speaker[spk] = self._voice(ctx, spk, tr, mask, cfg, measures[spk])
                ctx.affect_by_speaker[spk] = self._affect(tr, mask, cfg)
                ctx.f0_tracks[spk] = self._f0_timeline(tr, mask, res_sec, n_bins)

        ctx.pipeline_info.prosody = S.ModelInfo(name="audioanalizer.dsp")

    # ------------------------------------------------------------------ tracks

    @staticmethod
    def _whole_file_tracks(
        audio: np.ndarray, sr: int, cfg, hum_hz: float | None,
        diarized: list[tuple[float, float]], find_hum: bool = False,
    ) -> _Tracks:
        """The whole-file tracks. One full-length float64 signal at a time where it can be
        (review VQP-03): the raw signal's level tracks first, then the DC-blocked signal
        without the raw one, then the pitch tracker's input without the DC-blocked one.
        The same calls on the same arrays as in any order. ``find_hum``: look for mains
        hum here (no audio_quality stage ran), on the same float64 signal."""
        x = np.asarray(audio, dtype=np.float64)
        n = len(x)
        if find_hum:
            hum_hz = dsp.hum_frequency_hz(x, sr)
        hop = max(1, round(cfg.frame_sec * sr)) / sr
        # NCCF needs > 1 period of f0_min inside the window; 2.5 periods is comfortable.
        f0_win = max(0.025, 2.5 / cfg.f0_min_hz)
        # Voicing gate: the background level of the pitch tracker's own input, measured
        # outside diarized speech.
        # = dsp.ac_level_db_track(x, sr, f0_win, hop, filtered=x_f0), with the filtered
        # track kept: f0_track's own energy gate is that same track.
        raw, times = dsp.rms_db_track(x, sr, f0_win, hop)
        # intensity = dsp.ac_level_db_track(x, sr, INTENSITY_FRAME_SEC, hop, filtered=x_lvl)
        raw_int, _ = dsp.rms_db_track(x, sr, INTENSITY_FRAME_SEC, hop)
        x_lvl = dsp.dc_block(x, sr)
        del x
        intensity = np.minimum(raw_int, dsp.rms_db_track(x_lvl, sr, INTENSITY_FRAME_SEC, hop)[0])
        x_f0 = x_lvl
        if hum_hz:
            background = [
                x_lvl[round(s * sr) : round(e * sr)]
                for s, e in subtract_spans([(0.0, n / sr)], diarized)
            ]
            x_f0 = dsp.notch(x_lvl, sr, dsp.hum_harmonics_hz(background, sr, hum_hz))
            del background
        del x_lvl
        filtered, _ = dsp.rms_db_track(x_f0, sr, f0_win, hop)
        level = np.minimum(raw, filtered)
        floor = dsp.noise_floor(level, dsp.mask_from_spans(diarized, times), hop).floor_db
        f0 = dsp.f0_track(
            x_f0,
            sr,
            frame_sec=f0_win,
            hop_sec=hop,
            f0_min_hz=cfg.f0_min_hz,
            f0_max_hz=cfg.f0_max_hz,
            noise_floor_db=floor,
            rms_db=filtered,
        )
        return _Tracks(hop, times, f0.f0_hz, f0.voiced, intensity, np.zeros(0, dtype=int))

    @staticmethod
    def _nuclei(tr: _Tracks, masks: dict[str, np.ndarray]) -> np.ndarray:
        """Syllable-nucleus frames with a per-frame threshold: each speaker's own
        de Jong & Wempe threshold on their frames, the whole-file one elsewhere."""
        base = dsp.nuclei_threshold_db(tr.intensity_db)
        if base is None:
            return np.zeros(0, dtype=int)
        threshold = np.full(len(tr.intensity_db), base)
        for mask in masks.values():
            own = dsp.nuclei_threshold_db(tr.intensity_db[mask])
            if own is not None:
                threshold[mask] = own
        return dsp.syllable_nuclei_frames(
            tr.intensity_db, tr.voiced, tr.hop, min_height_db=threshold
        )

    # ------------------------------------------------------------------ voice

    @staticmethod
    def _piece_measures(ctx: Context, spk: str, cfg) -> tuple[object, VoiceQuality]:
        """What _voice measures on the speaker's own audio (pieces without overlap), apart
        from the whole-file tracks: spectral tilt (_NO_TILT when too little audio) and
        voice quality. Started for every speaker before the tracks are computed."""
        sr = ctx.sample_rate
        pieces = ctx.speaker_pieces(spk, exclude_overlap=True)
        f, psd, n_seg = dsp.welch_psd_pieces(pieces, sr)
        tilt: object = _NO_TILT
        if n_seg and sum(len(p) for p in pieces) >= MIN_TILT_SEC * sr:
            tilt = _opt(dsp.spectral_tilt_db_per_octave(f, psd, 100.0, 4000.0), 2)
        vq = analyze_voice(pieces, sr, f0_min_hz=cfg.f0_min_hz, f0_max_hz=cfg.f0_max_hz)
        return tilt, vq

    @staticmethod
    def _voice(ctx: Context, spk: str, tr: _Tracks, mask: np.ndarray, cfg,
               measures: Future | None = None) -> S.Voice:
        v = S.Voice()
        n_spk = int(mask.sum())
        if n_spk == 0:
            return v
        vmask = mask & tr.voiced & np.isfinite(tr.f0_hz)
        v.voiced_ratio = _opt(vmask.sum() / n_spk)

        min_frames = max(1, math.ceil(MIN_STAT_SEC / tr.hop - 1e-9))
        f0 = tr.f0_hz[vmask]
        if len(f0) >= min_frames:
            p5, p95 = np.percentile(f0, [5, 95])
            st = dsp.hz_to_semitones(f0)
            v.f0_mean_hz = _opt(f0.mean(), 2)
            v.f0_median_hz = _opt(np.median(f0), 2)
            v.f0_std_hz = _opt(f0.std(), 2)
            v.f0_p5_hz = _opt(p5, 2)
            v.f0_p95_hz = _opt(p95, 2)
            v.f0_range_semitones = _opt(dsp.hz_to_semitones(p95) - dsp.hz_to_semitones(p5), 2)
            v.monotony_index = _opt(1.0 - float(np.clip(st.std() / 4.0, 0.0, 1.0)))

        # Intensity over the speaker's voiced frames so pauses inside diar segments do
        # not drag the mean down; with too little voicing (whispered or very noisy
        # speech) over all their frames that are not digital silence.
        live = mask & ~dsp.is_digital_silence(tr.intensity_db)
        inten = tr.intensity_db[vmask] if vmask.sum() >= min_frames else tr.intensity_db[live]
        if len(inten) >= min_frames:
            ip5, ip95 = np.percentile(inten, [5, 95])
            v.intensity_mean_db = _opt(inten.mean(), 2)
            v.intensity_std_db = _opt(inten.std(), 2)
            v.intensity_range_db = _opt(ip95 - ip5, 2)

        tilt, vq = measures.result() if measures is not None else Prosody._piece_measures(ctx, spk, cfg)
        if tilt is not _NO_TILT:
            v.spectral_tilt_db = tilt
        v.jitter_local = _opt(vq.jitter_local, 5)
        v.shimmer_local = _opt(vq.shimmer_local, 5)
        v.hnr_db = _opt(vq.hnr_db, 2)
        v.formants_hz = S.Formants(
            f1_mean=_opt(vq.f1_mean_hz, 1),
            f2_mean=_opt(vq.f2_mean_hz, 1),
            f3_mean=_opt(vq.f3_mean_hz, 1),
        )
        return v

    # ------------------------------------------------------------------ affect

    def _affect(self, tr: _Tracks, mask: np.ndarray, cfg) -> S.Affect:
        aff = S.Affect(
            ema_window_sec=cfg.ema_window_sec, high_arousal_threshold=cfg.high_arousal_threshold
        )
        vmask = mask & tr.voiced & np.isfinite(tr.f0_hz)
        idx = np.flatnonzero(vmask)
        if len(idx) < MIN_AFFECT_FRAMES:
            return aff
        t = tr.times[idx]

        # --- the three component tracks on this speaker's voiced frames -----------
        f0_st = np.asarray(dsp.hz_to_semitones(tr.f0_hz[idx]))
        inten = self._peak_envelope(tr.intensity_db, vmask, tr.hop)[idx]
        rate = self._local_rate(tr, mask, t)

        # --- global baselines: median + MAD -----------------------------------------
        f0_med, f0_mad = dsp.median_mad(f0_st)
        in_med, in_mad = dsp.median_mad(inten)
        ra_med, ra_mad = dsp.median_mad(rate)
        aff.baseline = S.AffectBaseline(
            f0_median_semitones=_opt(f0_med, 2),
            f0_mad_semitones=_opt(f0_mad, 3),
            intensity_median_db=_opt(in_med, 2),
            intensity_mad_db=_opt(in_mad, 3),
            rate_median_syl_per_sec=_opt(ra_med, 3),
            rate_mad_syl_per_sec=_opt(ra_mad, 3),
        )
        z_f0 = np.asarray(dsp.robust_z(f0_st, f0_med, f0_mad, MAD_FLOOR_F0_ST))
        z_in = np.asarray(dsp.robust_z(inten, in_med, in_mad, MAD_FLOOR_INTENSITY_DB))
        z_ra = np.asarray(dsp.robust_z(rate, ra_med, ra_mad, MAD_FLOOR_RATE))

        # --- EMA baseline for f0: wall-clock time constant, seeded with the median ------
        ema_vals = dsp.ema_time_aware(f0_st, t, cfg.ema_window_sec, seed=f0_med)
        z_f0_ema = (f0_st - ema_vals) / (1.4826 * max(f0_mad, MAD_FLOOR_F0_ST))

        # --- arousal index: mean of the available global z's (z_f0 is always finite) ----
        arousal = np.nanmean(np.vstack([z_f0, z_in, z_ra]), axis=0)
        aff.arousal_index_mean = _opt(arousal.mean())
        aff.arousal_index_std = _opt(arousal.std())

        segments, hot_frames = self._high_arousal(
            tr, idx, arousal, (z_f0, z_in, z_ra), cfg.high_arousal_threshold
        )
        aff.high_arousal_segments = segments
        aff.high_arousal_ratio = _opt(hot_frames / len(idx))

        # --- timeline at affect_timeline_sec ----------------------------------------
        step = cfg.affect_timeline_sec
        bins = np.floor(t / step).astype(int)
        frames: list[S.ArousalFrame] = []
        # t ascends, so each bin's frames are one contiguous run: a slice, not a mask per bin
        for b, m in _bin_slices(bins):
            frames.append(
                S.ArousalFrame(
                    t_sec=round(float(b * step), 3),
                    f0_z_global=_opt(_mean(z_f0[m])),
                    f0_z_ema=_opt(_mean(z_f0_ema[m])),
                    intensity_z_global=_opt(_mean(z_in[m])),
                    rate_z_global=_opt(_mean(z_ra[m])),
                    arousal_index=_opt(_mean(arousal[m])),
                )
            )
        aff.arousal_timeline = frames
        aff.model_emotion = None
        return aff

    @staticmethod
    def _peak_envelope(level_db: np.ndarray, frames: np.ndarray, hop: float) -> np.ndarray:
        """Syllable-peak level: the largest ``level_db`` of the ``frames`` within a
        centred INTENSITY_ENVELOPE_SEC window; -inf where the window holds none. Finite
        on every frame in ``frames`` (each window holds the frame itself)."""
        k = max(1, round(INTENSITY_ENVELOPE_SEC / hop)) | 1  # odd, so centred
        v = np.where(frames, level_db, -np.inf)
        return ndimage.maximum_filter1d(v, size=k, mode="constant", cval=-np.inf)

    @staticmethod
    def _local_rate(tr: _Tracks, mask: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Syllables per second of the speaker's own speech around each time in ``t``:
        their nuclei within +-RATE_WINDOW_SEC/2, divided by their active (non-overlapped)
        time in that window, at least RATE_MIN_ACTIVE_SEC (so turn edges are not diluted
        by silence). All NaN when the speaker has no nuclei: rate unknown, not zero."""
        nuclei_t = tr.times[tr.nuclei[mask[tr.nuclei]]]
        if len(nuclei_t) == 0:
            return np.full(len(t), np.nan)
        half = RATE_WINDOW_SEC / 2.0
        counts = np.searchsorted(nuclei_t, t + half, side="right") - np.searchsorted(
            nuclei_t, t - half, side="left"
        )
        active_cum = np.concatenate([[0.0], np.cumsum(mask.astype(np.float64))])
        lo = np.searchsorted(tr.times, t - half, side="left")
        hi = np.searchsorted(tr.times, t + half, side="right")
        active_sec = np.maximum((active_cum[hi] - active_cum[lo]) * tr.hop, RATE_MIN_ACTIVE_SEC)
        return counts / active_sec

    @staticmethod
    def _high_arousal(
        tr: _Tracks,
        idx: np.ndarray,
        arousal: np.ndarray,
        z: tuple[np.ndarray, np.ndarray, np.ndarray],
        threshold: float,
    ) -> tuple[list[S.HighArousalSegment], int]:
        """High-arousal segments (see the module docstring) and the number of hot frames
        inside them. A short accent cannot hold a segment open: the smoothing removes it,
        and a bridged span needs HIGH_AROUSAL_MIN_SEC of genuinely hot frames."""
        k = max(1, round(AROUSAL_SMOOTH_SEC / tr.hop)) | 1  # odd
        hot = ndimage.median_filter(arousal, size=k, mode="nearest") >= threshold
        grid = np.zeros(len(tr.times), dtype=bool)
        grid[idx[hot]] = True
        runs = [(tr.times[a], tr.times[b - 1] + tr.hop) for a, b in dsp.bool_runs(grid)]
        t = tr.times[idx]
        z_f0, z_in, z_ra = z
        segments: list[S.HighArousalSegment] = []
        hot_total = 0
        for s, e in dsp.merge_spans(runs, HIGH_AROUSAL_MERGE_GAP_SEC):
            # t ascends: the frames with s <= t < e are one index range
            lo, hi = int(np.searchsorted(t, s, "left")), int(np.searchsorted(t, e, "left"))
            n_hot = int(hot[lo:hi].sum())
            if n_hot * tr.hop < HIGH_AROUSAL_MIN_SEC:
                continue
            j = lo + int(np.argmax(arousal[lo:hi]))
            segments.append(
                S.HighArousalSegment(
                    start_sec=round(float(s), 3),
                    end_sec=round(float(e), 3),
                    peak_index=round(float(arousal[j]), 3),
                    f0_z_global=_opt(z_f0[j]),
                    intensity_z_global=_opt(z_in[j]),
                    rate_z_global=_opt(z_ra[j]),
                )
            )
            hot_total += n_hot
        return segments, hot_total

    # ------------------------------------------------------------------ f0 timeline

    @staticmethod
    def _f0_timeline(
        tr: _Tracks, mask: np.ndarray, res_sec: float, n_bins: int
    ) -> list[float | None]:
        out: list[float | None] = [None] * n_bins
        vmask = mask & tr.voiced & np.isfinite(tr.f0_hz)
        if not vmask.any():
            return out
        bins = np.floor(tr.times[vmask] / res_sec).astype(int)
        f0 = tr.f0_hz[vmask]
        for b, m in _bin_slices(bins):  # times ascend: one contiguous run per bin
            if 0 <= b < n_bins:
                out[int(b)] = round(float(np.median(f0[m])), 2)
        return out
