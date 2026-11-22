"""Recording-quality metrics: loudness, true peak, noise floor, SNR, clipping,
bandwidth, dropouts, mains hum, stereo. Also fills the short-term loudness timeline.

Runs after VAD: noise floor, SNR, bandwidth and dropouts split frames into speech /
non-speech with ``ctx.speech_regions``. Without speech regions (VAD disabled or found
nothing) the stage falls back to percentile heuristics and warns ``AQ_NO_VAD``.

Loudness, true peak and clipping come from ``ctx.extras["levels"]``: ingest measures
them at the file's own sample rate with the channels apart (for a video, on the source
track before the mp3). Without it (a Context built by hand) they are measured on
``ctx.audio``.

Definitions (levels in dB re digital full scale):
- ``integrated_loudness_lufs`` / ``loudness_range_lu``: ITU-R BS.1770-4 / EBU Tech 3342
  on the raw signal (K-weighting itself removes DC); the channels' K-weighted energies
  add up with weight 1 (left, right; more channels arrive downmixed to stereo).
- ``true_peak_dbtp``: the largest |x| of any channel's raw samples after 4x
  oversampling (BS.1770-4 Annex 2). None for a silent file.
- level track: RMS in dBFS of FRAME_SEC frames every HOP_SEC without the DC offset
  (``dsp.ac_level_db_track``: the lower of the raw and the DC-blocked frame level).
  Digital silence: frames within 1 dB of ``dsp.DB_FLOOR`` (-120).
- ``noise_floor_dbfs``: 10th percentile of the level of the non-speech frames that are
  not digital silence, when they add up to >= 1 s. Otherwise (noise gate, edited or
  padded audio, speech everywhere) the 5th percentile of the non-silent speech frames,
  ``noise_floor_is_upper_bound`` True and warning ``NOISE_GATED``. None without usable
  frames. ``digital_silence_ratio``: share of the non-speech frames that are digital
  silence.
- ``snr_db``: median level of the non-silent speech frames minus the noise floor (a
  lower bound when the floor is an upper bound).
- ``clipping_ratio`` / ``clipping_segments``: the share of raw samples (every channel)
  with |x| >= 0.99 in runs of >= 3 samples of one channel; spans closer than 50 ms
  merged.
- ``effective_bandwidth_hz``: highest frequency at which the speech spectrum (mean
  Welch PSD of the speech frames, 1/3-octave smoothed) is >= 10 dB above the
  background spectrum (non-speech, non-silent frames) and within 50 dB of its own
  peak, and below any codec cliff (> 25 dB fall within 1/3 octave). Without >= 1 s of
  background only the last two rules apply.
- ``spectral_rolloff_99_hz``: frequency below which 99 % of the speech-frame energy
  lies. Follows spectral tilt and noise; not a bandwidth.
- ``dropout_segments``: see ``_dropouts``.
- ``hum_detected_hz``: 50 or 60 Hz when a narrow spectral peak there stands >= 20 dB
  above its neighbourhood (``dsp.hum_frequency_hz``).
"""

from __future__ import annotations

import numpy as np

from audioanalizer import dsp
from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S

FRAME_SEC = 0.025
HOP_SEC = 0.01
SPEECH_ABOVE_FLOOR_DB = 10.0  # no-VAD fallback: frames this far above the floor are speech
DROPOUT_DB = -80.0  # near digital silence
DROPOUT_MIN_SEC = 0.2
DROPOUT_LOOKBACK_SEC = 0.15  # about one syllable: where to look for the cut-off speech
DROPOUT_MAX_FADE_SEC = 0.08  # speech-level signal must end at most this long before the run
DROPOUT_CUT_WITHIN_DB = 12.0  # "speech level": within this of the median speech level
GATED_SILENCE_RATIO = 0.5  # more of the gaps than this digital silence: gated / edited audio
BANDWIDTH_NPERSEG = 512  # 32 ms at 16 kHz, so short pauses still give background spectra
MONO_CORRELATION = 0.98


def _dropouts(
    rms_db: np.ndarray, times: np.ndarray, speech_median_db: float
) -> list[tuple[float, float]]:
    """Runs of frames under DROPOUT_DB lasting >= DROPOUT_MIN_SEC that cut off speech.

    Silence at the very start or end of the file is padding, not a dropout. The signal
    must have been at speech level (within DROPOUT_CUT_WITHIN_DB of the median speech
    level) at most DROPOUT_MAX_FADE_SEC before the run, looking back up to
    DROPOUT_LOOKBACK_SEC: a cut can land in the dip between two syllables, but a pause
    or a noise gate that holds before closing leaves a longer low stretch. Frames are
    centred and FRAME_SEC long, so the span is widened by half a frame.
    """
    loud = rms_db >= speech_median_db - DROPOUT_CUT_WITHIN_DB
    look = max(1, round(DROPOUT_LOOKBACK_SEC / HOP_SEC))
    max_fade = round(DROPOUT_MAX_FADE_SEC / HOP_SEC)
    half = FRAME_SEC / 2.0
    out: list[tuple[float, float]] = []
    for a, b in dsp.bool_runs(rms_db < DROPOUT_DB):
        if a == 0 or b >= len(rms_db):
            continue
        s, e = float(times[a]) - half, float(times[b - 1]) + half
        if e - s < DROPOUT_MIN_SEC:
            continue
        lead = np.flatnonzero(loud[max(0, a - look) : a])
        if len(lead) and (a - 1 - (max(0, a - look) + int(lead[-1]))) <= max_fade:
            out.append((max(0.0, s), e))
    return out


def _pieces(x: np.ndarray, sr: int, times: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """Sample stretches of ``x`` under the True runs of a frame mask (frame i stands for
    times[i] +- HOP_SEC / 2)."""
    out = []
    for a, b in dsp.bool_runs(mask):
        s = max(0, round((float(times[a]) - HOP_SEC / 2.0) * sr))
        e = min(len(x), round((float(times[b - 1]) + HOP_SEC / 2.0) * sr))
        if e > s:
            out.append(x[s:e])
    return out


def _spans(pairs: list[tuple[float, float]]) -> list[S.TimeSpan]:
    return [S.TimeSpan(start_sec=round(s, 3), end_sec=round(e, 3)) for s, e in pairs]


def _r(v: float | None, nd: int = 2) -> float | None:
    return None if v is None or not np.isfinite(v) else float(round(float(v), nd))


class AudioQualityStage:
    name = "audio_quality"
    requires = ("audio", "speech_regions")
    provides = ("audio_quality", "loudness_short_term")

    def __call__(self, ctx: Context) -> None:
        assert ctx.audio is not None
        x = np.asarray(ctx.audio, dtype=np.float64)
        sr = ctx.sample_rate
        cfg = ctx.config
        aq = S.AudioQuality()
        levels = ctx.extras.pop("levels", None)
        if levels is None:
            levels = dsp.measure_levels(x, sr)
        resolution = cfg.thresholds.timeline_resolution_sec
        # as many bins as the other timeline tracks, which follow ctx.audio
        n_bins = int(np.ceil(len(x) / sr / resolution)) if len(x) else 0
        ctx.loudness_short_term = dsp.timeline_from_steps(levels.steps, resolution, n_bins=n_bins)

        if len(x) < int(0.5 * sr):
            ctx.warn(
                "AUDIO_TOO_SHORT",
                f"{self.name}: audio shorter than 0.5 s, quality metrics skipped",
            )
            ctx.audio_quality = aq
            return

        # ---- loudness (BS.1770-4 / EBU R128) and true peak: raw samples ------------
        loud = dsp.loudness_from_steps(levels.steps)
        aq.integrated_loudness_lufs = _r(loud.integrated_lufs)
        aq.loudness_range_lu = _r(loud.loudness_range_lu)
        aq.true_peak_dbtp = _r(levels.true_peak_dbtp)

        # ---- noise floor / SNR: level track without the DC offset ---------------------
        x_lvl = dsp.dc_block(x, sr)
        rms_db, times = dsp.ac_level_db_track(x, sr, FRAME_SEC, HOP_SEC, filtered=x_lvl)
        silent = dsp.is_digital_silence(rms_db)
        speech_mask, nf = self._speech_and_noise_floor(ctx, rms_db, times)
        live_speech = speech_mask & ~silent
        speech_db = float(np.median(rms_db[live_speech])) if live_speech.any() else None
        aq.noise_floor_dbfs = _r(nf.floor_db)
        aq.noise_floor_is_upper_bound = nf.is_upper_bound
        aq.digital_silence_ratio = _r(nf.digital_silence_ratio, 4)
        if speech_db is not None and nf.floor_db is not None:
            aq.snr_db = _r(speech_db - nf.floor_db)

        # ---- clipping: raw samples --------------------------------------------------
        clip_ratio, clip_spans = levels.clipping_ratio, levels.clipping_spans
        aq.clipping_ratio = float(round(clip_ratio, 6))
        aq.clipping_segments = _spans(clip_spans)
        if clip_spans:
            ctx.warn(
                "CLIPPING_DETECTED",
                f"{len(clip_spans)} clipped region(s), {clip_ratio:.4%} of samples at |x| >= 0.99",
            )

        # ---- bandwidth: speech vs background long-term spectra ------------------------
        f, p_speech, n_speech = dsp.welch_psd_pieces(
            _pieces(x_lvl, sr, times, live_speech), sr, BANDWIDTH_NPERSEG
        )
        if n_speech:
            p_noise = None
            if nf.is_upper_bound is not True:
                _, p_bg, n_bg = dsp.welch_psd_pieces(
                    _pieces(x_lvl, sr, times, ~speech_mask & ~silent), sr, BANDWIDTH_NPERSEG
                )
                p_noise = p_bg if n_bg else None
            aq.effective_bandwidth_hz = _r(dsp.effective_bandwidth_hz(f, p_speech, p_noise), 1)
            aq.spectral_rolloff_99_hz = _r(dsp.spectral_rolloff_hz(f, p_speech, 0.99), 1)
        del x_lvl  # its last use: not held through the hum search (review DSP-04)

        # ---- reverberation --------------------------------------------------------
        # Blind RT60 needs a decay-curve method (e.g. Schroeder integration over free
        # decays after speech offsets, or a modulation-spectrum model). Not implemented
        # yet; left as None rather than a guess. Hook: dsp.rt60_estimate(x, sr, offsets).
        aq.reverb_rt60_estimate_sec = None

        # ---- dropouts: the signal cuts to near-digital silence in mid-speech ----------
        # "Inside a VAD region" cannot be the test: the VAD ends its region exactly where
        # the signal vanishes, so a dropout is never inside one. A dropout is instead a
        # near-silent run that starts right after speech-level signal (an abrupt cut,
        # unlike the fade into a pause or a noise gate's hold) and has signal after it.
        aq.dropout_segments = (
            _spans(_dropouts(rms_db, times, speech_db))
            if ctx.speech_regions and speech_db is not None
            else []
        )
        if aq.dropout_segments:
            gated = (nf.digital_silence_ratio or 0.0) > GATED_SILENCE_RATIO
            note = (
                "; low confidence: the gaps between speech are mostly digital silence (noise "
                "gate or edited audio), and a gate closing fast looks the same as a cut"
                if gated
                else ""
            )
            ctx.warn(
                "DROPOUT_DETECTED",
                f"{len(aq.dropout_segments)} dropout(s): the signal cut to digital silence "
                f"mid-speech{note}",
                aq.dropout_segments[0].start_sec,
                aq.dropout_segments[0].end_sec,
            )

        # ---- mains hum --------------------------------------------------------------
        hum = dsp.hum_frequency_hz(x, sr)
        aq.hum_detected_hz = hum
        if hum is not None:
            ctx.warn("HUM_DETECTED", f"narrow spectral peak at {hum:.0f} Hz (mains hum)")

        # ---- stereo -----------------------------------------------------------------
        # ctx.audio is already mono. Ingest measures the inter-channel correlation before
        # the downmix and decides "effectively mono" itself, because it also knows about
        # mono files and silent channels. Without either value we cannot know.
        corr = ctx.extras.get("stereo_correlation")
        mono = ctx.extras.get("effectively_mono")
        aq.stereo_correlation = _r(float(corr), 4) if corr is not None else None
        if mono is not None:
            aq.is_effectively_mono = bool(mono)
        elif corr is not None:
            aq.is_effectively_mono = bool(float(corr) >= MONO_CORRELATION)
        else:
            aq.is_effectively_mono = None

        ctx.audio_quality = aq

    def _speech_and_noise_floor(
        self, ctx: Context, rms_db: np.ndarray, times: np.ndarray
    ) -> tuple[np.ndarray, dsp.NoiseFloor]:
        """Speech frame mask and noise floor (see the module docstring)."""
        spans = [(r.start_sec, r.end_sec) for r in ctx.speech_regions]
        silent = dsp.is_digital_silence(rms_db)
        if spans:
            speech = dsp.mask_from_spans(spans, times)
            nf = dsp.noise_floor(rms_db, speech, HOP_SEC)
            if nf.is_upper_bound:
                share = nf.digital_silence_ratio
                ctx.warn(
                    "NOISE_GATED",
                    f"{self.name}: under {dsp.NOISE_MIN_BACKGROUND_SEC:g} s of real background "
                    "between the speech regions"
                    + (f" ({share:.0%} of the non-speech frames are digital silence: noise gate, "
                       "edits or padding)" if share is not None else "")
                    + "; noise_floor_dbfs comes from the quietest speech frames and is an upper "
                    "bound, snr_db a lower bound",
                )
            elif nf.floor_db is None:
                ctx.warn(
                    "NOISE_FLOOR_UNKNOWN",
                    f"{self.name}: no frames to estimate the noise floor from",
                )
            return speech, nf
        ctx.warn(
            "AQ_NO_VAD",
            f"{self.name}: no speech regions available; noise floor / SNR use percentile "
            "heuristics instead of speech vs. non-speech frames",
        )
        # The quietest 5 % of the non-silent frames is background; everything 10 dB above
        # it is signal. Whether that 5 % really is background cannot be told here.
        live = rms_db[~silent]
        floor = float(np.percentile(live, dsp.NOISE_IN_SPEECH_PERCENTILE)) if len(live) else None
        speech = (rms_db > floor + SPEECH_ABOVE_FLOOR_DB) if floor is not None else ~silent
        rest = ~speech
        ratio = float(silent[rest].mean()) if rest.any() else None
        return speech, dsp.NoiseFloor(floor, None, ratio)
