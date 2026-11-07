"""Acoustic / prosodic features per speaker (Praat via parselmouth), timeline
tracks, and the speaker-relative arousal block (`affect`)."""

from __future__ import annotations

import math

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S


class Prosody:
    name = "prosody"
    requires = ("audio", "diar_segments")
    provides = ("voice_by_speaker", "affect_by_speaker", "f0_tracks", "loudness_short_term")

    def __call__(self, ctx: Context) -> None:
        # TODO voice: per speaker -> parselmouth Sound -> Pitch (f0), Intensity,
        # PointProcess (jitter/shimmer), Harmonicity (HNR), Formant.
        # monotony_index = 1 - clip(f0_std_semitones / 4, 0, 1).
        #
        # TODO affect (no trained model):
        #   1. f0 track per speaker at frame_sec (e.g. 0.05 s), Hz -> semitones (hz_to_semitones)
        #   2. intensity track (dB) and local syllable rate (from STT words, when available)
        #   3. global baseline per speaker: median + MAD over all voiced frames
        #   4. ema baseline: ema(x, alpha = frame_sec / ema_window_sec) over voiced frames,
        #      reset at gaps > 10 s so a long silence does not drag the mean
        #   5. per frame: z_global = (x - median) / (1.4826 * MAD); z_ema = (x - ema) / robust_std
        #   6. arousal_index = mean of available z_global (f0, intensity, rate)
        #   7. high-arousal segments: runs where arousal_index >= high_arousal_threshold
        #      for >= 1 s, merged if gap < 1 s; report peak and component z's
        #   8. downsample the timeline to thresholds.timeline_resolution_sec for output
        for spk in ctx.speaker_ids:
            ctx.voice_by_speaker[spk] = S.Voice()
            ctx.affect_by_speaker[spk] = S.Affect()
        ctx.pipeline_info.prosody = S.ModelInfo(name="parselmouth")
        ctx.warn("STAGE_STUB", f"{self.name} not implemented")


def hz_to_semitones(hz: float, ref_hz: float = 27.5) -> float:
    """Semitones above A0 (27.5 Hz). Log scale makes pitch deviations comparable
    between a 100 Hz voice and a 220 Hz voice."""
    return 12.0 * math.log2(hz / ref_hz)


def ema(values: list[float], alpha: float) -> list[float]:
    out: list[float] = []
    acc: float | None = None
    for v in values:
        acc = v if acc is None else alpha * v + (1 - alpha) * acc
        out.append(acc)
    return out


def robust_z(x: float, median: float, mad: float) -> float | None:
    if mad <= 0:
        return None
    return (x - median) / (1.4826 * mad)
