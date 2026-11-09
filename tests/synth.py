"""Synthetic multi-speaker audio for tests. No models, no files.

Each "speaker" is a band-limited sawtooth with a 4-6 Hz syllable-like amplitude
modulation, so pitch trackers, VAD, intensity and syllable-nucleus detection all have
something real to find.

By default a voice has a fixed f0 and one shared band-pass "formant" shape, so two
speakers differ only in pitch. A speaker with `formants` gets its own vocal-tract
resonances instead (timbre, like real voices), and `intonation_st` adds a smooth pitch
contour of that many semitones. Real speakers differ in both; a diarizer that has only
pitch to go on rightly splits off a turn spoken a few semitones higher.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

SR = 16000


@dataclass
class SynthSpeaker:
    id: str
    f0_hz: float
    gain: float = 0.3
    syllable_rate_hz: float = 5.0
    # (centre Hz, bandwidth Hz) vocal-tract resonances; None = the shared band-pass shape
    formants: tuple[tuple[float, float], ...] | None = None
    intonation_st: float = 0.0  # amplitude of the pitch contour in semitones; 0 = flat


@dataclass
class SynthTurn:
    speaker: SynthSpeaker
    start_sec: float
    end_sec: float
    f0_scale: float = 1.0  # >1 = raised pitch (excited)
    gain_scale: float = 1.0  # >1 = louder
    rate_scale: float = 1.0  # >1 = faster syllables


def _resonator(x: np.ndarray, f_hz: float, bw_hz: float) -> np.ndarray:
    """Second-order all-pole resonance (one formant)."""
    r = np.exp(-np.pi * bw_hz / SR)
    th = 2 * np.pi * f_hz / SR
    return lfilter([1.0 - r], [1.0, -2 * r * np.cos(th), r * r], x)


def _voice(
    sp: SynthSpeaker, n: int, f0_scale: float, gain_scale: float, seed: int, rate_scale: float = 1.0
) -> np.ndarray:
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    f0 = sp.f0_hz * f0_scale
    if sp.intonation_st:
        ph = rng.uniform(0, 2 * np.pi)
        st = sp.intonation_st * (np.sin(2 * np.pi * 0.6 * t + ph) + 0.5 * np.sin(2 * np.pi * 1.7 * t + 2 * ph))
        phase = 2 * np.pi * np.cumsum(f0 * 2 ** (st / 12)) / SR
    else:
        phase = 2 * np.pi * f0 * t
    # band-limited sawtooth: 12 harmonics for the shared shape, up to ~4 kHz with formants
    n_harm = 12 if sp.formants is None else max(12, int(4000 / (f0 * 1.4)))
    sig = np.zeros(n)
    for k in range(1, n_harm + 1):
        sig += np.sin(k * phase) / k
    if sp.formants is None:
        # crude formant shaping: band-pass 300-3400 Hz
        sos = butter(2, [300, 3400], btype="band", fs=SR, output="sos")
        shaped = None
    else:
        for f_hz, bw_hz in sp.formants:
            sig = _resonator(sig, f_hz, bw_hz)
        shaped = True
    # syllable-like AM: raised cosine bursts at syllable_rate
    am = 0.5 * (1 + np.cos(2 * np.pi * sp.syllable_rate_hz * rate_scale * t))
    am = np.clip(am, 0.05, 1.0) ** 1.5
    sig *= am
    if shaped is None:
        sig = sosfilt(sos, sig)
        sig += 0.01 * rng.standard_normal(n)
        sig /= np.max(np.abs(sig)) + 1e-9  # peak = gain
    else:
        sig += 0.01 * np.std(sig) * rng.standard_normal(n)
        # RMS = gain / 4: resonances make the crest factor depend on f0 and intonation, so
        # peak normalisation would make a gain_scale > 1 turn not reliably louder.
        sig /= 4.0 * np.sqrt(np.mean(sig**2)) + 1e-9
    return (sig * sp.gain * gain_scale).astype(np.float32)


def render(turns: list[SynthTurn], duration_sec: float, noise_db: float = -60.0, seed: int = 0):
    """Returns (audio float32 mono @16k, expected [(speaker_id, start, end)])."""
    n = int(duration_sec * SR)
    rng = np.random.default_rng(seed)
    audio = (10 ** (noise_db / 20)) * rng.standard_normal(n).astype(np.float32)
    expected = []
    for i, tr in enumerate(turns):
        a, b = int(tr.start_sec * SR), int(tr.end_sec * SR)
        seg = _voice(tr.speaker, b - a, tr.f0_scale, tr.gain_scale, seed + i, tr.rate_scale)
        # 20 ms fade to avoid clicks
        fade = int(0.02 * SR)
        if len(seg) > 2 * fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        audio[a:b] += seg
        expected.append((tr.speaker.id, tr.start_sec, tr.end_sec))
    return audio, expected


A = SynthSpeaker("A", f0_hz=120.0)
B = SynthSpeaker("B", f0_hz=210.0)
# Conversation voices: distinct vocal tracts (a longer and a shorter one) and natural
# intonation, so speaker identity is carried by timbre as in real speech.
TALKER_A = SynthSpeaker("A", f0_hz=120.0, formants=((600, 80), (1100, 90), (2450, 120)), intonation_st=2.0)
TALKER_B = SynthSpeaker("B", f0_hz=210.0, formants=((800, 90), (1500, 100), (2900, 130)), intonation_st=2.0)


def two_speaker_conversation() -> tuple[np.ndarray, list[SynthTurn], float]:
    """~30 s: A talks most, B interjects, one overlap, one excited A turn.

    Flat-pitch voices that differ only in f0: unit tests of pitch, level and VAD rely on
    the exact f0. A diarizer rightly hears the raised-pitch turn as a third voice; use
    natural_conversation() for anything that needs speaker identity."""
    turns = [
        SynthTurn(A, 0.5, 6.0),
        SynthTurn(B, 6.6, 8.0),
        SynthTurn(A, 8.5, 14.0),
        SynthTurn(B, 13.5, 15.5),  # overlaps A's tail -> interruption
        SynthTurn(A, 16.0, 22.0, f0_scale=1.25, gain_scale=1.6),  # excited
        SynthTurn(B, 22.8, 24.0),
        SynthTurn(A, 24.5, 29.0),
    ]
    dur = 30.0
    audio, _ = render(turns, dur)
    return audio, turns, dur


def natural_conversation() -> tuple[np.ndarray, list[SynthTurn], float]:
    """The same 30 s script with TALKER_A / TALKER_B: speaker identity carried by timbre,
    natural intonation, and an excited A turn that is higher, louder and faster, as
    excited speech is. For end-to-end tests (diarization through affect)."""
    a, b = TALKER_A, TALKER_B
    turns = [
        SynthTurn(a, 0.5, 6.0),
        SynthTurn(b, 6.6, 8.0),
        SynthTurn(a, 8.5, 14.0),
        SynthTurn(b, 13.5, 15.5),  # overlaps A's tail -> interruption
        # excited: ~4 st higher, ~4 dB louder, 30 % faster
        SynthTurn(a, 16.0, 22.0, f0_scale=1.25, gain_scale=1.6, rate_scale=1.3),
        SynthTurn(b, 22.8, 24.0),
        SynthTurn(a, 24.5, 29.0),
    ]
    dur = 30.0
    audio, _ = render(turns, dur)
    return audio, turns, dur
