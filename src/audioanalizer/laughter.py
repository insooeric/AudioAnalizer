"""Conversational laughter: the detector of jrgillick/laughter-detection (Gillick, Deng,
Ryokai and Bamman, "Robust Laughter Detection in Noisy Environments", Interspeech 2021;
MIT license for its code and weights; trained on Switchboard telephone conversations).

AudioSet taggers (AST, stage audio_events) know laughter that fills a clip; a meeting's
laughs are mostly one person's short chuckle among others' speech. On AMI's four test
meetings this detector finds half of the annotated laughs at precision 0.65 where AST
finds a fifth (ops/log/2026-11-15/results.md).

Ported without their dependencies (librosa needs soxr, LGPL): 8 kHz audio (scipy's
polyphase resampler in place of resampy), librosa 0.8.1's power mel spectrogram (n_fft
2048, hop 186, Hann window, centred with reflection, 128 Slaney mel bands) in dB against
the file's maximum (their amplitude_to_db on the power spectrogram, top 80 dB), windows of
44 frames (1.02 s) every `stride` frames, their ResNetBigger, their low-pass of the
probability track (Butterworth order 2 at 0.215 Hz: 0.01 of Nyquist at stride 1) and runs
over a threshold.

Their checkpoint is a pickle; scripts/download_models.py checks its SHA-256, unpickles it
with torch's weights_only loader (only the numpy scalar it stores a loss in is allowed
besides tensors) and stores the weights as safetensors. Analysis reads only that file.
"""

from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import numpy as np

SR = 8000
N_FFT, HOP, N_MELS, N_FRAMES = 2048, 186, 128, 44
COMMIT = "5d5e0327916959d832d95ffbef5f484efc93d799"
CHECKPOINT_URL = (
    f"https://raw.githubusercontent.com/jrgillick/laughter-detection/{COMMIT}/"
    "checkpoints/in_use/resnet_with_augmentation/best.pth.tar"
)
CHECKPOINT_BYTES = 9_805_316
CHECKPOINT_SHA256 = "bfe450e41926a4e9de2abf007c9a13fa8420439eaa1383e986563c565f5ef206"
MODEL_ID = "jrgillick/laughter-detection resnet_with_augmentation"
CUTOFF_HZ = 0.215


def weights_path(models_dir: Path) -> Path:
    return models_dir / "laughter" / "jrgillick-resnet-with-augmentation.safetensors"


# ------------------------------------------------------------------ features (numpy only)


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    log = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0)
    return np.where(f >= 1000.0, log, f / (200.0 / 3))


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), m * (200.0 / 3))


def mel_filters(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """librosa.filters.mel(sr, n_fft, n_mels) with its defaults: Slaney's mel scale and
    area normalisation, 0 Hz to Nyquist. (n_mels, 1 + n_fft // 2)."""
    fft_f = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]))
    return (w * (2.0 / (mel_f[2:] - mel_f[:-2]))[:, None]).astype(np.float32)


def to_8k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    from scipy import signal

    if sample_rate == SR:
        return np.asarray(audio, dtype=np.float32)
    g = gcd(SR, sample_rate)
    return signal.resample_poly(audio, SR // g, sample_rate // g).astype(np.float32)


def features(y: np.ndarray, speech_ref_db: float | None = None) -> np.ndarray:
    """(frames, 128) dB mel spectrogram of 8 kHz audio, frame j centred at j * HOP.

    dB against the file's loudest bin (the original), floored 80 dB under it; with
    `speech_ref_db`, against the 99th percentile of the mel power raised by that many dB
    (in the same unit), louder bins clipped to 0 dB and quieter ones floored at -80 dB, the
    range the model was trained on: where speech sits then no longer depends on how far the
    file's peak stands above it. (Without that floor, audio whose speech sits near its peak,
    a normalised podcast, reached about -80 - K dB and read as one laugh the file long.)

    The waveform is first scaled to a peak of 1, so a quiet recording reads as a loud one:
    the original's fixed amplitude floor (1e-5) otherwise moved the features of files
    peaking under about -35 dBFS (by 20 dB on average at -60 dBFS)."""
    from scipy import signal

    y = np.asarray(y, dtype=np.float32)
    if len(y) < 2:
        return np.full((1, N_MELS), -80.0, dtype=np.float32)
    peak = float(np.abs(y).max())
    if peak > 0:
        y = y / peak
    fb = mel_filters()
    win = signal.get_window("hann", N_FFT).astype(np.float32)
    pad = N_FFT // 2
    yp = np.pad(y, pad, mode="reflect" if len(y) > pad else "constant")
    n = 1 + (len(yp) - N_FFT) // HOP
    out = np.empty((n, N_MELS), dtype=np.float32)
    for a in range(0, n, 4096):
        b = min(n, a + 4096)
        idx = (np.arange(a, b) * HOP)[:, None] + np.arange(N_FFT)[None, :]
        spec = np.abs(np.fft.rfft(yp[idx] * win, axis=1)) ** 2
        out[a:b] = spec.astype(np.float32) @ fb.T
    db = 20.0 * np.log10(np.maximum(1e-5, out))
    db -= 20.0 * np.log10(max(1e-5, float(out.max())))
    db = np.maximum(db, db.max() - 80.0)
    if speech_ref_db is not None:
        p99 = 20.0 * np.log10(float(np.percentile(10.0 ** (db / 20.0), 99)))
        db = np.clip(db - (p99 + speech_ref_db), -80.0, 0.0)
    return db.astype(np.float32)


def window_times(n_windows: int, stride: int) -> np.ndarray:
    """Centre (seconds) of each window: window i covers frames i * stride ... + N_FRAMES."""
    return (np.arange(n_windows) * stride + N_FRAMES / 2 - 0.5) * HOP / SR


def instances(probs: np.ndarray, times: np.ndarray, threshold: float, min_sec: float,
              cutoff_hz: float | None = CUTOFF_HZ) -> list[tuple[float, float, float]]:
    """(start, end, peak) of each run of the smoothed track over `threshold` lasting more
    than `min_sec`; a run reaches half a window step past its first and last window."""
    from scipy import signal

    probs = np.asarray(probs, dtype=np.float64)
    if len(probs) == 0:
        return []
    step = float(times[1] - times[0]) if len(times) > 1 else HOP / SR
    if cutoff_hz and len(probs) > 9:
        b, a = signal.butter(2, min(0.99, cutoff_hz / (0.5 / step)), output="ba")
        probs = signal.filtfilt(b, a, probs)
    out: list[tuple[float, float, float]] = []
    i = 0
    while i < len(probs):
        if probs[i] <= threshold:
            i += 1
            continue
        j = i
        while j + 1 < len(probs) and probs[j + 1] > threshold:
            j += 1
        s, e = times[i] - step / 2, times[j] + step / 2
        if e - s > min_sec:
            out.append((max(0.0, float(s)), float(e), float(min(1.0, probs[i:j + 1].max()))))
        i = j + 1
    return out


# ------------------------------------------------------------------ model (torch)


def _net():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResidualBlock(nn.Module):
        def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=True)
            self.bn1 = nn.BatchNorm2d(cout)
            self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=True)
            self.bn2 = nn.BatchNorm2d(cout)
            self.shortcut = nn.Sequential()
            if stride != 1 or cin != cout:
                self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                              nn.BatchNorm2d(cout))

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))

    class ResNetBigger(nn.Module):
        """Their models.ResNetBigger with the config resnet_with_augmentation (linear layer
        128, filters 128 / 64 / 32 / 32); dropout left out (inference)."""

        def __init__(self, linear_layer_size: int = 128, filters=(128, 64, 32, 32)) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 64, 3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            f = filters
            self.block1 = nn.Sequential(ResidualBlock(64, f[0], 1), ResidualBlock(f[0], f[0], 1))
            self.block2 = nn.Sequential(ResidualBlock(f[0], f[1], 2), ResidualBlock(f[1], f[1], 1))
            self.block3 = nn.Sequential(ResidualBlock(f[1], f[2], 2), ResidualBlock(f[2], f[2], 1))
            self.block4 = nn.Sequential(ResidualBlock(f[2], f[3], 2), ResidualBlock(f[3], f[3], 1))
            self.bn2 = nn.BatchNorm1d(linear_layer_size)
            self.bn3 = nn.BatchNorm1d(32)
            self.linear1 = nn.Linear(linear_layer_size, 32)
            self.linear2 = nn.Linear(32, 1)

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.block4(self.block3(self.block2(self.block1(out))))
            out = F.avg_pool2d(out, 4).flatten(1)
            out = F.relu(self.bn3(self.linear1(self.bn2(out))))
            return torch.sigmoid(self.linear2(out)).squeeze(1)

    return ResNetBigger


def convert_checkpoint(data: bytes, dst: Path) -> None:
    """Their best.pth.tar (already checked against CHECKPOINT_SHA256) -> safetensors."""
    import torch
    from safetensors.torch import save_file

    try:
        from numpy._core.multiarray import scalar
    except ImportError:  # numpy 1.x
        from numpy.core.multiarray import scalar

    allowed = [(scalar, "numpy.core.multiarray.scalar"), np.dtype,
               type(np.dtype(np.float64)), type(np.dtype(np.float32))]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    net = _net()()
    net.load_state_dict(state)  # every key, the right shapes: raises otherwise
    tensors = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    save_file(tensors, str(part), metadata={"source": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256})
    part.replace(dst)


class LaughterDetector:
    """Laughter probability every `stride` frames (186 ms at 8) of a recording."""

    def __init__(self, net, device: str) -> None:
        self.net = net
        self.device = device

    @classmethod
    def load(cls, path: Path, *, device: str) -> LaughterDetector:
        from safetensors.torch import load_file

        if not path.is_file():
            raise FileNotFoundError(f"{path} (scripts/download_models.py fetches it)")
        net = _net()()
        net.load_state_dict(load_file(str(path)))
        return cls(net.to(device).eval(), device)

    def probabilities(self, audio: np.ndarray, sample_rate: int, stride: int, batch: int = 64,
                      speech_ref_db: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(probabilities, window centre times in seconds)."""
        import torch

        feats = features(to_8k(audio, sample_rate), speech_ref_db)
        if len(feats) < N_FRAMES:
            feats = np.pad(feats, ((0, N_FRAMES - len(feats)), (0, 0)), constant_values=float(feats.min()))
        win = np.lib.stride_tricks.sliding_window_view(feats, (N_FRAMES, N_MELS))[::stride, 0]
        out = []
        cuda = self.device.startswith("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            for a in range(0, len(win), batch):
                x = torch.from_numpy(np.ascontiguousarray(win[a:a + batch])).unsqueeze(1).to(self.device)
                out.append(self.net(x).float().cpu().numpy())
        probs = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
        return probs, window_times(len(probs), stride)
