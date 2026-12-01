"""pyannote/speaker-diarization-community-1 without pyannote.audio's package (2026-11-24).

Importing pyannote.audio and what it pulls in (lightning, torchmetrics, pandas, matplotlib, scikit-learn, optuna)
takes 3 to 4 s of Python on the MSI whatever the file's length (front-trace, 2026-11-24), on the front's critical path: the
diarization can only start after it. This is the same pipeline on the same weights, pyannote.audio 4.0's SpeakerDiarization
with its VBxClustering, over torch, numpy and scipy alone: the segmentation network over 10 s each second, the frames'
number of speakers, the local speakers' embeddings (diarization._embeddings_shared and _embeddings_per_chunk,
which the pyannote pipeline uses here too), agglomerative clustering, VBx, the assignment, and the turns.

``load`` gives a pipeline only for the four weights files and the config.yaml it was written for (their SHA-256
and contents); for anything else (another model, a newer revision) it gives None and diarization loads pyannote's own.

After pyannote.audio 4.0 (MIT, Copyright (c) 2020- CNRS, 2022- Hervé Bredin, 2025- pyannoteAI: the pipeline, the networks' wiring, the
aggregation), WeSpeaker (Apache-2.0: the ResNet34), BUTSpeechFIT/VBx (Apache-2.0: VBx and the PLDA transform),
asteroid-filterbanks (MIT: the sinc filters) and torchaudio (BSD-2-Clause: Kaldi's filterbank). See NOTICE.md.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import math
import pickle
import string
import threading
import types
import warnings
from functools import cached_property, lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO = "pyannote/speaker-diarization-community-1"
# The files it was written for: their SHA-256 (as the Hub lists them), and what config.yaml says.
FILES = {
    "segmentation/pytorch_model.bin": "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e",
    "embedding/pytorch_model.bin": "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929",
    "plda/xvec_transform.npz": "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f",
    "plda/plda.npz": "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255",
}
CONFIG = {
    "pipeline": {
        "name": "pyannote.audio.pipelines.SpeakerDiarization",
        "params": {
            "clustering": "VBxClustering",
            "segmentation": "$model/segmentation",
            "segmentation_batch_size": 32,
            "embedding": "$model/embedding",
            "embedding_batch_size": 32,
            "embedding_exclude_overlap": True,
            "plda": "$model/plda",
        },
    },
    "params": {
        "clustering": {"threshold": 0.6, "Fa": 0.07, "Fb": 0.8},
        "segmentation": {"min_duration_off": 0.0},
    },
}
SAMPLE_RATE = 16000
DURATION, STEP = 10.0, 1.0  # a chunk and the step between two, seconds
N_LOCAL, N_AT_ONCE = 3, 2  # the speakers of a chunk, and how many of them may speak at once
# A frame of the segmentation: PyanNet's receptive field and step, in samples
FRAME, FRAME_STEP = 991, 270
_THRESHOLD, _FA, _FB = 0.6, 0.07, 0.8
_LDA_DIM = 128
_MIN_ACTIVE = 0.2  # of a chunk: a local speaker alone for less does not train the clustering
_MIN_SAMPLES = 400  # the fewest the embedding network takes (one fbank frame)


# ---------------------------------------------------------------------- checkpoint


class _Stub:
    """Anything in the checkpoint's pickle that is not a tensor or a plain container."""

    def __init__(self, *_a: Any, **_k: Any) -> None:
        pass

    def __setstate__(self, _state: Any) -> None:
        pass

    def __call__(self, *_a: Any, **_k: Any) -> _Stub:
        return _Stub()

    def append(self, *_a: Any) -> None:
        pass

    def extend(self, *_a: Any) -> None:
        pass

    def __setitem__(self, _k: Any, _v: Any) -> None:
        pass


_SAFE = {
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("collections", "OrderedDict"), ("torch", "Size"), ("torch", "device"),
    ("torch.serialization", "_get_layout"),
}
_STORAGES = ("FloatStorage", "LongStorage", "DoubleStorage", "IntStorage", "BoolStorage", "HalfStorage")


class _TensorsOnly(pickle.Unpickler):
    """Tensors and plain containers only: any other class in the file becomes a _Stub, so nothing it names runs."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _SAFE or (module == "torch" and name in _STORAGES):
            return super().find_class(module, name)
        return type(name, (_Stub,), {})


_PICKLE = types.SimpleNamespace(
    Unpickler=_TensorsOnly, load=lambda f, **k: _TensorsOnly(f, **k).load(), __name__="tensors_only")


def _state(torch: Any, data: bytes) -> dict:
    """The tensors of a pyannote checkpoint's state_dict."""
    found = torch.load(io.BytesIO(data), map_location="cpu", pickle_module=_PICKLE, weights_only=False)["state_dict"]
    return {k: v for k, v in found.items() if isinstance(v, torch.Tensor)}


def snapshot(cache_dir: Path, repo: str = REPO) -> Path | None:
    """The revision of `repo` that the Hugging Face cache's refs/main names, if it is there."""
    folder = Path(cache_dir) / ("models--" + repo.replace("/", "--"))
    try:
        path = folder / "snapshots" / (folder / "refs" / "main").read_text(encoding="utf-8").strip()
        return path if (path / "config.yaml").is_file() else None
    except OSError:
        return None


def _files(path: Path) -> dict[str, bytes] | None:
    """The weights in `path`, when config.yaml and they are the ones this was written for."""
    import yaml

    try:
        config = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        data = {name: (path / name).read_bytes() for name in FILES}
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(config, dict) or {k: config.get(k) for k in CONFIG} != CONFIG:
        return None
    if set(config) - set(CONFIG) - {"dependencies"}:
        return None
    if any(hashlib.sha256(data[name]).hexdigest() != FILES[name] for name in FILES):
        return None
    return data


# ---------------------------------------------------------------------- networks


@lru_cache(maxsize=1)
def _networks() -> SimpleNamespace:
    """The networks' classes (torch is imported here, not with this module)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class SincFilters(nn.Module):
        """asteroid_filterbanks.ParamSincFB(80, 251, stride=10, sample_rate=16000, min_low_hz=50, min_band_hz=50)
        as a convolution; the filters are made once on the device they are on."""

        def __init__(self) -> None:
            super().__init__()
            self.filterbank = nn.Module()
            self.filterbank.low_hz_ = nn.Parameter(torch.empty(40, 1))
            self.filterbank.band_hz_ = nn.Parameter(torch.empty(40, 1))
            self.filterbank.register_buffer("window_", torch.empty(125))
            self.filterbank.register_buffer("n_", torch.empty(1, 125))
            self._made: Any = None

        def filters(self) -> Any:
            fb = self.filterbank
            if self._made is not None and self._made.device == fb.low_hz_.device:
                return self._made
            low = 50 + torch.abs(fb.low_hz_)
            high = torch.clamp(low + 50 + torch.abs(fb.band_hz_), 50, SAMPLE_RATE / 2)
            band = (high - low)[:, 0]
            ft_low, ft_high = torch.matmul(low, fb.n_), torch.matmul(high, fb.n_)

            def made(left: Any, center: Any, right: Any) -> Any:
                return (torch.cat([left, center, right], dim=1) / (2 * band[:, None])).view(40, 1, 251)

            cos = ((torch.sin(ft_high) - torch.sin(ft_low)) / (fb.n_ / 2)) * fb.window_
            sin = ((torch.cos(ft_low) - torch.cos(ft_high)) / (fb.n_ / 2)) * fb.window_
            self._made = torch.cat([made(cos, 2 * band.view(-1, 1), torch.flip(cos, dims=[1])),
                                    made(sin, torch.zeros_like(band.view(-1, 1)), -torch.flip(sin, dims=[1]))], dim=0)
            return self._made

        def forward(self, x: Any) -> Any:
            return F.conv1d(x, self.filters(), stride=10)

    class SincNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wav_norm1d = nn.InstanceNorm1d(1, affine=True)
            self.conv1d = nn.ModuleList([SincFilters(), nn.Conv1d(80, 60, 5), nn.Conv1d(60, 60, 5)])
            self.pool1d = nn.ModuleList([nn.MaxPool1d(3, stride=3) for _ in range(3)])
            self.norm1d = nn.ModuleList([nn.InstanceNorm1d(n, affine=True) for n in (80, 60, 60)])

        def forward(self, waveforms: Any) -> Any:
            x = self.wav_norm1d(waveforms)
            for c, (conv, pool, norm) in enumerate(zip(self.conv1d, self.pool1d, self.norm1d, strict=True)):
                x = conv(x)
                if c == 0:
                    x = torch.abs(x)
                x = F.leaky_relu(norm(pool(x)))
            return x

    class PyanNet(nn.Module):
        """The segmentation network: (chunks, 1, samples) -> (chunks, frames, powerset classes)."""

        def __init__(self) -> None:
            super().__init__()
            self.sincnet = SincNet()
            self.lstm = nn.LSTM(60, 128, num_layers=4, bidirectional=True, batch_first=True)
            self.linear = nn.ModuleList([nn.Linear(256, 128), nn.Linear(128, 128)])
            self.classifier = nn.Linear(128, len(powerset()))
            self.activation = nn.LogSoftmax(dim=-1)

        def forward(self, waveforms: Any) -> Any:
            y = self.lstm(self.sincnet(waveforms).transpose(1, 2))[0]
            for linear in self.linear:
                y = F.leaky_relu(linear(y))
            return self.activation(self.classifier(y))

    class Block(nn.Module):
        def __init__(self, n_in: int, n: int, stride: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(n_in, n, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(n)
            self.conv2 = nn.Conv2d(n, n, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(n)
            self.shortcut = nn.Sequential()
            if stride != 1 or n_in != n:
                self.shortcut = nn.Sequential(nn.Conv2d(n_in, n, 1, stride=stride, bias=False), nn.BatchNorm2d(n))

        def forward(self, x: Any) -> Any:
            y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
            y += self.shortcut(x)
            return F.relu(y)

    class StatisticsPool(nn.Module):
        """The weighted mean and standard deviation over time, once for each speaker's weights."""

        def forward(self, x: Any, weights: Any) -> Any:
            x = x.flatten(1, 2)  # (rows, channels x mels, frames)
            if weights.shape[-1] != x.shape[-1]:
                weights = F.interpolate(weights, size=x.shape[-1], mode="nearest")
            return torch.stack([self.one(x, weights[:, s, :]) for s in range(weights.shape[1])], dim=1)

        @staticmethod
        def one(x: Any, weights: Any) -> Any:
            weights = weights.unsqueeze(dim=1)
            v1 = weights.sum(dim=2) + 1e-8
            mean = torch.sum(x * weights, dim=2) / v1
            dx2 = torch.square(x - mean.unsqueeze(2))
            v2 = torch.square(weights).sum(dim=2)
            var = torch.sum(dx2 * weights, dim=2) / (v1 - v2 / v1 + 1e-8)
            return torch.cat([mean, torch.sqrt(var)], dim=1)

    class ResNet34(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
            n_in = 32
            for i, (n, blocks, stride) in enumerate([(32, 3, 1), (64, 4, 2), (128, 6, 2), (256, 3, 2)], 1):
                layers = [Block(n_in if k == 0 else n, n, stride if k == 0 else 1) for k in range(blocks)]
                setattr(self, f"layer{i}", nn.Sequential(*layers))
                n_in = n
            self.pool = StatisticsPool()
            self.seg_1 = nn.Linear(2 * 256 * 10, 256)

    class Embedder(nn.Module):
        """The embedding network: (chunks, 1, samples) and (chunks, speakers, frames) -> (chunks, speakers, 256)."""

        def __init__(self) -> None:
            super().__init__()
            self.resnet = ResNet34()

        def _fbank(self, waveform: Any) -> Any:
            return fbank(waveform)

        def compute_fbank(self, waveforms: Any) -> Any:
            features = torch.vmap(fbank)(waveforms * (1 << 15))
            return features - torch.mean(features, dim=1, keepdim=True)

        def forward(self, waveforms: Any, weights: Any) -> Any:
            r = self.resnet
            x = self.compute_fbank(waveforms).permute(0, 2, 1).unsqueeze(1)
            x = F.relu(r.bn1(r.conv1(x)))
            x = r.layer4(r.layer3(r.layer2(r.layer1(x))))
            return r.seg_1(r.pool(x, weights=weights))

    return SimpleNamespace(PyanNet=PyanNet, Embedder=Embedder)


def powerset() -> list[tuple[int, ...]]:
    """The segmentation's classes: the local speakers that speak in each."""
    return [s for n in range(N_AT_ONCE + 1) for s in itertools.combinations(range(N_LOCAL), n)]


_MELS: dict = {}  # device -> the mel filters


def _mel_filters(torch: Any, device: Any) -> Any:
    """torchaudio.compliance.kaldi.get_mel_banks(80, 512, 16000, 20, 0, ...), with the zero column it gets after."""
    if device not in _MELS:
        low, high = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + 8000.0 / 700.0)
        delta = (high - low) / 81
        n = torch.arange(80).unsqueeze(1)
        left, center, right = low + n * delta, low + (n + 1.0) * delta, low + (n + 2.0) * delta
        mel = (1127.0 * (1.0 + (SAMPLE_RATE / 512) * torch.arange(256.0) / 700.0).log()).unsqueeze(0)
        bins = torch.max(torch.zeros(1), torch.min((mel - left) / (center - left), (right - mel) / (right - center)))
        _MELS[device] = torch.nn.functional.pad(bins.to(device=device, dtype=torch.float32), (0, 1))
    return _MELS[device]


def fbank(waveform: Any) -> Any:
    """torchaudio.compliance.kaldi.fbank of a (1, samples) waveform at 16 kHz as WeSpeaker uses it: (frames, 80) from
    25 ms each 10 ms, Hamming window, no dither, no energy, log."""
    import torch
    import torch.nn.functional as F

    x = waveform[0]
    if len(x) < 400:
        raise ValueError(f"{len(x)} samples are less than a frame")
    x = x.as_strided((1 + (len(x) - 400) // 160, 400), (160 * x.stride(0), x.stride(0)))
    x = x - torch.mean(x, dim=1).unsqueeze(1)
    x = x - 0.97 * F.pad(x.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)[:, :-1]
    x = x * torch.hamming_window(400, periodic=False, alpha=0.54, beta=0.46, device=x.device, dtype=x.dtype).unsqueeze(0)
    x = F.pad(x.unsqueeze(0), (0, 112)).squeeze(0)
    power = torch.fft.rfft(x).abs().pow(2.0)
    mels = torch.mm(power, _mel_filters(torch, x.device).T)
    return torch.max(mels, torch.tensor(torch.finfo(torch.float).eps, device=x.device, dtype=x.dtype)).log()


# ---------------------------------------------------------------------- windows


class Window:
    """pyannote.core.SlidingWindow: the same expressions, so the same times."""

    def __init__(self, start: float, duration: float, step: float) -> None:
        self.start, self.duration, self.step = start, duration, step

    def closest_frame(self, t: Any) -> Any:
        return np.rint((t - self.start - 0.5 * self.duration) / self.step).astype(np.int64)

    def starts(self, n: int) -> np.ndarray:
        return self.start + np.arange(n) * self.step

    def middles(self, i: np.ndarray) -> np.ndarray:
        s = self.start + i * self.step
        return 0.5 * (s + (s + self.duration))


class Chunks:
    """Scores of each chunk, (chunks, frames, speakers), as the embedding functions read them."""

    def __init__(self, data: np.ndarray, sliding_window: Window) -> None:
        self.data, self.sliding_window = data, sliding_window

    def __iter__(self) -> Any:
        w = self.sliding_window
        for start, row in zip(w.starts(len(self.data)).tolist(), self.data, strict=True):
            yield SimpleNamespace(start=start, end=start + w.duration), row


class Audio:
    """The crops the embedding functions ask for: a chunk of the waveform, zeros past its end."""

    def crop(self, file: dict, chunk: Any, mode: str = "pad") -> tuple[Any, int]:
        import torch.nn.functional as F

        waveform, rate = file["waveform"], file["sample_rate"]
        n = waveform.shape[1]
        a, b = round(chunk.start * rate), round(chunk.end * rate)
        data = waveform[:, max(0, a):min(b, n)]
        return F.pad(data, (max(0, -a), max(b, n) - n)), rate


# ---------------------------------------------------------------------- clustering


def vbx(x: np.ndarray, phi: np.ndarray, gamma: np.ndarray, fa: float, fb: float,
        iterations: int = 20, epsilon: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """(responsibilities, speakers' priors): BUTSpeechFIT's VBx without the HMM (pyannote.audio.utils.vbx.VBx)."""
    from scipy.special import logsumexp

    pi = np.ones(gamma.shape[1]) / gamma.shape[1]
    g = -0.5 * (np.sum(x**2, axis=1, keepdims=True) + x.shape[1] * np.log(2 * np.pi))
    rho = x * np.sqrt(phi)
    before = None
    for i in range(iterations):
        inv_l = 1.0 / (1 + fa / fb * gamma.sum(axis=0, keepdims=True).T * phi)
        alpha = fa / fb * inv_l * gamma.T.dot(rho)
        log_p = fa * (rho.dot(alpha.T) - 0.5 * (inv_l + alpha**2).dot(phi) + g)
        log_pi = np.log(pi + 1e-8)
        log_px = logsumexp(log_p + log_pi, axis=-1)
        total = np.sum(log_px, axis=0)
        gamma = np.exp(log_p + log_pi - log_px[:, None])
        pi = np.sum(gamma, axis=0)
        pi = pi / pi.sum()
        bound = total + fb * 0.5 * np.sum(np.log(inv_l) - inv_l - alpha**2 + 1)
        if i > 0 and bound - before < epsilon:
            break
        before = bound
    return gamma, pi


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, ord=2)[:, np.newaxis]


class Plda:
    """The transform of embeddings into the space VBx works in (pyannote.audio.core.plda)."""

    def __init__(self, transform: bytes, plda: bytes) -> None:
        from scipy.linalg import eigh

        x, p = np.load(io.BytesIO(transform)), np.load(io.BytesIO(plda))
        self._mean1, self._mean2, self._lda = x["mean1"], x["mean2"], x["lda"]
        self._mu, tr, psi = p["mu"], p["tr"], p["psi"]
        acvar, wccn = eigh(np.linalg.inv((tr.T / psi).dot(tr)), np.linalg.inv(tr.T.dot(tr)))
        self._tr, psi = wccn.T[::-1], acvar[::-1]
        self.phi = psi[:_LDA_DIM]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        lda = self._lda
        y = np.sqrt(lda.shape[1]) * _unit(lda.T.dot(np.sqrt(lda.shape[0]) * _unit(x - self._mean1).T).T - self._mean2)
        return (y - self._mu).dot(self._tr.T)[:, :_LDA_DIM]


def _assign(scores: np.ndarray) -> np.ndarray:
    """(chunks, speakers): each chunk's speakers on different clusters, the best together; -2 for one left without."""
    from scipy.optimize import linear_sum_assignment

    scores = np.nan_to_num(scores, nan=np.nanmin(scores))
    out = -2 * np.ones(scores.shape[:2], dtype=np.int8)
    for c, row in enumerate(scores):
        speakers, clusters = linear_sum_assignment(row, maximize=True)
        out[c, speakers] = clusters
    return out


def _more_by_split(train: np.ndarray, unit: np.ndarray, labels: np.ndarray, distance: float, fewest: int) -> int:
    """How many of VBx's clusters hold two voices: each cluster's training rows in two by k-means on their unit
    vectors; one that has at least `fewest` rows in each half and whose halves' mean embeddings are further apart
    (cosine distance) than `distance` counts once."""
    from scipy.spatial.distance import cosine
    from sklearn.cluster import KMeans

    more = 0
    for c in np.unique(labels):
        m = labels == c
        if m.sum() < 2 * fewest:
            continue
        by = KMeans(n_clusters=2, n_init=3, random_state=42).fit_predict(unit[m])
        if min(int(np.sum(by == 0)), int(np.sum(by == 1))) < fewest:
            continue
        rows = train[m]
        if cosine(rows[by == 0].mean(axis=0), rows[by == 1].mean(axis=0)) > distance:
            more += 1
    return more


def cluster(embeddings: np.ndarray, segmentations: np.ndarray, plda: Plda, num_clusters: int | None = None,
            min_clusters: int = 1, max_clusters: float = math.inf,
            split: tuple[float, int] | None = None) -> np.ndarray:
    """(chunks, speakers) clusters: pyannote.audio 4.0's VBxClustering.

    split: (distance, fewest rows a half), for short recordings (Pipeline.__call__, DiarizationConfig.short_split_*;
    not pyannote's): with no number of clusters given, each of VBx's clusters that _more_by_split finds two voices in
    counts as two, and the clusters are made again with that count (the k-means path a given count takes)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import cdist
    from scipy.special import softmax

    from audioanalizer.pipeline.stages.diarization import _linkage

    n_chunks, n_frames, n_local = segmentations.shape
    alone = np.sum(segmentations, axis=2, keepdims=True) == 1
    active = np.sum(segmentations * alone, axis=1) >= _MIN_ACTIVE * n_frames
    train = embeddings[np.where(active * ~np.any(np.isnan(embeddings), axis=2))]
    if len(train) < 2:
        return np.zeros((n_chunks, n_local), dtype=np.int8)
    unit = train / np.linalg.norm(train, axis=1, keepdims=True)
    first = fcluster(_linkage(linkage)(unit, method="centroid", metric="euclidean"), _THRESHOLD, criterion="distance") - 1
    _, first = np.unique(first, return_inverse=True)
    start = np.zeros((len(first), first.max() + 1))
    start[range(len(first)), first.astype(int)] = 1.0
    gamma, pi = vbx(plda(train), plda.phi, softmax(start * 7.0, axis=1), _FA, _FB)
    kept = gamma[:, pi > 1e-7]
    centroids = kept.T @ train / kept.sum(0, keepdims=True).T
    found = len(centroids)
    want = found + (_more_by_split(train, unit, kept.argmax(axis=1), *split) if split and not num_clusters else 0)
    if want < min_clusters:
        num_clusters = min_clusters
    elif want > max_clusters:
        num_clusters = int(max_clusters)
    elif want != found:
        num_clusters = want
    forced = bool(num_clusters) and num_clusters != found
    if forced:
        from sklearn.cluster import KMeans

        by = KMeans(n_clusters=num_clusters, n_init=3, random_state=42, copy_x=False).fit_predict(unit)
        centroids = np.vstack([np.mean(train[by == k], axis=0) for k in range(num_clusters)])
    far = cdist(embeddings.reshape(n_chunks * n_local, -1), centroids, metric="cosine")
    scores = 2 - far.reshape(n_chunks, n_local, -1)
    if forced:
        return np.argmax(scores, axis=2)
    scores[segmentations.sum(1) == 0] = scores.min() - 1.0
    return _assign(scores)


# ---------------------------------------------------------------------- turns


def _summed(values: np.ndarray, at: np.ndarray, total: int) -> np.ndarray:
    """(chunks, frames, n) added up over the recording's `total` frames, each chunk's from its frame `at`."""
    out = np.zeros((total, values.shape[2]), dtype=np.float32)
    for a, v in zip(at.tolist(), values, strict=True):
        out[a: a + len(v)] += v
    return out


def speaker_count(active: np.ndarray, at: np.ndarray, total: int) -> np.ndarray:
    """(total,): how many speak in each frame, the mean of the chunks that see it, rounded."""
    n = active.sum(axis=2, keepdims=True, dtype=np.float32)
    seen = np.zeros(total + 1, dtype=np.int64)
    np.add.at(seen, at, 1)
    np.add.at(seen, np.minimum(at + active.shape[1], total), -1)
    seen = np.cumsum(seen)[:total].astype(np.float32)
    return np.rint(_summed(n, at, total)[:, 0] / np.maximum(seen, 1e-12)).astype(np.uint8)


def turns(active: np.ndarray, clusters: np.ndarray, count: np.ndarray, at: np.ndarray,
          frames: Window) -> list[tuple[float, float, int]]:
    """(start, end, cluster) of every turn: per chunk and cluster the highest of its local speakers, summed over the
    chunks; per frame as many clusters as `count` says, the most active first; their runs of frames, from the middle of
    the first to the middle of the first one after it."""
    n_clusters, n_local, total = int(clusters.max()) + 1, active.shape[2], len(count)
    sums = np.zeros((total, max(n_clusters, int(count.max()))), dtype=np.float32)
    ones = active == 1
    for c, row in enumerate(clusters.tolist()):
        here = sums[at[c]: at[c] + ones.shape[1]]
        for k in set(row):
            if k != -2:
                local = [s for s in range(n_local) if row[s] == k]
                here[:, k] += ones[c, :, local[0]] if len(local) == 1 else ones[c][:, local].any(1)
    order = np.argsort(-sums, axis=-1)
    taken = np.arange(order.shape[1]) < count[:, None].astype(np.int64)
    on = np.zeros(sums.shape, dtype=bool)
    np.put_along_axis(on, order, taken, axis=-1)
    out = []
    middles = frames.middles(np.arange(total))
    for k in range(on.shape[1]):
        edges = np.flatnonzero(np.diff(np.concatenate([[False], on[:, k], [False]])))
        for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
            start, end = float(middles[a]), float(middles[min(b, total - 1)])
            if end - start > 1e-6:
                out.append((start, end, k))
    return out


class Turns:
    """The turns as pyannote's Annotation gives them: itertracks' order, speakers named in the order of the
    clusters' numbers as strings."""

    def __init__(self, found: list[tuple[float, float, int]]) -> None:
        names = {k: f"SPEAKER_{i:02d}" for i, k in enumerate(sorted({k for _, _, k in found}, key=str))}
        letters: list[str] = []
        for n in itertools.count(1):
            letters += ["".join(c) for c in itertools.product(string.ascii_uppercase, repeat=n)]
            if len(letters) > max((k for _, _, k in found), default=0):
                break
        self._rows = sorted((start, end, letters[k], names[k]) for start, end, k in found)

    def itertracks(self, yield_label: bool = False) -> Any:
        for start, end, track, name in self._rows:
            turn = SimpleNamespace(start=start, end=end)
            yield (turn, track, name) if yield_label else (turn, track)


# ---------------------------------------------------------------------- pipeline


class Pipeline:
    """What diarization._run_pyannote runs, in place of pyannote's SpeakerDiarization."""

    embedding_batch_size = 32
    segmentation_batch_size = 32

    def __init__(self, files: dict[str, bytes]) -> None:
        import torch

        nets = _networks()
        self._torch = torch
        built = []
        for net, name in ((nets.PyanNet, "segmentation"), (nets.Embedder, "embedding")):
            with torch.device("meta"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = net()
            m.load_state_dict(_state(torch, files[f"{name}/pytorch_model.bin"]), strict=True, assign=True)
            built.append(m.eval().requires_grad_(False))
        self.network = built[0]
        self._embedding = SimpleNamespace(model_=built[1], device=torch.device("cpu"), sample_rate=SAMPLE_RATE,
                                          min_num_samples=_MIN_SAMPLES)
        self._audio = Audio()
        self._plda = (files["plda/xvec_transform.npz"], files["plda/plda.npz"])
        self.device = torch.device("cpu")
        # what _run_pyannote sets per call (DiarizationConfig's embedding_fp16, embedding_shared, segmentation_fp16)
        self._aa_half_ok = self._aa_share_ok = True
        self._aa_half = self._aa_share = self._aa_seg_half = False
        self._aa_seg_batch = self.segmentation_batch_size
        # (longest recording in seconds, distance, fewest rows a half): cluster's split on short recordings, or None
        # (DiarizationConfig.short_split_*, set by _run_pyannote per call)
        self._aa_split: tuple[float, float, int] | None = None
        # scipy's parts, which the clustering needs after the networks' seconds: imported beside them
        self._ready = threading.Thread(target=self._prepare, name="community-imports", daemon=True)
        self._ready.start()

    def _prepare(self) -> None:
        import scipy.cluster.hierarchy
        import scipy.optimize
        import scipy.spatial.distance
        import scipy.special  # noqa: F401

        _ = self.plda

    @cached_property
    def plda(self) -> Plda:
        return Plda(*self._plda)

    def to(self, device: Any) -> Pipeline:
        self.network.to(device)
        self._embedding.model_.to(device)
        self.device = self._embedding.device = self._torch.device(device)
        return self

    def segmentations(self, waveform: Any) -> np.ndarray:
        """(chunks, frames, local speakers) zeros and ones: pyannote's Inference.slide, batch for batch (the chunks
        that are whole in batches, then the last with zeros after it)."""
        from audioanalizer.pipeline.stages.diarization import _half_lstm

        torch, device = self._torch, self.device
        size, step, size_at_once = round(DURATION * SAMPLE_RATE), round(STEP * SAMPLE_RATE), self.segmentation_batch_size
        n = waveform.shape[1]
        whole = 1 + (n - size) // step if n >= size else 0
        half = self._aa_seg_half and device.type == "cuda"
        net = self.network
        out = []

        def run(batch: Any) -> None:
            y = _half_lstm(net, batch) if half else net(batch)
            out.append(torch.argmax(y, dim=-1).to(torch.uint8))

        with torch.inference_mode():
            for c in range(0, whole, size_at_once):
                k = min(size_at_once, whole - c)
                piece = waveform[0, c * step: (c + k - 1) * step + size].to(device)
                run(piece.unfold(0, size, step).unsqueeze(1).contiguous())
            if n < size or (n - size) % step > 0:
                last = waveform[:, whole * step:]
                run(torch.nn.functional.pad(last, (0, size - last.shape[1]))[None].to(device))
            classes = torch.cat(out).cpu().numpy()
        members = np.zeros((len(powerset()), N_LOCAL), dtype=np.float32)
        for k, who in enumerate(powerset()):
            members[k, list(who)] = 1
        return members[classes]

    def __call__(self, file: dict, num_speakers: int | None = None, min_speakers: int | None = None,
                 max_speakers: int | None = None) -> Turns:
        from audioanalizer.pipeline.stages import diarization as D

        waveform, rate = file["waveform"], file["sample_rate"]
        if rate != SAMPLE_RATE or waveform.ndim != 2 or waveform.shape[0] != 1:
            raise ValueError(f"not one channel of {SAMPLE_RATE} Hz")
        low = num_speakers or min_speakers or 1
        high = num_speakers or max_speakers or math.inf
        if low > high:
            raise ValueError("min_speakers is larger than max_speakers")
        if low == high:
            num_speakers = int(low)
        if self.device.type == "cuda":
            D._set_tf32_off(self._torch)  # as pyannote's fix_reproducibility, at every call
        active = self.segmentations(waveform)
        frames = Window(0.0, FRAME / SAMPLE_RATE, FRAME_STEP / SAMPLE_RATE)
        chunks = Window(0.0, DURATION, STEP)
        n = len(active)
        at = frames.closest_frame(chunks.starts(n) + 0.5 * frames.duration)
        total = int(frames.closest_frame(np.float64(
            chunks.start + chunks.duration + (n - 1) * chunks.step + 0.5 * frames.duration))) + 1
        count = speaker_count(active, at, total)
        if not count.any():
            return Turns([])
        embeddings = D._embeddings_per_chunk(self, file, Chunks(active, chunks), exclude_overlap=True)
        self._ready.join()
        split = None
        if self._aa_split is not None and not num_speakers and waveform.shape[1] <= self._aa_split[0] * SAMPLE_RATE:
            split = (float(self._aa_split[1]), int(self._aa_split[2]))
        hard = cluster(embeddings, active, self.plda, num_speakers, int(low), high, split=split)
        count = np.minimum(count, high).astype(np.int8)
        hard[np.sum(active, axis=1) == 0] = -2
        return Turns(turns(active, hard, count, at, frames))


def expected(config: Any, cfg: Any) -> bool:
    """Whether ``load`` will try: cfg.model and the settings are those this was written for and the cache has a revision of
    it (whose files ``load`` then checks)."""
    return cfg.model == REPO and bool(cfg.embedding_per_chunk) and snapshot(Path(config.models_dir) / "hub") is not None


def load(config: Any, cfg: Any) -> Pipeline | None:
    """The pipeline (on the CPU) for cfg.model from the cache in config.models_dir/hub, or None where it is not the model,
    the revision or the settings this was written for."""
    if cfg.model != REPO or not cfg.embedding_per_chunk:
        return None
    path = snapshot(Path(config.models_dir) / "hub")
    files = _files(path) if path is not None else None
    if files is None:
        return None
    try:
        return Pipeline(files)
    except (RuntimeError, KeyError, TypeError, ValueError, pickle.UnpicklingError):
        return None  # another torch: pyannote's own
