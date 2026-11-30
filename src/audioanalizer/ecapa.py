# Portions of this file are ported from SpeechBrain v1.1.2
# (https://github.com/speechbrain/speechbrain/tree/v1.1.2), Copyright the SpeechBrain
# authors, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Ported from these files:
#   speechbrain/processing/features.py      STFT, spectral_magnitude, Filterbank,
#                                           InputNormalization, make_padding_mask
#   speechbrain/lobes/features.py           Fbank
#   speechbrain/nnet/CNN.py                 Conv1d ("same" reflect padding), get_padding_elem
#   speechbrain/nnet/normalization.py       BatchNorm1d
#   speechbrain/nnet/linear.py              Linear
#   speechbrain/nnet/activations.py         Softmax
#   speechbrain/nnet/containers.py          Sequential (forward only)
#   speechbrain/lobes/models/ECAPA_TDNN.py  TDNNBlock, Res2NetBlock, SEBlock,
#                                           AttentiveStatisticsPooling, SERes2NetBlock,
#                                           ECAPA_TDNN, Classifier
#   speechbrain/lobes/models/Xvector.py     Classifier
#   speechbrain/dataio/dataio.py            length_to_mask
#   speechbrain/dataio/encoder.py           CategoricalEncoder (label file format, decoding)
#   speechbrain/inference/classifiers.py    EncoderClassifier.encode_batch / classify_batch
# Authors named in those files: Mirco Ravanelli, Peter Plantinga, Rogier van Dalen,
# Sarthak Yadav, Sylvain de Langen, Jianyuan Zhong, Cem Subakan, Davide Borra, Andreas
# Nautsch, Guillermo Cámbara, Hwidong Na, Nauman Dawalatabad, Aku Rouhe, Ju-Chieh Chou,
# Samuele Cornell, Abdel Heba, Gaëlle Laperrière, Sahar Ghannay, Adel Moumen, Loren Lugosch,
# Titouan Parcollet, Pooneh Mousavi, Pradnya Kandarkar.
# Changes from the original: inference only (training-only paths such as running-statistics
# updates, learnable or randomised filterbanks, deltas / context windows, weight norm and
# multi-channel input are removed and rejected); no dependency on the speechbrain package;
# the hyperparams file is read as data, never executed; Filterbank precomputes its filter
# matrix once; Sequential shape inference is replaced by explicit sizes; checkpoints load
# with torch.load(weights_only=True) and load_state_dict(strict=True).
"""Inference-only ECAPA-TDNN classifiers (spoken language ID, accent ID) on torch alone.

SpeechBrain cannot be a dependency: speechbrain 1.1 imports soundfile on import, and the
soundfile wheels bundle libsndfile (LGPL-2.1). This module ports, for inference only, the
parts of SpeechBrain (Apache-2.0, see the header) that a pretrained ``EncoderClassifier``
repo such as ``speechbrain/lang-id-voxlingua107-ecapa`` or
``Jzuluaga/accent-id-commonaccent_ecapa`` runs: Fbank features, sentence mean
normalisation, the ECAPA-TDNN embedding model, the classifier head (cosine similarity, or an
x-vector MLP with log-softmax) and the label file.

``load_classifier(repo_id, models_dir, device, offline)`` finds the repo's snapshot in the
HF cache ``models_dir/hub`` (read in place: nothing is copied or symlinked), parses its
``hyperparams.yaml`` (SpeechBrain's ``!new:`` / ``!name:`` / ``!ref`` tags are read as data
by a PyYAML safe loader), builds the ported modules and loads the checkpoints with
``strict=True``. The returned ``EcapaClassifier`` mirrors SpeechBrain's EncoderClassifier:
``classify_batch(wavs, wav_lens)`` -> ``(out_prob, score, index, text_lab)``,
``encode_batch``, ``mods``, and ``hparams.label_encoder.ind2lab``. ``out_prob`` holds
log-posteriors for an x-vector head (VoxLingua107) and cosine similarities for the cosine
head (CommonAccent), exactly as SpeechBrain returns them; ``output_kind`` says which.

torch is needed only to build and run the model. The hparams parser, the label file reader
and the cache lookup are pure Python (numpy is not needed either).
"""

from __future__ import annotations

import ast
import functools
import json
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import yaml

try:  # the pure-Python parts below work without torch
    import torch
    import torch.nn.functional as F
    from torch import nn
except (ImportError, OSError) as _exc:  # OSError: a broken install (missing DLL)
    torch = F = None  # type: ignore[assignment]
    nn = SimpleNamespace(Module=object, ModuleDict=dict)  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR: BaseException | None = _exc
else:
    _TORCH_IMPORT_ERROR = None

__all__ = [
    "CALIBRATION_FILE",
    "HPARAMS_FILE",
    "MODULES_NEEDED",
    "EcapaClassifier",
    "EcapaLoadError",
    "LabelEncoder",
    "Ref",
    "Tagged",
    "build_modules",
    "checkpoint_files",
    "load_classifier",
    "load_from_snapshot",
    "load_hparams",
    "module_entries",
    "parse_hparams",
    "read_calibration",
    "resolve_snapshot",
]

HPARAMS_FILE = "hyperparams.yaml"
# Optional, written by scripts/finetune/accent_calibrate.py: {"temperature": T, "abstain_below": p}
CALIBRATION_FILE = "calibration.json"
# The modules EncoderClassifier runs, in order (SpeechBrain's MODULES_NEEDED).
MODULES_NEEDED = ("compute_features", "mean_var_norm", "embedding_model", "classifier")
# What an online snapshot_download fetches (not the sample audio or the README).
_SNAPSHOT_PATTERNS = ["*.yaml", "*.ckpt", "*.txt", "*.json"]

# hparams target -> the ported class (by name: the classes need torch, this table does not).
_PORTED = {
    "speechbrain.lobes.features.Fbank": "Fbank",
    "speechbrain.processing.features.InputNormalization": "InputNormalization",
    "speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN": "ECAPA_TDNN",
    "speechbrain.lobes.models.ECAPA_TDNN.Classifier": "CosineClassifier",
    "speechbrain.lobes.models.Xvector.Classifier": "XvectorClassifier",
}
_LABEL_ENCODER_TARGETS = frozenset({"speechbrain.dataio.encoder.CategoricalEncoder"})


class EcapaLoadError(RuntimeError):
    """The snapshot's hyperparams, labels or checkpoints cannot be read, or describe a model
    this port does not support. A RuntimeError, like a corrupt checkpoint."""


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            f"audioanalizer.ecapa needs torch to run a model: {_TORCH_IMPORT_ERROR}"
        ) from _TORCH_IMPORT_ERROR


# ===================================================================== hyperparams (YAML)


@dataclass(eq=False)
class Tagged:
    """A tagged hyperparams entry, kept as data: ``!new:<target>`` (an instance),
    ``!name:<target>`` (a callable), and any other ``!<kind>[:<target>]`` tag. A mapping
    value becomes ``kwargs``, a sequence ``args``, a non-empty scalar one ``arg``."""

    kind: str
    target: str
    args: list[Any] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Ref:
    """``!ref <key>`` (or ``!copy``) before parse_hparams resolves it."""

    expr: str


class _HparamsLoader(yaml.SafeLoader):
    """PyYAML's SafeLoader plus SpeechBrain's hyperpyyaml tags, read as Tagged / Ref data.
    Nothing is imported or called; Python tags (``!!python/...``) stay refused."""


def _construct_ref(loader: _HparamsLoader, node: yaml.Node) -> Ref:
    return Ref(str(loader.construct_scalar(node)))  # type: ignore[arg-type]


def _construct_tagged(loader: _HparamsLoader, suffix: str, node: yaml.Node) -> Tagged:
    kind, _, target = suffix.partition(":")
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    if isinstance(node, yaml.MappingNode):
        kwargs = dict(loader.construct_mapping(node, deep=True))
    elif isinstance(node, yaml.SequenceNode):
        args = list(loader.construct_sequence(node, deep=True))
    else:
        value = loader.construct_scalar(node)  # type: ignore[arg-type]
        if value != "":
            args = [value]
    return Tagged(kind, target, args, kwargs)


_HparamsLoader.add_constructor("!ref", _construct_ref)
_HparamsLoader.add_constructor("!copy", _construct_ref)
_HparamsLoader.add_multi_constructor("!", _construct_tagged)

_REF_RE = re.compile(r"<([^<>]+)>")
_ARITH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def parse_hparams(text: str) -> dict[str, Any]:
    """The hyperparams document with every ``!ref`` resolved.

    ``!ref <key>`` alone is the referenced entry itself (the same object, so
    ``modules.embedding_model`` *is* the top-level ``embedding_model`` entry);
    ``<key[sub]>`` indexes into it. A ``!ref`` with other text is the text with each
    reference substituted, evaluated when it is plain arithmetic (``<a> // 2``).
    Raises EcapaLoadError for invalid YAML, a missing or circular reference.
    """
    try:
        raw = yaml.load(text, Loader=_HparamsLoader)
    except yaml.YAMLError as e:
        raise EcapaLoadError(f"unreadable {HPARAMS_FILE}: {e}") from e
    if not isinstance(raw, dict):
        raise EcapaLoadError(f"{HPARAMS_FILE} is not a mapping")
    return _resolve_refs(raw)


def load_hparams(path: str | Path) -> dict[str, Any]:
    """parse_hparams of a file (OSError when it cannot be read)."""
    return parse_hparams(_read_text(Path(path)))


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:  # a ValueError: the stages catch RuntimeErrors
        raise EcapaLoadError(f"{path.name} is not UTF-8 text: {e}") from e


def _resolve_refs(root: dict[str, Any]) -> dict[str, Any]:
    done: dict[str, Any] = {}
    active: set[str] = set()

    def lookup(expr: str) -> Any:
        parts = re.findall(r"[^\[\]]+", expr.strip())
        if not parts or parts[0] not in root:
            raise EcapaLoadError(f"!ref <{expr}>: no such entry")
        key = parts[0]
        if key not in done:
            if key in active:
                raise EcapaLoadError(f"!ref <{expr}>: circular reference")
            active.add(key)
            done[key] = walk(root[key])
            active.discard(key)
        value = done[key]
        for sub in parts[1:]:
            container = value.kwargs if isinstance(value, Tagged) else value
            try:
                value = container[int(sub)] if isinstance(container, list) else container[sub]
            except (KeyError, IndexError, TypeError, ValueError) as e:
                raise EcapaLoadError(f"!ref <{expr}>: no {sub!r}") from e
        return value

    def expand(ref: Ref) -> Any:
        text = ref.expr.strip()
        whole = _REF_RE.fullmatch(text)
        if whole:
            return lookup(whole.group(1))
        out = _REF_RE.sub(lambda m: str(lookup(m.group(1))), text)
        number = _arith(out)
        return out if number is None else number

    def walk(value: Any) -> Any:
        if isinstance(value, Ref):
            return expand(value)
        if isinstance(value, Tagged):
            value.args = [walk(a) for a in value.args]
            value.kwargs = {k: walk(v) for k, v in value.kwargs.items()}
            return value
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    return {key: lookup(key) for key in root}


def _arith(text: str) -> int | float | None:
    """The value of plain number arithmetic (+ - * / // % and unary minus), else None."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return None

    def ev(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_OPS:
            return _ARITH_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        raise ValueError("not arithmetic")

    try:
        return ev(tree.body)
    except (ValueError, ArithmeticError):
        return None


def module_entries(hparams: dict[str, Any]) -> dict[str, Tagged]:
    """``modules`` entry of each MODULES_NEEDED name, checked against the ported classes."""
    mods = hparams.get("modules")
    if not isinstance(mods, dict):
        raise EcapaLoadError(f"{HPARAMS_FILE} has no 'modules' mapping")
    out: dict[str, Tagged] = {}
    for name in MODULES_NEEDED:
        entry = mods.get(name)
        if not (isinstance(entry, Tagged) and entry.kind == "new"):
            raise EcapaLoadError(f"modules.{name} is not a !new: entry")
        if entry.target not in _PORTED:
            raise EcapaLoadError(f"modules.{name}: {entry.target} is not ported")
        out[name] = entry
    return out


def _loadables(hparams: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """(name, entry, file name in the snapshot) of every Pretrainer loadable; without a
    Pretrainer, the embedding model, the classifier and the label encoder."""
    pre = hparams.get("pretrainer")
    if isinstance(pre, Tagged) and isinstance(pre.kwargs.get("loadables"), dict):
        loadables: dict[str, Any] = pre.kwargs["loadables"]
        paths = pre.kwargs.get("paths") or {}
    else:
        mods = hparams.get("modules") or {}
        loadables = {
            "embedding_model": mods.get("embedding_model"),
            "classifier": mods.get("classifier"),
            "label_encoder": hparams.get("label_encoder"),
        }
        loadables = {k: v for k, v in loadables.items() if v is not None}
        paths = {}
    out = []
    for name, entry in loadables.items():
        filename = PurePosixPath(str(paths.get(name) or "").replace("\\", "/")).name
        if not filename:
            filename = f"{name}.txt" if _is_label_encoder(entry) else f"{name}.ckpt"
        out.append((name, entry, filename))
    return out


def checkpoint_files(hparams: dict[str, Any]) -> dict[str, str]:
    """Loadable name -> the file it loads from, inside the snapshot (the Pretrainer's
    ``paths`` point into the HF repo: only the file name counts)."""
    return {name: filename for name, _entry, filename in _loadables(hparams)}


def _is_label_encoder(entry: Any) -> bool:
    return isinstance(entry, Tagged) and entry.target in _LABEL_ENCODER_TARGETS


# ======================================================================== label encoder


class LabelEncoder:
    """A SpeechBrain CategoricalEncoder's label file read without SpeechBrain.

    The file holds ``'label' => index`` lines (labels are Python literals), a
    ``================`` line, then extras such as ``'starting_index' => 0``. ``ind2lab``
    (index -> label), ``lab2ind``, ``decode_torch`` and ``decode_ndim`` behave as there.
    """

    VALUE_SEPARATOR = " => "
    EXTRAS_SEPARATOR = "================"

    def __init__(self, ind2lab: dict[int, Any] | None = None, extras: dict | None = None):
        self.ind2lab: dict[int, Any] = dict(ind2lab or {})
        self.lab2ind: dict[Any, int] = {lab: i for i, lab in self.ind2lab.items()}
        self.extras: dict[Any, Any] = dict(extras or {})

    @classmethod
    def parse(cls, text: str, source: str = "label file") -> LabelEncoder:
        ind2lab: dict[int, Any] = {}
        extras: dict[Any, Any] = {}
        in_extras = False
        for n, line in enumerate(text.splitlines(), 1):
            if line.rstrip("\r\n") == cls.EXTRAS_SEPARATOR:
                in_extras = True
                continue
            if not line.strip():
                continue
            left, sep, right = line.strip().partition(cls.VALUE_SEPARATOR)
            try:
                if not sep:
                    raise ValueError(f"no {cls.VALUE_SEPARATOR.strip()!r}")
                if in_extras:
                    extras[ast.literal_eval(left)] = ast.literal_eval(right)
                else:
                    ind2lab[int(right)] = ast.literal_eval(left)
            except (ValueError, SyntaxError, TypeError) as e:
                raise EcapaLoadError(f"{source} line {n}: {line.strip()!r} ({e})") from e
        return cls(ind2lab, extras)

    @classmethod
    def from_file(cls, path: str | Path) -> LabelEncoder:
        path = Path(path)
        return cls.parse(_read_text(path), source=path.name)

    @property
    def labels(self) -> list[Any]:
        """The labels in index order."""
        return [self.ind2lab[i] for i in sorted(self.ind2lab)]

    def __len__(self) -> int:
        return len(self.ind2lab)

    def decode_torch(self, x: Any) -> list:
        """Labels of an integer tensor of any shape, as nested lists (SpeechBrain's)."""
        if x.ndim == 1:
            return [self.ind2lab[int(element)] for element in x]
        return [self.decode_torch(sub) for sub in x]

    def decode_ndim(self, x: Any) -> Any:
        """Labels of any nested iterable of indices, or of one index (SpeechBrain's)."""
        try:
            return [self.decode_ndim(sub) for sub in x]
        except TypeError:  # not iterable: one index
            return self.ind2lab[int(x)]


# ======================================================================== snapshot lookup


def resolve_snapshot(repo_id: str, models_dir: str | Path, offline: bool = True) -> Path:
    """The folder holding ``repo_id``'s files: a local folder with a hyperparams.yaml, else
    its snapshot in the HF cache ``models_dir/hub`` (huggingface_hub's snapshot_download,
    ``local_files_only=offline``; without huggingface_hub, or when it fails, the cache
    folder is scanned: refs/main first, then the newest snapshot). FileNotFoundError when
    there is none."""
    local = Path(repo_id)
    if local.is_dir() and (local / HPARAMS_FILE).is_file():
        return local
    cache_dir = Path(models_dir) / "hub"
    error: BaseException | None = None
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        error = e
    else:
        try:
            path = Path(
                snapshot_download(
                    repo_id,
                    cache_dir=str(cache_dir),
                    local_files_only=offline,
                    allow_patterns=_SNAPSHOT_PATTERNS,
                )
            )
        except (OSError, ValueError) as e:  # not cached / offline / invalid repo id
            error = e
        else:
            if (path / HPARAMS_FILE).is_file():
                return path
            error = FileNotFoundError(f"no {HPARAMS_FILE} in {path}")
    found = _scan_cache(repo_id, cache_dir)
    if found is not None:
        return found
    detail = f" ({type(error).__name__}: {error})" if error is not None else ""
    raise FileNotFoundError(
        f"{repo_id!r} is not in the model cache {cache_dir}{detail}"
    ) from error


def _scan_cache(repo_id: str, cache_dir: Path) -> Path | None:
    repo_dir = cache_dir / ("models--" + repo_id.strip("/").replace("/", "--"))
    snapshots = repo_dir / "snapshots"
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        commit = ref.read_text(encoding="utf-8").strip()
        if commit and (snapshots / commit / HPARAMS_FILE).is_file():
            return snapshots / commit
    if snapshots.is_dir():
        found = [p for p in snapshots.iterdir() if (p / HPARAMS_FILE).is_file()]
        if found:
            return max(found, key=lambda p: (p / HPARAMS_FILE).stat().st_mtime)
    return None


# ================================================================== features (torch)


class STFT(nn.Module):
    """SpeechBrain's STFT for [batch, time] input: [batch, frames, bins, 2] out."""

    def __init__(
        self,
        sample_rate,
        win_length=25,
        hop_length=10,
        n_fft=400,
        normalized_stft=False,
        center=True,
        pad_mode="constant",
        onesided=True,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.normalized_stft = normalized_stft
        self.center = center
        self.pad_mode = pad_mode
        self.onesided = onesided
        # win_length and hop_length from ms to samples
        self.win_length = round((sample_rate / 1000.0) * win_length)
        self.hop_length = round((sample_rate / 1000.0) * hop_length)
        self.register_buffer("window", torch.hamming_window(self.win_length), persistent=False)

    def forward(self, x):
        stft = torch.stft(
            x,
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=self.normalized_stft,
            onesided=self.onesided,
            return_complex=True,
        )
        return torch.view_as_real(stft).transpose(2, 1)  # (batch, time, bins, 2)


def spectral_magnitude(stft, power: float = 1, log: bool = False, eps: float = 1e-14):
    """SpeechBrain's spectral_magnitude: power=1 is the power spectrogram."""
    spectr = stft.pow(2).sum(-1)
    if power < 1:  # eps avoids NaN when spectr is zero
        spectr = spectr + eps
    spectr = spectr.pow(power)
    if log:
        return torch.log(spectr + eps)
    return spectr


def _to_mel(hz):
    return 2595 * math.log10(1 + hz / 700)


def _to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


class Filterbank(nn.Module):
    """SpeechBrain's Filterbank, frozen triangular filters (the matrix is computed once, on
    the CPU in float32 as SpeechBrain does on every call), then the log-mel in dB clipped
    to top_db below each sequence's maximum."""

    def __init__(
        self,
        n_mels=40,
        log_mel=True,
        f_min=0,
        f_max=8000,
        n_fft=400,
        sample_rate=16000,
        power_spectrogram=2,
        amin=1e-10,
        ref_value=1.0,
        top_db=80.0,
    ):
        super().__init__()
        self.log_mel = log_mel
        self.amin = amin
        self.top_db = top_db
        self.db_multiplier = math.log10(max(amin, ref_value))
        self.multiplier = 10 if power_spectrogram == 2 else 20
        if f_min >= f_max:
            raise ValueError(f"Filterbank needs f_min < f_max, got {f_min} >= {f_max}")
        n_stft = n_fft // 2 + 1

        mel = torch.linspace(_to_mel(f_min), _to_mel(f_max), n_mels + 2)
        hz = _to_hz(mel)
        band = hz[1:] - hz[:-1]
        band = band[:-1]
        f_central = hz[1:-1]
        all_freqs = torch.linspace(0, sample_rate // 2, n_stft)
        all_freqs_mat = all_freqs.repeat(f_central.shape[0], 1)
        f_central_mat = f_central.repeat(n_stft, 1).transpose(0, 1)
        band_mat = band.repeat(n_stft, 1).transpose(0, 1)
        # triangular filters
        slope = (all_freqs_mat - f_central_mat) / band_mat
        left_side = slope + 1.0
        right_side = -slope + 1.0
        zero = torch.zeros(1)
        fbank_matrix = torch.max(zero, torch.min(left_side, right_side)).transpose(0, 1)
        self.register_buffer("fbank_matrix", fbank_matrix, persistent=False)

    def forward(self, spectrogram):
        fbanks = torch.matmul(spectrogram, self.fbank_matrix)
        if self.log_mel:
            fbanks = self._amplitude_to_DB(fbanks)
        return fbanks

    def _amplitude_to_DB(self, x):
        x_db = self.multiplier * torch.log10(torch.clamp(x, min=self.amin))
        x_db -= self.multiplier * self.db_multiplier
        # dB max over time and frequency, i.e. of the whole sequence
        new_x_db_max = x_db.amax(dim=(-2, -1)) - self.top_db
        return torch.max(x_db, new_x_db_max.view(x_db.shape[0], 1, 1))


class Fbank(nn.Module):
    """SpeechBrain's Fbank (lobes/features.py): STFT -> power spectrum -> log-mel. Inference
    only: deltas, context windows and learnable filters are not ported."""

    def __init__(
        self,
        deltas=False,
        context=False,
        requires_grad=False,
        sample_rate=16000,
        f_min=0,
        f_max=None,
        n_fft=400,
        n_mels=40,
        filter_shape="triangular",
        param_change_factor=1.0,  # only used by learnable filters
        param_rand_factor=0.0,  # only used in training
        left_frames=5,  # only used with context=True
        right_frames=5,
        win_length=25,
        hop_length=10,
    ):
        super().__init__()
        if deltas or context:
            raise ValueError("Fbank deltas / context windows are not ported")
        if requires_grad:
            raise ValueError("learnable Fbank filters are not ported")
        if filter_shape != "triangular":
            raise ValueError(f"Fbank filter_shape {filter_shape!r} is not ported")
        if f_max is None:
            f_max = sample_rate // 2
        self.sample_rate = sample_rate
        self.compute_STFT = STFT(
            sample_rate=sample_rate, n_fft=n_fft, win_length=win_length, hop_length=hop_length
        )
        self.compute_fbanks = Filterbank(
            sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, f_min=f_min, f_max=f_max
        )

    def forward(self, wav):
        stft = self.compute_STFT(wav)
        mag = spectral_magnitude(stft)
        return self.compute_fbanks(mag)


def make_padding_mask(x, lengths=None, length_dim=1, eps=1e-6):
    """SpeechBrain's make_padding_mask: True at the valid positions of each sequence."""
    if lengths is None:
        lengths = torch.ones(x.size(0), device=x.device)
    max_len = x.size(length_dim)
    abs_lengths = (lengths * max_len - eps).unsqueeze(1)
    mask = torch.arange(max_len, device=x.device).unsqueeze(0) < abs_lengths
    for dim in range(1, x.ndim):
        if dim != length_dim:
            mask = mask.unsqueeze(dim)
    return mask


class InputNormalization(nn.Module):
    """SpeechBrain 1.1's InputNormalization with norm_type 'sentence': each sequence minus
    its mean over its valid frames (and divided by its std when std_norm). The 'global'
    and 'batch' types (running statistics) are not ported."""

    def __init__(
        self,
        mean_norm=True,
        std_norm=True,
        norm_type="global",
        avg_factor=None,
        length_dim=1,
        update_until_epoch=2,  # only used in training
        avoid_padding_norm=False,
        epsilon=1e-10,
        device="cpu",
    ):
        super().__init__()
        if not mean_norm:
            raise ValueError("InputNormalization mean_norm=False is not supported")
        if avg_factor is not None:
            raise ValueError("InputNormalization avg_factor is not supported")
        if norm_type != "sentence":
            raise ValueError(f"InputNormalization norm_type {norm_type!r} is not ported")
        self.std_norm = std_norm
        self.norm_type = norm_type
        self.length_dim = length_dim
        self.avoid_padding_norm = avoid_padding_norm
        self.epsilon = epsilon

    def forward(self, x, lengths=None):
        mask = make_padding_mask(x, lengths, length_dim=1)
        mean, std = self._compute_current_stats(x, mask, self.length_dim)
        if self.std_norm is False:
            std = torch.ones_like(mean)
        mean = mean.unsqueeze(self.length_dim)
        std = std.unsqueeze(self.length_dim)
        if self.avoid_padding_norm:
            mean = mean.masked_fill(~mask, 0.0)
            std = std.masked_fill(~mask, 1.0)
        return (x - mean) / std.clamp(min=self.epsilon)

    def _compute_current_stats(self, x, mask, dim):
        n = mask.sum(dim, keepdim=True)
        mean = (x * mask).sum(dim, keepdim=True) / n
        if self.std_norm:
            var = ((x - mean) * mask).square().sum(dim, keepdim=True) / n
        else:
            var = torch.ones_like(mean)
        return mean.squeeze(dim), var.squeeze(dim).sqrt()


# =================================================================== layers (torch)


def length_to_mask(length, max_len=None, dtype=None, device=None):
    """SpeechBrain's length_to_mask: [batch, max_len], 1 where position < length."""
    assert len(length.shape) == 1
    if max_len is None:
        max_len = length.max().long().item()
    mask = torch.arange(max_len, device=length.device, dtype=length.dtype).expand(
        len(length), max_len
    ) < length.unsqueeze(1)
    if dtype is None:
        dtype = length.dtype
    if device is None:
        device = length.device
    return torch.as_tensor(mask, dtype=dtype, device=device)


def get_padding_elem(L_in: int, stride: int, kernel_size: int, dilation: int):
    """SpeechBrain's get_padding_elem: [left, right] padding that keeps the length."""
    if stride > 1:
        return [math.floor(kernel_size / 2), math.floor(kernel_size / 2)]
    L_out = math.floor((L_in - dilation * (kernel_size - 1) - 1) / stride) + 1
    return [math.floor((L_in - L_out) / 2), math.floor((L_in - L_out) / 2)]


class Conv1d(nn.Module):
    """SpeechBrain's Conv1d as ECAPA_TDNN builds it (skip_transpose=True): [batch, channels,
    time] in and out, "same" padding by reflection (or "valid")."""

    def __init__(
        self,
        out_channels,
        kernel_size,
        in_channels,
        stride=1,
        dilation=1,
        padding="same",
        groups=1,
        bias=True,
        padding_mode="reflect",
    ):
        super().__init__()
        if padding not in ("same", "valid"):
            raise ValueError(f"Conv1d padding {padding!r} is not ported")
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.padding = padding
        self.padding_mode = padding_mode
        self.in_channels = in_channels
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            padding=0,
            groups=groups,
            bias=bias,
        )

    def forward(self, x):
        if self.padding == "same":
            # SpeechBrain passes in_channels as L_in; with stride 1 it cancels out
            padding = get_padding_elem(self.in_channels, self.stride, self.kernel_size,
                                       self.dilation)
            x = F.pad(x, padding, mode=self.padding_mode)
        return self.conv(x)


class BatchNorm1d(nn.Module):
    """SpeechBrain's BatchNorm1d: [batch, time, channels] in and out, or [batch, channels,
    time] with skip_transpose=True (ECAPA_TDNN)."""

    def __init__(
        self,
        input_size,
        eps=1e-05,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
        skip_transpose=False,
    ):
        super().__init__()
        self.skip_transpose = skip_transpose
        self.norm = nn.BatchNorm1d(
            input_size,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
        )

    def forward(self, x):
        if not self.skip_transpose:
            x = x.transpose(-1, 1)
        x_n = self.norm(x)
        if not self.skip_transpose:
            x_n = x_n.transpose(1, -1)
        return x_n


class Linear(nn.Module):
    """SpeechBrain's Linear (the torch layer is ``w``)."""

    def __init__(self, n_neurons, input_size, bias=True):
        super().__init__()
        self.w = nn.Linear(input_size, n_neurons, bias=bias)

    def forward(self, x):
        return self.w(x)


class Softmax(nn.Module):
    """SpeechBrain's Softmax (log-softmax with apply_log) over the last dimension."""

    def __init__(self, apply_log=False, dim=-1, reshape=True, dtype=None):
        super().__init__()
        self.act = F.log_softmax if apply_log else F.softmax
        self.dim = dim
        self.reshape = reshape
        self.dtype = torch.float32 if dtype is None else dtype

    def forward(self, x):
        dims = x.shape
        if self.reshape:
            if len(dims) == 3:
                x = x.reshape(dims[0] * dims[1], dims[2])
            if len(dims) == 4:
                x = x.reshape(dims[0] * dims[1], dims[2], dims[3])
        x_act = self.act(x, dim=self.dim, dtype=self.dtype)
        if self.reshape:
            if len(dims) == 3:
                x_act = x_act.reshape(dims[0], dims[1], dims[2])
            if len(dims) == 4:
                x_act = x_act.reshape(dims[0], dims[1], dims[2], dims[3])
        return x_act


class _Sequential(nn.ModuleDict):
    """SpeechBrain's Sequential at inference: named layers applied in order (the first
    element of a tuple output is passed on)."""

    def forward(self, x):
        for layer in self.values():
            x = layer(x)
            if isinstance(x, tuple):
                x = x[0]
        return x


# ================================================================ ECAPA-TDNN (torch)


class TDNNBlock(nn.Module):
    """Conv1d -> activation -> BatchNorm1d -> Dropout1d, [batch, channels, time]."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        activation=None,
        groups=1,
        dropout=0.0,
    ):
        super().__init__()
        self.conv = Conv1d(
            out_channels,
            kernel_size,
            in_channels=in_channels,
            dilation=dilation,
            groups=groups,
        )
        self.activation = (activation or nn.ReLU)()
        self.norm = BatchNorm1d(out_channels, skip_transpose=True)
        self.dropout = nn.Dropout1d(p=dropout)

    def forward(self, x):
        return self.dropout(self.norm(self.activation(self.conv(x))))


class Res2NetBlock(nn.Module):
    """Res2Net with dilation. Its TDNN blocks always use ReLU (as in SpeechBrain)."""

    def __init__(self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1,
                 dropout=0.0):
        super().__init__()
        assert in_channels % scale == 0
        assert out_channels % scale == 0
        in_channel = in_channels // scale
        hidden_channel = out_channels // scale
        self.blocks = nn.ModuleList(
            [
                TDNNBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for _ in range(scale - 1)
            ]
        )
        self.scale = scale

    def forward(self, x):
        y = []
        for i, x_i in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                y_i = x_i
            elif i == 1:
                y_i = self.blocks[i - 1](x_i)
            else:
                y_i = self.blocks[i - 1](x_i + y_i)
            y.append(y_i)
        return torch.cat(y, dim=1)


class SEBlock(nn.Module):
    """Squeeze-and-excitation over the valid frames."""

    def __init__(self, in_channels, se_channels, out_channels):
        super().__init__()
        self.conv1 = Conv1d(se_channels, 1, in_channels=in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv1d(out_channels, 1, in_channels=se_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, lengths=None):
        L = x.shape[-1]
        if lengths is not None:
            mask = length_to_mask(lengths * L, max_len=L, device=x.device)
            mask = mask.unsqueeze(1)
            total = mask.sum(dim=2, keepdim=True)
            s = (x * mask).sum(dim=2, keepdim=True) / total
        else:
            s = x.mean(dim=2, keepdim=True)
        s = self.relu(self.conv1(s))
        s = self.sigmoid(self.conv2(s))
        return s * x


class AttentiveStatisticsPooling(nn.Module):
    """Attentive mean and std per channel: [batch, 2 * channels, 1]."""

    def __init__(self, channels, attention_channels=128, global_context=True):
        super().__init__()
        self.eps = 1e-12
        self.global_context = global_context
        if global_context:
            self.tdnn = TDNNBlock(channels * 3, attention_channels, 1, 1)
        else:
            self.tdnn = TDNNBlock(channels, attention_channels, 1, 1)
        self.tanh = nn.Tanh()
        self.conv = Conv1d(channels, 1, in_channels=attention_channels)

    def forward(self, x, lengths=None):
        L = x.shape[-1]

        def _compute_statistics(x, m, dim=2, eps=self.eps):
            mean = (m * x).sum(dim)
            std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(eps))
            return mean, std

        if lengths is None:
            lengths = torch.ones(x.shape[0], device=x.device)

        # binary mask of shape [N, 1, L]
        mask = length_to_mask(lengths * L, max_len=L, device=x.device)
        mask = mask.unsqueeze(1)

        # the attention also looks at the utterance's global mean and std
        if self.global_context:
            total = mask.sum(dim=2, keepdim=True).float()
            mean, std = _compute_statistics(x, mask / total)
            mean = mean.unsqueeze(2).repeat(1, 1, L)
            std = std.unsqueeze(2).repeat(1, 1, L)
            attn = torch.cat([x, mean, std], dim=1)
        else:
            attn = x

        attn = self.conv(self.tanh(self.tdnn(attn)))
        attn = attn.masked_fill(mask == 0, float("-inf"))  # padding gets no weight
        attn = F.softmax(attn, dim=2)
        mean, std = _compute_statistics(x, attn)
        pooled_stats = torch.cat((mean, std), dim=1)
        return pooled_stats.unsqueeze(2)


class SERes2NetBlock(nn.Module):
    """TDNN -> Res2Net -> TDNN -> SE, plus the (projected) input."""

    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
        activation=None,
        groups=1,
        dropout=0.0,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.tdnn1 = TDNNBlock(
            in_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=groups,
            dropout=dropout,
        )
        self.res2net_block = Res2NetBlock(
            out_channels, out_channels, res2net_scale, kernel_size, dilation
        )
        self.tdnn2 = TDNNBlock(
            out_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
            activation=activation,
            groups=groups,
            dropout=dropout,
        )
        self.se_block = SEBlock(out_channels, se_channels, out_channels)
        self.shortcut = None
        if in_channels != out_channels:
            self.shortcut = Conv1d(out_channels, 1, in_channels=in_channels)

    def forward(self, x, lengths=None):
        residual = x
        if self.shortcut:
            residual = self.shortcut(x)
        x = self.tdnn1(x)
        x = self.res2net_block(x)
        x = self.tdnn2(x)
        x = self.se_block(x, lengths)
        return x + residual


class ECAPA_TDNN(nn.Module):
    """ECAPA-TDNN embedding model: [batch, time, features] -> [batch, 1, lin_neurons]."""

    def __init__(
        self,
        input_size,
        device="cpu",
        lin_neurons=192,
        activation=None,
        channels=(512, 512, 512, 512, 1536),
        kernel_sizes=(5, 3, 3, 3, 1),
        dilations=(1, 2, 3, 4, 1),
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=(1, 1, 1, 1, 1),
        dropout=0.0,
    ):
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        assert len(channels) == len(dilations)
        activation = activation or nn.ReLU
        self.channels = list(channels)
        self.blocks = nn.ModuleList()

        # the initial TDNN layer
        self.blocks.append(
            TDNNBlock(
                input_size,
                channels[0],
                kernel_sizes[0],
                dilations[0],
                activation,
                groups[0],
                dropout,
            )
        )
        # SE-Res2Net layers
        for i in range(1, len(channels) - 1):
            self.blocks.append(
                SERes2NetBlock(
                    channels[i - 1],
                    channels[i],
                    res2net_scale=res2net_scale,
                    se_channels=se_channels,
                    kernel_size=kernel_sizes[i],
                    dilation=dilations[i],
                    activation=activation,
                    groups=groups[i],
                    dropout=dropout,
                )
            )
        # multi-layer feature aggregation
        self.mfa = TDNNBlock(
            channels[-2] * (len(channels) - 2),
            channels[-1],
            kernel_sizes[-1],
            dilations[-1],
            activation,
            groups=groups[-1],
            dropout=dropout,
        )
        # attentive statistical pooling
        self.asp = AttentiveStatisticsPooling(
            channels[-1],
            attention_channels=attention_channels,
            global_context=global_context,
        )
        self.asp_bn = BatchNorm1d(channels[-1] * 2, skip_transpose=True)
        # final linear transformation
        self.fc = Conv1d(lin_neurons, 1, in_channels=channels[-1] * 2)

    def forward(self, x, lengths=None):
        x = x.transpose(1, 2)
        xl = []
        for layer in self.blocks:
            if isinstance(layer, TDNNBlock):
                x = layer(x)
            else:
                x = layer(x, lengths=lengths)
            xl.append(x)
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x)
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)
        x = self.fc(x)
        return x.transpose(1, 2)


class CosineClassifier(nn.Module):
    """SpeechBrain's ECAPA_TDNN.Classifier: cosine similarity of the embedding with each
    class weight vector, [batch, 1, out_neurons] in [-1, 1] (not probabilities)."""

    def __init__(self, input_size, device="cpu", lin_blocks=0, lin_neurons=192,
                 out_neurons=1211):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(lin_blocks):
            self.blocks.extend(
                [BatchNorm1d(input_size), Linear(lin_neurons, input_size=input_size)]
            )
            input_size = lin_neurons
        self.weight = nn.Parameter(torch.empty(out_neurons, input_size))
        nn.init.xavier_uniform_(self.weight)

    @property
    def n_outputs(self) -> int:
        return int(self.weight.shape[0])

    def forward(self, x):
        for layer in self.blocks:
            x = layer(x)
        x = F.linear(F.normalize(x.squeeze(1)), F.normalize(self.weight))
        return x.unsqueeze(1)


class XvectorClassifier(_Sequential):
    """SpeechBrain's Xvector.Classifier: activation -> BatchNorm -> lin_blocks x (Linear ->
    activation -> BatchNorm) -> Linear -> log-softmax, [batch, 1, out_neurons]."""

    def __init__(self, input_shape, activation=None, lin_blocks=1, lin_neurons=512,
                 out_neurons=1211):
        super().__init__()
        activation = activation or nn.LeakyReLU
        size = int(input_shape[-1] or 256)  # SpeechBrain's Sequential reads None as 256
        self["act"] = activation()
        self["norm"] = BatchNorm1d(size)
        if lin_blocks > 0:
            self["DNN"] = _Sequential()
        for block_index in range(lin_blocks):
            self["DNN"][f"block_{block_index}"] = _Sequential(
                {
                    "linear": Linear(lin_neurons, input_size=size, bias=True),
                    "act": activation(),
                    "norm": BatchNorm1d(lin_neurons),
                }
            )
            size = lin_neurons
        self["out"] = Linear(out_neurons, input_size=size)
        self["softmax"] = Softmax(apply_log=True)

    @property
    def n_outputs(self) -> int:
        return int(self["out"].w.out_features)


# ================================================================ building and loading


def build_modules(hparams: dict[str, Any]) -> dict[str, Any]:
    """The MODULES_NEEDED modules of a parsed hparams document, built with the ported
    classes (random weights). EcapaLoadError when an argument is not supported."""
    _require_torch()
    return {name: _build(entry) for name, entry in module_entries(hparams).items()}


def _build(entry: Tagged) -> Any:
    cls = globals()[_PORTED[entry.target]]
    try:
        args = [_value(a) for a in entry.args]
        kwargs = {k: _value(v) for k, v in entry.kwargs.items()}
        return cls(*args, **kwargs)
    except (TypeError, ValueError, AssertionError) as e:
        raise EcapaLoadError(f"{entry.target}: {type(e).__name__}: {e}") from e


def _value(value: Any) -> Any:
    """An argument of a module: a ``!name:torch.nn.<Module>`` becomes that class."""
    if isinstance(value, Tagged):
        if value.kind == "name":
            return _torch_nn_class(value)
        raise EcapaLoadError(f"unsupported argument !{value.kind}:{value.target}")
    if isinstance(value, list):
        return [_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _value(v) for k, v in value.items()}
    return value


def _torch_nn_class(entry: Tagged) -> Any:
    prefix = "torch.nn."
    name = entry.target[len(prefix):] if entry.target.startswith(prefix) else ""
    obj = getattr(nn, name, None) if name.isidentifier() else None
    if not (isinstance(obj, type) and issubclass(obj, nn.Module)):
        raise EcapaLoadError(f"!name:{entry.target} is not a torch.nn module class")
    if entry.args or entry.kwargs:
        return functools.partial(obj, *entry.args, **entry.kwargs)
    return obj


def _load_state(module: Any, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint missing: {path}")
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as e:  # zip / pickle errors: a partial or corrupt file
        raise EcapaLoadError(f"unreadable checkpoint {path.name}: {e}") from e
    if not isinstance(state, dict):
        raise EcapaLoadError(f"{path.name} is not a state dict")
    try:
        module.load_state_dict(state, strict=True)
    except RuntimeError as e:  # missing / unexpected keys, shape mismatch
        raise EcapaLoadError(f"{path.name} does not fit the ported module: {e}") from e


def _torch_device(device: Any) -> Any:
    if isinstance(device, str) and device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


class EcapaClassifier:
    """A loaded ECAPA classifier, used like SpeechBrain's EncoderClassifier.

    ``mods`` holds compute_features, mean_var_norm, embedding_model and classifier (eval
    mode, frozen). ``hparams`` holds the document's plain values, those modules and
    ``label_encoder`` (``ind2lab``: index -> label).
    """

    def __init__(self, modules: dict[str, Any], label_encoder: LabelEncoder,
                 hparams: dict[str, Any] | None = None, device: Any = "cpu"):
        _require_torch()
        missing = [name for name in MODULES_NEEDED if name not in modules]
        if missing:
            raise EcapaLoadError(f"missing modules: {missing}")
        n_out = modules["classifier"].n_outputs
        if sorted(label_encoder.ind2lab) != list(range(n_out)):
            raise EcapaLoadError(
                f"the label file has {len(label_encoder)} labels for a {n_out}-way classifier"
            )
        self.device = _torch_device(device)
        self.mods = nn.ModuleDict(modules).to(self.device)
        self.mods.eval()
        for p in self.mods.parameters():
            p.requires_grad = False
        ns = {k: v for k, v in (hparams or {}).items() if not isinstance(v, Tagged)}
        ns.update(modules)
        ns["modules"] = dict(modules)
        ns["label_encoder"] = label_encoder
        self.hparams = SimpleNamespace(**ns)
        # the snapshot's calibration.json (temperature, abstain_below), or None
        self.calibration: dict[str, Any] | None = None
        self._many: Any = None  # classify_windows' form of the embedding model; False: none

    @property
    def labels(self) -> list[Any]:
        """The class labels in output order."""
        return self.hparams.label_encoder.labels

    @property
    def output_kind(self) -> str:
        """'log_posteriors' (x-vector head) or 'cosine' (cosine head): what out_prob holds."""
        if isinstance(self.mods["classifier"], CosineClassifier):
            return "cosine"
        return "log_posteriors"

    @property
    def sample_rate(self) -> int:
        """The sample rate the features expect (16 kHz for both models)."""
        return int(self.mods["compute_features"].sample_rate)

    def _batch(self, wavs: Any, wav_lens: Any) -> tuple[Any, Any]:
        wavs = torch.as_tensor(wavs)
        if wavs.ndim == 1:
            wavs = wavs.unsqueeze(0)
        if wavs.ndim != 2:
            raise ValueError(f"wavs must be [batch, time] or [time], got {tuple(wavs.shape)}")
        if wav_lens is None:
            wav_lens = torch.ones(wavs.shape[0], device=self.device)
        wav_lens = torch.as_tensor(wav_lens)
        return wavs.to(self.device).float(), wav_lens.to(self.device)

    def encode_batch(self, wavs: Any, wav_lens: Any = None) -> Any:
        """Embeddings [batch, 1, lin_neurons] of 16 kHz waveforms [batch, time] (or [time]).
        ``wav_lens``: each waveform's length relative to the longest (padding ignored)."""
        with torch.no_grad():
            wavs, wav_lens = self._batch(wavs, wav_lens)
            feats = self.mods["compute_features"](wavs)
            feats = self.mods["mean_var_norm"](feats, wav_lens)
            return self.mods["embedding_model"](feats, wav_lens)

    def classify_batch(self, wavs: Any, wav_lens: Any = None) -> tuple[Any, Any, Any, list]:
        """(out_prob [batch, classes], score [batch], index [batch], text_lab), as
        SpeechBrain's EncoderClassifier.classify_batch: score and index are the max of
        out_prob, text_lab the labels of index. out_prob: see output_kind."""
        with torch.no_grad():
            wavs, wav_lens = self._batch(wavs, wav_lens)
            out_prob, score, index = self._head(self.mods["compute_features"](wavs), wav_lens)
        text_lab = self.hparams.label_encoder.decode_torch(index)
        return out_prob, score, index, text_lab

    def _head(self, feats: Any, wav_lens: Any) -> tuple[Any, Any, Any]:
        """(out_prob, score, index) of the features: sentence normalisation, the embedding
        model, the classifier and the max, as classify_batch runs them after the features."""
        feats = self.mods["mean_var_norm"](feats, wav_lens)
        emb = self.mods["embedding_model"](feats, wav_lens)
        out_prob = self.mods["classifier"](emb).squeeze(1)
        score, index = torch.max(out_prob, dim=-1)
        return out_prob, score, index

    def frames(self, n_samples: int) -> int:
        """The frame count of the features of a waveform of `n_samples` samples."""
        stft = self.mods["compute_features"].compute_STFT
        if stft.center:
            return 1 + n_samples // stft.hop_length
        return 1 + (n_samples - stft.n_fft) // stft.hop_length

    def classify_windows(self, wavs: list, batch: int = 32) -> tuple[Any, Any, Any, list]:
        """classify_batch of each of these waveforms ([time] arrays of any lengths) alone, as one
        (out_prob, score, index, text_lab) on the CPU in their order, up to rounding: `batch` of
        them at once (half as many where the GPU has no memory for them), those of nearest length
        together (``_ManyWindows``). A window alone is 14 ms of kernel launches for 2 ms of work."""
        if self._many is None:
            try:
                self._many = _ManyWindows(self.mods)
            except (AttributeError, ValueError):  # other modules than those it is written for
                self._many = False
        n_out = self.mods["classifier"].n_outputs
        out_prob = torch.empty((len(wavs), n_out), dtype=torch.float32)
        # the longest first: a batch's blocks are then there for the next (shortest first, every
        # batch's would be new ones, until the GPU has no more and the cache is emptied)
        order = sorted(range(len(wavs)), key=lambda i: -len(wavs[i]))
        with torch.no_grad():
            a = 0
            while a < len(order):
                rows = order[a : a + (batch if self._many else 1)]
                wav = torch.zeros((len(rows), len(wavs[rows[0]])), dtype=torch.float32)
                for k, i in enumerate(rows):
                    x = torch.as_tensor(wavs[i])
                    wav[k, : len(x)] = x
                try:
                    if self._many:
                        counts = [self.frames(len(wavs[i])) for i in rows]
                        emb = self._many(wav.to(self.device), counts)
                        got = self.mods["classifier"](emb).squeeze(1)
                    else:
                        got = self.classify_batch(wav)[0]
                    out_prob[rows] = got.cpu()
                except torch.cuda.OutOfMemoryError:
                    if len(rows) == 1:
                        raise
                    batch = len(rows) // 2
                    continue
                a += len(rows)
        score, index = torch.max(out_prob, dim=-1)
        return out_prob, score, index, self.hparams.label_encoder.decode_torch(index)


class _ManyWindows:
    """The embedding model over many waveforms at once, zero-padded to the longest: each row's
    embedding is the one it has alone, up to rounding. The padding is kept out of sight of the dB
    clip, the means and the pooling, a convolution's reflection is taken at a row's own end, and
    each convolution is a matrix product over the frames it sees, gathered by their indices (the
    states lie frame by frame: cuDNN's kernel-1 convolutions channel by channel take the GPU three
    times as long). ValueError or AttributeError for modules it is not written for."""

    def __init__(self, mods: Any):
        self._stft = mods["compute_features"].compute_STFT
        self._fbank = mods["compute_features"].compute_fbanks
        self._norm = mods["mean_var_norm"]
        net = mods["embedding_model"]
        if self._stft.pad_mode != "constant" or not self._fbank.log_mel or not net.asp.global_context:
            raise ValueError("not the features or the pooling this is written for")
        self._first, *blocks = net.blocks
        self._first = self._tdnn(self._first)
        self._blocks = [
            (
                None if b.shortcut is None else self._linear(b.shortcut),
                self._tdnn(b.tdnn1),
                b.res2net_block.scale,
                [self._tdnn(t) for t in b.res2net_block.blocks],
                self._tdnn(b.tdnn2),
                (self._linear(b.se_block.conv1), self._linear(b.se_block.conv2)),
            )
            for b in blocks
        ]
        self._mfa = self._tdnn(net.mfa)
        self._asp, self._asp_out = self._tdnn(net.asp.tdnn), self._linear(net.asp.conv)
        self._eps = net.asp.eps
        self._pooled, self._fc = self._affine(net.asp_bn), self._linear(net.fc)

    @staticmethod
    def _linear(conv: Any) -> tuple[Any, Any]:
        """(weight, bias) of a kernel-1 Conv1d as a linear map."""
        c = conv.conv
        if c.kernel_size != (1,) or c.stride != (1,) or c.groups != 1:
            raise ValueError("not a kernel-1 convolution")
        return c.weight[:, :, 0], c.bias

    @staticmethod
    def _affine(norm: Any) -> tuple[Any, Any]:
        """(scale, shift) of a BatchNorm1d at inference."""
        n = norm.norm
        scale = n.weight / torch.sqrt(n.running_var + n.eps)
        return scale, n.bias - n.running_mean * scale

    def _tdnn(self, block: Any) -> tuple[Any, ...]:
        """(weight over the frames it sees, bias, (reach, dilation), activation, scale, shift) of a
        TDNNBlock."""
        conv, c = block.conv, block.conv.conv
        k = c.kernel_size[0]
        if (conv.padding, conv.padding_mode) != ("same", "reflect") or c.stride != (1,) or c.groups != 1 or not k % 2:
            raise ValueError("not a convolution this is written for")
        w = c.weight.permute(0, 2, 1).reshape(c.out_channels, -1)  # (out, kernel * in)
        return w, c.bias, (k // 2, c.dilation[0]), block.activation, *self._affine(block.norm)

    def __call__(self, wav: Any, counts: list[int]) -> Any:
        """[batch, 1, embedding] of waveforms [batch, samples] with these frame counts."""
        n = torch.tensor(counts, device=wav.device)[:, None]
        batch, time = len(counts), max(counts)
        t = torch.arange(time, device=wav.device)[None]
        row = torch.arange(batch, device=wav.device)[:, None, None] * time
        own = (t < n)[:, :, None]
        seen: dict[tuple[int, int], Any] = {}

        def frames(x: Any, reach: int, dilation: int) -> Any:
            if not reach:
                return x
            if (reach, dilation) not in seen:
                off = torch.arange(-reach, reach + 1, device=x.device) * dilation
                i = (t[:, :, None] + off).abs()  # reflected at the start, then at the row's end
                i = torch.where(i < n[:, :, None], i, 2 * (n[:, :, None] - 1) - i)
                seen[reach, dilation] = (i.clamp(0, time - 1) + row).flatten()  # past the end: any frame
            return x[seen[reach, dilation]].reshape(len(x), -1)

        def tdnn(x: Any, block: tuple[Any, ...]) -> Any:
            w, b, sees, act, scale, shift = block
            return torch.addcmul(shift, act(F.linear(frames(x, *sees), w, b)), scale)

        x = self._features(wav, own).reshape(batch * time, -1)
        x = tdnn(x, self._first)
        kept = []
        for shortcut, tdnn1, scale, inner, tdnn2, (se1, se2) in self._blocks:
            residual = x if shortcut is None else F.linear(x, *shortcut)
            parts = tdnn(x, tdnn1).chunk(scale, dim=1)
            ys = [parts[0]]
            for part, block in zip(parts[1:], inner, strict=True):
                ys.append(tdnn(part if len(ys) == 1 else part + ys[-1], block))
            y = tdnn(torch.cat(ys, dim=1), tdnn2).view(batch, time, -1)
            s = F.linear((y * own).sum(1) / n, *se1)
            s = torch.sigmoid(F.linear(F.relu(s), *se2))
            x = torch.addcmul(residual.view(batch, time, -1), y, s[:, None]).view(batch * time, -1)
            kept.append(x)
        x = tdnn(torch.cat(kept, dim=1), self._mfa).view(batch, time, -1)
        return self._pool(x, own, n)[:, None]

    def _features(self, wav: Any, own: Any) -> Any:
        """Fbank and InputNormalization over each row's own frames."""
        fb, norm = self._fbank, self._norm
        x = torch.matmul(spectral_magnitude(self._stft(wav)), fb.fbank_matrix)
        x = fb.multiplier * torch.log10(torch.clamp(x, min=fb.amin)) - fb.multiplier * fb.db_multiplier
        x = torch.max(x, x.masked_fill(~own, -math.inf).amax(dim=(1, 2), keepdim=True) - fb.top_db)
        mean, std = norm._compute_current_stats(x, own, 1)
        return (x - mean[:, None]) / std[:, None].clamp(min=norm.epsilon)

    def _pool(self, x: Any, own: Any, n: Any) -> Any:
        """AttentiveStatisticsPooling over each row's own frames, its BatchNorm and the last layer."""

        def stats(weight: Any) -> Any:
            mean = (weight * x).sum(1)
            var = (weight * (x - mean[:, None]).pow(2)).sum(1)
            return torch.cat((mean, torch.sqrt(var.clamp(self._eps))), dim=1)

        # the attention sees each frame beside the row's mean and deviation: their part of its
        # first layer is one vector a row
        w, b, _, act, scale, shift = self._asp
        c = x.shape[2]
        h = F.linear(x, w[:, :c], b) + F.linear(stats(own / n[:, :, None]), w[:, c:])[:, None]
        h = F.linear(torch.tanh(torch.addcmul(shift, act(h), scale)), *self._asp_out)
        h = torch.softmax(h.masked_fill(~own, -math.inf), dim=1)
        scale, shift = self._pooled
        return F.linear(torch.addcmul(shift, stats(h), scale), *self._fc)


def load_from_snapshot(snapshot: str | Path, device: Any = "cpu") -> EcapaClassifier:
    """The classifier of a snapshot folder (hyperparams.yaml, checkpoints, label file).

    Raises ImportError without torch, OSError when a file is missing or unreadable, and
    EcapaLoadError (a RuntimeError) for unsupported hparams or a checkpoint that does not
    fit (``strict=True``)."""
    _require_torch()
    snapshot = Path(snapshot)
    hparams = load_hparams(snapshot / HPARAMS_FILE)
    entries = module_entries(hparams)
    modules = {name: _build(entry) for name, entry in entries.items()}
    by_entry = {id(entries[name]): modules[name] for name in entries}
    label_encoder: LabelEncoder | None = None
    for name, entry, filename in _loadables(hparams):
        path = snapshot / filename
        if _is_label_encoder(entry):
            label_encoder = LabelEncoder.from_file(path)
        elif id(entry) in by_entry:
            module = by_entry[id(entry)]
            if isinstance(module, InputNormalization):
                continue  # sentence normalisation keeps no statistics
            _load_state(module, path)
        else:
            raise EcapaLoadError(f"pretrainer loadable {name!r} is not one of the modules")
    if label_encoder is None:
        raise EcapaLoadError(f"{HPARAMS_FILE} names no label encoder file")
    clf = EcapaClassifier(modules, label_encoder, hparams, device)
    clf.calibration = read_calibration(snapshot)
    return clf


def read_calibration(snapshot: str | Path) -> dict[str, Any] | None:
    """The snapshot's calibration.json: a positive ``temperature`` (divides the logits before
    the softmax) and an optional ``abstain_below`` in [0, 1]. None when there is no file;
    EcapaLoadError when it is unreadable or out of range."""
    path = Path(snapshot) / CALIBRATION_FILE
    if not path.is_file():
        return None
    try:
        cal = json.loads(_read_text(path))
        temperature = float(cal["temperature"])
        abstain = float(cal.get("abstain_below", 0.0))
    except (ValueError, KeyError, TypeError) as e:
        raise EcapaLoadError(f"{CALIBRATION_FILE}: {type(e).__name__}: {e}") from e
    if not (temperature > 0 and math.isfinite(temperature)) or not 0.0 <= abstain <= 1.0:
        raise EcapaLoadError(f"{CALIBRATION_FILE}: temperature {temperature}, abstain_below {abstain}")
    return {**cal, "temperature": temperature, "abstain_below": abstain}


def load_classifier(
    repo_id: str, models_dir: str | Path, device: Any = "cpu", offline: bool = True
) -> EcapaClassifier:
    """Load ``repo_id`` (an HF repo id, or a local folder) from the HF cache
    ``models_dir/hub``. ``offline``: never fetch (snapshot_download local_files_only).

    Raises ImportError without torch, OSError when the model is not cached or a file is
    missing, EcapaLoadError (RuntimeError) for an unsupported or broken model."""
    _require_torch()
    return load_from_snapshot(resolve_snapshot(repo_id, models_dir, offline=offline), device)
