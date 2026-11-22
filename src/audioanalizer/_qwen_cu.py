"""Qwen3-ASR's audio encoder (transformers' modeling_qwen3_asr) handed its attention windows made on the CPU
(2026-11-21; opt-align-prof's cuts B and C, without copying transformers' code).

The encoder works out ``cu_seqlens``, the bounds of its attention windows, on the card from
``input_features_mask`` (a ``.item()``, a host sync), and every encoder layer's attention (sdpa / eager: one call
per window) reads the windows' lengths with ``.tolist()`` three times, a host sync each: 72 of the forced
aligner's 89 synchronising calls a forward (opt-align-prof, 2026-11-20; a call is bound by the host's kernel
launches, so each sync stalls them). ``get_audio_cu_seqlens`` returns a ``cu_seqlens`` given in the encoder's
kwargs as it is, and ``Qwen3ASRModel.get_audio_features`` passes its kwargs on to the encoder, but
``Qwen3ASRModel.forward`` calls it with none. So the caller ``remember``\\ s, for the mask tensor it moved to the
card, the ``cu_seqlens`` that ``get_audio_cu_seqlens`` itself makes from the same mask on the CPU (sums of an
integer mask: the same values), and ``get_audio_features`` (wrapped by ``install``) hands it on for that mask.
The encoder then runs the same kernels on the same inputs, so the same numbers, without those syncs (the
window lengths come from a CPU tensor). Its two sums of the mask on the card still run, unread.

Installed only for the transformers file this was read against (its sha256: transformers 5.22.2) and never under
flash attention (which reads ``cu_seqlens`` on the card); otherwise, or with AUDIOANALIZER_QWEN_CU=0, nothing is
wrapped or remembered and the encoder runs as transformers has it. ``enabled`` (module-level) switches the
hand-on off at run time, for measuring."""

from __future__ import annotations

import functools
import hashlib
import importlib
import os
import threading
import weakref
from pathlib import Path
from typing import Any

ENV = "AUDIOANALIZER_QWEN_CU"  # "0": not installed
# sha256 of transformers/models/qwen3_asr/modeling_qwen3_asr.py as read for this (transformers 5.22.2)
KNOWN_FILES = frozenset({"f6247469bc82ee40aa83909c530053d6bfbb1cfa8d34e74ff842f81f6c0bb2a4"})

enabled = True
_LOCK = threading.Lock()
_installed: bool | None = None  # None: not tried yet
_CU: dict[int, tuple[Any, Any]] = {}  # id(mask on the card) -> (weak reference to it, its CPU cu_seqlens)


def install() -> bool:
    """Wrap ``Qwen3ASRModel.get_audio_features`` once per process; True when it is wrapped. False, and
    nothing changed, without transformers' Qwen3-ASR module, for another version of its file, or with
    AUDIOANALIZER_QWEN_CU=0."""
    global _installed
    with _LOCK:
        if _installed is not None:
            return _installed
        _installed = False
        if os.environ.get(ENV, "1").strip() == "0":
            return False
        try:
            # import_module, not ``from package import module``: that one takes the package's attribute when
            # the module was imported before, past a None in sys.modules (how a missing module is mocked)
            MQ = importlib.import_module("transformers.models.qwen3_asr.modeling_qwen3_asr")
            digest = hashlib.sha256(Path(MQ.__file__).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001 - no such module or file: transformers' own path
            return False
        if digest not in KNOWN_FILES:
            return False
        orig = MQ.Qwen3ASRModel.get_audio_features
        if getattr(orig, "_aa_qwen_cu", False):  # wrapped already (install's state reset): never twice
            _installed = True
            return True

        @functools.wraps(orig)
        def get_audio_features(self, input_features, input_features_mask=None, **kwargs):
            if enabled and "cu_seqlens" not in kwargs and input_features_mask is not None:
                cu = _take(input_features_mask)
                if cu is not None and not MQ.is_flash_attention_requested(self.audio_tower.config):
                    kwargs["cu_seqlens"] = cu
            return orig(self, input_features, input_features_mask, **kwargs)

        get_audio_features._aa_qwen_cu = True
        MQ.Qwen3ASRModel.get_audio_features = get_audio_features
        _installed = True
        return True


def cpu_cu_seqlens(encoder: Any, mask: Any) -> Any:
    """``cu_seqlens`` as Qwen3ASREncoder.forward makes it from `mask` (batch, padded frames), computed on the
    CPU by transformers' own get_audio_cu_seqlens; None when the mask's length is not a multiple of the
    encoder's chunk (the encoder raises then)."""
    import torch
    from transformers.models.qwen3_asr import modeling_qwen3_asr as MQ

    batch, frames = mask.shape
    chunk_len = encoder.n_window * 2
    if frames % chunk_len:
        return None
    feature_lens = mask.sum(-1).to(torch.long)
    chunk_lengths = mask.reshape(batch, frames // chunk_len, chunk_len).sum(dim=-1).reshape(-1).to(torch.long)
    return MQ.get_audio_cu_seqlens(chunk_lengths, feature_lens, encoder.n_window_infer, encoder.n_window)


def remember(model: Any, mask_cpu: Any, mask_dev: Any) -> bool:
    """Keep, for `mask_dev` (the mask a Qwen3-ASR `model` will be given, moved to the card), the cu_seqlens of
    `mask_cpu` (the same mask before the move), for as long as `mask_dev` lives; True when kept. Nothing when
    not installed, when either is missing, for a floating-point mask (its sums on the card round), or for
    masks of other dtypes or shapes."""
    if not _installed or mask_cpu is None or mask_dev is None or mask_dev is mask_cpu:
        return False
    import torch

    if not (isinstance(mask_cpu, torch.Tensor) and isinstance(mask_dev, torch.Tensor)):
        return False
    if (mask_cpu.device.type != "cpu" or mask_cpu.is_floating_point() or mask_dev.dtype != mask_cpu.dtype
            or tuple(mask_dev.shape) != tuple(mask_cpu.shape) or mask_cpu.dim() != 2):
        return False
    encoder = getattr(getattr(model, "model", None), "audio_tower", None)
    if encoder is None or not hasattr(encoder, "n_window") or not hasattr(encoder, "n_window_infer"):
        return False
    cu = cpu_cu_seqlens(encoder, mask_cpu)
    if cu is None:
        return False
    key = id(mask_dev)

    def gone(_ref: Any, key: int = key) -> None:
        _CU.pop(key, None)

    _CU[key] = (weakref.ref(mask_dev, gone), cu)
    return True


def _take(mask: Any) -> Any:
    """The cu_seqlens remembered for this very mask tensor, else None."""
    entry = _CU.get(id(mask))
    if entry is None or entry[0]() is not mask:
        return None
    return entry[1]
