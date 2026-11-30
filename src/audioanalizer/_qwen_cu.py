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

And under sdpa attention the encoder's own forward is not run at all (2026-11-25; ``encode``): its modules are, on
the same inputs, but

- its convolutions are given no chunk of a second that holds padding alone, and some chunks at a time (``FRAMES``):
  the first one's output and the GELU of it take 6 MB a second of audio (Qwen3-ASR 1.7B in bfloat16; eight clips of
  30 s: 1.4 GB), and on a card of 6 GB that went over into the system's memory, four times as slow (drafts-many,
  2026-11-24);
- its layers read all the clips at once, the windows of one length in one attention call (a clip of 15 s has two:
  eight calls a layer for four clips), put one after the other by their length for that (the rows of a product are
  none of each other's business), and back in order after it;
- where the frames are is worked out on the CPU, where the mask is known (the encoder's ``nonzero`` of it on the
  card waits for all that was asked of the card before).

Under any other attention it is given some of several clips padded together at a time, as it would be given those
alone.

Installed only for the transformers file this was read against (its sha256: transformers 5.22.2) and never under
flash attention (which reads ``cu_seqlens`` on the card); otherwise, or with AUDIOANALIZER_QWEN_CU=0, nothing is
wrapped or remembered and the encoder runs as transformers has it. ``enabled`` (module-level) switches the
hand-on off at run time, and ``packed`` ``encode`` alone, for measuring."""

from __future__ import annotations

import functools
import hashlib
import importlib
import itertools
import os
import threading
import weakref
from pathlib import Path
from typing import Any

ENV = "AUDIOANALIZER_QWEN_CU"  # "0": not installed
# sha256 of transformers/models/qwen3_asr/modeling_qwen3_asr.py as read for this (transformers 5.22.2)
KNOWN_FILES = frozenset({"f6247469bc82ee40aa83909c530053d6bfbb1cfa8d34e74ff842f81f6c0bb2a4"})

FRAMES = 3200  # mel frames (padding included, 10 ms each) the encoder (its convolutions) is given together

enabled = True
packed = True
_LOCK = threading.Lock()
_installed: bool | None = None  # None: not tried yet
# id(mask on the card) -> (weak reference to it, its CPU cu_seqlens, the mask on the CPU)
_CU: dict[int, tuple[Any, Any, Any]] = {}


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
                kept = _take(input_features_mask)
                if kept is not None and not MQ.is_flash_attention_requested(self.audio_tower.config):
                    kwargs["cu_seqlens"], mask = kept
                    if packed and isinstance(self.audio_tower, MQ.Qwen3ASREncoder) and _can_encode(
                            self.audio_tower, input_features, kwargs):
                        hidden = encode(self.audio_tower, input_features, mask, kwargs["cu_seqlens"])
                        out = MQ.BaseModelOutputWithPooling(last_hidden_state=hidden)
                        out.pooler_output = self.multi_modal_projector(hidden)
                        return out
                    some = parts(mask.sum(-1).tolist(), self.audio_tower.n_window * 2)
                    if len(some) > 1:
                        return _in_parts(orig, self, input_features, input_features_mask, mask, some, kwargs)
            return orig(self, input_features, input_features_mask, **kwargs)

        get_audio_features._aa_qwen_cu = True
        MQ.Qwen3ASRModel.get_audio_features = get_audio_features
        _installed = True
        return True


def parts(lengths: list[int], chunk_len: int) -> list[tuple[int, int, int]]:
    """The clips (of so many mel frames each) the encoder is given together: (first, end, their padded length)."""
    out: list[tuple[int, int, int]] = []
    for k, n in enumerate(lengths):
        own = max(1, -(-n // chunk_len)) * chunk_len
        if out:
            first, _end, length = out[-1]
            if (k + 1 - first) * max(length, own) <= FRAMES:
                out[-1] = (first, k + 1, max(length, own))
                continue
        out.append((k, k + 1, own))
    return out


def _in_parts(orig, model, features, mask, mask_cpu, some, kwargs):
    """``get_audio_features`` of some clips at a time: what it gives of them all, one after the other."""
    import torch

    got = []
    for first, end, length in some:
        cu = cpu_cu_seqlens(model.audio_tower, mask_cpu[first:end, :length])
        got.append(orig(model, features[first:end, :, :length], mask[first:end, :length],
                        **{**kwargs, "cu_seqlens": cu}))
    out = got[0]
    out.last_hidden_state = torch.cat([g.last_hidden_state for g in got])
    out.pooler_output = torch.cat([g.pooler_output for g in got])
    return out


def _can_encode(encoder: Any, features: Any, kwargs: dict) -> bool:
    """Whether ``encode`` gives what `encoder` is asked for: its output, and nothing recorded on the way."""
    import torch

    config = encoder.config
    return (set(kwargs) <= {"return_dict", "cu_seqlens"} and kwargs.get("return_dict", True) is True
            and config._attn_implementation == "sdpa" and not encoder.training and features.dtype != torch.float16
            and not getattr(config, "output_hidden_states", False) and not getattr(config, "output_attentions", False))


def encode(encoder: Any, features: Any, mask: Any, cu_seqlens: Any) -> Any:
    """Qwen3ASREncoder.forward's last hidden state of clips padded together: `features` (batch, mels, frames),
    `mask` (batch, frames) and `cu_seqlens` on the CPU (the module's docstring tells how)."""
    import torch
    import torch.nn.functional as F

    batch, mels, frames = features.shape
    chunk = encoder.n_window * 2
    dev = features.device
    # the chunks that hold audio, and how many of the positions the convolutions make of one are its
    held = mask.view(batch, frames // chunk, chunk).sum(-1).reshape(-1).to(torch.long)
    used = held.nonzero()[:, 0]
    chunks = features.view(batch, mels, -1, chunk).permute(0, 2, 1, 3).reshape(-1, 1, mels, chunk)
    if len(used) < len(held):
        chunks = chunks.index_select(0, _there(used, dev))
    made, most = [], max(1, FRAMES // chunk)
    for at in range(0, len(chunks), most):
        x = F.gelu(encoder.conv2d1(chunks[at: at + most]))
        x = F.gelu(encoder.conv2d2(x))
        x = F.gelu(encoder.conv2d3(x))
        n, channels, bins, steps = x.size()
        made.append(encoder.conv_out(x.permute(0, 3, 1, 2).contiguous().view(n, steps, channels * bins)))
    hidden = made[0] if len(made) == 1 else torch.cat(made)
    del made, chunks, x
    hidden += encoder.positional_embedding.positional_embedding[:steps].to(hidden.dtype)
    hidden = hidden.reshape(len(used) * steps, -1)
    valid = (torch.arange(steps) < encoder._post_cnn_length(held[used])[:, None]).flatten().nonzero()[:, 0]
    # the windows, those of one length next to each other
    bounds = cu_seqlens.tolist()
    windows: dict[int, list[int]] = {}
    for start, end in itertools.pairwise(bounds):
        windows.setdefault(end - start, []).append(start)
    order = torch.cat([torch.arange(start, start + n) for n, starts in windows.items() for start in starts])
    in_order = torch.equal(order, torch.arange(len(order)))
    if not in_order or len(valid) < len(hidden):
        hidden = hidden.index_select(0, _there(valid[order], dev))
    for layer in encoder.layers:
        attn = layer.self_attn
        x = layer.self_attn_layer_norm(hidden)
        q, k, v = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
        heard, at = [], 0
        for n, starts in windows.items():
            end, shape = at + n * len(starts), (len(starts), n, attn.num_heads, -1)
            x = F.scaled_dot_product_attention(
                *(part[at:end].view(shape).transpose(1, 2) for part in (q, k, v)), scale=attn.scaling)
            heard.append(x.transpose(1, 2).reshape(end - at, -1))
            at = end
        hidden = hidden + attn.out_proj(heard[0] if len(heard) == 1 else torch.cat(heard))
        hidden = hidden + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(hidden))))
    if not in_order:
        back = torch.empty_like(order)
        back[order] = torch.arange(len(order))
        hidden = hidden.index_select(0, _there(back, dev))
    return encoder.ln_post(hidden)


def _there(index: Any, device: Any) -> Any:
    """`index` (on the CPU) on `device`, the card not waited for."""
    return index.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else index.to(device)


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

    _CU[key] = (weakref.ref(mask_dev, gone), cu, mask_cpu)
    return True


def _take(mask: Any) -> Any:
    """The cu_seqlens remembered for this very mask tensor and the mask on the CPU, else None."""
    entry = _CU.get(id(mask))
    if entry is None or entry[0]() is not mask:
        return None
    return entry[1:]
