"""Minimal LoRA for Whisper (no peft dependency): inject, save, load, merge.

LoRA (Hu et al. 2021): a frozen linear layer W gets a trainable low-rank update,
y = W x + (alpha / r) * B A x, with A (r x in) random and B (out x r) zero at the start, so
training starts from the base model exactly.

Default targets: the self-attention projections (q, k, v, out) and the feed-forward layers
(fc1, fc2) of the encoder and the decoder. The decoder's cross-attention (`encoder_attn`) is
left frozen on purpose: the pipeline times words by DTW over the cross-attention of Whisper's
alignment heads (stt_models.Whisper), and training those projections can move them.

An adapter file (torch.save) holds {"config": {...}, "state": {module name: {"a", "b"}}}.
`merge` folds an adapter into the weights for inference or for export as a plain Whisper
folder (usable as stt.per_language_models).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
DEFAULT_SKIP = ("encoder_attn",)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32,
                                               device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32,
                                               device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        z = self.drop(x).to(self.lora_a.dtype) @ self.lora_a.t() @ self.lora_b.t()
        return y + (z * self.scale).to(y.dtype)


def inject(model: nn.Module, r: int = 32, alpha: float = 64.0, dropout: float = 0.05,
           targets: tuple[str, ...] = DEFAULT_TARGETS, skip: tuple[str, ...] = DEFAULT_SKIP) -> list[str]:
    """Wrap matching nn.Linear layers of `model.model` (encoder + decoder; not proj_out, which
    shares the token embedding) and freeze everything else. Returns the wrapped names."""
    for p in model.parameters():
        p.requires_grad_(False)
    root = model.model
    names: list[str] = []
    for parent_name, parent in list(root.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if (isinstance(child, nn.Linear) and child_name in targets
                    and not any(s in full.split(".") for s in skip)):
                setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
                names.append(full)
    return names


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.model.named_modules() if isinstance(m, LoRALinear)}


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    ps = []
    for m in lora_modules(model).values():
        ps += [m.lora_a, m.lora_b]
    return ps


def adapter_state(model: nn.Module, config: dict) -> dict:
    return {"config": config,
            "state": {n: {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu()}
                      for n, m in lora_modules(model).items()}}


def save(model: nn.Module, config: dict, path: Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(adapter_state(model, config), tmp)
    tmp.replace(path)


def load_into(model: nn.Module, path: Path) -> dict:
    """Inject LoRA layers as the adapter's config says and load its weights. Returns config."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    cfg = blob["config"]
    inject(model, r=cfg["r"], alpha=cfg["alpha"], dropout=0.0, targets=tuple(cfg["targets"]),
           skip=tuple(cfg["skip"]))
    mods = lora_modules(model)
    missing = set(mods) ^ set(blob["state"])
    if missing:
        raise ValueError(f"adapter does not match the model: {sorted(missing)[:5]} ...")
    with torch.no_grad():
        for n, m in mods.items():
            m.lora_a.copy_(blob["state"][n]["a"])
            m.lora_b.copy_(blob["state"][n]["b"])
    return cfg


def merge(model: nn.Module) -> int:
    """Fold every LoRA update into its base weight (in float32, then back to the weight's
    dtype) and put the plain nn.Linear back. Returns the number of merged layers."""
    root = model.model
    count = 0
    with torch.no_grad():
        for parent_name, parent in list(root.named_modules()):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    w = child.base.weight
                    delta = (child.lora_b.float() @ child.lora_a.float()) * child.scale
                    w.copy_((w.float() + delta.to(w.device)).to(w.dtype))
                    setattr(parent, child_name, child.base)
                    count += 1
    return count


def merge_adapter_file(model: nn.Module, path: Path) -> dict:
    cfg = load_into(model, path)
    merge(model)
    return cfg
