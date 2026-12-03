"""Rapid Speaker-Style LoRA adapters for HSVC-TTS.

Attaches tiny (< 1 MB) low-rank adapters strictly to the duration predictor and
OT-CFM velocity network while keeping the multilingual text/phoneme encoder 100% frozen,
enabling ~1-2 minute per-speaker rhythm & intonation alignment with zero language forgetting.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in Linear wrapper with frozen base weight and trainable low-rank A/B residual."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return out + self.scale * delta


def _replace_linear_modules(module: nn.Module, rank: int, alpha: float, dropout: float) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.MultiheadAttention):
            # PyTorch MultiheadAttention accesses out_proj.weight directly in C++.
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        elif not isinstance(child, LoRALinear):
            replaced += _replace_linear_modules(child, rank=rank, alpha=alpha, dropout=dropout)
    return replaced


def inject_style_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_submodules: Iterable[str] = ("duration_predictor", "velocity_net", "style_encoder"),
) -> int:
    """Freeze the full model and attach trainable LoRA adapters only to prosody/CFM modules."""
    for p in model.parameters():
        p.requires_grad_(False)

    count = 0
    for attr in target_submodules:
        sub = getattr(model, attr, None)
        if sub is not None:
            count += _replace_linear_modules(sub, rank=rank, alpha=alpha, dropout=dropout)
    return count


def style_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def extract_style_lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return a compact state dict containing only trainable LoRA weights (< 1 MB)."""
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if (".lora_a" in k or ".lora_b" in k)
    }


def load_style_lora_state(model: nn.Module, state: Dict[str, torch.Tensor], strict: bool = False) -> None:
    model.load_state_dict(state, strict=strict)
