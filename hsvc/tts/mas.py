"""Exact Monotonic Alignment Search (MAS) and differentiable length regulation for HSVC-TTS."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch


def _mas_single_np(log_p: np.ndarray, t_x: int, t_y: int) -> np.ndarray:
    """Exact Viterbi monotonic alignment for one sequence ``log_p[t_x, t_y]``.

    Guarantees a strictly monotonic path from ``(0, 0)`` to ``(t_x - 1, t_y - 1)``
    where every text token receives at least 1 frame when ``t_y >= t_x`` (or gracefully
    clamps when ``t_y < t_x``).
    """
    path = np.zeros((t_x, t_y), dtype=np.int32)
    if t_x <= 0 or t_y <= 0:
        return path
    if t_y < t_x:
        # Degenerate short clip: distribute monotonically across available frames
        for y in range(t_y):
            x = min(t_x - 1, int(round(y * (t_x - 1) / max(1, t_y - 1))))
            path[x, y] = 1
        return path

    neg_inf = -1e9
    Q = np.full((t_x, t_y), neg_inf, dtype=np.float64)
    Q[0, 0] = float(log_p[0, 0])

    # Forward DP: state (x, y) can come from (x, y-1) [stay] or (x-1, y-1) [advance]
    for y in range(1, t_y):
        x_lo = max(0, t_x - (t_y - y))
        x_hi = min(t_x - 1, y)
        for x in range(x_lo, x_hi + 1):
            v_stay = Q[x, y - 1]
            v_prev = Q[x - 1, y - 1] if x > 0 else neg_inf
            Q[x, y] = float(log_p[x, y]) + (v_prev if v_prev >= v_stay else v_stay)

    # Backtrack from (t_x - 1, t_y - 1)
    idx = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[idx, y] = 1
        if idx > 0 and y > 0:
            if y == idx or Q[idx - 1, y - 1] >= Q[idx, y - 1]:
                idx -= 1
    return path


@torch.no_grad()
def monotonic_alignment_search(
    mu_x: torch.Tensor,
    target_y: torch.Tensor,
    x_lengths: torch.Tensor,
    y_lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find optimal monotonic alignment path ``[B, T_x, T_y]`` and token durations ``[B, T_x]``.

    Args:
        mu_x: Text prior means ``[B, T_x, D]``.
        target_y: Acoustic targets ``[B, T_y, D]``.
        x_lengths: Valid text token lengths ``[B]``.
        y_lengths: Valid acoustic frame lengths ``[B]``.

    Returns:
        ``(attn [B, T_x, T_y], durations [B, T_x])`` as float32 tensors on ``mu_x.device``.
    """
    B, T_x, D = mu_x.shape
    T_y = target_y.shape[1]
    # Exact unit-variance Gaussian log-likelihood (up to constant -0.5*D*log(2*pi))
    mu_f = mu_x.float()
    y_f = target_y.float()
    # ||y - mu||^2 = ||y||^2 - 2 y @ mu^T + ||mu||^2
    y_sq = y_f.pow(2).sum(dim=-1, keepdim=True)  # [B, T_y, 1]
    mu_sq = mu_f.pow(2).sum(dim=-1).unsqueeze(1)  # [B, 1, T_x]
    dot = torch.bmm(y_f, mu_f.transpose(1, 2))  # [B, T_y, T_x]
    log_p = (-0.5 * (y_sq - 2.0 * dot + mu_sq)).transpose(1, 2)  # [B, T_x, T_y]
    # Scale by 1/sqrt(D) only for numerical stability? No: standard Gaussian log-p is linear in scale,
    # invariant to positive multiplicative constants in argmax!
    log_p_np = log_p.detach().cpu().numpy()

    attn_np = np.zeros((B, T_x, T_y), dtype=np.float32)
    for b in range(B):
        tx = int(x_lengths[b].item())
        ty = int(y_lengths[b].item())
        attn_np[b, :tx, :ty] = _mas_single_np(log_p_np[b, :tx, :ty], tx, ty)

    attn = torch.from_numpy(attn_np).to(device=mu_x.device, dtype=torch.float32)
    durations = attn.sum(dim=-1)  # [B, T_x]
    return attn, durations


def build_alignment_from_durations(
    durations: torch.Tensor,
    x_mask: torch.Tensor,
    max_len: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct hard alignment matrix ``[B, T_x, T_y]`` and ``y_lengths [B]`` from integer durations."""
    dur = (durations * x_mask).long().clamp_min(0)
    y_lengths = dur.sum(dim=1).clamp_min(1)
    T_y = int(max_len) if max_len is not None else int(y_lengths.max().item())
    B, T_x = dur.shape
    device = dur.device

    cum = torch.cumsum(dur, dim=1)  # [B, T_x]
    starts = cum - dur  # [B, T_x]
    pos = torch.arange(T_y, device=device).view(1, 1, T_y)  # [1, 1, T_y]
    attn = ((pos >= starts.unsqueeze(-1)) & (pos < cum.unsqueeze(-1))).float()
    return attn, y_lengths


def sequence_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Boolean mask ``[B, max_len]`` where True indicates a valid position."""
    m = int(max_len) if max_len is not None else int(lengths.max().item())
    rng = torch.arange(m, device=lengths.device).unsqueeze(0)
    return rng < lengths.unsqueeze(1)
