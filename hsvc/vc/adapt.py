"""Fast test-time single-clip reference adaptation (17 KB TTT-Timbre & mergeable FiLM-LoRA) for HSVC."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.vc.model import HSVCGenerator
from hsvc.vocoder.losses import HSVCLoss


class LinearLoRA(nn.Module):
    """Zero-overhead mergeable Rank-r LoRA adapter for ``nn.Linear`` conditioning layers."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, self.rank))
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(self.rank, base.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.delta_b = (
            nn.Parameter(torch.zeros_like(base.bias, dtype=torch.float32))
            if base.bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        if self.delta_b is not None:
            delta = delta + self.delta_b
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Fold learned low-rank delta directly into ``self.base`` for zero inference overhead."""
        delta_w = (self.B @ self.A) * self.scale
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        if self.delta_b is not None and self.base.bias is not None:
            self.base.bias.data.add_(self.delta_b.to(self.base.bias.dtype))
        return self.base


def _inject_film_lora(model: HSVCGenerator, rank: int = 8) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for blk in list(model.enc_blocks) + list(model.dec_1d_blocks) + list(model.spec_2d_blocks):
        lora = LinearLoRA(blk.film, rank=rank, alpha=float(rank * 2))
        blk.film = lora
        params.extend([lora.A, lora.B])
        if lora.delta_b is not None:
            params.append(lora.delta_b)
    return params


def _merge_film_lora(model: HSVCGenerator) -> None:
    for blk in list(model.enc_blocks) + list(model.dec_1d_blocks) + list(model.spec_2d_blocks):
        if isinstance(blk.film, LinearLoRA):
            blk.film = blk.film.merge_into_base()


def adapt_reference_timbre(
    model: HSVCGenerator,
    ref_wav: np.ndarray,
    ref_feats: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    init_timbre: Tuple[torch.Tensor, torch.Tensor],
    *,
    steps: int = 60,
    lr: float = 8e-3,
    timbre_anchor: float = 40.0,
    use_film_lora: bool = False,
    lora_rank: int = 8,
    lr_lora: float = 2e-3,
    lora_decay: float = 4.0,
    crop_frames: int = 200,
    batch_size: int = 4,
    seed: int = 42,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Optional[HSVCGenerator], Dict[str, Any]]:
    """Run fast test-time micro-adaptation from a single 3-30 s reference clip.

    By default (``use_film_lora=False``), keeps the entire 21.8M ``HSVCGenerator`` frozen
    and optimizes only the 17 KB ``(global_emb, proto_values)`` slot (~6 s on a consumer GPU)
    anchored to the ``HSVCReferenceEncoder`` initialization. The resulting ``adapted_timbre``
    plugs directly into both HSVC VC and HSTTS One-Shot with zero runtime overhead.

    When ``use_film_lora=True``, additionally adapts rank-``lora_rank`` LoRA adapters on all
    speaker FiLM conditioning projections on a cloned generator and merges them back into
    standard ``nn.Linear`` layers before returning, yielding zero extra runtime latency.

    Returns:
        Tuple of ``(adapted_timbre, adapted_model_or_None, meta)``.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"

    g_rng = torch.Generator(device="cpu")
    g_rng.manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))

    with torch.inference_mode(False):
        work_model = copy.deepcopy(model).to(device) if use_film_lora else model
        prev_training = work_model.training
        prev_req_grad = [p.requires_grad for p in work_model.parameters()]
        prev_jitter = getattr(work_model, "_ft_f0_jitter_prob", 0.0)
        prev_jitter_st = getattr(work_model, "_ft_f0_jitter_semitones", 12.0)
        prev_src_drop = getattr(work_model, "_ft_src_mag_drop_prob", 0.0)

        for p in work_model.parameters():
            p.requires_grad_(False)

        g_ref = init_timbre[0].detach().clone().to(device=device, dtype=torch.float32)
        p_ref = init_timbre[1].detach().clone().to(device=device, dtype=torch.float32)
        g_opt = nn.Parameter(g_ref.clone())
        p_opt = nn.Parameter(p_ref.clone())
        param_groups: List[Dict[str, Any]] = [{"params": [g_opt, p_opt], "lr": float(lr)}]

        lora_params: List[nn.Parameter] = []
        if use_film_lora:
            lora_params = _inject_film_lora(work_model, rank=int(lora_rank))
            param_groups.append({"params": lora_params, "lr": float(lr_lora)})

        n_trainable = g_opt.numel() + p_opt.numel() + sum(p.numel() for p in lora_params)

        c100, f0, vuv, e_db, hf_db = ref_feats
        T_tot = int(len(f0))
        hop = int(work_model.config.hop_in)
        need_samples = T_tot * hop
        wav_np = np.asarray(ref_wav, dtype=np.float32).reshape(-1)
        if len(wav_np) < need_samples:
            wav_np = np.pad(wav_np, (0, need_samples - len(wav_np)))
        else:
            wav_np = wav_np[:need_samples]

        wav_t = torch.from_numpy(wav_np).to(device=device, dtype=torch.float32)
        c_t = torch.from_numpy(np.asarray(c100, dtype=np.float32)).to(device=device)
        f0_t = torch.from_numpy(np.asarray(f0, dtype=np.float32)).to(device=device)
        vuv_t = torch.from_numpy(np.asarray(vuv, dtype=np.float32)).to(device=device)
        e_t = torch.from_numpy(np.asarray(e_db, dtype=np.float32)).to(device=device)
        hf_t = torch.from_numpy(np.asarray(hf_db, dtype=np.float32)).to(device=device)

        work_model.eval()
        with torch.no_grad():
            z_full = work_model.encode_content(c_t.unsqueeze(0))[0].detach().clone()

        loss_fn = HSVCLoss(sr=int(work_model.config.sample_rate), hop_in=hop).to(device)
        opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=float(lr) * 0.05)

        work_model.train()
        work_model._ft_f0_jitter_prob = 0.30
        work_model._ft_f0_jitter_semitones = 4.0
        work_model._ft_src_mag_drop_prob = 0.20

        crop_len = max(8, min(int(crop_frames), T_tot))
        max_start = max(1, T_tot - crop_len + 1)
        valid_starts = [
            s for s in range(max_start) if float(np.mean(e_db[s : s + crop_len] > -50.0)) > 0.35
        ]
        if not valid_starts:
            valid_starts = list(range(max_start))
        valid_starts_arr = np.asarray(valid_starts, dtype=np.int64)
        eff_bs = max(1, int(batch_size))
        sid_b = torch.zeros(eff_bs, dtype=torch.long, device=device)

        last_loss = 0.0
        try:
            with torch.enable_grad():
                for _ in range(int(steps)):
                    starts = np_rng.choice(valid_starts_arr, size=eff_bs, replace=True)
                    zb = torch.stack([z_full[s : s + crop_len] for s in starts], dim=0)
                    f0b = torch.stack([f0_t[s : s + crop_len] for s in starts], dim=0)
                    vuvb = torch.stack([vuv_t[s : s + crop_len] for s in starts], dim=0)
                    eb = torch.stack([e_t[s : s + crop_len] for s in starts], dim=0)
                    hfb = torch.stack([hf_t[s : s + crop_len] for s in starts], dim=0)
                    yb = torch.stack([wav_t[s * hop : (s + crop_len) * hop] for s in starts], dim=0).unsqueeze(1)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        ref_t = (g_opt.expand(eff_bs, -1), p_opt.expand(eff_bs, -1, -1))
                        y_hat, _ = work_model.decode_from_content(
                            zb, f0b, vuvb, eb, hfb, sid_b, ref_timbre=ref_t, reduce_artifacts=False
                        )
                        losses = loss_fn(yb, y_hat, energy_db=eb)
                        loss_recon = (
                            45.0 * losses["mel"]
                            + 2.0 * losses["stft_mag"]
                            + 2.0 * losses["stft_sc"]
                            + 5.0 * losses["delta"]
                            + 2.0 * losses["rms"]
                            + 10.0 * losses["silence"]
                        )
                        loss_anchor = float(timbre_anchor) * (
                            (g_opt - g_ref).pow(2).mean() + (p_opt - p_ref).pow(2).mean()
                        )
                        if lora_params:
                            loss_anchor = loss_anchor + float(lora_decay) * sum(p.pow(2).mean() for p in lora_params)
                        loss = loss_recon + loss_anchor

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([g_opt, p_opt] + lora_params, 1.5)
                    opt.step()
                    sched.step()
                    last_loss = float(loss.detach().item())
        finally:
            work_model._ft_f0_jitter_prob = prev_jitter
            work_model._ft_f0_jitter_semitones = prev_jitter_st
            work_model._ft_src_mag_drop_prob = prev_src_drop
            if not use_film_lora:
                for p, req in zip(work_model.parameters(), prev_req_grad):
                    p.requires_grad_(req)
                work_model.train(prev_training)

        adapted_timbre = (g_opt.detach().clone(), p_opt.detach().clone())
        adapted_model: Optional[HSVCGenerator] = None
        if use_film_lora:
            _merge_film_lora(work_model)
            work_model.inject_reference_timbre(adapted_timbre[0], adapted_timbre[1], sid=0)
            work_model.eval()
            for p in work_model.parameters():
                p.requires_grad_(False)
            adapted_model = work_model

    meta = {
        "steps": int(steps),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "trainable_params": int(n_trainable),
        "use_film_lora": bool(use_film_lora),
        "lora_rank": int(lora_rank) if use_film_lora else 0,
        "final_loss": round(last_loss, 4),
    }
    return adapted_timbre, adapted_model, meta
