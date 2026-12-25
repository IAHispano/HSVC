"""Hybrid Matcha-HSVC: Multilingual MAS + Style-Prompted OT-CFM TTS for HSVC 48 kHz Voices."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvc.tts.mas import (
    build_alignment_from_durations,
    monotonic_alignment_search,
    sequence_mask,
)
from hsvc.tts.text import BYTE_OFFSET, SUPPORTED_LANGUAGES, VOCAB_SIZE


@dataclass
class HSVCTTSConfig:
    """Architecture configuration for ``HSVCTTS``.

    Predicts 50 Hz ``[z_content (256-d), rel_log_f0, vuv_conf, energy_norm, hf_energy_norm]``
    (260 dims total) directly compatible with ``HSVCGenerator.decode_from_content``.
    """

    vocab_size: int = VOCAB_SIZE
    num_languages: int = len(SUPPORTED_LANGUAGES)
    content_dim: int = 256
    prosody_dim: int = 4
    text_dim: int = 256
    text_layers: int = 6
    text_heads: int = 4
    style_dim: int = 256
    cfm_dim: int = 384
    cfm_layers: int = 6
    cfm_heads: int = 6
    dropout: float = 0.1
    sigma_min: float = 1e-4
    cfg_drop_prob: float = 0.10
    frame_rate_hz: int = 50

    @property
    def target_dim(self) -> int:
        return int(self.content_dim) + int(self.prosody_dim)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HSVCTTSConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "HSVCTTSConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal embedding for either sequence positions or continuous flow time ``t in [0, 1]``."""

    def __init__(self, dim: int, scale: float = 1.0):
        super().__init__()
        self.dim = int(dim)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1))
        )
        args = x.float().unsqueeze(-1) * self.scale * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ConformerEncoderBlock(nn.Module):
    """Lightweight Transformer + depthwise-conv text/phoneme encoder block."""

    def __init__(self, dim: int, heads: int = 4, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_conv = nn.LayerNorm(dim, eps=1e-6)
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.pw = nn.Conv1d(dim, dim * 2, 1)
        self.pw_out = nn.Conv1d(dim, dim, 1)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(attn_out)

        hc = self.norm_conv(x).transpose(1, 2)
        hc = self.dw(hc)
        a, b = self.pw(hc).chunk(2, dim=1)
        hc = self.pw_out(F.silu(a) * b).transpose(1, 2)
        x = x + self.drop(hc)
        x = x + self.ffn(self.norm2(x))
        return x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)


class StylePromptEncoder(nn.Module):
    """Extracts a global speaking-style / cadence / intonation vector from a 3-10 s reference clip.

    Takes 50 Hz ``[z_content (256-d), rel_log_f0, vuv_conf, energy_norm, hf_energy_norm]``
    and pools attentive mean + std into ``style_dim``. Completely decoupled from HSVC timbre
    (which ``HSVCReferenceEncoder`` or fine-tuned ``sid`` handles at 48 kHz).
    """

    def __init__(self, target_dim: int = 260, style_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(target_dim, style_dim, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(style_dim, style_dim, kernel_size=5, dilation=2, padding=4),
            nn.SiLU(),
            nn.Conv1d(style_dim, style_dim, kernel_size=1),
        )
        self.attn_score = nn.Conv1d(style_dim, 1, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Linear(style_dim * 2, style_dim),
            nn.LayerNorm(style_dim, eps=1e-6),
            nn.SiLU(),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, ref_latents: torch.Tensor, ref_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode ``ref_latents [B, T_ref, target_dim]`` into ``style_emb [B, style_dim]``."""
        h = self.net(ref_latents.transpose(1, 2))  # [B, C, T]
        scores = self.attn_score(h).squeeze(1)  # [B, T]
        if ref_mask is not None:
            scores = scores.masked_fill(~ref_mask, -1e4)
        w = F.softmax(scores, dim=-1).unsqueeze(1)  # [B, 1, T]
        mean = (h * w).sum(dim=-1)
        var = (((h - mean.unsqueeze(-1)) ** 2) * w).sum(dim=-1)
        std = torch.sqrt(var + 1e-5)
        return self.proj(torch.cat([mean, std], dim=-1))


class DurationPredictor(nn.Module):
    """Style- and language-conditioned log-duration predictor."""

    def __init__(self, text_dim: int = 256, cond_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.cond_proj = nn.Linear(cond_dim, text_dim)
        self.conv1 = nn.Conv1d(text_dim, text_dim, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(text_dim, eps=1e-6)
        self.conv2 = nn.Conv1d(text_dim, text_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(text_dim, eps=1e-6)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(text_dim, 1)

    def forward(self, h_text: torch.Tensor, cond: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        """Predict ``log(1 + duration_frames)`` of shape ``[B, T_x]``."""
        h = h_text + self.cond_proj(cond).unsqueeze(1)
        h = h.masked_fill(~x_mask.unsqueeze(-1), 0.0)
        h = self.drop(F.silu(self.norm1(self.conv1(h.transpose(1, 2)).transpose(1, 2))))
        h = h.masked_fill(~x_mask.unsqueeze(-1), 0.0)
        h = self.drop(F.silu(self.norm2(self.conv2(h.transpose(1, 2)).transpose(1, 2))))
        h = h.masked_fill(~x_mask.unsqueeze(-1), 0.0)
        return self.out(h).squeeze(-1) * x_mask.float()


class CFMBlock(nn.Module):
    """AdaLN-conditioned ConvNeXt + Self-Attention block for 50 Hz OT-CFM velocity estimation."""

    def __init__(self, dim: int, cond_dim: int, heads: int = 6, kernel_size: int = 7, dilation: int = 1, use_attn: bool = False):
        super().__init__()
        self.use_attn = bool(use_attn)
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=(kernel_size - 1) * dilation // 2, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.adaln = nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.pw1 = nn.Linear(dim, dim * 4)
        self.pw2 = nn.Linear(dim * 2, dim)
        self.gamma = nn.Parameter(torch.full((1, 1, dim), 0.5))

        if self.use_attn:
            self.attn_norm = nn.LayerNorm(dim, eps=1e-6)
            self.attn = nn.MultiheadAttention(dim, heads, dropout=0.05, batch_first=True)
            self.attn_gamma = nn.Parameter(torch.full((1, 1, dim), 0.5))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], valid_mask: [B, T] bool
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        scale, shift = self.adaln(cond).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        a, b = self.pw1(h).chunk(2, dim=-1)
        h = self.pw2(F.silu(a) * b)
        x = x + self.gamma * h
        x = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        if self.use_attn:
            ha = self.attn_norm(x)
            ao, _ = self.attn(ha, ha, ha, key_padding_mask=~valid_mask, need_weights=False)
            x = x + self.attn_gamma * ao
            x = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return x


class OTCFMVelocityNet(nn.Module):
    """Predicts OT-CFM velocity ``v_theta(x_t, t | mu_prior, cond)`` at 50 Hz."""

    def __init__(self, target_dim: int, hidden_dim: int, cond_dim: int, n_layers: int = 6, heads: int = 6):
        super().__init__()
        self.time_emb = SinusoidalPosEmb(cond_dim, scale=1000.0)
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_proj = nn.Linear(target_dim * 2, hidden_dim)
        dilations = [1, 2, 4, 1, 2, 4, 1, 2][:n_layers]
        self.blocks = nn.ModuleList(
            [
                CFMBlock(
                    hidden_dim,
                    cond_dim,
                    heads=heads,
                    kernel_size=7,
                    dilation=dilations[i],
                    use_attn=(i % 2 == 1),
                )
                for i in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, target_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        mu_prior: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        t_cond = self.time_mlp(self.time_emb(t)) + cond
        h = self.in_proj(torch.cat([x_t, mu_prior], dim=-1))
        h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        for blk in self.blocks:
            h = blk(h, t_cond, valid_mask)
        return self.out_proj(self.out_norm(h)) * valid_mask.unsqueeze(-1).float()


class HSVCTTS(nn.Module):
    """Multilingual Flow-Matching TTS frontend targeting HSVC's 256-d ``z_content`` + 4 prosody channels."""

    def __init__(self, config: Optional[HSVCTTSConfig] = None):
        super().__init__()
        self.config = config or HSVCTTSConfig()
        self.package_metadata: Dict[str, Any] = {}
        c = self.config

        self.token_emb = nn.Embedding(c.vocab_size, c.text_dim, padding_idx=0)
        self.lang_emb = nn.Embedding(c.num_languages, c.style_dim)
        self.text_pos = SinusoidalPosEmb(c.text_dim, scale=1.0)
        self.text_lang_proj = nn.Linear(c.style_dim, c.text_dim)

        self.text_encoder = nn.ModuleList(
            [ConformerEncoderBlock(c.text_dim, heads=c.text_heads, dropout=c.dropout) for _ in range(c.text_layers)]
        )
        self.text_norm = nn.LayerNorm(c.text_dim, eps=1e-6)
        self.prior_proj = nn.Linear(c.text_dim, c.target_dim)

        self.style_encoder = StylePromptEncoder(target_dim=c.target_dim, style_dim=c.style_dim)
        self.duration_predictor = DurationPredictor(text_dim=c.text_dim, cond_dim=c.style_dim, dropout=c.dropout)
        self.velocity_net = OTCFMVelocityNet(
            target_dim=c.target_dim,
            hidden_dim=c.cfm_dim,
            cond_dim=c.style_dim,
            n_layers=c.cfm_layers,
            heads=c.cfm_heads,
        )
        # Per-dimension latent standardization buffers (identity by default; call set_latent_stats before training)
        self.register_buffer("latent_mean", torch.zeros(c.target_dim, dtype=torch.float32))
        self.register_buffer("latent_std", torch.ones(c.target_dim, dtype=torch.float32))

    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor, min_std: float = 0.05) -> None:
        """Store per-dimension dataset mean/std for unit-variance OT-CFM & MAS."""
        self.latent_mean.copy_(mean.detach().to(device=self.latent_mean.device, dtype=torch.float32).view(-1))
        self.latent_std.copy_(std.detach().to(device=self.latent_std.device, dtype=torch.float32).view(-1).clamp_min(min_std))

    def normalize_latents(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.latent_mean.to(dtype=x.dtype)) / self.latent_std.to(dtype=x.dtype)

    def denormalize_latents(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.latent_std.to(dtype=x.dtype) + self.latent_mean.to(dtype=x.dtype)

    def encode_text(self, tokens: torch.Tensor, x_lengths: torch.Tensor, lang_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T_x = tokens.shape
        x_mask = sequence_mask(x_lengths, T_x)
        pos = torch.arange(T_x, device=tokens.device)
        lang_v = self.lang_emb(lang_ids)  # [B, style_dim]
        h = self.token_emb(tokens) * math.sqrt(self.config.text_dim)
        h = h + self.text_pos(pos).unsqueeze(0).to(h.dtype) + self.text_lang_proj(lang_v).unsqueeze(1)
        h = h.masked_fill(~x_mask.unsqueeze(-1), 0.0)
        for blk in self.text_encoder:
            h = blk(h, ~x_mask)
        h = self.text_norm(h) * x_mask.unsqueeze(-1).float()
        mu_x = self.prior_proj(h) * x_mask.unsqueeze(-1).float()
        return h, mu_x, lang_v

    def compute_loss(
        self,
        tokens: torch.Tensor,
        x_lengths: torch.Tensor,
        lang_ids: torch.Tensor,
        target_latents: torch.Tensor,
        y_lengths: torch.Tensor,
        ref_latents: Optional[torch.Tensor] = None,
        ref_lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute joint MAS + duration + prior + prior-centered OT-CFM training losses."""
        c = self.config
        B, T_y, D = target_latents.shape
        T_x = tokens.shape[1]
        x_mask = sequence_mask(x_lengths, T_x)
        y_mask = sequence_mask(y_lengths, T_y)
        target_norm = self.normalize_latents(target_latents) * y_mask.unsqueeze(-1).float()

        h_text, mu_x, lang_v = self.encode_text(tokens, x_lengths, lang_ids)

        if ref_latents is not None:
            ref_mask = sequence_mask(ref_lengths, ref_latents.shape[1]) if ref_lengths is not None else None
            ref_norm = self.normalize_latents(ref_latents)
            if ref_mask is not None:
                ref_norm = ref_norm * ref_mask.unsqueeze(-1).float()
            style_v = self.style_encoder(ref_norm, ref_mask)
        else:
            style_v = torch.zeros_like(lang_v)

        cond = lang_v + style_v

        # 1. Exact Monotonic Alignment Search (aligns text prior mu_x to standardized target_norm)
        attn, target_dur = monotonic_alignment_search(mu_x.detach(), target_norm.detach(), x_lengths, y_lengths)
        # Upsample prior means to 50 Hz acoustic frame grid: [B, T_y, D]
        mu_y = torch.bmm(attn.transpose(1, 2), mu_x)

        # 2. Log-duration loss (MSE on log(1 + dur))
        pred_log_dur = self.duration_predictor(h_text.detach(), cond, x_mask)
        tgt_log_dur = torch.log1p(target_dur.clamp_min(0.0))
        loss_dur = ((pred_log_dur - tgt_log_dur).pow(2) * x_mask.float()).sum() / x_mask.float().sum().clamp_min(1.0)

        # 3. Prior matching loss (guides MAS alignment & stabilizes prior-centered OT-CFM)
        y_m_f = y_mask.unsqueeze(-1).float()
        loss_prior = ((mu_y - target_norm).pow(2) * y_m_f).sum() / (y_m_f.sum() * D).clamp_min(1.0)

        # 4. Standard CFG-consistent OT-CFM loss (x0 ~ N(0, I) -> x1 = standardized target)
        t = torch.rand(B, device=target_norm.device, dtype=torch.float32)
        x0 = torch.randn_like(target_norm)
        x1 = target_norm
        t_view = t.view(B, 1, 1)
        x_t = (1.0 - (1.0 - c.sigma_min) * t_view) * x0 + t_view * x1
        target_v = x1 - (1.0 - c.sigma_min) * x0

        # Random CFG dropout (zero out mu_prior & cond for p=cfg_drop_prob samples)
        if self.training and c.cfg_drop_prob > 0.0:
            keep = (torch.rand(B, device=target_norm.device) >= c.cfg_drop_prob).float()
            mu_cfm = mu_y.detach() * keep.view(B, 1, 1)
            cond_cfm = cond * keep.view(B, 1)
        else:
            mu_cfm = mu_y.detach()
            cond_cfm = cond

        pred_v = self.velocity_net(x_t, mu_cfm, t, cond_cfm, y_mask)

        # Upweight the 4 prosody channels (F0, VUV, energy_db, hf_energy_db) so pitch/silence stay razor-sharp
        ch_w = torch.ones(D, device=target_norm.device, dtype=torch.float32)
        ch_w[c.content_dim :] = 6.0
        sq_err = (pred_v - target_v).pow(2) * ch_w.view(1, 1, D) * y_m_f
        loss_cfm = sq_err.sum() / (y_m_f.sum() * ch_w.sum()).clamp_min(1.0)

        total = loss_cfm + 0.5 * loss_prior + 1.0 * loss_dur
        return {
            "total": total,
            "cfm": loss_cfm,
            "prior": loss_prior,
            "dur": loss_dur,
        }

    @torch.inference_mode()
    def synthesize_latents(
        self,
        tokens: torch.Tensor,
        lang_ids: torch.Tensor,
        x_lengths: Optional[torch.Tensor] = None,
        ref_latents: Optional[torch.Tensor] = None,
        ref_lengths: Optional[torch.Tensor] = None,
        n_steps: int = 8,
        cfg_scale: float = 1.5,
        length_scale: float = 1.0,
        temperature: float = 0.40,
        space_scale: float = 0.30,
        trailing_silence_frames: int = 6,
        sway_coef: float = 0.0,
        solver: str = "midpoint",
        batched_cfg: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Generate 50 Hz ``(z_content, rel_log_f0, vuv, energy_db, hf_energy_db)`` via OT-CFM ODE."""
        c = self.config
        B, T_x = tokens.shape
        if solver not in ("midpoint", "euler"):
            raise ValueError(f"Unsupported ODE solver '{solver}'; expected 'midpoint' or 'euler'.")
        if x_lengths is None:
            x_lengths = (tokens != 0).sum(dim=1).clamp_min(1)
        x_mask = sequence_mask(x_lengths, T_x)

        h_text, mu_x, lang_v = self.encode_text(tokens, x_lengths, lang_ids)
        if ref_latents is not None:
            ref_mask = sequence_mask(ref_lengths, ref_latents.shape[1]) if ref_lengths is not None else None
            ref_norm = self.normalize_latents(ref_latents)
            if ref_mask is not None:
                ref_norm = ref_norm * ref_mask.unsqueeze(-1).float()
            style_v = self.style_encoder(ref_norm, ref_mask)
        else:
            style_v = torch.zeros_like(lang_v)
        cond = lang_v + style_v

        pred_log_dur = self.duration_predictor(h_text, cond, x_mask)
        raw_dur = torch.expm1(pred_log_dur.clamp(0.0, 5.5)) * float(length_scale)
        # Scale down inter-word space tokens and use cumulative rounding so coarticulated words
        # flow naturally (e.g. "cuarenta y ocho") without forced micro-pauses on every space.
        is_space = tokens == (BYTE_OFFSET + ord(" "))
        raw_dur = torch.where(is_space, raw_dur * float(space_scale), raw_dur) * x_mask.float()
        cum = torch.cumsum(raw_dur, dim=1).round()
        dur = torch.cat([cum[:, :1], cum[:, 1:] - cum[:, :-1]], dim=1).clamp_min(0.0)
        # Ensure non-space valid tokens keep at least 1 frame when raw_dur >= 0.35
        keep_min = x_mask & (~is_space) & (raw_dur >= 0.35)
        dur = torch.where(keep_min, dur.clamp_min(1.0), dur) * x_mask.float()
        attn, y_lengths = build_alignment_from_durations(dur, x_mask)
        T_y = int(y_lengths.max().item())
        y_mask = sequence_mask(y_lengths, T_y)

        mu_y = torch.bmm(attn.transpose(1, 2), mu_x)  # [B, T_y, D]
        x = (float(temperature) * torch.randn_like(mu_y)).masked_fill(~y_mask.unsqueeze(-1), 0.0)

        # Uniform or Sway (F5-TTS) ODE time schedule in [0, 1]
        steps_n = max(1, int(n_steps))
        u = torch.linspace(0.0, 1.0, steps_n + 1, device=tokens.device, dtype=torch.float32)
        if sway_coef != 0.0:
            ts = u + float(sway_coef) * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
            ts[0] = 0.0
            ts[-1] = 1.0
        else:
            ts = u

        zeros_mu = torch.zeros_like(mu_y)
        zeros_cond = torch.zeros_like(cond)
        use_batched = bool(batched_cfg and cfg_scale != 1.0)
        if use_batched:
            mu_cat = torch.cat([mu_y, zeros_mu], dim=0)
            cond_cat = torch.cat([cond, zeros_cond], dim=0)
            mask_cat = torch.cat([y_mask, y_mask], dim=0)

        def _vel(x_in: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
            if cfg_scale == 1.0:
                return self.velocity_net(x_in, mu_y, t_scalar.expand(B), cond, y_mask)
            if use_batched:
                x_cat = torch.cat([x_in, x_in], dim=0)
                v_both = self.velocity_net(x_cat, mu_cat, t_scalar.expand(2 * B), cond_cat, mask_cat)
                v_c, v_u = v_both[:B], v_both[B:]
                return v_u + float(cfg_scale) * (v_c - v_u)
            t_b = t_scalar.expand(B)
            v_c = self.velocity_net(x_in, mu_y, t_b, cond, y_mask)
            v_u = self.velocity_net(x_in, zeros_mu, t_b, zeros_cond, y_mask)
            return v_u + float(cfg_scale) * (v_c - v_u)

        for step in range(steps_n):
            t0 = ts[step]
            t1 = ts[step + 1]
            dt = t1 - t0
            if solver == "euler":
                v0 = _vel(x, t0)
                x = (x + dt * v0).masked_fill(~y_mask.unsqueeze(-1), 0.0)
            else:
                # Midpoint (RK2) ODE integration for crisp formants & smooth trajectories
                t_mid = 0.5 * (t0 + t1)
                v0 = _vel(x, t0)
                x_mid = (x + 0.5 * dt * v0).masked_fill(~y_mask.unsqueeze(-1), 0.0)
                v_mid = _vel(x_mid, t_mid)
                x = (x + dt * v_mid).masked_fill(~y_mask.unsqueeze(-1), 0.0)

        # Denormalize back to raw HSVC latent space before splitting into z_content + prosody
        x = self.denormalize_latents(x)

        # Append clean trailing silence frames (50 Hz -> 120 ms at trailing_silence_frames=6)
        # so HSVC's triple energy gate naturally decays to < -75 dBFS with zero abrupt cut!
        z_50 = x[:, :, : c.content_dim]
        p_50 = x[:, :, c.content_dim :]
        rel_log_f0 = p_50[:, :, 0].clamp(-2.0, 2.0)
        vuv_conf = p_50[:, :, 1].clamp(0.0, 1.0)
        energy_db = (p_50[:, :, 2].clamp(0.0, 1.0) * 80.0) - 80.0
        hf_energy_db = (p_50[:, :, 3].clamp(0.0, 1.0) * 80.0) - 80.0

        if trailing_silence_frames > 0:
            pad_z = torch.zeros(B, trailing_silence_frames, c.content_dim, device=tokens.device, dtype=z_50.dtype)
            pad_zero = torch.zeros(B, trailing_silence_frames, device=tokens.device, dtype=rel_log_f0.dtype)
            pad_sil = torch.full((B, trailing_silence_frames), -85.0, device=tokens.device, dtype=energy_db.dtype)
            z_50 = torch.cat([z_50, pad_z], dim=1)
            rel_log_f0 = torch.cat([rel_log_f0, pad_zero], dim=1)
            vuv_conf = torch.cat([vuv_conf, pad_zero], dim=1)
            energy_db = torch.cat([energy_db, pad_sil], dim=1)
            hf_energy_db = torch.cat([hf_energy_db, pad_sil], dim=1)
            y_lengths = y_lengths + trailing_silence_frames

        return {
            "z_content_50hz": z_50,
            "rel_log_f0_50hz": rel_log_f0,
            "vuv_50hz": vuv_conf,
            "energy_db_50hz": energy_db,
            "hf_energy_db_50hz": hf_energy_db,
            "durations": dur,
            "y_lengths_50hz": y_lengths,
        }

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def export_package(self, path: Union[str, Path], fp16: bool = False, metadata: Optional[Dict[str, Any]] = None) -> None:
        weights = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            weights[k] = t
        pkg: Dict[str, Any] = {
            "architecture": "hsvc_tts",
            "version": "1.0",
            "config": self.config.to_dict(),
            "weight": weights,
        }
        combined_metadata = self.package_metadata | (metadata or {})
        if combined_metadata:
            pkg["metadata"] = combined_metadata
        torch.save(pkg, str(path))

    @classmethod
    def from_package(cls, path: Union[str, Path], device: str = "cpu") -> "HSVCTTS":
        pkg = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(pkg, dict) or pkg.get("architecture") != "hsvc_tts":
            raise ValueError(f"Not a valid hsvc_tts package: {path}")
        cfg = HSVCTTSConfig.from_dict(pkg["config"])
        model = cls(cfg)
        state = {k: v.float() if v.is_floating_point() else v for k, v in pkg["weight"].items()}
        model.load_state_dict(state, strict=True)
        model.package_metadata = pkg.get("metadata") or {}
        return model.to(device).eval()
