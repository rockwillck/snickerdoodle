"""Snickerdoodle v4 Models: Single-Voice 24h Studio Foundation + Matcha-Style Prior-Anchored Residual Flow U-Net.

100% AMD XDNA 2 NPU-native (`Conv2d k<=9, dilation=1, ReLU, FiLM2D, GlobalAttn2DNPU, Resize nearest`).
Zero multi-speaker averaging, built-in dropout (0.10-0.12) for rock-solid unseen-sentence generalization,
and Matcha-TTS data-dependent prior flow (`x_0 = mu + 0.5*eps -> mel_1`) eliminating all trajectory warble.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from snickerdoodle.models import AcousticVocosNet, ConvNeXt2DNPUBlock, FiLM2D, GlobalAttn2DNPU, MicroDirector
from snickerdoodle.models_v3 import (
    MEL_MEAN,
    MEL_STD,
    TIME_EMB_DIM,
    denormalize_mel,
    normalize_mel,
    sinusoidal_time_emb_np,
    sinusoidal_time_emb_torch,
)


class ConvNeXt2DDropBlock(nn.Module):
    """NPU-exact ConvNeXt2DNPUBlock with training-only Dropout2d (identity at eval/export!)."""

    def __init__(self, dim: int, k: int = 7, mult: int = 3, dropout: float = 0.12):
        super().__init__()
        self.blk = ConvNeXt2DNPUBlock(dim, k=k, mult=mult, dilation=1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return self.blk(x)
        return x + self.drop(self.blk(x) - x)


class TextProsodyEncoderV4(nn.Module):
    """Graph 2A v4 (~3.1M params): Regularized single-voice text + MicroDirector encoder."""

    def __init__(self, vocab_size: int, dim: int = 192, depth: int = 6, ctrl_dim: int = 4, z_dim: int = 8, dropout: float = 0.12):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(vocab_size, dim)
        self.in_proj = nn.Conv2d(dim + ctrl_dim + z_dim, dim, kernel_size=(1, 1))
        self.blocks = nn.ModuleList(
            [ConvNeXt2DDropBlock(dim, k=5 if i % 2 == 0 else 7, mult=3, dropout=dropout) for i in range(depth)]
        )
        self.attns = nn.ModuleDict(
            {
                "2": GlobalAttn2DNPU(dim, heads=4),
                "5": GlobalAttn2DNPU(dim, heads=4),
            }
        )
        self.dur_head = nn.Conv2d(dim, 1, kernel_size=(1, 1))
        self.hidden_head = nn.Conv2d(dim, dim, kernel_size=(1, 1))

    def forward_emb(
        self,
        tok_emb: torch.Tensor,  # [B, 192, 1, T_tok]
        z_dur: torch.Tensor,    # [B, 8, 1, T_tok]
        ctrl: torch.Tensor,     # [B, 4, 1, T_tok]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_proj(torch.cat([tok_emb, ctrl, z_dur], dim=1))
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if str(i) in self.attns:
                x = self.attns[str(i)](x)
        log_dur = self.dur_head(x)
        tok_h = self.hidden_head(x)
        return log_dur, tok_h

    def forward(
        self,
        tok_ids: torch.Tensor,
        z_dur: torch.Tensor | None = None,
        ctrl: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = tok_ids.shape
        tok_emb = self.emb(tok_ids).transpose(1, 2).unsqueeze(2)
        if z_dur is None:
            z_dur = torch.zeros(B, 8, 1, T, device=tok_ids.device, dtype=tok_emb.dtype)
        if ctrl is None:
            ctrl = torch.zeros(B, 4, 1, T, device=tok_ids.device, dtype=tok_emb.dtype)
        log_dur, tok_h = self.forward_emb(tok_emb, z_dur, ctrl)
        return log_dur, tok_h, tok_emb


class PriorProsodyNetV4(nn.Module):
    """Graph 2B-1 v4 (~5.8M params): Multi-Scale 1D U-Net + 2x GlobalAttn -> (prosody, rock-solid mel_prior mu).

    100% XDNA 2 NPU-native (`T -> T/2 -> T/4 -> T/2 -> T`, T divisible by 4; static T=640 for NPU!).
    """

    def __init__(self, in_dim: int = 192, ctrl_dim: int = 4, n_mels: int = 80, dropout: float = 0.12):
        super().__init__()
        c1, c2, c3 = 224, 288, 352
        self.in_proj = nn.Conv2d(in_dim + 2 + ctrl_dim, c1, kernel_size=(1, 1))

        # Level 1 (T)
        self.e1 = nn.Sequential(
            ConvNeXt2DDropBlock(c1, k=7, mult=3, dropout=dropout),
            ConvNeXt2DDropBlock(c1, k=9, mult=3, dropout=dropout),
        )
        # Level 2 (T/2)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.e2 = nn.Sequential(
            ConvNeXt2DDropBlock(c2, k=7, mult=3, dropout=dropout),
            ConvNeXt2DDropBlock(c2, k=7, mult=3, dropout=dropout),
        )
        # Bottleneck (T/4) with 2x GlobalAttn2DNPU (sees the ENTIRE 6.4s sentence!)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.bot1 = ConvNeXt2DDropBlock(c3, k=5, mult=3, dropout=dropout)
        self.attn1 = GlobalAttn2DNPU(c3, heads=4)
        self.bot2 = ConvNeXt2DDropBlock(c3, k=5, mult=3, dropout=dropout)
        self.attn2 = GlobalAttn2DNPU(c3, heads=4)

        # Decoder Level 2 (T/2)
        self.up2_proj = nn.Conv2d(c3 + c2, c2, kernel_size=(1, 1))
        self.d2 = ConvNeXt2DDropBlock(c2, k=7, mult=3, dropout=dropout)
        # Decoder Level 1 (T)
        self.up1_proj = nn.Conv2d(c2 + c1, c1, kernel_size=(1, 1))
        self.d1 = nn.Sequential(
            ConvNeXt2DDropBlock(c1, k=7, mult=3, dropout=dropout),
            ConvNeXt2DDropBlock(c1, k=9, mult=3, dropout=dropout),
        )

        self.prosody_head = nn.Conv2d(c1, 4, kernel_size=(1, 1))
        self.mu_head = nn.Conv2d(c1, n_mels, kernel_size=(1, 1))

    def forward(
        self,
        frame_hidden: torch.Tensor,  # [B, 192, 1, T]
        pos_ramp: torch.Tensor,      # [B, 2, 1, T]
        ctrl_frame: torch.Tensor,    # [B, 4, 1, T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = self.in_proj(torch.cat([frame_hidden, pos_ramp, ctrl_frame], dim=1))
        e1 = self.e1(x0)
        e2 = self.e2(F.relu(self.down1(e1), inplace=True))
        b = F.relu(self.down2(e2), inplace=True)
        b = self.attn1(self.bot1(b))
        b = self.attn2(self.bot2(b))

        u2 = F.interpolate(b, scale_factor=(1.0, 2.0), mode="nearest")
        d2 = self.d2(F.relu(self.up2_proj(torch.cat([u2, e2], dim=1)), inplace=True))
        u1 = F.interpolate(d2, scale_factor=(1.0, 2.0), mode="nearest")
        d1 = self.d1(F.relu(self.up1_proj(torch.cat([u1, e1], dim=1)), inplace=True))

        pro_raw = self.prosody_head(d1)  # [B, 4, 1, T]
        mu_norm = self.mu_head(d1)       # [B, 80, 1, T] normalized base mel prior
        return pro_raw, mu_norm


class ResidualFlowUNetV4(nn.Module):
    """Graph 2B-2 v4 (~6.9M params): Matcha-TTS Prior-Anchored Multi-Scale 1D U-Net Flow Field.

    Flows from data-dependent prior `x_0 = mu_norm + sigma * eps` -> `mel_norm` in 4-6 steps!
    Uses multi-scale U-Net (`T -> T/2 -> T/4 -> T/2 -> T`) + GlobalAttn2DNPU + FiLM2D(t_emb).
    """

    def __init__(
        self,
        n_mels: int = 80,
        hidden_dim: int = 192,
        time_dim: int = TIME_EMB_DIM,
        ctrl_dim: int = 4,
        dropout: float = 0.10,
    ):
        super().__init__()
        c1, c2, c3 = 256, 320, 384
        # Input: x_t(80) + mu_norm(80) + frame_hidden(192) + pos_ramp(2) + prosody(4) + ctrl_frame(4) = 362
        self.in_proj = nn.Conv2d(n_mels * 2 + hidden_dim + 2 + 4 + ctrl_dim, c1, kernel_size=(1, 1))

        self.e1_a = ConvNeXt2DDropBlock(c1, k=7, mult=3, dropout=dropout)
        self.f1_a = FiLM2D(time_dim, c1)
        self.e1_b = ConvNeXt2DDropBlock(c1, k=9, mult=3, dropout=dropout)

        self.down1 = nn.Conv2d(c1, c2, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.e2_a = ConvNeXt2DDropBlock(c2, k=7, mult=3, dropout=dropout)
        self.f2_a = FiLM2D(time_dim, c2)

        self.down2 = nn.Conv2d(c2, c3, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
        self.bot_a = ConvNeXt2DDropBlock(c3, k=5, mult=3, dropout=dropout)
        self.fbot = FiLM2D(time_dim, c3)
        self.attn = GlobalAttn2DNPU(c3, heads=4)
        self.bot_b = ConvNeXt2DDropBlock(c3, k=5, mult=3, dropout=dropout)

        self.up2_proj = nn.Conv2d(c3 + c2, c2, kernel_size=(1, 1))
        self.d2_a = ConvNeXt2DDropBlock(c2, k=7, mult=3, dropout=dropout)
        self.fd2 = FiLM2D(time_dim, c2)

        self.up1_proj = nn.Conv2d(c2 + c1, c1, kernel_size=(1, 1))
        self.d1_a = ConvNeXt2DDropBlock(c1, k=7, mult=3, dropout=dropout)
        self.fd1 = FiLM2D(time_dim, c1)
        self.d1_b = ConvNeXt2DDropBlock(c1, k=9, mult=3, dropout=dropout)

        self.vel_head = nn.Conv2d(c1, n_mels, kernel_size=(1, 1))
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    def forward(
        self,
        x_t: torch.Tensor,           # [B, 80, 1, T]
        mu_norm: torch.Tensor,       # [B, 80, 1, T]
        frame_hidden: torch.Tensor,  # [B, 192, 1, T]
        pos_ramp: torch.Tensor,      # [B, 2, 1, T]
        prosody: torch.Tensor,       # [B, 4, 1, T]
        ctrl_frame: torch.Tensor,    # [B, 4, 1, T]
        t_emb: torch.Tensor,         # [B, 32, 1, T]
    ) -> torch.Tensor:
        t2 = t_emb[:, :, :, ::2]
        t4 = t_emb[:, :, :, ::4]

        x = self.in_proj(torch.cat([x_t, mu_norm, frame_hidden, pos_ramp, prosody, ctrl_frame], dim=1))
        e1 = self.e1_b(self.e1_a(self.f1_a(x, t_emb)))
        e2 = self.e2_a(self.f2_a(F.relu(self.down1(e1), inplace=True), t2))

        b = F.relu(self.down2(e2), inplace=True)
        b = self.bot_b(self.attn(self.bot_a(self.fbot(b, t4))))

        u2 = F.interpolate(b, scale_factor=(1.0, 2.0), mode="nearest")
        d2 = self.d2_a(self.fd2(F.relu(self.up2_proj(torch.cat([u2, e2], dim=1)), inplace=True), t2))
        u1 = F.interpolate(d2, scale_factor=(1.0, 2.0), mode="nearest")
        d1 = self.d1_b(self.d1_a(self.fd1(F.relu(self.up1_proj(torch.cat([u1, e1], dim=1)), inplace=True), t_emb)))
        return self.vel_head(d1)


@torch.no_grad()
def sample_prior_flow_torch(
    flow_net: ResidualFlowUNetV4,
    mu_norm: torch.Tensor,
    frame_hidden: torch.Tensor,
    pos_ramp: torch.Tensor,
    prosody_cond: torch.Tensor,
    ctrl_frame: torch.Tensor,
    steps: int = 6,
    cfg_scale: float = 1.35,
    sigma: float = 0.35,
) -> torch.Tensor:
    """Prior-anchored Matcha-style Euler integration: x_0 = mu_norm + sigma * eps -> mel."""
    B, _, _, T = mu_norm.shape
    device = mu_norm.device
    x = mu_norm + torch.randn_like(mu_norm) * sigma
    dt = 1.0 / steps

    z_fh = torch.zeros_like(frame_hidden)
    z_pr = torch.zeros_like(prosody_cond)
    z_ct = torch.zeros_like(ctrl_frame)

    for s in range(steps):
        t_val = torch.full((B,), s / steps, device=device, dtype=torch.float32)
        t_emb = sinusoidal_time_emb_torch(t_val, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1).expand(B, TIME_EMB_DIM, 1, T)
        vc = flow_net(x, mu_norm, frame_hidden, pos_ramp, prosody_cond, ctrl_frame, t_emb)
        if cfg_scale > 1.0:
            vu = flow_net(x, mu_norm, z_fh, pos_ramp, z_pr, z_ct, t_emb)
            v = vu + cfg_scale * (vc - vu)
        else:
            v = vc
        x = x + dt * v
    return denormalize_mel(x)


__all__ = [
    "MEL_MEAN",
    "MEL_STD",
    "TIME_EMB_DIM",
    "normalize_mel",
    "denormalize_mel",
    "sinusoidal_time_emb_torch",
    "sinusoidal_time_emb_np",
    "TextProsodyEncoderV4",
    "PriorProsodyNetV4",
    "ResidualFlowUNetV4",
    "sample_prior_flow_torch",
    "MicroDirector",
    "AcousticVocosNet",
]
