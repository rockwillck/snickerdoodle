"""Snickerdoodle v2 NPU-native models: Parametric Voice Designer + Explicit F0-Before-Mel.

Upgrades over v1:
- VoiceTraitProjector: replaces fixed speaker IDs with 12 continuous voice controls
  (femininity, gravel, breathiness, brightness, projection + 7 blendable accents) + optional 8-dim z_voice.
- PitchConditionedAcousticDecoderV2 (Graph 2B v2): explicitly predicts frame-level
  [log_f0, voiced_logit, energy, aperiodicity] FIRST, then injects that prosody contour via FiLM
  into the 6-block ConvNeXt-2D mel generator so rising ? pitch, punchy ! spikes, and breathy sighs
  directly shape crisp harmonics inside ONE static XDNA 2 NPU graph.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from snickerdoodle.models import AcousticVocosNet, ConvNeXt2DNPUBlock, FiLM2D, GlobalAttn2DNPU, MicroDirector
from snickerdoodle.traits import TRAIT_DIM


class VoiceTraitProjector(nn.Module):
    """Maps 12 continuous voice traits/accents + 8-dim optional residual z_voice -> 64-dim voice embedding."""

    def __init__(self, trait_dim: int = TRAIT_DIM, z_voice_dim: int = 8, out_dim: int = 64):
        super().__init__()
        self.trait_dim = trait_dim
        self.z_voice_dim = z_voice_dim
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(trait_dim + z_voice_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, traits: torch.Tensor, z_voice: torch.Tensor | None = None) -> torch.Tensor:
        # traits: [B, 12], z_voice: [B, 8] or None
        if z_voice is None:
            z_voice = torch.zeros(traits.shape[0], self.z_voice_dim, device=traits.device, dtype=traits.dtype)
        return self.net(torch.cat([traits, z_voice], dim=-1))  # [B, 64]


class TextProsodyEncoderV2(nn.Module):
    """Graph 2A v2 (~3.3M params, 100% XDNA 2 NPU-native, dilation=1, k<=7, 2x GlobalAttn2DNPU)."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 256,
        voice_dim: int = 64,
        z_dim: int = 8,
        out_dim: int = 192,
        depth: int = 6,
    ):
        super().__init__()
        self.dim = dim
        self.voice_dim = voice_dim
        self.emb = nn.Embedding(vocab_size, dim)
        self.in_proj = nn.Conv2d(dim + z_dim + 4, dim, kernel_size=(1, 1))
        self.blocks = nn.ModuleList(
            [ConvNeXt2DNPUBlock(dim, k=5 if i % 2 == 0 else 7, mult=3, dilation=1) for i in range(depth)]
        )
        self.films = nn.ModuleList([FiLM2D(voice_dim, dim) for _ in range(depth)])
        self.attns = nn.ModuleDict({str(i): GlobalAttn2DNPU(dim, heads=4) for i in (2, depth - 1)})
        self.dur_head = nn.Conv2d(dim, 1, kernel_size=(1, 1))
        self.hidden_head = nn.Conv2d(dim, out_dim, kernel_size=(1, 1))
        with torch.no_grad():
            self.dur_head.bias.fill_(2.0)

    def forward_embedded(
        self,
        tok_emb: torch.Tensor,    # [B, 256, 1, T_tok]
        voice_vec: torch.Tensor,  # [B, 64, 1, T_tok]
        z_dur: torch.Tensor,      # [B, 8, 1, T_tok]
        ctrl: torch.Tensor,       # [B, 4, 1, T_tok] ([log_tempo, arousal, valence, dominance])
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_proj(torch.cat([tok_emb, z_dur, ctrl], dim=1))
        for i, (blk, film) in enumerate(zip(self.blocks, self.films)):
            x = blk(film(x, voice_vec))
            if str(i) in self.attns:
                x = self.attns[str(i)](x)
        return self.dur_head(x), self.hidden_head(x)

    def forward(
        self,
        token_ids: torch.Tensor,
        voice_emb: torch.Tensor,  # [B, 64]
        z_dur: torch.Tensor | None = None,
        ctrl: torch.Tensor | None = None,
    ):
        B, T = token_ids.shape
        tok_emb = self.emb(token_ids).transpose(1, 2).unsqueeze(2)
        voice_vec = voice_emb.view(B, self.voice_dim, 1, 1).expand(B, self.voice_dim, 1, T)
        if z_dur is None:
            z_dur = torch.zeros(B, 8, 1, T, device=token_ids.device, dtype=tok_emb.dtype)
        if ctrl is None:
            ctrl = torch.zeros(B, 4, 1, T, device=token_ids.device, dtype=tok_emb.dtype)
        log_dur, tok_hidden = self.forward_embedded(tok_emb, voice_vec, z_dur, ctrl)
        return log_dur, tok_hidden, tok_emb


class PitchConditionedAcousticDecoderV2(nn.Module):
    """Graph 2B v2 (~9.6M params, 100% XDNA 2 NPU-native, dilation=1, k<=9).

    Two-stage explicit F0-before-mel design inside ONE static ONNX graph:
      Stage 1 (3 ConvNeXt-2D blocks): predicts explicit frame prosody [log_f0, voiced_logit, energy, ap]
      Stage 2 (6 ConvNeXt-2D blocks): FiLM-conditioned directly on (voice_vec + predicted prosody) -> 80-bin mel!
    """

    def __init__(
        self,
        in_dim: int = 192,
        voice_dim: int = 64,
        z_dim: int = 8,
        ctrl_dim: int = 4,
        dim: int = 384,
        pro_depth: int = 3,
        mel_depth: int = 6,
        n_mels: int = 80,
    ):
        super().__init__()
        # Input: frame_hidden(192) + pos_ramp(2) + z_ac(8) + ctrl_frame(4) = 206
        self.in_proj = nn.Conv2d(in_dim + 2 + z_dim + ctrl_dim, dim, kernel_size=(1, 1))

        # Stage 1: Explicit Prosody (F0, voiced, energy, aperiodicity) Predictor
        self.pro_blocks = nn.ModuleList(
            [ConvNeXt2DNPUBlock(dim, k=7 if i % 2 == 0 else 9, mult=3, dilation=1) for i in range(pro_depth)]
        )
        self.pro_films = nn.ModuleList([FiLM2D(voice_dim, dim) for _ in range(pro_depth)])
        self.prosody_head = nn.Conv2d(dim, 4, kernel_size=(1, 1))

        # Stage 2: Pitch/Prosody-Conditioned Mel Generator (FiLM conditioned on voice_dim + 4 prosody!)
        self.mel_blocks = nn.ModuleList(
            [ConvNeXt2DNPUBlock(dim, k=7 if i % 2 == 0 else 9, mult=3, dilation=1) for i in range(mel_depth)]
        )
        self.mel_films = nn.ModuleList([FiLM2D(voice_dim + 4, dim) for _ in range(mel_depth)])
        self.mel_head = nn.Conv2d(dim, n_mels, kernel_size=(1, 1))
        with torch.no_grad():
            self.mel_head.bias.fill_(-5.0)

    def forward(
        self,
        frame_hidden: torch.Tensor,  # [B, 192, 1, T_frames]
        pos_ramp: torch.Tensor,      # [B, 2, 1, T_frames]
        voice_vec: torch.Tensor,     # [B, 64, 1, T_frames]
        z_ac: torch.Tensor,          # [B, 8, 1, T_frames]
        ctrl_frame: torch.Tensor,    # [B, 4, 1, T_frames]
        prosody_override: torch.Tensor | None = None,  # Optional teacher-forcing during training ONLY
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_proj(torch.cat([frame_hidden, pos_ramp, z_ac, ctrl_frame], dim=1))
        for blk, film in zip(self.pro_blocks, self.pro_films):
            x = blk(film(x, voice_vec))
        prosody_raw = self.prosody_head(x)  # [B, 4, 1, T_frames]

        # Stage 2 explicitly receives predicted prosody (or teacher-forced GT prosody during training)
        # Note: voiced channel (idx 1) is in logit space; clamp keeps Stage 2 conditioning bounded for INT8.
        pro_cond = torch.clamp(prosody_raw, -4.0, 4.0) if prosody_override is None else prosody_override
        full_cond = torch.cat([voice_vec, pro_cond], dim=1)  # [B, 68, 1, T_frames]
        for blk, film in zip(self.mel_blocks, self.mel_films):
            x = blk(film(x, full_cond))
        mel = self.mel_head(x)
        return mel, prosody_raw


__all__ = [
    "VoiceTraitProjector",
    "TextProsodyEncoderV2",
    "PitchConditionedAcousticDecoderV2",
    "MicroDirector",
    "AcousticVocosNet",
]
