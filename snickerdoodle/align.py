"""Monotonic Alignment Search (MAS) + Forward-Sum Alignment Loss for Snickerdoodle Graph 2.

Training-only module (completely discarded at ONNX/NPU export):
- AlignmentEncoder computes log-attention [B, 1, T_mel, T_tok] from text & mel.
- ForwardSumLoss (CTC-style) learns crisp diagonal monotonic alignments without MFA.
- Numba-accelerated maximum_path extracts exact integer token durations per utterance.
"""

from __future__ import annotations

import numba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@numba.njit
def _maximum_path_each(path: np.ndarray, value: np.ndarray, t_y: int, t_x: int) -> None:
    """Viterbi monotonic alignment on a single [T_mel, T_tok] log-prob matrix."""
    max_neg_val = -1e9
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[y - 1, x]
            if x == 0:
                if y == 0:
                    v_prev = 0.0
                else:
                    v_prev = max_neg_val
            else:
                v_prev = value[y - 1, x - 1]
            value[y, x] += max(v_prev, v_cur)

    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index -= 1


@numba.njit(parallel=True)
def _maximum_path_batch(paths: np.ndarray, values: np.ndarray, t_ys: np.ndarray, t_xs: np.ndarray) -> None:
    for b in numba.prange(paths.shape[0]):
        _maximum_path_each(paths[b], values[b], t_ys[b], t_xs[b])


def monotonic_alignment_search(
    attn_logprob: torch.Tensor, mel_lens: torch.Tensor, tok_lens: torch.Tensor
) -> torch.Tensor:
    """Extract hard monotonic alignment matrix [B, T_mel, T_tok] from log-prob [B, T_mel, T_tok]."""
    vals = attn_logprob.detach().cpu().numpy().astype(np.float32).copy()
    paths = np.zeros_like(vals, dtype=np.int32)
    t_ys = mel_lens.detach().cpu().numpy().astype(np.int32)
    t_xs = tok_lens.detach().cpu().numpy().astype(np.int32)
    _maximum_path_batch(paths, vals, t_ys, t_xs)
    return torch.from_numpy(paths).to(device=attn_logprob.device, dtype=torch.float32)


class AlignmentEncoder(nn.Module):
    """Lightweight RadTTS/Matcha-style pairwise log-attention encoder (training-only)."""

    def __init__(self, tok_dim: int = 256, mel_dim: int = 80, hidden: int = 128):
        super().__init__()
        self.key_proj = nn.Sequential(
            nn.Conv1d(tok_dim, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 1),
        )
        self.query_proj = nn.Sequential(
            nn.Conv1d(mel_dim, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 1),
        )

    def forward(
        self,
        tok_h: torch.Tensor,   # [B, D_tok, T_tok]
        mel: torch.Tensor,     # [B, 80, T_mel]
        tok_mask: torch.Tensor,  # [B, T_tok] bool (True = valid)
    ) -> torch.Tensor:
        keys = self.key_proj(tok_h)      # [B, H, T_tok]
        queries = self.query_proj(mel)   # [B, H, T_mel]
        # Negative squared L2 distance (scaled) -> sharp monotonic alignment log-probs
        # dist[b, t_mel, t_tok] = ||q - k||^2
        q_t = queries.transpose(1, 2)    # [B, T_mel, H]
        k_t = keys.transpose(1, 2)       # [B, T_tok, H]
        dist = (
            q_t.pow(2).sum(dim=-1, keepdim=True)
            + k_t.pow(2).sum(dim=-1).unsqueeze(1)
            - 2.0 * torch.bmm(q_t, keys)
        )
        attn_logprob = -0.05 * dist      # [B, T_mel, T_tok]
        attn_logprob = attn_logprob.masked_fill(~tok_mask.unsqueeze(1), -1e4)
        return attn_logprob


class ForwardSumLoss(nn.Module):
    """Exact CTC-based Forward-Sum monotonic alignment loss (RadTTS / FastPitch)."""

    def __init__(self, blank_logprob: float = -1.0):
        super().__init__()
        self.blank_logprob = blank_logprob
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def forward(
        self,
        attn_logprob: torch.Tensor,  # [B, T_mel, T_tok]
        tok_lens: torch.Tensor,      # [B]
        mel_lens: torch.Tensor,      # [B]
    ) -> torch.Tensor:
        B, T_mel, T_tok = attn_logprob.shape
        # Prepend blank column at index 0 -> [B, T_mel, T_tok + 1]
        blank = torch.full((B, T_mel, 1), self.blank_logprob, device=attn_logprob.device, dtype=attn_logprob.dtype)
        logits = torch.cat([blank, attn_logprob], dim=-1)
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T_mel, B, T_tok + 1]
        # Targets are simply [1, 2, ..., tok_len] for each sequence
        targets = torch.arange(1, T_tok + 1, device=attn_logprob.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        return self.ctc(log_probs.float(), targets, mel_lens.long(), tok_lens.long())


@numba.njit
def _build_pos_ramp_single(durations: np.ndarray, ramp: np.ndarray, total_frames: int) -> None:
    cursor = 0
    for i in range(durations.shape[0]):
        d_int = int(durations[i])
        if d_int <= 0 or cursor >= total_frames:
            continue
        end = cursor + d_int
        if end > total_frames:
            end = total_frames
        n = end - cursor
        if n == 1:
            ramp[0, cursor] = 0.5
            ramp[1, cursor] = 0.5
        else:
            inv = 1.0 / (n - 1)
            for k in range(n):
                f = k * inv
                ramp[0, cursor + k] = f
                ramp[1, cursor + k] = 1.0 - f
        cursor = end


@numba.njit(parallel=True)
def _build_pos_ramp_batch(durations: np.ndarray, ramps: np.ndarray, total_frames: int) -> None:
    for b in numba.prange(durations.shape[0]):
        _build_pos_ramp_single(durations[b], ramps[b], total_frames)


def build_pos_ramp(durations: np.ndarray, total_frames: int) -> np.ndarray:
    """Build [2, total_frames] intra-phoneme progress ramp ([frac_pos, 1 - frac_pos])."""
    ramp = np.zeros((2, total_frames), dtype=np.float32)
    _build_pos_ramp_single(np.asarray(durations, dtype=np.int32), ramp, total_frames)
    return ramp


def build_pos_ramp_batch_torch(durations: torch.Tensor, max_frames: int) -> torch.Tensor:
    """Fast Numba-parallel batch ramp builder -> [B, 2, 1, max_frames] on durations.device."""
    dur_np = durations.detach().cpu().numpy().astype(np.int32)
    ramps = np.zeros((dur_np.shape[0], 2, max_frames), dtype=np.float32)
    _build_pos_ramp_batch(dur_np, ramps, max_frames)
    return torch.from_numpy(ramps).unsqueeze(2).to(device=durations.device)


def expand_by_durations_torch(
    tok_hidden: torch.Tensor,  # [B, C, T_tok]
    durations: torch.Tensor,   # [B, T_tok] integer durations
    max_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand token features to frame level (inference/eval helper)."""
    B, C, _ = tok_hidden.shape
    device = tok_hidden.device
    out_feat = torch.zeros(B, C, max_frames, device=device, dtype=tok_hidden.dtype)
    dur_np = durations.detach().cpu().numpy().astype(np.int32)
    for b in range(B):
        cursor = 0
        for i, d in enumerate(dur_np[b]):
            if d <= 0 or cursor >= max_frames:
                continue
            end = min(cursor + d, max_frames)
            out_feat[b, :, cursor:end] = tok_hidden[b, :, i : i + 1]
            cursor = end
    out_ramp = build_pos_ramp_batch_torch(durations, max_frames)
    return out_feat.unsqueeze(2), out_ramp
