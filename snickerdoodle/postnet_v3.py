"""Graph 4: NPU-Native 2D Spectral Speech Post-Processor (AudioPostNetV1).

100% AMD XDNA 2 NPU-native (`Conv2d k<=5, dilation=1, folded BatchNorm2d, ReLU, Resize nearest`).
Operates on phase-free 1024-FFT (`hop=240`, 512 bins = 23.4 Hz spacing) power-law compressed (`c=0.3`)
magnitude spectrograms with an explicit frequency-coordinate ramp and a full-resolution (`512 x T`)
pointwise (`1x1`) skip-refinement head, predicting a bounded `[0, 2.0]` Ideal-Ratio Magnitude Mask
that erases inter-harmonic static, grainy vocoder fizz, and pause hiss while keeping Graph 3's
coherent speech phase intact.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

POST_N_FFT = 1024
POST_HOP = 240
POST_F_BINS = 512  # Bins 0..511 (bin 512 = 12 kHz Nyquist zeroed cleanly)
POST_COMP = 0.3


class ConvBNReLU2D(nn.Module):
    def __init__(self, ci: int, co: int, k: tuple[int, int] = (3, 3), s: tuple[int, int] = (1, 1)):
        super().__init__()
        pad = (k[0] // 2, k[1] // 2)
        self.conv = nn.Conv2d(ci, co, kernel_size=k, stride=s, padding=pad, bias=False)
        self.bn = nn.BatchNorm2d(co)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class ResBlock2D(nn.Module):
    def __init__(self, c: int, k: tuple[int, int] = (3, 3)):
        super().__init__()
        pad = (k[0] // 2, k[1] // 2)
        self.c1 = nn.Conv2d(c, c, kernel_size=k, padding=pad, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, kernel_size=k, padding=pad, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.c2(h))
        return F.relu(x + h, inplace=True)


class AudioPostNetV1(nn.Module):
    """Fast 2D Time-Frequency Spectral Mask U-Net with Full-Res 1x1 Skip Head.

    Input:  [B, 3, 512, T] = (lmag_norm, mag_c, freq_ramp), T divisible by 4
    Output: [B, 1, 512, T] = mask_logit -> mag_mask = 2.0 * sigmoid(mask_logit)
    """

    def __init__(self, base: int = 24):
        super().__init__()
        self.base = base
        # Frequency: 512 -> 256 -> 128 -> 64 -> 32; Time: T -> T/2 -> T/4 -> T/4 -> T/4
        self.enc1 = nn.Sequential(ConvBNReLU2D(3, base, (5, 3), (2, 2)), ResBlock2D(base, (3, 3)))
        self.enc2 = nn.Sequential(ConvBNReLU2D(base, base * 2, (3, 3), (2, 2)), ResBlock2D(base * 2, (3, 3)))
        self.enc3 = nn.Sequential(ConvBNReLU2D(base * 2, base * 3, (3, 3), (2, 1)), ResBlock2D(base * 3, (3, 3)))
        self.enc4 = nn.Sequential(ConvBNReLU2D(base * 3, base * 4, (3, 3), (2, 1)), ResBlock2D(base * 4, (3, 3)))
        self.mid = nn.Sequential(ResBlock2D(base * 4, (5, 3)), ResBlock2D(base * 4, (5, 3)))

        self.dec4 = nn.Sequential(ConvBNReLU2D(base * 4 + base * 3, base * 3, (3, 3)), ResBlock2D(base * 3, (3, 3)))
        self.dec3 = nn.Sequential(ConvBNReLU2D(base * 3 + base * 2, base * 2, (3, 3)), ResBlock2D(base * 2, (3, 3)))
        self.dec2 = nn.Sequential(ConvBNReLU2D(base * 2 + base, base, (3, 3)), ResBlock2D(base, (3, 3)))
        # Full-resolution (512 x T) pointwise skip head (no BN so zero train/eval shift!)
        self.dec1_pre = nn.Conv2d(base + 3, base, kernel_size=(1, 1))
        self.out_conv = nn.Conv2d(base, 1, kernel_size=(1, 1))

        # Small non-zero init near identity (2.0 * sigmoid(0) = 1.0) so gradients flow cleanly from step 1!
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        m = self.mid(e4)

        u4 = F.interpolate(m, scale_factor=(2.0, 1.0), mode="nearest")
        d4 = self.dec4(torch.cat([u4, e3], dim=1))
        u3 = F.interpolate(d4, scale_factor=(2.0, 1.0), mode="nearest")
        d3 = self.dec3(torch.cat([u3, e2], dim=1))
        u2 = F.interpolate(d3, scale_factor=(2.0, 2.0), mode="nearest")
        d2 = self.dec2(torch.cat([u2, e1], dim=1))
        u1 = F.interpolate(d2, scale_factor=(2.0, 2.0), mode="nearest")
        return self.out_conv(F.relu(self.dec1_pre(torch.cat([u1, x], dim=1)), inplace=True))


def stft_to_postnet_features_torch(
    wav: torch.Tensor, window: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert [B, L] wav -> (feat [B, 3, 512, T], S_re [B, 512, T], S_im [B, 512, T])."""
    S = torch.stft(wav, POST_N_FFT, hop_length=POST_HOP, win_length=POST_N_FFT, window=window, center=True, return_complex=True)
    S = S[:, :POST_F_BINS, :]  # [B, 512, T]
    mag = torch.sqrt(S.real.pow(2) + S.imag.pow(2) + 1e-10)
    mag_c = mag.pow(POST_COMP)
    lmag = torch.clamp((torch.log(mag + 1e-5) + 4.0) / 4.0, -2.0, 2.0)

    B, F_bins, T = mag.shape
    freq_ramp = torch.linspace(-1.0, 1.0, F_bins, device=wav.device, dtype=wav.dtype).view(1, F_bins, 1).expand(B, F_bins, T)
    feat = torch.stack([lmag, mag_c, freq_ramp], dim=1)
    return feat, S.real, S.imag


def apply_postnet_out_torch(
    out: torch.Tensor,
    s_re: torch.Tensor,
    s_im: torch.Tensor,
    window: torch.Tensor,
    length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply predicted mask logit [B, 1, 512, T] -> (wav_clean [B, L], mag_clean [B, 512, T])."""
    mag_mask = 2.0 * torch.sigmoid(out[:, 0])
    re_clean = s_re * mag_mask
    im_clean = s_im * mag_mask
    mag_clean = torch.sqrt(re_clean.pow(2) + im_clean.pow(2) + 1e-10)

    B, _, T = re_clean.shape
    zero_nyq = torch.zeros((B, 1, T), device=re_clean.device, dtype=re_clean.dtype)
    S_full = torch.complex(torch.cat([re_clean, zero_nyq], dim=1), torch.cat([im_clean, zero_nyq], dim=1))
    wav = torch.istft(
        S_full,
        POST_N_FFT,
        hop_length=POST_HOP,
        win_length=POST_N_FFT,
        window=window,
        center=True,
        length=length,
    )
    return wav, mag_clean


# --- Exact NumPy STFT / iSTFT for portable ONNX NPU/CPU inference (zero PyTorch dependency!) ---

_HANN_1024 = np.hanning(POST_N_FFT + 1)[:-1].astype(np.float32)  # periodic Hann matching torch.hann_window(1024)
_FREQ_RAMP_512 = np.linspace(-1.0, 1.0, POST_F_BINS, dtype=np.float32)[:, None]


def wav_to_postnet_input_np(wav: np.ndarray, T_bucket: int = 640) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert 1D float32 wav -> static [1, 3, 512, T_bucket] ONNX input + (s_re, s_im, n_valid_frames)."""
    wav = np.asarray(wav, dtype=np.float32)
    pad = POST_N_FFT // 2
    y_pad = np.pad(wav, (pad, pad), mode="reflect")
    n_frames = 1 + (len(y_pad) - POST_N_FFT) // POST_HOP
    n_use = min(n_frames, T_bucket)

    idx = np.arange(n_use)[:, None] * POST_HOP + np.arange(POST_N_FFT)[None, :]
    frames = y_pad[idx] * _HANN_1024[None, :]
    S = np.fft.rfft(frames, axis=-1).T[:POST_F_BINS, :]  # [512, n_use]

    s_re = S.real.astype(np.float32)
    s_im = S.imag.astype(np.float32)
    mag = np.sqrt(s_re * s_re + s_im * s_im + 1e-10)
    mag_c = np.power(mag, POST_COMP).astype(np.float32)
    lmag = np.clip((np.log(mag + 1e-5) + 4.0) / 4.0, -2.0, 2.0).astype(np.float32)

    feat = np.zeros((1, 3, POST_F_BINS, T_bucket), dtype=np.float32)
    feat[0, 0, :, :] = -2.0
    feat[0, 2, :, :] = _FREQ_RAMP_512
    feat[0, 0, :, :n_use] = lmag
    feat[0, 1, :, :n_use] = mag_c
    return feat, s_re, s_im, n_use


def apply_postnet_output_np(
    out: np.ndarray,
    s_re: np.ndarray,
    s_im: np.ndarray,
    n_use: int,
    orig_len: int,
) -> np.ndarray:
    """Apply ONNX output [1, 1, 512, T_bucket] -> exact FP32 iSTFT 1D waveform (length=orig_len)."""
    o = out[0, 0, :, :n_use].astype(np.float32)
    mag_mask = 2.0 / (1.0 + np.exp(-np.clip(o, -20.0, 20.0)))

    S_full = np.zeros((POST_N_FFT // 2 + 1, n_use), dtype=np.complex64)
    S_full[:POST_F_BINS, :] = (s_re * mag_mask) + 1j * (s_im * mag_mask)

    frames = np.fft.irfft(S_full.T, n=POST_N_FFT, axis=-1).astype(np.float32) * _HANN_1024[None, :]
    win_sq = _HANN_1024 * _HANN_1024
    out_len = (n_use - 1) * POST_HOP + POST_N_FFT
    y = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for t in range(n_use):
        s = t * POST_HOP
        y[s : s + POST_N_FFT] += frames[t]
        wsum[s : s + POST_N_FFT] += win_sq
    y /= np.maximum(wsum, 1e-6)
    pad = POST_N_FFT // 2
    y = y[pad : pad + orig_len]
    return np.clip(y, -0.99, 0.99).astype(np.float32)
