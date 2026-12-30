"""24 kHz acoustic & prosody feature extraction for Snickerdoodle.

Frame rate: 100 Hz (sample_rate=24000, hop_length=240, n_fft=1024).
Extracts:
- 80-bin log-mel spectrogram (0..12 kHz)
- Explicit 4-channel prosody conditioning:
    [0] normalized log-F0 (0 when unvoiced)
    [1] voiced flag (0 or 1)
    [2] normalized log-RMS energy
    [3] band-averaged D4C aperiodicity (0=pure harmonic, 1=pure noise/breath/whisper)
"""

from __future__ import annotations

import librosa
import numpy as np
import pyworld as pw
import soxr
import torch

SAMPLE_RATE = 24000
N_FFT = 1024
HOP_LENGTH = 240  # 10 ms -> 100 Hz frame rate
N_MELS = 80
N_BINS = N_FFT // 2 + 1  # 513

_MEL_FBANK: np.ndarray | None = None


def get_mel_fbank() -> np.ndarray:
    global _MEL_FBANK
    if _MEL_FBANK is None:
        _MEL_FBANK = librosa.filters.mel(
            sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=SAMPLE_RATE / 2.0
        ).astype(np.float32)
    return _MEL_FBANK


def resample_to_24k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if orig_sr != SAMPLE_RATE:
        wav = soxr.resample(wav, orig_sr, SAMPLE_RATE, quality="HQ").astype(np.float32)
    # Peak normalize gently if clipping
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:
        wav = wav * (0.98 / peak)
    return wav


def extract_features_np(wav: np.ndarray, use_pyworld: bool = True) -> dict[str, np.ndarray]:
    """Extract 100 Hz log-mel [80, T] and prosody [4, T] from 24 kHz mono float32 waveform."""
    wav = np.asarray(wav, dtype=np.float32)
    # STFT with center=True so T = len(wav)//hop + 1
    spec = librosa.stft(wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window="hann", center=True)
    mag = np.abs(spec).astype(np.float32)  # [513, T]
    T = mag.shape[1]

    mel_fb = get_mel_fbank()
    mel = np.matmul(mel_fb, mag)
    log_mel = np.log(np.clip(mel, 1e-5, None)).astype(np.float32)  # [80, T]

    # Log-RMS energy per frame
    rms = np.sqrt(np.mean(mag * mag, axis=0) + 1e-8)
    log_energy = np.log(np.clip(rms, 1e-5, None)).astype(np.float32)  # [T]

    if use_pyworld and len(wav) >= N_FFT:
        wav64 = wav.astype(np.float64)
        # Fast DIO + StoneMask F0 (much faster than Harvest for large corpora)
        f0, t_axis = pw.dio(wav64, SAMPLE_RATE, frame_period=10.0, f0_floor=50.0, f0_ceil=800.0)
        f0 = pw.stonemask(wav64, f0, t_axis, SAMPLE_RATE)
        ap = pw.d4c(wav64, f0, t_axis, SAMPLE_RATE)  # [T_pw, 513] in [0, 1]
        ap_mean = np.mean(ap, axis=1).astype(np.float32)

        # Align pyworld frame count T_pw to STFT frame count T
        def _fit(arr: np.ndarray, target_len: int) -> np.ndarray:
            if len(arr) >= target_len:
                return arr[:target_len]
            return np.pad(arr, (0, target_len - len(arr)), mode="edge")

        f0 = _fit(f0.astype(np.float32), T)
        ap_mean = _fit(ap_mean, T)
    else:
        f0 = np.zeros(T, dtype=np.float32)
        ap_mean = np.full(T, 0.5, dtype=np.float32)

    voiced = (f0 > 1.0).astype(np.float32)
    # Normalized log-F0 centered around ~160 Hz (log(160) ~ 5.075)
    log_f0 = np.where(f0 > 1.0, (np.log(np.maximum(f0, 1.0)) - 5.075) / 0.5, 0.0).astype(np.float32)
    # Normalize log_energy roughly to [-2, 2]
    norm_energy = ((log_energy + 3.0) / 2.5).astype(np.float32)
    # Aperiodicity in [0, 1] -> centered [-1, 1]
    norm_ap = (np.clip(ap_mean, 0.0, 1.0) * 2.0 - 1.0).astype(np.float32)

    prosody = np.stack([log_f0, voiced, norm_energy, norm_ap], axis=0).astype(np.float32)  # [4, T]
    return {
        "mel": log_mel,
        "prosody": prosody,
        "wav": wav,
    }


def vocos_head_to_wav_torch(
    stft_params: torch.Tensor,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    window: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Vocos STFT head -> 24 kHz waveform in PyTorch (FP32 for stability).

    Args:
        stft_params: [B, 3*n_bins, 1, T]
    Returns:
        wav: [B, samples]
        log_mag: [B, n_bins, T]
        unit_phase: [B, 2*n_bins, T] (cos, sin)
    """
    x = stft_params.squeeze(2).float()  # [B, 3*F, T]
    n_bins = n_fft // 2 + 1
    log_mag = x[:, :n_bins, :].clamp(-12.0, 6.0)
    cos_raw = x[:, n_bins : 2 * n_bins, :]
    sin_raw = x[:, 2 * n_bins : 3 * n_bins, :]

    norm = torch.sqrt(cos_raw * cos_raw + sin_raw * sin_raw + 1e-7)
    cos_p = cos_raw / norm
    sin_p = sin_raw / norm
    mag = torch.exp(log_mag)

    spec = torch.complex(mag * cos_p, mag * sin_p)
    if window is None:
        window = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    wav = torch.istft(
        spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
    )
    return wav, log_mag, torch.cat([cos_p, sin_p], dim=1)
