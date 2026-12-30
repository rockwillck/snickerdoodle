"""Cross-platform NPU/CPU ONNX runtime and exact FP32 iSTFT utilities for Snickerdoodle."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import librosa
import numpy as np
import onnxruntime as ort

DEFAULT_CACHE_DIR = Path(r"C:\Users\Public\snickerdoodle_npu_cache")
TOKEN_BUCKETS = (64, 128, 256)
FRAME_BUCKETS = (128, 256, 512)
_VITISAI_REGISTERED = False
_VITISAI_DLL_CHECKED = False
_VITISAI_DLL_CACHE: str | None = None


def find_vitisai_ep_dll() -> str | None:
    """Locate Windows' installed AMD VitisAI Execution Provider DLL (cached once per process)."""
    global _VITISAI_DLL_CHECKED, _VITISAI_DLL_CACHE
    if _VITISAI_DLL_CHECKED:
        return _VITISAI_DLL_CACHE
    _VITISAI_DLL_CHECKED = True
    if os.name != "nt":
        return None
    cmd = (
        "(Get-AppxPackage 'WindowsWorkload.EP.AMD.VitisAI.Framework*' "
        "| Sort-Object Version -Descending | Select-Object -First 1).InstallLocation"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return None
    loc = res.stdout.strip()
    if not loc:
        return None
    dll = os.path.join(loc, "ExecutionProvider", "onnxruntime_vitisai_ep.dll")
    _VITISAI_DLL_CACHE = dll if os.path.exists(dll) else None
    return _VITISAI_DLL_CACHE


def create_session(
    onnx_path: str | Path,
    prefer_npu: bool = True,
    cache_key: str = "snickerdoodle",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> ort.InferenceSession:
    """Create a portable ONNX Runtime session preferring AMD XDNA 2 NPU when available."""
    global _VITISAI_REGISTERED
    onnx_path = str(onnx_path)
    verbose = os.environ.get("SNICKERDOODLE_VERBOSE", "0") == "1"
    sev = 2 if verbose else 3  # 3 = ERROR only (suppresses verbose VitisAI PartitionPass warnings)
    try:
        ort.set_default_logger_severity(sev)
    except Exception:
        pass
    so = ort.SessionOptions()
    so.log_severity_level = sev
    if prefer_npu:
        dll = find_vitisai_ep_dll()
        if dll is not None:
            if not _VITISAI_REGISTERED:
                ort.register_execution_provider_library("VitisAIExecutionProvider", dll)
                _VITISAI_REGISTERED = True
            npu_devs = [d for d in ort.get_ep_devices() if d.ep_name == "VitisAIExecutionProvider"]
            if npu_devs:
                cache_dir.mkdir(parents=True, exist_ok=True)
                # Unique per-graph cache key so VitisAI persists all 6 compiled XCLBINs instead of overwriting!
                eff_key = Path(onnx_path).stem.replace(".", "_") if cache_key == "snickerdoodle" else cache_key
                so.add_provider_for_devices(
                    npu_devs,
                    {"cache_dir": str(cache_dir), "cache_key": eff_key},
                )
                return ort.InferenceSession(onnx_path, sess_options=so)

    return ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])


def pad_to_bucket(arr: np.ndarray, axis: int, buckets: tuple[int, ...], pad_val: float = 0.0) -> tuple[np.ndarray, int]:
    """Pad an array along `axis` to the smallest static bucket length."""
    orig_len = arr.shape[axis]
    target = next((b for b in buckets if b >= orig_len), buckets[-1])
    if orig_len > target:
        slices = [slice(None)] * arr.ndim
        slices[axis] = slice(0, target)
        return arr[tuple(slices)], target
    if orig_len == target:
        return arr, orig_len
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, target - orig_len)
    return np.pad(arr, pad_width, mode="constant", constant_values=pad_val), orig_len


def vocos_istft(
    stft_params: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 240,
    sample_rate: int = 24000,
) -> np.ndarray:
    """Convert Graph 3 output [1, 3*n_bins, 1, T] -> exact FP32 mono waveform via iSTFT.

    Uses librosa.istft (matches torch.istft scaling bit-for-bit; scipy.signal.istft differs by sum(window)).
    """
    x = stft_params[0, :, 0, :].astype(np.float32)  # [3*F, T]
    n_bins = n_fft // 2 + 1
    log_mag = np.clip(x[:n_bins], -12.0, 6.0)
    cos_p = x[n_bins : 2 * n_bins]
    sin_p = x[2 * n_bins : 3 * n_bins]
    norm = np.sqrt(cos_p * cos_p + sin_p * sin_p + 1e-8)
    mag = np.exp(log_mag)
    spec = (mag * ((cos_p / norm) + 1j * (sin_p / norm))).astype(np.complex64)
    audio = librosa.istft(
        spec,
        hop_length=hop_length,
        win_length=n_fft,
        n_fft=n_fft,
        window="hann",
        center=True,
    )
    return audio.astype(np.float32)
