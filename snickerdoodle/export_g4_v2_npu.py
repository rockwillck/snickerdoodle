"""Export & Live-NPU-Verify Snickerdoodle Graph 4 v2.1 (`ComplexStudioClarifier2D`) on AMD XDNA 2 NPU!

Exports `checkpoints/complex_clarifier_2d_v21/best.pt` (1.72M params, 100% original from-scratch, STE INT8 QAT)
to `exports/snickerdoodle_v3_zbn/g4_complex_clarifier_t64.{fp32,qdq_int8}.onnx` and immediately benchmarks:
  - Exact raw tensor parity: PyTorch FP32 vs ONNX FP32 vs Live AMD XDNA 2 NPU QDQ INT8
  - Exact live AMD XDNA 2 NPU latency (ms / 480 ms chunk and realtime multiplier)
  - Full 0.3-10 kHz band flatness, peak-to-valley contrast, and phase coherence on `long_diagnostic_npu_noclar.wav`
    comparing PyTorch FP32 vs Live AMD XDNA 2 NPU QDQ INT8 vs 0_STUDIO_GT vs AI_TARGET!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import time
import zlib

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf
import torch

from snickerdoodle.complex_clarifier import (
    COMPLEX_CHUNK_T,
    COMPLEX_PAD_T,
    COMPRESS_P,
    FEAT_SCALE,
    ComplexStudioClarifier2D,
    clarify_complex_chunked_np,
    sinegen_64harm_guide_np,
)
from snickerdoodle.export_v1_npu import export_qdq
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE
from snickerdoodle.runtime import create_session


def _save_png(path: Path, rgb: np.ndarray):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def collect_complex_calibration_chunks(raw_wav: np.ndarray, har64_wav: np.ndarray, max_chunks: int = 44) -> list[dict[str, np.ndarray]]:
    """Extract real multi-sentence NPU_RAW [1, 4, 512, 64] feature chunks for QDQ INT8 calibration."""
    L = len(raw_wav)
    har64_wav = har64_wav[:L] if len(har64_wav) >= L else np.pad(har64_wav, (0, L - len(har64_wav)))
    S_in = librosa.stft(raw_wav.astype(np.float32), n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window="hann", center=True)
    S_har = librosa.stft(har64_wav.astype(np.float32), n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window="hann", center=True)
    S = S_in[1:, :]
    T = S.shape[1]
    mag = np.abs(S).astype(np.float32)
    mag_c = np.power(mag + 1e-7, COMPRESS_P).astype(np.float32)
    inv_m = (1.0 / (mag + 1e-7)).astype(np.float32)
    re_c = (mag_c * (S.real.astype(np.float32) * inv_m)).astype(np.float32)
    im_c = (mag_c * (S.imag.astype(np.float32) * inv_m)).astype(np.float32)
    mag_har_c = np.power(np.abs(S_har[1:, :]).astype(np.float32) + 1e-7, COMPRESS_P).astype(np.float32)
    feat = (np.stack([re_c, im_c, mag_c, mag_har_c], axis=0) * np.float32(FEAT_SCALE)).astype(np.float32)

    stride = COMPLEX_CHUNK_T - 2 * COMPLEX_PAD_T
    feat_p = np.pad(feat, ((0, 0), (0, 0), (COMPLEX_PAD_T, COMPLEX_PAD_T + COMPLEX_CHUNK_T)), mode="edge")
    chunks = []
    pos = 0
    while pos < T:
        chunks.append({"stft_in": feat_p[:, :, pos : pos + COMPLEX_CHUNK_T][None, :, :, :].copy()})
        pos += stride
    # Evenly subsample across the full 34.76s multi-style utterance (statement, sigh, question, excited, amused, narrative, pangram)
    step = max(1, len(chunks) // max_chunks)
    return chunks[::step][:max_chunks]


def main():
    t0 = time.perf_counter()
    ckpt_p = Path("checkpoints/complex_clarifier_2d_v21/best.pt")
    out_dir = Path("exports/snickerdoodle_v3_zbn")
    diag_dir = out_dir / "warble_diagnostic"

    # 1. Load trained ComplexStudioClarifier2D (step 2,400 STE INT8 QAT!)
    model = ComplexStudioClarifier2D(base_ch=24).eval()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["ema_model"] if "ema_model" in ck else ck["model"])
    model.eval()
    print(f"Loaded ComplexStudioClarifier2D from {ckpt_p} (step={ck.get('step')}, qat={ck.get('qat')})", flush=True)

    # 2. Load 34.76s live NPU_RAW diagnostic audio + telemetry for calibration & verification
    raw_wav, _ = sf.read(diag_dir / "long_diagnostic_npu_noclar.wav")
    old_wav, _ = sf.read(diag_dir / "long_diagnostic_npu.wav")
    tel = np.load(diag_dir / "telemetry.npz")
    T_need = len(raw_wav) // HOP_LENGTH
    f0_100 = tel["f0_sm"].astype(np.float32)[:T_need]
    v_100 = tel["v_sm"].astype(np.float32)[:T_need]
    if len(f0_100) < T_need:
        f0_100 = np.pad(f0_100, (0, T_need - len(f0_100)), mode="edge")
        v_100 = np.pad(v_100, (0, T_need - len(v_100)), mode="constant")
    har64 = sinegen_64harm_guide_np(f0_100, v_100)

    cal_chunks = collect_complex_calibration_chunks(raw_wav.astype(np.float32), har64, max_chunks=44)
    print(f"Collected {len(cal_chunks)} diverse real NPU_RAW calibration chunks [1, 4, 512, 64]!", flush=True)

    # 3. Export FP32 + QDQ INT8 ONNX (opset 17, dynamo=False, quant_pre_process, out_head FP32!)
    stem_out = out_dir / f"g4_complex_clarifier_t{COMPLEX_CHUNK_T}"
    export_qdq(
        model,
        (torch.randn(1, 4, 512, COMPLEX_CHUNK_T),),
        ["stft_in"],
        ["complex_mask_raw"],
        cal_chunks,
        stem_out,
        exclude_substrings=("out_head",),
    )

    fp32_p = Path(f"{stem_out}.fp32.onnx")
    qdq_p = Path(f"{stem_out}.qdq_int8.onnx")
    print(f"Exported: {fp32_p.name} ({fp32_p.stat().st_size/1048576:.2f} MiB), {qdq_p.name} ({qdq_p.stat().st_size/1048576:.2f} MiB)", flush=True)

    # 4. Live Parity & Latency Benchmark: PyTorch FP32 vs ONNX FP32 vs LIVE AMD XDNA 2 NPU QDQ INT8!
    s_fp32 = create_session(fp32_p, prefer_npu=False)
    s_npu = create_session(qdq_p, prefer_npu=True)
    print(f"NPU session providers: {s_npu.get_providers()}", flush=True)

    # Warmup & tensor parity check across 5 real chunks
    _ = s_npu.run(None, cal_chunks[0])
    diffs_npu, diffs_onnx = [], []
    times_npu = []
    for c in cal_chunks[1:11]:
        with torch.no_grad():
            y_pt = model(torch.from_numpy(c["stft_in"])).numpy()
        y_ox = s_fp32.run(None, c)[0]
        t_s = time.perf_counter()
        y_npu = s_npu.run(None, c)[0]
        times_npu.append((time.perf_counter() - t_s) * 1000.0)
        diffs_onnx.append(float(np.mean(np.abs(y_ox - y_pt))))
        diffs_npu.append(float(np.mean(np.abs(y_npu - y_pt))))
    med_ms = float(np.median(times_npu))
    print(
        f"\n[LIVE NPU PARITY & SPEED]\n"
        f"  ONNX FP32 vs PyTorch FP32 mean |diff| : {np.mean(diffs_onnx):.6f}\n"
        f"  LIVE NPU INT8 vs PyTorch mean |diff|  : {np.mean(diffs_npu):.5f}\n"
        f"  LIVE AMD XDNA 2 NPU latency / 480ms   : {med_ms:.2f} ms ({480.0/med_ms:.1f}x RT!)\n",
        flush=True,
    )

    # 5. Synthesize full 34.76s clip on LIVE AMD XDNA 2 NPU AND on ONNX FP32 CPU for exact waveform parity!
    sos_hp = butter(3, 60.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")
    act_r = np.abs(raw_wav) > 0.015
    rms_r = float(np.sqrt(np.mean(raw_wav[act_r] ** 2))) + 1e-8

    def _finish(w):
        w = sosfiltfilt(sos_hp, w.astype(np.float64)).astype(np.float32)
        rms_o = float(np.sqrt(np.mean(w[act_r] ** 2))) + 1e-8
        return np.clip(w * (rms_r / rms_o), -0.95, 0.95).astype(np.float32)

    w_fp32 = _finish(clarify_complex_chunked_np(lambda f: s_fp32.run(None, {"stft_in": f})[0], raw_wav.astype(np.float32), har64))
    t_all = time.perf_counter()
    w_npu = _finish(clarify_complex_chunked_np(lambda f: s_npu.run(None, {"stft_in": f})[0], raw_wav.astype(np.float32), har64))
    dt_full = time.perf_counter() - t_all
    corr_wav = float(np.corrcoef(w_fp32, w_npu)[0, 1])
    print(f"Full 34.76s Live NPU G4 v2.1 clarify wall time: {dt_full:.2f}s ({34.76/dt_full:.1f}x RT) | FP32-vs-NPU wav corr: {corr_wav:.5f}", flush=True)

    npu_out_p = diag_dir / "long_npu_g4v21.wav"
    sf.write(npu_out_p, w_npu, SAMPLE_RATE)

    # 6. Full 0.3-10 kHz Band Benchmark: 0_STUDIO_GT vs NPU_RAW vs OLD_G4 vs FP32 G4 v2.1 vs LIVE NPU G4 v2.1 vs AI_TARGET!
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=1024)
    bands = [(300, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 6000), (6000, 10000)]

    def _row(w):
        S = librosa.stft(w.astype(np.float32), n_fft=1024, hop_length=240)
        M0 = np.abs(S)
        fr = np.sqrt(np.mean(M0 ** 2, axis=0))
        act = fr > np.percentile(fr, 30)
        sil = fr < np.percentile(fr, 12)
        M = M0[:, act]
        cells = []
        for a, b in bands:
            idx = (freqs >= a) & (freqs < b)
            P = M[idx] ** 2 + 1e-12
            fl = float(np.median(np.exp(np.mean(np.log(P), axis=0)) / (np.mean(P, axis=0) + 1e-12)))
            db = 20.0 * np.log10(M[idx] + 1e-6)
            pv = float(np.median(np.percentile(db, 90, axis=0) - np.percentile(db, 10, axis=0)))
            cells.append(f"{fl:.3f}/{pv:4.1f}")
        idx_p = (freqs >= 1500) & (freqs < 6000)
        dphi = np.angle(S[idx_p, 1:] * np.conj(S[idx_p, :-1]))
        ddphi = np.abs(np.angle(np.exp(1j * (dphi[:, 1:] - dphi[:, :-1]))))
        wp = M0[idx_p, 1:-1]
        ph = float(np.sum(ddphi * wp) / (np.sum(wp) + 1e-8))
        sil_db = 20.0 * np.log10((float(np.sqrt(np.mean(M0[:, sil] ** 2))) + 1e-9) / (float(np.sqrt(np.mean(M ** 2))) + 1e-9))
        return " | ".join(cells) + f" | ph:{ph:.3f} | sil:{sil_db:5.1f}dB"

    gt_w, _ = sf.read("checkpoints/nsf_istftnet_zbn_32h/earcheck_step14500/0_studio_gt.wav")
    ai_path = Path(r"C:\Users\William Choi-Kim\.gemini\antigravity\brain\d8aab6a8-5f4b-4fec-ae69-a60e914ff4c5\.user_uploaded\uploaded_media_1798578628843.wav")
    ai_w, sr_ai = sf.read(ai_path)
    if ai_w.ndim > 1:
        ai_w = ai_w.mean(axis=1)
    if sr_ai != SAMPLE_RATE:
        ai_w = librosa.resample(ai_w.astype(np.float32), orig_sr=sr_ai, target_sr=SAMPLE_RATE)

    print("\n=== LIVE AMD XDNA 2 NPU G4 v2.1 PARITY & QUALITY BENCHMARK ===", flush=True)
    print("Track              | 0.3-1k     | 1-2k       | 2-3k       | 3-4k       | 4-6k       | 6-10k      | ph1.5-6k | sil_flr", flush=True)
    print("-" * 124, flush=True)
    for name, w in [
        ("0_STUDIO_GT", gt_w),
        ("NPU_RAW(G3)", raw_wav),
        ("OLD_G4_v1", old_wav),
        ("FP32_G4_v2.1", w_fp32),
        ("LIVE_NPU_G4_v2.1", w_npu),
        ("AI_TARGET", ai_w),
    ]:
        print(f"{name:18s} | {_row(w)}", flush=True)

    # Save 3-row spectrogram: Top=FP32_G4_v2.1, Mid=LIVE_NPU_G4_v2.1, Bot=AI_TARGET
    def _cmap(x):
        x = np.clip(x, 0.0, 1.0)
        r = np.clip(np.interp(x, [0.0, 0.25, 0.5, 0.75, 1.0], [0, 87, 187, 249, 252]), 0, 255).astype(np.uint8)
        g = np.clip(np.interp(x, [0.0, 0.25, 0.5, 0.75, 1.0], [0, 16, 55, 142, 255]), 0, 255).astype(np.uint8)
        b = np.clip(np.interp(x, [0.0, 0.25, 0.5, 0.75, 1.0], [4, 110, 84, 9, 164]), 0, 255).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    def _resize(arr, nh, nw):
        yi = np.linspace(0, arr.shape[0] - 1, nh).astype(np.int32)
        xi = np.linspace(0, arr.shape[1] - 1, nw).astype(np.int32)
        return arr[yi[:, None], xi[None, :]]

    pw, ph_i, pad = 700, 220, 14
    canvas = np.full((pad + 3 * (ph_i + pad), pad + 2 * (pw + pad), 3), 18, dtype=np.uint8)
    f_idx = freqs <= 10000.0
    for col, (t0_s, t1_s) in enumerate([(0.0, 2.2), (3.0, 5.0)]):
        x0 = pad + col * (pw + pad)
        for row, w in enumerate([w_fp32, w_npu, ai_w]):
            y0 = pad + row * (ph_i + pad)
            seg = w[int(t0_s * SAMPLE_RATE) : int(t1_s * SAMPLE_RATE)].astype(np.float32)
            M = np.abs(librosa.stft(seg, n_fft=1024, hop_length=240))[f_idx]
            db = 20.0 * np.log10(M + 1e-6)
            vmax = float(np.percentile(db, 99.5))
            rgb = _cmap((db - (vmax - 72.0)) / 72.0)[::-1, :]
            canvas[y0 : y0 + ph_i, x0 : x0 + pw] = _resize(rgb, ph_i, pw)
            for fk in [2, 4, 6, 8]:
                fy = y0 + int((1.0 - fk / 10.0) * ph_i)
                canvas[fy : fy + 1, x0 : x0 + pw] = (85, 95, 115)
    sp_p = diag_dir / "spec_fp32_vs_live_npu_g4v21_vs_ai.png"
    _save_png(sp_p, canvas)
    print(f"\nSaved Live NPU audio -> {npu_out_p}")
    print(f"Saved 3-way parity spectrogram (Top=FP32, Mid=LIVE_NPU, Bot=AI_TARGET) -> {sp_p}")
    print(f"Done in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
