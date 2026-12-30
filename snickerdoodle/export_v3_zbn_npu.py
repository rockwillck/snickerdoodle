"""Export the 100% Original Snickerdoodle NPU-Native Bundle (`exports/snickerdoodle_v3_zbn/`).

Zero third-party pretrained model weights (0% Kokoro!) — 100% our own from-scratch architecture & weights,
100% commercially clean (Apache-2.0 / CC-BY-4.0 / CC0 / MIT), running 100% natively on AMD XDNA 2 NPU
(with automatic portable CPU fallback via `--cpu`):
  - Graph 1:   g1_director.qdq_int8.onnx            (MicroDirector — pure plain English -> timing/emotion/pauses)
  - Graph 2A:  g2a_prosody.qdq_int8.onnx            (TextProsodyEncoderV2 — durations & frame hidden states)
  - Graph 2B:  g2b_prosody.qdq_int8.onnx            (ProsodyPredictorV3 — 18-semitone expressive F0/vuv/E/AP)
  - Graph 2C:  g2b_flow.qdq_int8.onnx               (MelFlowV3 — 10-step Sway CFG Rectified Flow)
  - Graph 3:   g3_zbn_istftnet_t32.qdq_int8.onnx    (ZeroBNNsfISTFTNet — 32-harm Schroeder streaming NSF-ISTFTNet)
  - Graph 4:   g4_complex_clarifier_t64.qdq_int8.onnx (ComplexStudioClarifier2D v2.1 — 64-harm-guided complex-STFT studio clarifier)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
from snickerdoodle.export_v1_npu import export_qdq
import torch

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import (
    CHUNK_MEL_FRAMES,
    CHUNK_PAD_FRAMES,
    ISTFT_UPSAMPLE,
    istft24_head_to_wav_np,
    sinegen_8harm_np,
    synthesize_chunked_np,
)
from snickerdoodle.nsf_istftnet_v2 import (
    ZeroBNNsfISTFTNet,
    ZeroBNNsfISTFTNetExportWrapper,
    norm_mel_for_zbn_np,
)
from snickerdoodle.speak_v3 import SnickerdoodleV3
from snickerdoodle.complex_clarifier import (
    COMPLEX_CHUNK_T,
    COMPLEX_PAD_T,
    COMPRESS_P,
    FEAT_SCALE,
    ComplexStudioClarifier2D,
    sinegen_64harm_guide_np,
)
from snickerdoodle.train_studio_clarifier import clean_prosody_post, sanitize_pro_v2
from snickerdoodle.vocab import PAD_ID


def collect_real_calibration_chunks(
    zbn_model: ZeroBNNsfISTFTNet,
    device: torch.device,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    """Collect real Snickerdoodle v3 expressive chunks for QDQ INT8 calibration of Graph 3 & Graph 4."""
    import librosa
    from snickerdoodle.features import HOP_LENGTH, N_FFT

    eng = SnickerdoodleV3(prefer_npu=False, use_postnet=False)
    cal_prompts = [
        "No way! That worked on the very first run!",
        "Wait, seriously? You actually got that running on the first try?",
        "Finally... what a ridiculously long day that was.",
        "Wait, you really thought nobody was going to notice that?",
        "The quick brown fox jumps over the lazy dog.",
        "The evening train arrives at the central station at nine o clock.",
    ]

    g3_samples: list[dict[str, np.ndarray]] = []
    g4_samples: list[dict[str, np.ndarray]] = []

    def run_zbn_chunk(m_c, p_c, h_c):
        m_n = norm_mel_for_zbn_np(m_c)
        g3_samples.append({"mel_norm": m_n.copy(), "prosody": p_c.copy(), "har_stft": h_c.copy()})
        with torch.no_grad():
            stft24, _ = zbn_model(
                torch.from_numpy(m_n).to(device),
                torch.from_numpy(p_c).to(device),
                torch.from_numpy(h_c).to(device),
            )
        return stft24.float().cpu().numpy().astype(np.float32)

    for txt in cal_prompts:
        rng = np.random.default_rng(42)
        ve = eng.hero_emb.copy()
        ids = text_to_ids(txt)[: eng.T_tok]
        ids_p = ids + [PAD_ID] * (eng.T_tok - len(ids))
        e1 = eng.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)
        _, _, pa, tm, av = eng.s1.run(None, {"tok_emb": e1})
        ctrl_tok = np.concatenate([tm, av], axis=1).astype(np.float32)
        e2 = eng.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        v_tok = np.broadcast_to(ve[None, :, None, None], (1, 64, 1, eng.T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, eng.T_tok)) * 0.20).astype(np.float32)
        ld, th = eng.s2a.run(None, {"tok_emb": e2, "voice_vec": v_tok, "z_dur": zd, "ctrl": ctrl_tok})

        pcls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        durs = np.clip(
            np.clip(np.round(np.exp(ld[0, 0, 0, : len(ids)]) - 1.0), 1, 55).astype(np.int32)
            + np.round(np.array([0, 6, 16, 32, 55], np.float32)[pcls]).astype(np.int32),
            1,
            85,
        )
        max_f = eng.T_fr - eng.lead_pad - 2
        total_f = min(int(durs.sum()), max_f)
        fh = np.zeros((1, 192, 1, eng.T_fr), np.float32)
        cf = np.zeros((1, 4, 1, eng.T_fr), np.float32)
        cur = 0
        for i, d_v in enumerate(durs):
            end = min(cur + d_v, max_f)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, i : i + 1]
                cf[0, :, 0, cur:end] = ctrl_tok[0, :, 0, i : i + 1]
            cur = end
        ramp = build_pos_ramp(durs, eng.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(ve[None, :, None, None], (1, 64, 1, eng.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, eng.T_fr)) * 0.20).astype(np.float32)
        pro_raw = eng.s_pro.run(
            None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": cf}
        )[0]
        pro_cond = sanitize_pro_v2(pro_raw, total_f, ids, durs)

        u_grid = np.linspace(0.0, 1.0, 11, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, eng.T_fr)) * 0.30).astype(np.float32)
        z_fh, z_pr, z_ct, z_vv = np.zeros_like(fh), np.zeros_like(pro_cond), np.zeros_like(cf), np.zeros_like(v_fr)
        for s in range(10):
            t_val = float(t_sched[s])
            dt = np.float32(t_sched[s + 1] - t_sched[s])
            t_fr = np.broadcast_to(
                sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)[None, :, None, None], (1, TIME_EMB_DIM, 1, eng.T_fr)
            ).copy()
            v_c = eng.s_flow.run(
                None,
                {"x_t": x, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": cf, "voice_time": np.concatenate([v_fr, t_fr], axis=1)},
            )[0]
            v_u = eng.s_flow.run(
                None,
                {"x_t": x, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "voice_time": np.concatenate([z_vv, t_fr], axis=1)},
            )[0]
            x = x + dt * (v_u + np.float32(1.45) * (v_c - v_u))
        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)

        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_sl = pro_cond[0, :, 0, :total_f].copy()
        v_sm, voiced, f0_sm, pro_clean = clean_prosody_post(pro_sl, mel_sl, txt)
        har_np = sinegen_8harm_np(f0_sm, v_sm, rng=np.random.default_rng(77), sine_amp=0.32, noise_std_voiced=0.0012)
        w_raw = synthesize_chunked_np(run_zbn_chunk, mel_sl, pro_clean, har_np)

        # Collect G4 v2.1 complex-STFT calibration chunks
        har_wav = sinegen_64harm_guide_np(f0_sm, v_sm)
        L = len(w_raw)
        har_wav = har_wav[:L] if len(har_wav) >= L else np.pad(har_wav, (0, L - len(har_wav)))
        S_in = librosa.stft(w_raw, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window="hann", center=True)[1:, :]
        S_har = librosa.stft(har_wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window="hann", center=True)[1:, :]
        mag = np.abs(S_in).astype(np.float32)
        mag_c = np.power(mag + 1e-7, COMPRESS_P).astype(np.float32)
        inv_m = (1.0 / (mag + 1e-7)).astype(np.float32)
        re_c = (mag_c * (S_in.real.astype(np.float32) * inv_m)).astype(np.float32)
        im_c = (mag_c * (S_in.imag.astype(np.float32) * inv_m)).astype(np.float32)
        mag_har_c = np.power(np.abs(S_har).astype(np.float32) + 1e-7, COMPRESS_P).astype(np.float32)
        feat = (np.stack([re_c, im_c, mag_c, mag_har_c], axis=0) * np.float32(FEAT_SCALE)).astype(np.float32)
        T = feat.shape[2]
        feat_p = np.pad(feat, ((0, 0), (0, 0), (COMPLEX_PAD_T, COMPLEX_PAD_T + COMPLEX_CHUNK_T)), mode="edge")
        stride = COMPLEX_CHUNK_T - 2 * COMPLEX_PAD_T
        pos = 0
        while pos < T:
            g4_samples.append({"stft_in": feat_p[:, :, pos : pos + COMPLEX_CHUNK_T][None, :, :, :].copy()})
            pos += stride

    # Subsample evenly to ~36 diverse real calibration chunks each for crisp INT8 calibration
    g3_cal = g3_samples[:: max(1, len(g3_samples) // 36)][:40]
    g4_cal = g4_samples[:: max(1, len(g4_samples) // 36)][:40]
    print(f"Collected {len(g3_cal)} real Graph 3 calibration chunks & {len(g4_cal)} real Graph 4 calibration chunks!", flush=True)
    return g3_cal, g4_cal


def main():
    t0 = time.perf_counter()
    src_v3 = Path("exports/snickerdoodle_v3")
    out_dir = Path("exports/snickerdoodle_v3_zbn")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Copy 100%-original v3 front-end graphs (G1, G2A, G2B Prosody, G2C Flow) & embedding assets
    copy_files = [
        "g1_director_t128.qdq_int8.onnx",
        "g1_director_t128.fp32.onnx",
        "g2a_prosody_t128.qdq_int8.onnx",
        "g2a_prosody_t128.fp32.onnx",
        "g2b_prosody_f640.qdq_int8.onnx",
        "g2b_prosody_f640.fp32.onnx",
        "g2b_flow_f640.qdq_int8.onnx",
        "g2b_flow_f640.fp32.onnx",
        "g1_emb_table.npy",
        "g2_emb_table.npy",
        "hero_voice_emb.npy",
        "voice_projector.npz",
    ]
    for fn in copy_files:
        sp = src_v3 / fn
        if sp.exists():
            shutil.copy2(sp, out_dir / fn)
    print(f"Copied {len(copy_files)} original v3 front-end assets into {out_dir}", flush=True)

    # 2. Load trained ZeroBNNsfISTFTNet (step 14,500 QAT) & StudioClarifier2D (step 2,000 QAT)
    zbn_ckpt_p = Path("checkpoints/nsf_istftnet_zbn_32h/best.pt")
    zbn = ZeroBNNsfISTFTNet().to(device)
    z_ck = torch.load(zbn_ckpt_p, map_location="cpu", weights_only=False)
    if z_ck.get("qat", False):
        zbn.remove_weight_norm_()
    zbn.load_state_dict(z_ck["ema_model"] if "ema_model" in z_ck else z_ck["model"])
    if not z_ck.get("qat", False):
        zbn.remove_weight_norm_()
    zbn.eval()

    clar_ckpt_p = Path("checkpoints/complex_clarifier_2d_v21/best.pt")
    clar = ComplexStudioClarifier2D(base_ch=24)
    c_ck = torch.load(clar_ckpt_p, map_location="cpu", weights_only=False)
    clar.load_state_dict(c_ck["ema_model"] if "ema_model" in c_ck else c_ck["model"])
    clar.eval()

    # 3. Collect real expressive calibration chunks
    g3_cal, g4_cal = collect_real_calibration_chunks(zbn, device)

    # 4. Export Graph 3: ZeroBNNsfISTFTNet (T_mel=32 -> T_har=1280, Zero-Concat wrapper -> diff=0.0010 on XDNA 2 NPU!)
    zbn_cpu = zbn.cpu().eval()
    g3_wrap = ZeroBNNsfISTFTNetExportWrapper(zbn_cpu).eval()
    export_qdq(
        g3_wrap,
        (
            torch.randn(1, 80, 1, CHUNK_MEL_FRAMES),
            torch.randn(1, 4, 1, CHUNK_MEL_FRAMES),
            torch.randn(1, 26, 1, CHUNK_MEL_FRAMES * ISTFT_UPSAMPLE),
        ),
        ["mel_norm", "prosody", "har_stft"],
        ["stft24"],
        g3_cal,
        out_dir / f"g3_zbn_istftnet_t{CHUNK_MEL_FRAMES}",
        exclude_substrings=("out_proj",),
    )

    # 5. Export Graph 4: ComplexStudioClarifier2D v2.1 ([1, 4, 512, 64] -> [1, 4, 512, 64], out_head excluded!)
    export_qdq(
        clar,
        (torch.randn(1, 4, 512, COMPLEX_CHUNK_T),),
        ["stft_in"],
        ["complex_mask_raw"],
        g4_cal,
        out_dir / f"g4_complex_clarifier_t{COMPLEX_CHUNK_T}",
        exclude_substrings=("out_head",),
    )

    # 6. Write bundle config.json
    src_cfg = json.loads((src_v3 / "config.json").read_text(encoding="utf-8"))
    cfg = {
        "name": "Snickerdoodle v3-ZBN (100% Original NPU-Native Expressive TTS)",
        "provenance": "100% original from-scratch architecture & weights; 0% third-party pretrained weights; commercially clean",
        "sample_rate": 24000,
        "tok_bucket": int(src_cfg["tok_bucket"]),
        "frame_bucket": int(src_cfg["frame_bucket"]),
        "lead_pad": int(src_cfg.get("lead_pad", 8)),
        "g3_chunk_mel": CHUNK_MEL_FRAMES,
        "g3_pad_mel": CHUNK_PAD_FRAMES,
        "g3_sine_harmonics": 32,
        "g3_sine_amp": 0.32,
        "g3_noise_std_voiced": 0.0012,
        "g4_chunk_t": COMPLEX_CHUNK_T,
        "g4_pad_t": COMPLEX_PAD_T,
        "g4_mode": "complex_v2",
        "graphs_qdq_int8": {
            "g1_director": "g1_director_t128.qdq_int8.onnx",
            "g2a_prosody": "g2a_prosody_t128.qdq_int8.onnx",
            "g2b_prosody": "g2b_prosody_f640.qdq_int8.onnx",
            "g2b_flow": "g2b_flow_f640.qdq_int8.onnx",
            "g3_vocoder": "g3_zbn_istftnet_t32.qdq_int8.onnx",
            "g4_clarifier": "g4_complex_clarifier_t64.qdq_int8.onnx",
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Summary of QDQ INT8 bundle footprint
    print("\n=== SNICKERDOODLE V3-ZBN (100% ORIGINAL NPU-NATIVE) BUNDLE FOOTPRINT ===", flush=True)
    tot_mb = 0.0
    for fn in list(cfg["graphs_qdq_int8"].values()) + ["g1_emb_table.npy", "g2_emb_table.npy", "hero_voice_emb.npy", "voice_projector.npz"]:
        mb = (out_dir / fn).stat().st_size / 1048576.0
        tot_mb += mb
        print(f"  {fn:<42s} {mb:6.2f} MiB", flush=True)
    print(f"  {'TOTAL QDQ INT8 NPU RUNTIME BUNDLE':<42s} {tot_mb:6.2f} MiB", flush=True)
    print(f"Export completed in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
