"""Train Snickerdoodle 100% Original NPU-Native Harmonic-Locked NSF Vocoder (`NSFVocos200Hz`).

Zero third-party pretrained weights — 100% trained from scratch on our commercially clean 24 kHz studio pool:
- Hero Speaker 1116 (8x) + expressive_v3 (5x) + LibriTTS-R + LJSpeech (44h clean studio speech).
- 50% clean GT mel + 50% realistic TTS Flow-corrupted mel (via `TTSWarbleCorruptorGPU`) so the vocoder
  produces razor-sharp, zero-warble studio speech directly from Snickerdoodle v3's NPU Flow mels!
- 100% phase-shift invariant losses: Multi-Res STFT (128/256/512/1024/2048) + Mel L1 + MelPolisher2D
  + 5-period MPD + MRD GAN + Feature Matching + EMA + STE INT8 QAT!
- Evaluates live on REAL unseen Snickerdoodle v3 expressive clips (sigh, question, excited, amused,
  fox, statement) at midpoint and final step, saving FP32 ear-check WAVs + 0-5 kHz harmonic PNG!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import struct
import time
import zlib

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import HOP_LENGTH, N_MELS, SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_vocos import (
    NSFVocos200Hz,
    apply_question_rise_np,
    nsf_head_to_wav_torch,
    prosody_to_f0_hz_np,
    sinegen_excitation_np,
    sinegen_excitation_torch,
    smooth_continuous_f0_np,
)
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss
from snickerdoodle.restorer_v3 import TTSWarbleCorruptorGPU
from snickerdoodle.speak_v3 import SnickerdoodleV3
from snickerdoodle.train_graph3_v2 import CombinedMPDMRD, enable_weight_qat_hooks_v2
from snickerdoodle.vocab import PAD_ID


def _save_compare_png(path: Path, pairs: list[tuple[np.ndarray, np.ndarray]]):
    """Render high-res 0-5 kHz STFT spectrogram comparison: Top=Old v3 Vocos, Bottom=New NSFVocos200Hz."""
    rows = []
    for w_old, w_new in pairs:
        for w in (w_old, w_new):
            seg = w[int(0.25 * SAMPLE_RATE) : min(int(2.45 * SAMPLE_RATE), len(w))].astype(np.float32)
            if len(seg) < 2048:
                seg = w.astype(np.float32)
            S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=120))
            S_db = librosa.amplitude_to_db(S, ref=np.max, top_db=65)[:215, :]
            norm = np.repeat(np.clip((S_db + 65.0) / 65.0, 0.0, 1.0)[::-1], 3, axis=1)
            r = np.clip(norm * 2.2, 0, 1)
            g = np.clip((norm - 0.35) * 2.0, 0, 1)
            b = np.clip(np.sin(norm * np.pi) * 0.8 + (norm - 0.75) * 4.0, 0, 1)
            rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
            rows.append(np.full((6, rgb.shape[1], 3), 240, dtype=np.uint8))
            rows.append(rgb)
        rows.append(np.full((12, rgb.shape[1], 3), 80, dtype=np.uint8))
    min_w = min(x.shape[1] for x in rows)
    full = np.concatenate([x[:, :min_w, :] for x in rows], axis=0)
    h, w, _ = full.shape
    raw = b"".join(b"\x00" + full[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack("!I", len(d)) + t + d + struct.pack("!I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _metrics(wav: np.ndarray) -> tuple[float, float, float]:
    w64 = wav.astype(np.float64)
    f0, _ = pw.harvest(w64, SAMPLE_RATE, frame_period=10.0)
    v = f0 > 40.0
    jit = float(np.median(np.abs(np.diff(np.log(f0[v])))) * 100.0) if v.sum() > 5 else 99.0
    flat = float(np.mean(librosa.feature.spectral_flatness(y=wav, n_fft=1024, hop_length=240)))
    sc = float(np.mean(librosa.feature.spectral_contrast(y=wav, sr=SAMPLE_RATE, n_fft=1024, hop_length=240)[:4]))
    return jit, flat, sc


def load_studio_pool() -> list[str]:
    pool: list[str] = []
    libri = [json.loads(l) for l in open("data/libritts_r_24k/train_manifest.jsonl", encoding="utf-8") if l.strip()]
    hero = [r["npz"] for r in libri if str(r.get("speaker_id", r.get("speaker", ""))) == "1116" and r.get("frames", 0) >= 80]
    other_libri = [r["npz"] for r in libri if r.get("frames", 0) >= 80]
    expr_p = Path("data/expressive_v3/manifest.jsonl")
    expr = [json.loads(l)["npz"] for l in open(expr_p, encoding="utf-8") if l.strip()] if expr_p.exists() else []
    lj = [json.loads(l)["npz"] for l in open("data/ljspeech_24k/train_manifest.jsonl", encoding="utf-8") if l.strip()]

    pool.extend(hero * 8)
    pool.extend(expr * 5)
    pool.extend(other_libri)
    pool.extend(lj[:8000])
    print(f"Studio pool: hero1116={len(hero)}x8 | expr_v3={len(expr)}x5 | libri={len(other_libri)} | lj=8000 -> total={len(pool)}", flush=True)
    return pool


class StudioSegmentDataset(torch.utils.data.Dataset):
    """Loads sample-aligned (mel [80, T], prosody [4, T], f0_cont [T], wav [T*240]) studio segments."""

    def __init__(self, paths: list[str], seg_frames: int = 128, virtual_len: int = 100000):
        self.paths = paths
        self.seg_frames = seg_frames
        self.virtual_len = virtual_len

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int):
        seg_f = self.seg_frames
        seg_s = seg_f * HOP_LENGTH
        for _ in range(12):
            p = self.paths[random.randint(0, len(self.paths) - 1)]
            try:
                d = np.load(p)
                mel = d["mel"].astype(np.float32)          # [80, T]
                pro = d["prosody"].astype(np.float32)      # [4, T]
                wav = d["wav"].astype(np.float32)          # [S]
            except Exception:
                continue
            T = min(mel.shape[1], pro.shape[1], len(wav) // HOP_LENGTH)
            if T < 36:
                continue
            if T >= seg_f:
                s0 = random.randint(0, T - seg_f)
                m = mel[:, s0 : s0 + seg_f].copy()
                pr = pro[:, s0 : s0 + seg_f].copy()
                w = wav[s0 * HOP_LENGTH : (s0 + seg_f) * HOP_LENGTH].copy()
            else:
                m = np.full((N_MELS, seg_f), -11.5, dtype=np.float32)
                pr = np.zeros((4, seg_f), dtype=np.float32)
                w = np.zeros(seg_s, dtype=np.float32)
                m[:, :T] = mel[:, :T]
                pr[:, :T] = pro[:, :T]
                w[: T * HOP_LENGTH] = wav[: T * HOP_LENGTH]

            # Extract clean continuous F0 (Hz) for exact SineGen!
            f0_hz, voiced = prosody_to_f0_hz_np(pr)
            f0_cont = smooth_continuous_f0_np(f0_hz, voiced, med_k=3, gauss_sigma=0.45)
            # Clean voiced/log_f0 consistency in prosody
            pr[1] = voiced
            pr[0] = np.where(voiced > 0.5, pr[0], 0.0)
            return torch.from_numpy(m), torch.from_numpy(pr), torch.from_numpy(f0_cont), torch.from_numpy(w)
        raise RuntimeError("Failed to sample valid studio npz segment")


@torch.no_grad()
def evaluate_on_real_v3(model: NSFVocos200Hz, device: torch.device, out_dir: Path, tag: str = "final"):
    """Run REAL Snickerdoodle v3 (Stages 1+2) -> NEW 100%-Original NSFVocos200Hz on 6 unseen expressive prompts!"""
    model.eval()
    sdir = out_dir / f"earcheck_{tag}"
    sdir.mkdir(parents=True, exist_ok=True)

    eng = SnickerdoodleV3(prefer_npu=False, use_postnet=False)
    prompts = [
        ("sigh",      "Finally... what a ridiculously long day that was."),
        ("question",  "Wait, seriously? You actually got that running on the first try?"),
        ("excited",   "No way! That worked on the very first run!"),
        ("amused",    "Wait, you really thought nobody was going to notice that?"),
        ("fox",       "The quick brown fox jumps over the lazy dog."),
        ("statement", "The evening train arrives at the central station at nine o clock."),
    ]
    spec_pairs = []
    print(f"\n=== REAL V3 -> 100% ORIGINAL NSFVocos200Hz ({tag}) ===", flush=True)
    for name, txt in prompts:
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
        padd = np.round(np.array([0, 6, 16, 32, 55], np.float32)[pcls]).astype(np.int32)
        durs = np.clip(np.clip(np.round(np.exp(ld[0, 0, 0, : len(ids)]) - 1.0), 1, 55).astype(np.int32) + padd, 1, 85)
        max_f = eng.T_fr - eng.lead_pad - 2
        total_f = min(int(durs.sum()), max_f)
        fh = np.zeros((1, 192, 1, eng.T_fr), np.float32)
        cf = np.zeros((1, 4, 1, eng.T_fr), np.float32)
        cur = 0
        for i, d in enumerate(durs):
            end = min(cur + d, max_f)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, i : i + 1]
                cf[0, :, 0, cur:end] = ctrl_tok[0, :, 0, i : i + 1]
            cur = end
        ramp = build_pos_ramp(durs, eng.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(ve[None, :, None, None], (1, 64, 1, eng.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, eng.T_fr)) * 0.20).astype(np.float32)
        pro_raw = eng.s_pro.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": cf})[0]
        pro_cond = np.clip(pro_raw, -4.0, 4.0).astype(np.float32)

        # 10-step Sway CFG Flow
        u_grid = np.linspace(0.0, 1.0, 11, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, eng.T_fr)) * 0.30).astype(np.float32)
        z_fh, z_pr, z_ct, z_vv = np.zeros_like(fh), np.zeros_like(pro_cond), np.zeros_like(cf), np.zeros_like(v_fr)
        for s in range(10):
            t_val = float(t_sched[s])
            dt = np.float32(t_sched[s + 1] - t_sched[s])
            t_emb = sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)
            t_fr = np.broadcast_to(t_emb[None, :, None, None], (1, TIME_EMB_DIM, 1, eng.T_fr)).copy()
            v_c = eng.s_flow.run(None, {"x_t": x, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": cf, "voice_time": np.concatenate([v_fr, t_fr], axis=1)})[0]
            v_u = eng.s_flow.run(None, {"x_t": x, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "voice_time": np.concatenate([z_vv, t_fr], axis=1)})[0]
            x = x + dt * (v_u + np.float32(1.45) * (v_c - v_u))
        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)

        # Baseline old v3 Vocos audio for direct A/B spectrogram comparison
        w_old, _ = eng.synthesize_chunk(txt, rng=np.random.default_rng(42))

        # NEW 100%-Original NSFVocos200Hz with 8-frame silence priming + smooth F0 + phantom-twang fix + voicing gate!
        from scipy.ndimage import gaussian_filter1d as _gf1d
        from scipy.signal import butter as _butter, sosfiltfilt as _sosfilt
        from snickerdoodle.nsf_vocos import NSF_N_BINS, NSF_N_FFT, NSF_HOP, minimum_phase_filter_torch

        lp = eng.lead_pad
        T_use = lp + total_f + 4
        mel_in = np.full((1, 80, 1, T_use), -11.5, dtype=np.float32)
        pro_in = np.zeros((1, 4, 1, T_use), dtype=np.float32)
        pro_slice = pro_raw[0, :, 0, :total_f].copy()
        mel_sl = mel_pred[0, :, 0, :total_f]
        v_prob = 1.0 / (1.0 + np.exp(-np.clip(pro_slice[1], -20.0, 20.0)))
        f0_hz, voiced = prosody_to_f0_hz_np(pro_slice)
        mel_e = np.mean(mel_sl[:40, :], axis=0)
        is_q = txt.strip().endswith("?")
        strong_v = (v_prob > 0.65) & (mel_e > -5.5) & (f0_hz > 50.0)
        med_f0 = float(np.median(f0_hz[strong_v])) if strong_v.sum() > 8 else 185.0
        for i_t in range(len(v_prob)):
            if mel_e[i_t] < -7.5 or ((not is_q) and i_t >= max(0, len(v_prob) - 60) and f0_hz[i_t] > med_f0 * 1.35):
                v_prob[i_t] = 0.0
        voiced = (v_prob > 0.5).astype(np.float32)
        f0_hz = np.where(voiced > 0.5, f0_hz, 0.0).astype(np.float32)
        f0_hz = apply_question_rise_np(f0_hz, voiced, txt)
        f0_cont_speech = smooth_continuous_f0_np(f0_hz, voiced, med_k=5, gauss_sigma=2.4)
        pro_slice[1] = voiced
        pro_slice[0] = np.where(voiced > 0.5, (np.log(np.maximum(f0_cont_speech, 40.0)) - 5.075) / 0.5, 0.0)

        mel_in[0, :, 0, lp : lp + total_f] = mel_sl
        pro_in[0, :, 0, lp : lp + total_f] = pro_slice

        f0_full = np.full(T_use, float(np.median(f0_cont_speech)), dtype=np.float32)
        f0_full[lp : lp + total_f] = f0_cont_speech

        v_full_100 = np.zeros(T_use, dtype=np.float32)
        v_full_100[lp : lp + total_f] = v_prob
        v_full_200 = _gf1d(np.interp(np.linspace(0, T_use - 1, T_use * 2), np.arange(T_use), v_full_100), sigma=0.9).astype(np.float32)
        harm_gate = np.clip((v_full_200 - 0.14) / 0.38, 0.0, 1.0).astype(np.float32)

        har_feat_np, H_np, N_np = sinegen_excitation_np(f0_full, rng=np.random.default_rng(77))
        sf_params, _ = model(
            torch.from_numpy(mel_in).to(device),
            torch.from_numpy(pro_in).to(device),
            torch.from_numpy(har_feat_np).to(device),
        )
        x_sf = sf_params.squeeze(2).float()
        F_b = NSF_N_BINS
        log_gh = x_sf[:, :F_b, :].clamp(-10.0, 4.5)
        log_gh = torch.where(log_gh > 3.4, 3.4 + 0.40 * torch.tanh((log_gh - 3.4) / 0.40), log_gh)
        log_gn = x_sf[:, F_b : 2 * F_b, :].clamp(-10.0, 4.5)
        W_min = minimum_phase_filter_torch(log_gh)
        M_h = torch.complex(1.0 + 0.45 * torch.tanh(x_sf[:, 2 * F_b : 3 * F_b, :]), 0.45 * torch.tanh(x_sf[:, 3 * F_b : 4 * F_b, :]))
        G_n = torch.exp(log_gn)
        freqs_nsf = torch.linspace(0.0, SAMPLE_RATE / 2.0, F_b, device=device)
        t_hf = torch.clamp((freqs_nsf - 2100.0) / 2500.0, 0.0, 1.0)
        harm_taper = (1.0 - 0.40 * (0.5 - 0.5 * torch.cos(t_hf * np.pi))).view(1, F_b, 1)
        gate_t = torch.from_numpy(harm_gate).to(device).view(1, 1, -1)
        Y = ((W_min * M_h) * torch.from_numpy(H_np).to(device)) * gate_t * harm_taper + G_n * torch.from_numpy(N_np).to(device)
        win = torch.hann_window(NSF_N_FFT, device=device)
        wav_full = torch.istft(Y, n_fft=NSF_N_FFT, hop_length=NSF_HOP, win_length=NSF_N_FFT, window=win, center=True, length=T_use * HOP_LENGTH)[0].cpu().numpy().astype(np.float32)

        s0 = lp * HOP_LENGTH
        w_new = wav_full[s0 : s0 + total_f * HOP_LENGTH]
        sos_hp = _butter(3, 80.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")
        w_new = _sosfilt(sos_hp, w_new.astype(np.float64)).astype(np.float32)
        fade = min(144, len(w_new) // 4)
        if fade > 0:
            w_new[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        act = np.abs(w_new) > 0.012
        arms = float(np.sqrt(np.mean(w_new[act] ** 2))) if act.sum() > 200 else 0.05
        peak = float(np.max(np.abs(w_new))) + 1e-9
        gain = min(0.11 / max(arms, 1e-4), 0.72 / peak)
        w_new = (w_new * np.float32(gain)).astype(np.float32)

        sf.write(sdir / f"nsf_{name}.wav", w_new, SAMPLE_RATE)
        j0, f0_m, c0 = _metrics(w_old)
        j1, f1_m, c1 = _metrics(w_new)
        print(
            f"  nsf_{name:10s}.wav | flat: {f0_m:.4f}->{f1_m:.4f} | contrast: {c0:.1f}->{c1:.1f} dB | jit: {j0:.2f}%->{j1:.2f}%",
            flush=True,
        )
        if name in ("sigh", "question", "amused"):
            spec_pairs.append((w_old, w_new))

    if spec_pairs:
        _save_compare_png(sdir / "old_vs_nsf_harmonics.png", spec_pairs)
        print(f"Saved 0-5 kHz comparison PNG -> {sdir / 'old_vs_nsf_harmonics.png'}", flush=True)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/nsf_vocos_v1"))
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--anti-alias", action="store_true")
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--gan-start", type=int, default=400)
    ap.add_argument("--qat-start", type=int, default=2800)
    ap.add_argument("--eval-every", type=int, default=1500)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 100% Original NSFVocos200Hz on {torch.cuda.get_device_name(0)}", flush=True)

    pool = load_studio_pool()
    ds = StudioSegmentDataset(pool, seg_frames=args.seg_frames, virtual_len=args.steps * args.batch_size + 2000)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = NSFVocos200Hz(anti_alias=args.anti_alias).to(device)
    disc = CombinedMPDMRD().to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        miss, unexp = model.load_state_dict(ck["model"], strict=False)
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        print(f"Warm-started from {args.init_ckpt} (anti_alias={args.anti_alias}, new_buffers={len(miss)}, unexp={len(unexp)})!", flush=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    corruptor = TTSWarbleCorruptorGPU(device).to(device)
    stft_mel_loss = SharpTransientSTFTMelLoss(device).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"NSFVocos200Hz params: {n_params / 1e6:.2f}M (anti_alias={args.anti_alias})", flush=True)

    opt_g = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.85, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.lr * 0.08)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.lr * 0.08)

    qat_enabled = False
    t_start = time.perf_counter()
    it = iter(dl)

    for step in range(1, args.steps + 1):
        try:
            mel_gt, pro_gt, f0_cont, wav_gt = next(it)
        except StopIteration:
            it = iter(dl)
            mel_gt, pro_gt, f0_cont, wav_gt = next(it)

        mel_gt = mel_gt.to(device, non_blocking=True)        # [B, 80, T]
        pro_gt = pro_gt.to(device, non_blocking=True)        # [B, 4, T]
        f0_cont = f0_cont.to(device, non_blocking=True)      # [B, T]
        wav_gt = wav_gt.to(device, non_blocking=True)        # [B, S]

        if step == args.qat_start and not qat_enabled:
            enable_weight_qat_hooks_v2(model)
            qat_enabled = True
            print(f"[step {step}] Enabled STE INT8 Weight QAT hooks for AMD XDNA 2 NPU!", flush=True)

        # 50% clean GT mel, 50% Flow-warbled/corrupted mel (so it masters BOTH studio GT and v3 Flow mels!)
        with torch.no_grad():
            mel_corr = corruptor.corrupt_batch(wav_gt, mel_gt)
            use_corr = (torch.rand((mel_gt.shape[0], 1, 1), device=device) < 0.50).float()
            mel_in = mel_gt * (1.0 - use_corr) + mel_corr * use_corr

            # Mild smooth F0 jitter (+/-1.2%) on 25% of items for robustness to ProsodyPredictorV3
            f0_jit = f0_cont * (1.0 + torch.randn((f0_cont.shape[0], 1), device=device).clamp(-2, 2) * 0.008 * (torch.rand((f0_cont.shape[0], 1), device=device) < 0.25).float())
            har_feat, H_stft, N_stft = sinegen_excitation_torch(f0_jit, random_phase=True)

        # Generator forward
        sf_params, mel_clean = model(mel_in.unsqueeze(2), pro_gt.unsqueeze(2), har_feat)
        wav_pred = nsf_head_to_wav_torch(sf_params, H_stft, N_stft, length=wav_gt.shape[1])

        # Discriminator step (warms up 150 steps before feeding GAN gradients to G!)
        disc_start = max(1, args.gan_start - 150)
        loss_d_val = 0.0
        real_fmaps = None
        if step >= disc_start:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_r, fm_r_raw = disc(wav_gt)
                y_f, _ = disc(wav_pred.detach())
            if step >= args.gan_start:
                real_fmaps = [[rf.detach() for rf in fms] for fms in fm_r_raw]
            loss_d = sum(
                torch.mean((dr.float() - 1.0).pow(2)) + torch.mean(df.float().pow(2))
                for dr, df in zip(y_r, y_f)
            ) / len(y_r)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 3.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # Generator step
        opt_g.zero_grad(set_to_none=True)
        l_stft, l_mel = stft_mel_loss(wav_pred, wav_gt)

        # MelPolisher2D auxiliary loss: restores corrupted mel + sharpens 2D harmonic ribbons
        mc = mel_clean.squeeze(2)
        l_mp = F.l1_loss(mc, mel_gt)
        l_df = F.l1_loss(mc[:, 1:, :] - mc[:, :-1, :], mel_gt[:, 1:, :] - mel_gt[:, :-1, :])
        l_dt = F.l1_loss(mc[:, :, 1:] - mc[:, :, :-1], mel_gt[:, :, 1:] - mel_gt[:, :, :-1])
        loss_pol = l_mp + 0.5 * l_df + 0.5 * l_dt

        loss_g = 2.0 * l_stft + 45.0 * l_mel + 6.0 * loss_pol
        loss_adv_val, loss_fm_val = 0.0, 0.0
        if step >= args.gan_start:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_f, fm_f = disc(wav_pred)
            l_adv = sum(torch.mean((df.float() - 1.0).pow(2)) for df in y_f) / len(y_f)
            fm_terms = [
                F.l1_loss(ff.float(), rf.float())
                for fms_f, fms_r in zip(fm_f, real_fmaps)
                for ff, rf in zip(fms_f, fms_r)
            ]
            l_fm = sum(fm_terms) / max(len(fm_terms), 1)
            # Smooth GAN ramp over 200 steps
            gan_w = min(1.0, (step - args.gan_start + 1) / 200.0)
            loss_g = loss_g + gan_w * (0.8 * l_adv + 8.0 * l_fm)
            loss_adv_val = float(l_adv.item())
            loss_fm_val = float(l_fm.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt_g.step()
        sched_g.step()
        if step >= disc_start:
            sched_d.step()

        # EMA update (copy float parameters + BN buffers)
        with torch.no_grad():
            decay = 0.995 if step < 1000 else 0.998
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.data.mul_(decay).add_(p_m.data, alpha=1.0 - decay)
            for b_e, b_m in zip(ema_model.buffers(), model.buffers()):
                b_e.data.copy_(b_m.data)

        if step == 1 or step % 100 == 0:
            el = time.perf_counter() - t_start
            eta = (el / step) * (args.steps - step) / 60.0
            print(
                f"step {step:4d}/{args.steps} | mel={l_mel.item():.4f} stft={l_stft.item():.4f} pol={l_mp.item():.4f} "
                f"adv={loss_adv_val:.3f} fm={loss_fm_val:.3f} d={loss_d_val:.2f} | {el/60:.1f}m ETA {eta:.1f}m",
                flush=True,
            )

        if step == args.eval_every or step == args.steps:
            ck_path = args.out_dir / (f"step_{step}.pt" if step < args.steps else "best.pt")
            torch.save({"step": step, "model": ema_model.state_dict(), "raw_model": model.state_dict(), "disc": disc.state_dict()}, ck_path)
            print(f"Saved checkpoint -> {ck_path}", flush=True)
            evaluate_on_real_v3(ema_model, device, args.out_dir, tag=f"step{step}")

    print(f"DONE training 100% Original NSFVocos200Hz in {(time.perf_counter() - t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
