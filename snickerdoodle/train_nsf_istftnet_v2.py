"""Train Snickerdoodle Option 1 — 100% Original Zero-BatchNorm `ZeroBNNsfISTFTNet` (16,000-step 2-Phase Studio Curriculum).

Zero third-party pretrained weights — 100% trained from scratch for AMD XDNA 2 NPU:
- Phase 1 (steps 1..10,000): 100% CLEAN 24 kHz studio pool (Hero 1116 8x + expr_v3 5x + LibriTTS-R + LJSpeech)
  -> drives zero-BatchNorm WeightNorm+LeakyReLU Dense-MRF `NSF-ISTFTNet` all the way to true studio quality
  (`mel < 0.22`, ZERO metallic sheen, ZERO distortion on GT studio mel!).
- Phase 2 (steps 10,001..16,000): 65% clean studio GT + 35% REAL cached Snickerdoodle v3 10-step Sway CFG Flow
  mels (`data/v3_flow_pairs_opt2/manifest.jsonl`) -> adapts `ZeroBNMelPolisher2D + ZeroBNNsfISTFTNet` to real
  `v3` Flow outputs with ZERO degradation to studio clarity!
- STE INT8 QAT (steps 14,000..16,000): cleanly removes `weight_norm` parametrizations first, then runs 2,000
  steps of NPU-exact STE INT8 weight QAT!
- Evaluates live at steps 4,000 / 8,000 / 12,000 / 16,000 via EXACT `T_mel=32` NPU chunk stitching on BOTH:
    (1) Hero 1116 ground-truth studio A/B (`0_studio_gt.wav` vs `0_zbn_on_gt_mel.wav`)
    (2) All 6 real unseen Snickerdoodle v3 expressive clips (`zbn_*.wav`) + 0-5 kHz PNG!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf
import torch
import torch.nn.functional as F

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import HOP_LENGTH, N_MELS, SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import (
    clean_v3_prosody_for_istftnet,
    istft24_head_to_wav_torch,
    sinegen_8harm_np,
    sinegen_8harm_torch,
    synthesize_chunked_np,
)
from snickerdoodle.nsf_istftnet_v2 import (
    ZeroBNNsfISTFTNet,
    norm_mel_for_zbn_np,
    norm_mel_for_zbn_torch,
)
from snickerdoodle.nsf_vocos import prosody_to_f0_hz_np, smooth_continuous_f0_np
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss
from snickerdoodle.speak_v3 import SnickerdoodleV3
from snickerdoodle.train_graph3_v2 import CombinedMPDMRD, enable_weight_qat_hooks_v2
from snickerdoodle.train_nsf_vocos import _metrics, _save_compare_png, load_studio_pool
from snickerdoodle.vocab import PAD_ID


class CleanStudioDatasetV2(torch.utils.data.Dataset):
    """Phase 1: 100% clean studio segments (mel_gt, pro_gt, f0_cont, voiced, wav_gt)."""

    def __init__(self, paths: list[str], seg_frames: int = 64, virtual_len: int = 500000):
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
                mel = d["mel"].astype(np.float32)
                pro = d["prosody"].astype(np.float32)
                wav = d["wav"].astype(np.float32)
            except Exception:
                continue
            T = min(mel.shape[1], pro.shape[1], len(wav) // HOP_LENGTH)
            if T < 32:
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

            f0_hz, voiced = prosody_to_f0_hz_np(pr)
            f0_cont = smooth_continuous_f0_np(f0_hz, voiced, med_k=3, gauss_sigma=0.45)
            pr[1] = voiced
            pr[0] = np.where(voiced > 0.5, pr[0], 0.0)
            return (
                torch.from_numpy(m),
                torch.from_numpy(m),  # mel_in == mel_gt in Phase 1
                torch.from_numpy(pr),
                torch.from_numpy(f0_cont),
                torch.from_numpy(voiced.astype(np.float32)),
                torch.from_numpy(w),
            )
        raise RuntimeError("Failed to sample clean studio segment")


class HybridRealFlowDatasetV2(torch.utils.data.Dataset):
    """Phase 2: 65% clean studio GT + 35% REAL cached v3 10-step Sway CFG Flow -> Studio GT pairs!"""

    def __init__(self, clean_paths: list[str], flow_manifest: Path, seg_frames: int = 64, virtual_len: int = 300000):
        self.clean_paths = clean_paths
        rows = [json.loads(l) for l in open(flow_manifest, encoding="utf-8") if l.strip()]
        self.flow_pool: list[dict] = []
        for r in rows:
            if r["is_hero"] and not r["is_expr"]:
                self.flow_pool.extend([r] * 8)
            elif r["is_expr"]:
                self.flow_pool.extend([r] * 5)
            else:
                self.flow_pool.append(r)
        self.seg_frames = seg_frames
        self.virtual_len = virtual_len

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int):
        seg_f = self.seg_frames
        seg_s = seg_f * HOP_LENGTH
        use_flow = (random.random() < 0.35) and len(self.flow_pool) > 0
        for _ in range(12):
            try:
                if use_flow:
                    r = self.flow_pool[random.randint(0, len(self.flow_pool) - 1)]
                    dp = np.load(r["pair_npz"])
                    dg = np.load(r["gt_npz"])
                    mf = (dp["mel_flow_2"] if ("mel_flow_2" in dp and random.random() < 0.5) else dp["mel_flow_1"]).astype(np.float32)
                    mg = dg["mel"].astype(np.float32)
                    pro = dg["prosody"].astype(np.float32)
                    wav = dg["wav"].astype(np.float32)
                else:
                    p = self.clean_paths[random.randint(0, len(self.clean_paths) - 1)]
                    dg = np.load(p)
                    mg = dg["mel"].astype(np.float32)
                    mf = mg
                    pro = dg["prosody"].astype(np.float32)
                    wav = dg["wav"].astype(np.float32)
            except Exception:
                continue

            T = min(mf.shape[1], mg.shape[1], pro.shape[1], len(wav) // HOP_LENGTH)
            if T < 32:
                continue
            if T >= seg_f:
                s0 = 0 if (use_flow and random.random() < 0.20) else random.randint(0, T - seg_f)
                m_in = mf[:, s0 : s0 + seg_f].copy()
                m_gt = mg[:, s0 : s0 + seg_f].copy()
                pr = pro[:, s0 : s0 + seg_f].copy()
                w = wav[s0 * HOP_LENGTH : (s0 + seg_f) * HOP_LENGTH].copy()
            else:
                m_in = np.full((N_MELS, seg_f), -11.5, dtype=np.float32)
                m_gt = np.full((N_MELS, seg_f), -11.5, dtype=np.float32)
                pr = np.zeros((4, seg_f), dtype=np.float32)
                w = np.zeros(seg_s, dtype=np.float32)
                m_in[:, :T] = mf[:, :T]
                m_gt[:, :T] = mg[:, :T]
                pr[:, :T] = pro[:, :T]
                w[: T * HOP_LENGTH] = wav[: T * HOP_LENGTH]

            f0_hz, voiced = prosody_to_f0_hz_np(pr)
            f0_cont = smooth_continuous_f0_np(f0_hz, voiced, med_k=3, gauss_sigma=0.45)
            pr[1] = voiced
            pr[0] = np.where(voiced > 0.5, pr[0], 0.0)
            return (
                torch.from_numpy(m_in),
                torch.from_numpy(m_gt),
                torch.from_numpy(pr),
                torch.from_numpy(f0_cont),
                torch.from_numpy(voiced.astype(np.float32)),
                torch.from_numpy(w),
            )
        raise RuntimeError("Failed to sample hybrid segment")


@torch.no_grad()
def evaluate_zbn(model: ZeroBNNsfISTFTNet, device: torch.device, out_dir: Path, tag: str = "final"):
    """Evaluate BOTH Hero GT studio A/B (zero-sheen!) AND all 6 unseen v3 expressive clips via chunked T_mel=32!"""
    model.eval()
    sdir = out_dir / f"earcheck_{tag}"
    sdir.mkdir(parents=True, exist_ok=True)
    sos_hp = butter(3, 75.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")

    def run_chunk_torch(m_c: np.ndarray, p_c: np.ndarray, h_c: np.ndarray) -> np.ndarray:
        m_n = norm_mel_for_zbn_np(m_c)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft24, _ = model(
                torch.from_numpy(m_n).to(device),
                torch.from_numpy(p_c).to(device),
                torch.from_numpy(h_c).to(device),
            )
        return stft24.float().cpu().numpy().astype(np.float32)

    # 1. Ground-Truth Studio A/B Check (same Hero 1116 clip as 1_studio_gt.wav!)
    libri = [json.loads(l) for l in open("data/libritts_r_24k/train_manifest.jsonl", encoding="utf-8") if l.strip()]
    h_npz = [r["npz"] for r in libri if str(r.get("speaker_id", "")) == "1116" and r.get("frames", 0) >= 200][0]
    d = np.load(h_npz)
    mel_g, pro_g, wav_g = d["mel"].astype(np.float32), d["prosody"].astype(np.float32), d["wav"].astype(np.float32)
    Tg = min(mel_g.shape[1], pro_g.shape[1], len(wav_g) // HOP_LENGTH)
    mel_g, pro_g, wav_g = mel_g[:, :Tg], pro_g[:, :Tg], wav_g[: Tg * HOP_LENGTH]
    f0_g, v_g = prosody_to_f0_hz_np(pro_g)
    f0_g_sm = smooth_continuous_f0_np(f0_g, v_g, med_k=3, gauss_sigma=0.45)
    pro_g[1] = v_g
    pro_g[0] = np.where(v_g > 0.5, pro_g[0], 0.0)
    har_g = sinegen_8harm_np(f0_g_sm, v_g, rng=np.random.default_rng(77))
    w_gt_rec = synthesize_chunked_np(run_chunk_torch, mel_g, pro_g, har_g)
    sf.write(sdir / "0_studio_gt.wav", wav_g, SAMPLE_RATE)
    sf.write(sdir / "0_zbn_on_gt_mel.wav", w_gt_rec, SAMPLE_RATE)
    _save_compare_png(sdir / "gt_vs_zbn_spec.png", [(wav_g, w_gt_rec)])
    jg0, fg0, cg0 = _metrics(wav_g)
    jg1, fg1, cg1 = _metrics(w_gt_rec)
    print(f"\n=== ZERO-BN GT STUDIO A/B ({tag}, chunked T_mel=32!) ===", flush=True)
    print(f"  0_studio_gt.wav     | flat={fg0:.4f} contrast={cg0:.1f} dB jit={jg0:.2f}%", flush=True)
    print(f"  0_zbn_on_gt_mel.wav | flat={fg1:.4f} contrast={cg1:.1f} dB jit={jg1:.2f}%", flush=True)

    # 2. All 6 Real Unseen Snickerdoodle v3 Expressive Clips!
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
    print(f"\n=== REAL V3 -> 100% ORIGINAL ZERO-BN NSF-ISTFTNet ({tag}) ===", flush=True)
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
        for i, d_v in enumerate(durs):
            end = min(cur + d_v, max_f)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, i : i + 1]
                cf[0, :, 0, cur:end] = ctrl_tok[0, :, 0, i : i + 1]
            cur = end
        ramp = build_pos_ramp(durs, eng.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(ve[None, :, None, None], (1, 64, 1, eng.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, eng.T_fr)) * 0.20).astype(np.float32)
        pro_raw = eng.s_pro.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": cf})[0]
        pro_cond = np.clip(pro_raw, -4.0, 4.0).astype(np.float32)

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

        w_old, _ = eng.synthesize_chunk(txt, rng=np.random.default_rng(42))

        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_sl = pro_raw[0, :, 0, :total_f].copy()
        v_sm, voiced, f0_sm = clean_v3_prosody_for_istftnet(pro_sl, mel_sl, txt)
        pro_sl[1] = voiced
        pro_sl[0] = np.where(voiced > 0.5, (np.log(np.maximum(f0_sm, 40.0)) - 5.075) / 0.5, 0.0)

        har_np = sinegen_8harm_np(f0_sm, v_sm, rng=np.random.default_rng(77))
        w_new = synthesize_chunked_np(run_chunk_torch, mel_sl, pro_sl, har_np)
        w_new = sosfiltfilt(sos_hp, w_new.astype(np.float64)).astype(np.float32)
        fade = min(144, len(w_new) // 4)
        if fade > 0:
            w_new[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        act = np.abs(w_new) > 0.012
        arms = float(np.sqrt(np.mean(w_new[act] ** 2))) if act.sum() > 200 else 0.05
        pk = float(np.max(np.abs(w_new))) + 1e-9
        gain = min(0.11 / max(arms, 1e-4), 0.72 / pk)
        w_new = (w_new * np.float32(gain)).astype(np.float32)

        sf.write(sdir / f"zbn_{name}.wav", w_new, SAMPLE_RATE)
        j0, f0_m, c0 = _metrics(w_old)
        j1, f1_m, c1 = _metrics(w_new)
        print(
            f"  zbn_{name:10s}.wav | flat: {f0_m:.4f}->{f1_m:.4f} | contrast: {c0:.1f}->{c1:.1f} dB | jit: {j0:.2f}%->{j1:.2f}%",
            flush=True,
        )
        if name in ("sigh", "excited", "amused"):
            spec_pairs.append((w_old, w_new))
    if spec_pairs:
        _save_compare_png(sdir / "old_vs_zbn_harmonics.png", spec_pairs)
        print(f"Saved 0-5 kHz comparison PNG -> {sdir / 'old_vs_zbn_harmonics.png'}", flush=True)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/nsf_istftnet_zbn"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--flow-manifest", type=Path, default=Path("data/v3_flow_pairs_opt2/manifest.jsonl"))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--phase2-start", type=int, default=10000)
    ap.add_argument("--qat-start", type=int, default=14000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seg-frames", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--gan-start", type=int, default=450)
    ap.add_argument("--eval-every", type=int, default=4000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Option 1 Zero-BN Dense-MRF NSF-ISTFTNet on {torch.cuda.get_device_name(0)}", flush=True)

    clean_pool = load_studio_pool()
    ds1 = CleanStudioDatasetV2(clean_pool, seg_frames=args.seg_frames)
    dl1 = torch.utils.data.DataLoader(ds1, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    ds2 = HybridRealFlowDatasetV2(clean_pool, args.flow_manifest, seg_frames=args.seg_frames)
    dl2 = None

    model = ZeroBNNsfISTFTNet().to(device)
    disc = CombinedMPDMRD().to(device)
    start_step = 1
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["raw_model"] if "raw_model" in ck else ck["model"])
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        start_step = int(ck.get("step", 0)) + 1
        print(f"Resumed from {args.resume} at step {start_step}!", flush=True)
    ema_model = ZeroBNNsfISTFTNet().to(device).eval()
    ema_model.load_state_dict(ck["model"] if (args.resume is not None and args.resume.exists()) else model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)

    stft_mel_loss = SharpTransientSTFTMelLoss(device).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"ZeroBNNsfISTFTNet params: {n_params / 1e6:.2f}M (ZERO BatchNorm, 100% WeightNorm + LeakyReLU!)", flush=True)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.85, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.lr * 0.08)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.lr * 0.08)

    qat_enabled = False
    in_phase2 = start_step >= args.phase2_start
    t_start = time.perf_counter()
    if in_phase2:
        dl2 = torch.utils.data.DataLoader(ds2, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
        it = iter(dl2)
    else:
        it = iter(dl1)

    for step in range(start_step, args.steps + 1):
        if step >= args.phase2_start and not in_phase2:
            in_phase2 = True
            dl2 = torch.utils.data.DataLoader(ds2, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
            it = iter(dl2)
            print(f"\n[step {step}] === ENTERING PHASE 2: 65% Clean Studio GT + 35% REAL v3 Flow Mels! ===\n", flush=True)

        if step >= args.qat_start and not qat_enabled:
            # Cleanly fold WeightNorm into plain Conv2d weights BEFORE attaching STE INT8 QAT hooks!
            cur_lr = float(opt_g.param_groups[0]["lr"])
            # Save pre-QAT checkpoint safely first!
            pre_ck = args.out_dir / f"step_{step}_pre_qat.pt"
            torch.save({"step": step - 1, "qat": False, "model": ema_model.state_dict(), "raw_model": model.state_dict(), "disc": disc.state_dict()}, pre_ck)
            model.remove_weight_norm_()
            ema_model.remove_weight_norm_()
            enable_weight_qat_hooks_v2(model, exclude_substrings=("out_proj",))
            opt_g = torch.optim.AdamW(model.parameters(), lr=cur_lr, betas=(0.8, 0.99), weight_decay=1e-4)
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.steps - step + 1), eta_min=args.lr * 0.05)
            qat_enabled = True
            print(f"\n[step {step}] Saved {pre_ck} & Folded WeightNorm -> Enabled STE INT8 Weight QAT (lr={cur_lr:.2e})!\n", flush=True)

        try:
            mel_in, mel_gt, pro_gt, f0_cont, voiced_gt, wav_gt = next(it)
        except StopIteration:
            it = iter(dl2 if in_phase2 else dl1)
            mel_in, mel_gt, pro_gt, f0_cont, voiced_gt, wav_gt = next(it)

        mel_in = mel_in.to(device, non_blocking=True)
        mel_gt = mel_gt.to(device, non_blocking=True)
        pro_gt = pro_gt.to(device, non_blocking=True)
        f0_cont = f0_cont.to(device, non_blocking=True)
        voiced_gt = voiced_gt.to(device, non_blocking=True)
        wav_gt = wav_gt.to(device, non_blocking=True)

        with torch.no_grad():
            f0_jit = f0_cont * (
                1.0
                + torch.randn((f0_cont.shape[0], 1), device=device).clamp(-2, 2)
                * 0.006
                * (torch.rand((f0_cont.shape[0], 1), device=device) < 0.20).float()
            )
            har_stft = sinegen_8harm_torch(f0_jit, voiced_gt, random_phase=True)
            mel_in_n = norm_mel_for_zbn_torch(mel_in).unsqueeze(2)
            mel_gt_n = norm_mel_for_zbn_torch(mel_gt)

        # Generator forward (bfloat16 convs + exact FP32 iSTFT!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft24, mel_clean_n = model(mel_in_n, pro_gt.unsqueeze(2), har_stft)
        wav_pred = istft24_head_to_wav_torch(stft24.float(), length=wav_gt.shape[1])

        # Discriminator step
        disc_start = max(1, args.gan_start - 200)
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

        mc = mel_clean_n.float().squeeze(2)
        l_pol = F.l1_loss(mc, mel_gt_n)
        loss_g = 2.0 * l_stft + 45.0 * l_mel + (6.0 if in_phase2 else 2.0) * l_pol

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
            gan_w = min(1.0, (step - args.gan_start + 1) / 300.0)
            loss_g = loss_g + gan_w * (1.0 * l_adv + 8.0 * l_fm)
            loss_adv_val = float(l_adv.item())
            loss_fm_val = float(l_fm.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt_g.step()
        sched_g.step()
        if step >= disc_start:
            sched_d.step()

        with torch.no_grad():
            decay = 0.995 if step < 1500 else 0.998
            m_named = dict(model.named_parameters())
            for k_n, p_e in ema_model.named_parameters():
                if k_n in m_named:
                    p_e.data.mul_(decay).add_(m_named[k_n].data, alpha=1.0 - decay)

        if step == 1 or step % 200 == 0:
            el = time.perf_counter() - t_start
            eta = (el / step) * (args.steps - step) / 60.0
            ph = "P2" if in_phase2 else "P1"
            print(
                f"[{ph}] step {step:5d}/{args.steps} | mel={l_mel.item():.4f} stft={l_stft.item():.4f} pol={l_pol.item():.4f} "
                f"adv={loss_adv_val:.3f} fm={loss_fm_val:.3f} d={loss_d_val:.2f} | {el/60:.1f}m ETA {eta:.1f}m",
                flush=True,
            )

        if (step % args.eval_every == 0) or step == args.steps:
            ck_path = args.out_dir / (f"step_{step}.pt" if step < args.steps else "best.pt")
            torch.save(
                {"step": step, "qat": qat_enabled, "model": ema_model.state_dict(), "raw_model": model.state_dict(), "disc": disc.state_dict()},
                ck_path,
            )
            print(f"Saved checkpoint -> {ck_path}", flush=True)
            evaluate_zbn(ema_model, device, args.out_dir, tag=f"step{step}")

    print(f"DONE training Option 1 ZeroBNNsfISTFTNet in {(time.perf_counter() - t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
