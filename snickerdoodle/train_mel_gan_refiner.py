"""Train Snickerdoodle Option 2 — 100% Original NPU-Native 2D Mel-GAN Refiner (`MelGANRefiner2D`).

100% our own architecture & from-scratch weights (zero Kokoro / zero third-party models):
- Loads REAL frame-aligned `(mel_v3_flow, mel_gt, pro_gt, wav_gt)` pairs cached from Snickerdoodle v3's
  exact 10-step Sway CFG Rectified Flow (`data/v3_flow_pairs_opt2/manifest.jsonl`).
- Trains `MelGANRefiner2D` (`2.05M` params, `8.2 ms` on AMD XDNA 2 NPU!) END-TO-END through our FROZEN,
  ear-verified `"1 is clean"` `AcousticVocosNet` (`checkpoints/graph3_v3/best.pt`) with:
    (1) 5-period MPD + MRD Waveform GAN + Feature Matching (directly punishes Vocos phase warble!)
    (2) Multi-Resolution STFT (128/256/512/1024/2048) + 80-bin Waveform Mel Loss
    (3) 2D Harmonic Ribbon Sharpness Loss (L1 + df + dt against exact studio GT mel)
    (4) EMA + STE INT8 Weight QAT for AMD XDNA 2 NPU!
- Evaluates live at midpoint (`step 1500`) & final (`step 3000`) on ALL 6 real unseen Snickerdoodle v3
  expressive clips (`sigh`, `question`, `excited`, `amused`, `fox`, `statement`) + 0-5 kHz PNG!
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
from snickerdoodle.features import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.mel_gan_refiner import MelGANRefiner2D
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import clean_v3_prosody_for_istftnet
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss
from snickerdoodle.speak_v3 import SnickerdoodleV3
from snickerdoodle.train_graph3_v2 import CombinedMPDMRD, enable_weight_qat_hooks_v2
from snickerdoodle.train_nsf_vocos import _metrics, _save_compare_png
from snickerdoodle.vocab import PAD_ID


class RealV3FlowPairDataset(torch.utils.data.Dataset):
    """Frame-exact `(mel_v3_flow, mel_gt, pro_gt, wav_gt)` dataset with 8-frame silence priming."""

    def __init__(self, manifest_path: Path, seg_frames: int = 128, lead_pad: int = 8, virtual_len: int = 100000):
        rows = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()]
        self.pool: list[dict] = []
        n_h = n_e = n_o = 0
        for r in rows:
            if r["is_hero"] and not r["is_expr"]:
                self.pool.extend([r] * 8)
                n_h += 1
            elif r["is_expr"]:
                self.pool.extend([r] * 5)
                n_e += 1
            else:
                self.pool.append(r)
                n_o += 1
        print(f"Real v3 Flow pair pool: hero={n_h}x8 | expr={n_e}x5 | libri={n_o} -> weighted={len(self.pool)}", flush=True)
        self.seg_frames = seg_frames
        self.lead_pad = lead_pad
        self.virtual_len = virtual_len

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, idx: int):
        seg_f = self.seg_frames
        lp = self.lead_pad
        seg_s = (seg_f - 1) * HOP_LENGTH
        for _ in range(12):
            r = self.pool[random.randint(0, len(self.pool) - 1)]
            try:
                dp = np.load(r["pair_npz"])
                dg = np.load(r["gt_npz"])
                if "mel_flow_2" in dp and random.random() < 0.50:
                    mf = dp["mel_flow_2"].astype(np.float32)
                else:
                    mf = dp["mel_flow_1"].astype(np.float32)
                mg = dg["mel"].astype(np.float32)
                pg = dg["prosody"].astype(np.float32)
                wg = dg["wav"].astype(np.float32)
            except Exception:
                continue

            T = min(mf.shape[1], mg.shape[1], pg.shape[1], len(wg) // HOP_LENGTH)
            if T < 36:
                continue
            if T >= seg_f:
                # 25% start-of-utterance focus so onset ('Finally...', 'The...') is razor-sharp!
                s0 = 0 if random.random() < 0.25 else random.randint(0, T - seg_f)
                mf_s = mf[:, s0 : s0 + seg_f].copy()
                mg_s = mg[:, s0 : s0 + seg_f].copy()
                pg_s = pg[:, s0 : s0 + seg_f].copy()
                wg_s = wg[s0 * HOP_LENGTH : s0 * HOP_LENGTH + seg_s].copy()
            else:
                mf_s = np.full((N_MELS, seg_f), -11.5, dtype=np.float32)
                mg_s = np.full((N_MELS, seg_f), -11.5, dtype=np.float32)
                pg_s = np.zeros((4, seg_f), dtype=np.float32)
                wg_s = np.zeros(seg_s, dtype=np.float32)
                mf_s[:, :T] = mf[:, :T]
                mg_s[:, :T] = mg[:, :T]
                pg_s[:, :T] = pg[:, :T]
                n_w = min(len(wg), seg_s)
                wg_s[:n_w] = wg[:n_w]

            if len(wg_s) < seg_s:
                wg_s = np.pad(wg_s, (0, seg_s - len(wg_s)))

            # 10% identity clean-mel pass-through so already-clean speech is never over-processed!
            if random.random() < 0.10:
                mf_s = mg_s.copy()

            # Prepend 8-frame -11.5 silence priming matching exact Graph 3 runtime!
            mf_in = np.full((N_MELS, seg_f + lp), -11.5, dtype=np.float32)
            mg_in = np.full((N_MELS, seg_f + lp), -11.5, dtype=np.float32)
            pg_in = np.zeros((4, seg_f + lp), dtype=np.float32)
            mf_in[:, lp:] = mf_s
            mg_in[:, lp:] = mg_s
            pg_in[:, lp:] = pg_s
            return (
                torch.from_numpy(mf_in),
                torch.from_numpy(mg_in),
                torch.from_numpy(pg_in),
                torch.from_numpy(wg_s),
            )
        raise RuntimeError("Failed to load Flow pair")


@torch.no_grad()
def evaluate_option2(
    refiner: MelGANRefiner2D,
    g3_frozen: AcousticVocosNet,
    device: torch.device,
    out_dir: Path,
    tag: str = "final",
):
    """Run REAL unseen Snickerdoodle v3 -> MelGANRefiner2D -> Frozen Clean AcousticVocosNet on 6 clips!"""
    refiner.eval()
    g3_frozen.eval()
    sdir = out_dir / f"earcheck_{tag}"
    sdir.mkdir(parents=True, exist_ok=True)
    win = torch.hann_window(N_FFT, device=device)
    sos_hp = butter(3, 75.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")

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
    print(f"\n=== REAL V3 -> 100% ORIGINAL OPTION 2 MEL-GAN REFINER -> FROZEN VOCOS ({tag}) ===", flush=True)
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

        # Baseline old v3 Vocos audio for direct comparison
        w_old, _ = eng.synthesize_chunk(txt, rng=np.random.default_rng(42))

        # Clean prosody (de-rippled F0 + phantom-twang fix + mel-rescued voicing + '?' rise!)
        lp = eng.lead_pad
        T_use = lp + total_f + 4
        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_sl = pro_raw[0, :, 0, :total_f].copy()
        _, voiced, f0_sm = clean_v3_prosody_for_istftnet(pro_sl, mel_sl, txt)
        pro_sl[1] = voiced
        pro_sl[0] = np.where(voiced > 0.5, (np.log(np.maximum(f0_sm, 40.0)) - 5.075) / 0.5, 0.0)

        mel_in = np.full((1, 80, 1, T_use), -11.5, dtype=np.float32)
        pro_in = np.zeros((1, 4, 1, T_use), dtype=np.float32)
        mel_in[0, :, 0, lp : lp + total_f] = mel_sl
        pro_in[0, :, 0, lp : lp + total_f] = pro_sl

        m_t = torch.from_numpy(mel_in).to(device)
        p_t = torch.from_numpy(pro_in).to(device)
        m_ref = refiner(m_t, p_t)
        stft_out = g3_frozen(m_ref, p_t)
        wav_full, _, _ = vocos_head_to_wav_torch(stft_out, window=win)
        w_new = wav_full[0, lp * HOP_LENGTH : (lp + total_f) * HOP_LENGTH].cpu().numpy().astype(np.float32)

        w_new = sosfiltfilt(sos_hp, w_new.astype(np.float64)).astype(np.float32)
        fade = min(144, len(w_new) // 4)
        if fade > 0:
            w_new[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        act = np.abs(w_new) > 0.012
        arms = float(np.sqrt(np.mean(w_new[act] ** 2))) if act.sum() > 200 else 0.05
        pk = float(np.max(np.abs(w_new))) + 1e-9
        gain = min(0.11 / max(arms, 1e-4), 0.72 / pk)
        w_new = (w_new * np.float32(gain)).astype(np.float32)

        sf.write(sdir / f"opt2_{name}.wav", w_new, SAMPLE_RATE)
        j0, f0_m, c0 = _metrics(w_old)
        j1, f1_m, c1 = _metrics(w_new)
        print(
            f"  opt2_{name:10s}.wav | flat: {f0_m:.4f}->{f1_m:.4f} | contrast: {c0:.1f}->{c1:.1f} dB | jit: {j0:.2f}%->{j1:.2f}%",
            flush=True,
        )
        if name in ("sigh", "excited", "amused"):
            spec_pairs.append((w_old, w_new))
    if spec_pairs:
        _save_compare_png(sdir / "old_vs_opt2_harmonics.png", spec_pairs)
        print(f"Saved 0-5 kHz comparison PNG -> {sdir / 'old_vs_opt2_harmonics.png'}", flush=True)
    refiner.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-manifest", type=Path, default=Path("data/v3_flow_pairs_opt2/manifest.jsonl"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v3/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/mel_gan_refiner_v1"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lead-pad", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--gan-start", type=int, default=250)
    ap.add_argument("--qat-start", type=int, default=2400)
    ap.add_argument("--eval-every", type=int, default=1500)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Option 2 MelGANRefiner2D end-to-end through FROZEN Vocos on {torch.cuda.get_device_name(0)}", flush=True)

    ds = RealV3FlowPairDataset(args.pairs_manifest, seg_frames=args.seg_frames, lead_pad=args.lead_pad)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    # Load FROZEN clean AcousticVocosNet (already verified '1 is clean' on studio mel!)
    g3_ck = torch.load(args.g3_ckpt, map_location=device, weights_only=False)
    g3_frozen = AcousticVocosNet().to(device).eval()
    g3_frozen.load_state_dict(g3_ck["model"])
    for p in g3_frozen.parameters():
        p.requires_grad_(False)
    print(f"Loaded FROZEN clean AcousticVocosNet from {args.g3_ckpt}!", flush=True)

    disc = CombinedMPDMRD().to(device)
    if "disc" in g3_ck:
        disc.load_state_dict(g3_ck["disc"])
        print("Warm-started 5-period MPD+MRD discriminator from Graph 3 v3!", flush=True)

    refiner = MelGANRefiner2D().to(device)
    ema_refiner = copy.deepcopy(refiner).eval()
    for p in ema_refiner.parameters():
        p.requires_grad_(False)
    print(f"MelGANRefiner2D params: {sum(p.numel() for p in refiner.parameters())/1e6:.2f}M (100% ours!)", flush=True)

    stft_mel_loss = SharpTransientSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)

    opt_g = torch.optim.AdamW(refiner.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.lr * 0.08)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.lr * 0.08)

    lp = args.lead_pad
    seg_s = (args.seg_frames - 1) * HOP_LENGTH
    qat_enabled = False
    t_start = time.perf_counter()
    it = iter(dl)

    for step in range(1, args.steps + 1):
        try:
            mf_in, mg_in, pg_in, wav_gt = next(it)
        except StopIteration:
            it = iter(dl)
            mf_in, mg_in, pg_in, wav_gt = next(it)

        mf_in = mf_in.to(device, non_blocking=True).unsqueeze(2)   # [B, 80, 1, T+lp]
        mg_in = mg_in.to(device, non_blocking=True).unsqueeze(2)
        pg_in = pg_in.to(device, non_blocking=True).unsqueeze(2)   # [B, 4, 1, T+lp]
        wav_gt = wav_gt.to(device, non_blocking=True)              # [B, seg_s]

        if step == args.qat_start and not qat_enabled:
            enable_weight_qat_hooks_v2(refiner)
            qat_enabled = True
            print(f"[step {step}] Enabled STE INT8 Weight QAT hooks on MelGANRefiner2D!", flush=True)

        # Forward: MelGANRefiner2D -> FROZEN clean AcousticVocosNet -> exact FP32 iSTFT!
        mel_ref = refiner(mf_in, pg_in)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3_frozen(mel_ref, pg_in)
        wav_pred, _, _ = vocos_head_to_wav_torch(stft_out.float()[:, :, :, lp:], window=istft_win)
        wav_pred = wav_pred[:, :seg_s]

        # Discriminator step
        disc_start = max(1, args.gan_start - 100)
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

        # Generator (MelGANRefiner2D) step
        opt_g.zero_grad(set_to_none=True)
        l_stft, l_wmel = stft_mel_loss(wav_pred, wav_gt)

        mr = mel_ref[:, :, 0, lp:]
        mg = mg_in[:, :, 0, lp:]
        l_mel = F.l1_loss(mr, mg)
        l_df = F.l1_loss(mr[:, 1:, :] - mr[:, :-1, :], mg[:, 1:, :] - mg[:, :-1, :])
        l_dt = F.l1_loss(mr[:, :, 1:] - mr[:, :, :-1], mg[:, :, 1:] - mg[:, :, :-1])
        loss_2d = l_mel + 0.6 * l_df + 0.4 * l_dt

        loss_g = 2.0 * l_stft + 35.0 * l_wmel + 12.0 * loss_2d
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
            gan_w = min(1.0, (step - args.gan_start + 1) / 150.0)
            loss_g = loss_g + gan_w * (1.0 * l_adv + 10.0 * l_fm)
            loss_adv_val = float(l_adv.item())
            loss_fm_val = float(l_fm.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 3.0)
        opt_g.step()
        sched_g.step()
        if step >= disc_start:
            sched_d.step()

        with torch.no_grad():
            decay = 0.994 if step < 800 else 0.997
            for p_e, p_m in zip(ema_refiner.parameters(), refiner.parameters()):
                p_e.data.mul_(decay).add_(p_m.data, alpha=1.0 - decay)
            for b_e, b_m in zip(ema_refiner.buffers(), refiner.buffers()):
                b_e.data.copy_(b_m.data)

        if step == 1 or step % 100 == 0:
            el = time.perf_counter() - t_start
            eta = (el / step) * (args.steps - step) / 60.0
            print(
                f"step {step:4d}/{args.steps} | wmel={l_wmel.item():.4f} stft={l_stft.item():.4f} mel2d={l_mel.item():.4f} "
                f"adv={loss_adv_val:.3f} fm={loss_fm_val:.3f} d={loss_d_val:.2f} | {el/60:.1f}m ETA {eta:.1f}m",
                flush=True,
            )

        if step == args.eval_every or step == args.steps:
            ck_path = args.out_dir / (f"step_{step}.pt" if step < args.steps else "best.pt")
            torch.save({"step": step, "model": ema_refiner.state_dict(), "raw_model": refiner.state_dict(), "disc": disc.state_dict()}, ck_path)
            print(f"Saved checkpoint -> {ck_path}", flush=True)
            evaluate_option2(ema_refiner, g3_frozen, device, args.out_dir, tag=f"step{step}")

    print(f"DONE training Option 2 MelGANRefiner2D in {(time.perf_counter() - t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
