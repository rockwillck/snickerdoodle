"""Fine-tune Graph 3 Vocoder (AcousticVocosNet) specifically on 24 kHz Single-Voice LJSpeech + expressive_v4_lj.

Starts from onset-polished `checkpoints/graph3_v3/best.pt` and runs 1,500 steps with 5-period MPD + MRD +
256-FFT transient loss + leading 8-frame -11.5 priming + NPU-exact STE INT8 QAT -> checkpoints/graph3_v4/best.pt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss, eval_onset_primed
from snickerdoodle.train_graph3_v2 import (
    CombinedMPDMRD,
    compute_soft_speech_frame_weights,
    enable_weight_qat_hooks_v2,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, default=Path("checkpoints/graph3_v3/best.pt"))
    ap.add_argument("--lj-manifest", type=Path, default=Path("data/ljspeech_24k/train_manifest.jsonl"))
    ap.add_argument("--expr-manifest", type=Path, default=Path("data/expressive_v4_lj/manifest.jsonl"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/ljspeech_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph3_v4"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=8e-5)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning Graph 3 v4 on LJSpeech 24 kHz on {torch.cuda.get_device_name(0)}", flush=True)

    lj_recs = [json.loads(l) for l in open(args.lj_manifest, encoding="utf-8") if l.strip()]
    expr_recs = [json.loads(l) for l in open(args.expr_manifest, encoding="utf-8") if l.strip()] if args.expr_manifest.exists() else []
    val_recs = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()][:64]
    # Pool: 85% studio LJSpeech + 15% LJSpeech expressive (3x)
    pool = lj_recs + expr_recs * 3
    print(f"Graph 3 v4 data: {len(lj_recs)} studio LJSpeech + {len(expr_recs)} expressive (val={len(val_recs)})", flush=True)

    g3 = AcousticVocosNet().to(device)
    disc = CombinedMPDMRD().to(device)
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    g3.load_state_dict(ck["model"])
    if "disc" in ck:
        disc.load_state_dict(ck["disc"])
    enable_weight_qat_hooks_v2(g3, exclude_substrings=("out_proj",))

    criterion = SharpTransientSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)
    opt_g = torch.optim.AdamW(g3.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)

    seg_f = args.seg_frames
    seg_s = (seg_f - 1) * HOP_LENGTH
    lead_pad = 8

    val0, _ = eval_onset_primed(g3, val_recs, criterion, device, args.out_dir, 0, lead_pad=lead_pad)
    print(f"  [Init LJSpeech Val] val_mel_l1 = {val0:.4f}", flush=True)
    best_val = val0

    t0 = time.perf_counter()
    acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
    for step in range(1, args.steps + 1):
        batch = random.choices(pool, k=args.batch_size)
        B = len(batch)
        mel_in = torch.full((B, 80, 1, seg_f + lead_pad), -11.5, dtype=torch.float32)
        pro_in = torch.zeros((B, 4, 1, seg_f + lead_pad), dtype=torch.float32)
        wav_gt = torch.zeros((B, seg_s), dtype=torch.float32)

        for i, r in enumerate(batch):
            d = np.load(r["npz"])
            m = d["mel"].astype(np.float32)
            p = d["prosody"].astype(np.float32)
            w = d["wav"].astype(np.float32)
            T = m.shape[1]
            if T > seg_f:
                s0 = 0 if random.random() < 0.30 else random.randint(0, T - seg_f)
                m_seg = m[:, s0 : s0 + seg_f]
                p_seg = p[:, s0 : s0 + seg_f]
                w_seg = w[s0 * HOP_LENGTH : s0 * HOP_LENGTH + seg_s]
            else:
                m_seg = np.pad(m, ((0, 0), (0, seg_f - T)), constant_values=-11.5)
                p_seg = np.pad(p, ((0, 0), (0, seg_f - T)), constant_values=0.0)
                w_seg = w[:seg_s]
            if len(w_seg) < seg_s:
                w_seg = np.pad(w_seg, (0, seg_s - len(w_seg)))
            mel_in[i, :, 0, lead_pad:] = torch.from_numpy(m_seg)
            pro_in[i, :, 0, lead_pad:] = torch.from_numpy(p_seg)
            wav_gt[i] = torch.from_numpy(w_seg)

        mel_in = mel_in.to(device, non_blocking=True)
        pro_in = pro_in.to(device, non_blocking=True)
        wav_gt = wav_gt.to(device, non_blocking=True)

        # Forward G
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(mel_in, pro_in)
        wav_pred, _, _ = vocos_head_to_wav_torch(stft_out.float()[:, :, :, lead_pad:], window=istft_win)
        wav_pred = wav_pred[:, :seg_s]

        # 1. Update D
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_outs, _ = disc(wav_gt)
            f_outs, _ = disc(wav_pred.detach())
            loss_d = sum(F.mse_loss(ro, torch.ones_like(ro)) + F.mse_loss(fo, torch.zeros_like(fo)) for ro, fo in zip(r_outs, f_outs)) / len(r_outs)
        loss_d.backward()
        nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt_d.step()

        # 2. Update G
        opt_g.zero_grad(set_to_none=True)
        stft_l, mel_l = criterion(wav_pred, wav_gt)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_outs, r_fmaps = disc(wav_gt)
            f_outs, f_fmaps = disc(wav_pred)
            loss_adv = sum(F.mse_loss(fo, torch.ones_like(fo)) for fo in f_outs) / len(f_outs)
            loss_fm = sum(F.l1_loss(ff, rf.detach()) for r_fs, f_fs in zip(r_fmaps, f_fmaps) for rf, ff in zip(r_fs, f_fs)) / sum(len(x) for x in r_fmaps)
        loss_g = 2.5 * stft_l + 45.0 * mel_l + 1.0 * loss_adv + 2.0 * loss_fm
        loss_g.backward()
        nn.utils.clip_grad_norm_(g3.parameters(), 2.0)
        opt_g.step()
        sched_g.step()

        acc["stft"] += float(stft_l.item())
        acc["mel"] += float(mel_l.item())
        acc["adv"] += float(loss_adv.item())
        acc["d"] += float(loss_d.item())
        acc["n"] += 1

        if step % 250 == 0 or step == args.steps:
            n = acc["n"]
            print(
                f"step {step:4d}/{args.steps} | stft={acc['stft']/n:.4f} mel={acc['mel']/n:.4f} "
                f"adv={acc['adv']/n:.4f} d={acc['d']/n:.4f} | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )
            acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

        if step % 500 == 0 or step == args.steps:
            vm, _ = eval_onset_primed(g3, val_recs, criterion, device, args.out_dir, step, lead_pad=lead_pad)
            print(f"  >>> LJSpeech VAL @ {step}: val_mel_l1 = {vm:.4f} (best={best_val:.4f})", flush=True)
            ck_out = {"model": g3.state_dict(), "disc": disc.state_dict(), "step": step, "val_mel_l1": vm}
            torch.save(ck_out, args.out_dir / "latest.pt")
            if vm < best_val or step == args.steps:
                best_val = min(best_val, vm)
                torch.save(ck_out, args.out_dir / "best.pt")

    print(f"Done! Saved checkpoints/graph3_v4/best.pt (val_mel_l1={best_val:.4f}) in {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
