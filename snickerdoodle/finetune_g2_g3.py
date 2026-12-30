"""Joint G2B -> G3 fine-tuning + QAT to eliminate train/test mel mismatch warbling.

Runs frozen Graph 2A + Graph 2B on real aligned utterances to produce predicted (mel, prosody),
then fine-tunes Graph 3 directly on those predicted mels (mixed 50/50 with ground-truth mels)
with STE INT8 QAT enabled so Graph 3 outputs clean, warble-free 24 kHz audio on the XDNA 2 NPU.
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
import soundfile as sf
import torch
import torch.nn.functional as F

from snickerdoodle.align import AlignmentEncoder, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, FrameAcousticDecoder, TextProsodyEncoder
from snickerdoodle.train_graph3 import MultiResSTFTMelLoss, enable_weight_qat_hooks
from snickerdoodle.vocab import PAD_ID, VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v1/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v1/best.pt"))
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[Path("data/expressive_voxcpm2/manifest.jsonl"), Path("data/libritts_r_24k/train_manifest.jsonl")],
    )
    ap.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/graph3_v1/best_joint_qat.pt"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g2_ckpt = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    g3_ckpt = torch.load(args.g3_ckpt, map_location=device, weights_only=False)
    spk_to_idx = g2_ckpt["spk_to_idx"]
    num_spks = g2_ckpt["g2a"]["spk_emb.weight"].shape[0]

    g2a = TextProsodyEncoder(len(VOCAB), num_speakers=num_spks).to(device).eval()
    g2a.load_state_dict(g2_ckpt["g2a"])
    g2b = FrameAcousticDecoder().to(device).eval()
    g2b.load_state_dict(g2_ckpt["g2b"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(g2_ckpt["aligner"])
    for m in (g2a, g2b, aligner):
        for p in m.parameters():
            p.requires_grad_(False)

    g3 = AcousticVocosNet().to(device)
    g3.load_state_dict(g3_ckpt["model"])
    enable_weight_qat_hooks(g3)

    # Load up to 2,000 utterances (prioritizing expressive corpus!)
    items = []
    for mp in args.manifests:
        if not mp.exists():
            continue
        recs = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
        random.shuffle(recs)
        for r in recs[:1200]:
            ids = text_to_ids(r["text"])
            if 3 <= len(ids) and args.seg_frames <= r["frames"] <= 700 and r["frames"] > len(ids) + 2:
                avd = r.get("avd", [0.0, 0.0, 0.0])
                wps = float(r.get("words_per_sec", 2.8))
                lt = float(np.clip(np.log(max(wps, 0.8) / 2.8), -0.6, 0.6)) if "avd" in r else 0.0
                items.append((r, np.array(ids, dtype=np.int64), spk_to_idx.get(str(r["speaker_id"]), 0), np.array([lt, *avd], dtype=np.float32)))
    print(f"Joint G2B->G3 QAT fine-tuning on {len(items)} utterances for {args.steps} steps...", flush=True)

    criterion = MultiResSTFTMelLoss(device).to(device)
    win = torch.hann_window(N_FFT, device=device)
    opt = torch.optim.AdamW(g3.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-6)

    seg_samples = (args.seg_frames - 1) * HOP_LENGTH
    t0 = time.perf_counter()
    acc = {"stft": 0.0, "mel": 0.0, "n": 0}

    for step in range(1, args.steps + 1):
        batch = random.sample(items, args.batch_size)
        B = len(batch)
        max_tok = ((max(len(x[1]) for x in batch) + 31) // 32) * 32
        max_mel = ((max(x[0]["frames"] for x in batch) + 63) // 64) * 64

        tok_ids = torch.full((B, max_tok), PAD_ID, dtype=torch.long, device=device)
        tok_lens = torch.zeros(B, dtype=torch.long, device=device)
        spk_ids = torch.zeros(B, dtype=torch.long, device=device)
        ctrl = torch.zeros((B, 4, 1, max_tok), dtype=torch.float32, device=device)
        mel_gt = torch.full((B, 80, max_mel), -11.5, dtype=torch.float32, device=device)
        pro_gt = torch.zeros((B, 4, max_mel), dtype=torch.float32, device=device)
        mel_lens = torch.zeros(B, dtype=torch.long, device=device)
        wavs_raw = []

        for i, (r, ids, spk, cvec) in enumerate(batch):
            d = np.load(r["npz"])
            tl = len(ids)
            ml = d["mel"].shape[1]
            tok_ids[i, :tl] = torch.from_numpy(ids)
            tok_lens[i] = tl
            spk_ids[i] = spk
            ctrl[i, :, :, :tl] = torch.from_numpy(cvec).view(4, 1, 1)
            mel_gt[i, :, :ml] = torch.from_numpy(d["mel"].astype(np.float32))
            pro_gt[i, :, :ml] = torch.from_numpy(d["prosody"].astype(np.float32))
            mel_lens[i] = ml
            wavs_raw.append(d["wav"].astype(np.float32))

        tok_mask = torch.arange(max_tok, device=device)[None, :] < tok_lens[:, None]
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, tok_h, tok_emb = g2a(tok_ids, spk_ids, ctrl=ctrl)
                attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)
            attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)
            frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ramp = build_pos_ramp_batch_torch(dur_gt, max_mel)
            spk_f = g2a.spk_emb(spk_ids).view(B, g2a.spk_dim, 1, 1).expand(B, g2a.spk_dim, 1, max_mel)
            z_ac = torch.randn(B, 8, 1, max_mel, device=device) * 0.25
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_pred, pro_raw = g2b(frame_h, ramp, spk_f, z_ac)
            pro_pred = pro_raw.float()
            pro_pred[:, 1:2] = (torch.sigmoid(pro_pred[:, 1:2]) > 0.5).float()
            pro_pred[:, 0:1] = pro_pred[:, 0:1] * pro_pred[:, 1:2]

        # Crop seg_frames chunks (65% G2B-predicted mel, 35% ground-truth mel so crispness stays high!)
        mel_in = torch.zeros(B, 80, 1, args.seg_frames, device=device)
        pro_in = torch.zeros(B, 4, 1, args.seg_frames, device=device)
        wav_gt = torch.zeros(B, seg_samples, device=device)

        for i in range(B):
            ml = int(mel_lens[i].item())
            start = random.randint(0, max(0, ml - args.seg_frames))
            use_pred = random.random() < 0.65
            if use_pred:
                mel_in[i] = mel_pred[i, :, :, start : start + args.seg_frames].float()
                pro_in[i] = pro_pred[i, :, :, start : start + args.seg_frames]
            else:
                mel_in[i] = mel_gt[i, :, start : start + args.seg_frames].unsqueeze(1)
                pro_in[i] = pro_gt[i, :, start : start + args.seg_frames].unsqueeze(1)
            w_st = start * HOP_LENGTH
            w_seg = wavs_raw[i][w_st : w_st + seg_samples]
            if len(w_seg) < seg_samples:
                w_seg = np.pad(w_seg, (0, seg_samples - len(w_seg)))
            wav_gt[i] = torch.from_numpy(w_seg).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(mel_in, pro_in)
        pred_wav, pred_log_mag, _ = vocos_head_to_wav_torch(stft_out, window=win)
        min_l = min(pred_wav.shape[-1], wav_gt.shape[-1])
        pred_wav = pred_wav[..., :min_l]
        wav_gt_c = wav_gt[..., :min_l]

        gt_spec = torch.stft(wav_gt_c.float(), N_FFT, HOP_LENGTH, N_FFT, win, center=True, return_complex=True)
        gt_log_mag = torch.log(torch.sqrt(gt_spec.real.pow(2) + gt_spec.imag.pow(2) + 1e-7) + 1e-5)
        t_min = min(pred_log_mag.shape[-1], gt_log_mag.shape[-1])
        mag_l1 = F.l1_loss(pred_log_mag[..., :t_min], gt_log_mag[..., :t_min])

        stft_l, mel_l = criterion(pred_wav, wav_gt_c)
        loss = stft_l + 2.5 * mel_l + 1.0 * mag_l1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g3.parameters(), 3.0)
        opt.step()
        sched.step()

        acc["stft"] += float(stft_l.item())
        acc["mel"] += float(mel_l.item())
        acc["n"] += 1
        if step % 150 == 0 or step == 1:
            dt = time.perf_counter() - t0
            n = acc["n"]
            print(f"joint step {step:4d}/{args.steps} | stft={acc['stft']/n:.4f} | mel={acc['mel']/n:.4f} | {n/max(dt,1e-6):.2f} steps/s", flush=True)
            acc = {"stft": 0.0, "mel": 0.0, "n": 0}
            t0 = time.perf_counter()

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": g3.state_dict(), "step": args.steps, "best_val": 0.0}, args.out_ckpt)
    print(f"Saved joint G2B->G3 QAT checkpoint -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
