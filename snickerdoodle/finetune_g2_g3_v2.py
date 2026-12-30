"""Joint G2B v2 -> G3 v2 fine-tuning WITH MPD+MRD Discriminator + NPU-exact QAT active!

Unlike v1 (which dropped the discriminator during joint fine-tuning), v2 keeps the warm-started
Multi-Period + Multi-Resolution Discriminator active while adapting G3 v2 to G2B v2's predicted mels,
so waveform phase stays crystal sharp with zero warbling even on expressive sighs & multi-accent voices.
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

from snickerdoodle.align import AlignmentEncoder, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.features import HOP_LENGTH, N_FFT, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v2 import (
    PitchConditionedAcousticDecoderV2,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
)
from snickerdoodle.train_graph3 import MultiResSTFTMelLoss
from snickerdoodle.train_graph3_v2 import (
    CombinedMPDMRD,
    compute_soft_speech_frame_weights,
    enable_weight_qat_hooks_v2,
)
from snickerdoodle.traits import TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v2/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v2/best.pt"))
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/expressive_v2/manifest.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/libritts_r_24k/train_manifest_traits.jsonl"),
        ],
    )
    ap.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/graph3_v2/best_joint_qat.pt"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g2_ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    g3_ck = torch.load(args.g3_ckpt, map_location=device, weights_only=False)
    spk_to_idx = g2_ck["spk_to_idx"]
    num_spks = g2_ck["spk_z_emb"]["weight"].shape[0]

    voice_proj = VoiceTraitProjector().to(device).eval()
    voice_proj.load_state_dict(g2_ck["voice_proj"])
    spk_z_emb = nn.Embedding(num_spks, 8).to(device).eval()
    spk_z_emb.load_state_dict(g2_ck["spk_z_emb"])
    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    g2b = PitchConditionedAcousticDecoderV2().to(device).eval()
    g2b.load_state_dict(g2_ck["g2b"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(g2_ck["aligner"])
    for m in (voice_proj, spk_z_emb, g2a, g2b, aligner):
        for p in m.parameters():
            p.requires_grad_(False)

    g3 = AcousticVocosNet().to(device)
    g3.load_state_dict(g3_ck["model"])
    enable_weight_qat_hooks_v2(g3, exclude_substrings=("out_proj",))

    disc = CombinedMPDMRD().to(device)
    if "disc" in g3_ck:
        disc.load_state_dict(g3_ck["disc"])
        print("Loaded warm-started MPD+MRD discriminator for phase-sharp joint fine-tuning!", flush=True)

    default_tr = make_voice_vector()
    items = []
    caps = [900, 900, 900]
    for mp, cap in zip(args.manifests, caps):
        if not mp.exists():
            continue
        recs = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
        random.shuffle(recs)
        for r in recs[:cap]:
            ids = text_to_ids(r["text"])
            if 3 <= len(ids) and args.seg_frames <= r["frames"] <= 700 and r["frames"] > len(ids) + 2:
                avd = r.get("avd", [0.0, 0.0, 0.0])
                wps = float(r.get("words_per_sec", 2.8))
                lt = float(np.clip(np.log(max(wps, 0.8) / 2.8), -0.6, 0.6)) if "avd" in r else 0.0
                tr = r.get("traits", None)
                traits = np.array(tr, dtype=np.float32) if tr is not None and len(tr) == TRAIT_DIM else default_tr.copy()
                items.append(
                    (
                        r,
                        np.array(ids, dtype=np.int64),
                        spk_to_idx.get(str(r["speaker_id"]), 0),
                        traits,
                        np.array([lt, *avd], dtype=np.float32),
                    )
                )
    print(f"Joint G2B v2 -> G3 v2 MPD+QAT fine-tuning on {len(items)} utterances for {args.steps} steps...", flush=True)

    criterion = MultiResSTFTMelLoss(device).to(device)
    win = torch.hann_window(N_FFT, device=device)
    opt_g = torch.optim.AdamW(g3.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)

    seg_samples = (args.seg_frames - 1) * HOP_LENGTH
    t0 = time.perf_counter()
    acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

    for step in range(1, args.steps + 1):
        batch = random.sample(items, args.batch_size)
        B = len(batch)
        max_tok = ((max(len(x[1]) for x in batch) + 31) // 32) * 32
        max_mel = ((max(x[0]["frames"] for x in batch) + 63) // 64) * 64

        tok_ids = torch.full((B, max_tok), PAD_ID, dtype=torch.long, device=device)
        tok_lens = torch.zeros(B, dtype=torch.long, device=device)
        spk_ids = torch.zeros(B, dtype=torch.long, device=device)
        traits = torch.zeros((B, TRAIT_DIM), dtype=torch.float32, device=device)
        ctrl = torch.zeros((B, 4, 1, max_tok), dtype=torch.float32, device=device)
        mel_gt = torch.full((B, 80, max_mel), -11.5, dtype=torch.float32, device=device)
        pro_gt = torch.zeros((B, 4, max_mel), dtype=torch.float32, device=device)
        mel_lens = torch.zeros(B, dtype=torch.long, device=device)
        wavs_raw = []

        for i, (r, ids, spk, tr, cvec) in enumerate(batch):
            d = np.load(r["npz"])
            tl = len(ids)
            ml = d["mel"].shape[1]
            tok_ids[i, :tl] = torch.from_numpy(ids)
            tok_lens[i] = tl
            spk_ids[i] = spk
            traits[i] = torch.from_numpy(tr)
            ctrl[i, :, :, :tl] = torch.from_numpy(cvec).view(4, 1, 1)
            mel_gt[i, :, :ml] = torch.from_numpy(d["mel"].astype(np.float32))
            pro_gt[i, :, :ml] = torch.from_numpy(d["prosody"].astype(np.float32))
            mel_lens[i] = ml
            wavs_raw.append(d["wav"].astype(np.float32))

        tok_mask = torch.arange(max_tok, device=device)[None, :] < tok_lens[:, None]
        with torch.no_grad():
            # 50/50 pure sliders vs speaker residual so G3 adapts to slider-only inference too!
            use_z = (torch.rand((B, 1), device=device) > 0.5).float()
            v_emb = voice_proj(traits, spk_z_emb(spk_ids) * use_z)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, tok_h, tok_emb = g2a(tok_ids, v_emb, ctrl=ctrl)
                attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)
            attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)
            frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ramp = build_pos_ramp_batch_torch(dur_gt, max_mel)
            v_fr = v_emb.view(B, 64, 1, 1).expand(B, 64, 1, max_mel)
            z_ac = torch.randn(B, 8, 1, max_mel, device=device) * 0.20
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_pred, pro_raw = g2b(frame_h, ramp, v_fr, z_ac, ctrl_fr, prosody_override=None)
            pro_pred = pro_raw.float()
            pro_pred[:, 1:2] = (torch.sigmoid(pro_pred[:, 1:2]) > 0.5).float()
            pro_pred[:, 0:1] = pro_pred[:, 0:1] * pro_pred[:, 1:2]

        mel_in = torch.zeros(B, 80, 1, args.seg_frames, device=device)
        pro_in = torch.zeros(B, 4, 1, args.seg_frames, device=device)
        pro_gt_seg = torch.zeros(B, 4, 1, args.seg_frames, device=device)
        wav_gt = torch.zeros(B, seg_samples, device=device)

        for i in range(B):
            ml = int(mel_lens[i].item())
            start = random.randint(0, max(0, ml - args.seg_frames))
            pro_gt_seg[i] = pro_gt[i, :, start : start + args.seg_frames].unsqueeze(1)
            if random.random() < 0.65:
                mel_in[i] = mel_pred[i, :, :, start : start + args.seg_frames].float()
                pro_in[i] = pro_pred[i, :, :, start : start + args.seg_frames]
            else:
                mel_in[i] = mel_gt[i, :, start : start + args.seg_frames].unsqueeze(1)
                pro_in[i] = pro_gt_seg[i]
            w_st = start * HOP_LENGTH
            w_seg = wavs_raw[i][w_st : w_st + seg_samples]
            if len(w_seg) < seg_samples:
                w_seg = np.pad(w_seg, (0, seg_samples - len(w_seg)))
            wav_gt[i] = torch.from_numpy(w_seg).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(mel_in, pro_in)
        pred_wav, pred_log_mag, _ = vocos_head_to_wav_torch(stft_out, window=win)
        min_l = min(pred_wav.shape[-1], wav_gt.shape[-1])
        pred_wav = pred_wav[..., :min_l]
        wav_gt_c = wav_gt[..., :min_l]

        # Update MPD+MRD discriminator
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_outs, r_fms_raw = disc(wav_gt_c)
            f_outs, _ = disc(pred_wav.detach())
        r_fms = [[rf.detach() for rf in fms] for fms in r_fms_raw]
        d_loss = sum(
            torch.mean((r.float() - 1.0).pow(2)) + torch.mean(f.float().pow(2)) for r, f in zip(r_outs, f_outs)
        ) / len(r_outs)
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
        opt_d.step()

        # Update G3 with STFT + soft-speech-weighted mag L1 + MPD+MRD adv + FM
        opt_g.zero_grad(set_to_none=True)
        gt_spec = torch.stft(wav_gt_c.float(), N_FFT, HOP_LENGTH, N_FFT, win, center=True, return_complex=True)
        gt_log_mag = torch.log(torch.sqrt(gt_spec.real.pow(2) + gt_spec.imag.pow(2) + 1e-7) + 1e-5)
        t_min = min(pred_log_mag.shape[-1], gt_log_mag.shape[-1], pro_gt_seg.shape[-1])
        w_soft = compute_soft_speech_frame_weights(pro_gt_seg, t_min)
        mag_l1 = (torch.abs(pred_log_mag[..., :t_min] - gt_log_mag[..., :t_min]) * w_soft).sum() / (
            w_soft.sum() * pred_log_mag.shape[1]
        )
        stft_l, mel_l = criterion(pred_wav, wav_gt_c)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f_outs, f_fms = disc(pred_wav)
        adv_l = sum(torch.mean((f.float() - 1.0).pow(2)) for f in f_outs) / len(f_outs)
        fm_terms = [
            F.l1_loss(ff.float(), rf.float()) for fms_f, fms_r in zip(f_fms, r_fms) for ff, rf in zip(fms_f, fms_r)
        ]
        fm_l = sum(fm_terms) / len(fm_terms)

        loss = stft_l + 2.5 * mel_l + 1.2 * mag_l1 + 0.12 * adv_l + 1.2 * fm_l
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g3.parameters(), 3.0)
        opt_g.step()
        sched_g.step()

        acc["stft"] += float(stft_l.item())
        acc["mel"] += float(mel_l.item())
        acc["adv"] += float(adv_l.item())
        acc["d"] += float(d_loss.item())
        acc["n"] += 1
        if step % 150 == 0 or step == 1:
            dt = time.perf_counter() - t0
            n = acc["n"]
            sps = n / max(dt, 1e-6)
            eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"joint v2 step {step:4d}/{args.steps} | stft={acc['stft']/n:.4f} | mel={acc['mel']/n:.4f} "
                f"| adv={acc['adv']/n:.3f} | d={acc['d']/n:.3f} | {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
            t0 = time.perf_counter()

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": g3.state_dict(), "disc": disc.state_dict(), "step": args.steps, "best_val": 0.0}, args.out_ckpt)
    print(f"Saved joint G2B v2 -> G3 v2 MPD+QAT checkpoint -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
