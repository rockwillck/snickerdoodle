"""Surgical Frozen-Flow Graph 3 De-Warbler for Snickerdoodle v3.

100% FREEZES G1, G2A, ProsodyPredictorV3, and FlowMelVelocityNetV3 (ZERO changes to timing, pace,
or expressive inflections!). Pre-generates actual 10-step Sway Flow-predicted mels on Radeon 8060S,
then fine-tunes ONLY Graph 3 (AcousticVocosNet) with 5-period MPD + MRD + 256-FFT transient loss +
NPU-exact STE INT8 QAT to turn Flow's exact mel texture into crystal-clear, warble-free 24 kHz audio.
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
import torch.nn as nn
import torch.nn.functional as F

from snickerdoodle.align import AlignmentEncoder, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v3 import (
    TIME_EMB_DIM,
    FlowMelVelocityNetV3,
    ProsodyPredictorV3,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
    denormalize_mel,
    sinusoidal_time_emb_torch,
)
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss, eval_onset_primed
from snickerdoodle.train_graph3_v2 import (
    CombinedMPDMRD,
    compute_soft_speech_frame_weights,
    enable_weight_qat_hooks_v2,
)
from snickerdoodle.traits import TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


@torch.no_grad()
def sample_sway_flow_batch(
    flow_net: FlowMelVelocityNetV3,
    frame_hidden: torch.Tensor,
    pos_ramp: torch.Tensor,
    prosody_cond: torch.Tensor,
    ctrl_frame: torch.Tensor,
    voice_vec: torch.Tensor,
    steps: int = 10,
    cfg_scale: float = 1.45,
    noise_scale: float = 0.30,
) -> torch.Tensor:
    B, _, _, T = frame_hidden.shape
    device = frame_hidden.device
    u = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    ts = 1.0 - (1.0 - u).pow(1.6)  # Sway sampling: denser near t=1 where crisp harmonics form
    x = torch.randn((B, 80, 1, T), device=device, dtype=torch.float32) * noise_scale

    z_fh = torch.zeros_like(frame_hidden)
    z_pr = torch.zeros_like(prosody_cond)
    z_ct = torch.zeros_like(ctrl_frame)
    z_vv = torch.zeros_like(voice_vec)

    for s in range(steps):
        t_val = torch.full((B,), float(ts[s].item()), device=device, dtype=torch.float32)
        dt = float((ts[s + 1] - ts[s]).item())
        t_emb = sinusoidal_time_emb_torch(t_val, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1).expand(B, TIME_EMB_DIM, 1, T)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vc = flow_net(x, frame_hidden, pos_ramp, prosody_cond, ctrl_frame, torch.cat([voice_vec, t_emb], dim=1))
            if cfg_scale > 1.0:
                vu = flow_net(x, z_fh, pos_ramp, z_pr, z_ct, torch.cat([z_vv, t_emb], dim=1))
                v = vu.float() + cfg_scale * (vc.float() - vu.float())
            else:
                v = vc.float()
        x = x + dt * v
    return denormalize_mel(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v3/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v3/best.pt"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/graph3_v3/best_dewarble.pt"))
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Surgical Frozen-Flow Graph 3 De-Warbler on {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Load 100% FROZEN Graph 2 v3 (G2A + Prosody + Flow + Aligner)
    g2_ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    spk_to_idx = g2_ck["spk_to_idx"]
    num_spks = g2_ck["spk_z_emb"]["weight"].shape[0]

    voice_proj = VoiceTraitProjector().to(device).eval()
    voice_proj.load_state_dict(g2_ck["voice_proj"])
    spk_z_emb = nn.Embedding(num_spks, 8).to(device).eval()
    spk_z_emb.load_state_dict(g2_ck["spk_z_emb"])
    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    pro_net = ProsodyPredictorV3().to(device).eval()
    pro_net.load_state_dict(g2_ck["pro_net"])
    flow_net = FlowMelVelocityNetV3().to(device).eval()
    flow_net.load_state_dict(g2_ck["flow_net"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(g2_ck["aligner"])
    for m in (voice_proj, spk_z_emb, g2a, pro_net, flow_net, aligner):
        for p in m.parameters():
            p.requires_grad_(False)

    # Collect ~1,200 diverse utterances (ALL 700 expressive v3 + 100 Hero studio + 250 LibriTTS-R + 250 VCTK)
    default_tr = make_voice_vector()
    raw_items = []
    sources = [
        (Path("data/expressive_v3/manifest.jsonl"), 700, None),
        (Path("data/libritts_r_24k/train_manifest_traits.jsonl"), 120, "1116"),
        (Path("data/libritts_r_24k/train_manifest_traits.jsonl"), 250, None),
        (Path("data/vctk_24k/manifest.jsonl"), 250, None),
    ]
    seen = set()
    for mp, cap, spk_filter in sources:
        if not mp.exists():
            continue
        recs = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
        if spk_filter:
            recs = [r for r in recs if str(r["speaker_id"]) == spk_filter]
        else:
            random.Random(42).shuffle(recs)
        added = 0
        for r in recs:
            if added >= cap:
                break
            if r["id"] in seen or r["frames"] < 60 or r["frames"] > 640:
                continue
            ids = text_to_ids(r["text"])
            if len(ids) < 3 or r["frames"] <= len(ids) + 2:
                continue
            seen.add(r["id"])
            avd = r.get("avd", [0.0, 0.0, 0.0])
            wps = float(r.get("words_per_sec", 2.8))
            lt = float(np.clip(np.log(max(wps, 0.7) / 2.8), -0.65, 0.65)) if "avd" in r else 0.0
            tr = r.get("traits", None)
            traits = np.array(tr, dtype=np.float32) if tr is not None and len(tr) == TRAIT_DIM else default_tr.copy()
            raw_items.append(
                (r, np.array(ids, dtype=np.int64), spk_to_idx.get(str(r["speaker_id"]), 0), traits, np.array([lt, *avd], dtype=np.float32))
            )
            added += 1

    # 2. Pre-generate REAL 10-step Sway Flow mels ONCE in fast GPU batches (~90 sec!)
    print(f"Stage A: Pre-generating real 10-step Sway Flow mels for {len(raw_items)} utterances...", flush=True)
    t_gen = time.perf_counter()
    cached_pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    gen_bs = 16
    for i0 in range(0, len(raw_items), gen_bs):
        batch = raw_items[i0 : i0 + gen_bs]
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
        gt_raws = []

        for i, (r, ids, spk, tr, cvec) in enumerate(batch):
            d = np.load(r["npz"])
            tl, ml = len(ids), d["mel"].shape[1]
            tok_ids[i, :tl] = torch.from_numpy(ids)
            tok_lens[i] = tl
            spk_ids[i] = spk
            traits[i] = torch.from_numpy(tr)
            ctrl[i, :, :, :tl] = torch.from_numpy(cvec).view(4, 1, 1)
            mel_gt[i, :, :ml] = torch.from_numpy(d["mel"].astype(np.float32))
            pro_gt[i, :, :ml] = torch.from_numpy(d["prosody"].astype(np.float32))
            mel_lens[i] = ml
            gt_raws.append((d["mel"].astype(np.float16), d["prosody"].astype(np.float16), d["wav"].astype(np.float32), ml))

        tok_mask = torch.arange(max_tok, device=device)[None, :] < tok_lens[:, None]
        with torch.no_grad():
            # Keep exact speaker z_voice for Hero/anchors (85% keep, 15% slider-only!)
            keep_z = (torch.rand((B, 1), device=device) < 0.85).float()
            v_emb = voice_proj(traits, spk_z_emb(spk_ids) * keep_z)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, tok_h, tok_emb = g2a(tok_ids, v_emb, ctrl=ctrl)
                attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)
            attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)
            frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ramp = build_pos_ramp_batch_torch(dur_gt, max_mel)
            v_fr = v_emb.view(B, 64, 1, 1).expand(B, 64, 1, max_mel)
            z_pro = torch.randn(B, 8, 1, max_mel, device=device) * 0.20
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pro_raw = pro_net(frame_h, ramp, v_fr, z_pro, ctrl_fr).float()
            mel_flow = sample_sway_flow_batch(
                flow_net, frame_h, ramp, torch.clamp(pro_raw, -4.0, 4.0), ctrl_fr, v_fr, steps=10, cfg_scale=1.45, noise_scale=0.30
            )
            pro_pred = pro_raw.clone()
            pro_pred[:, 1:2] = (torch.sigmoid(pro_pred[:, 1:2]) > 0.5).float()
            pro_pred[:, 0:1] = pro_pred[:, 0:1] * pro_pred[:, 1:2]

        mf_np = mel_flow.squeeze(2).cpu().numpy()
        pp_np = pro_pred.squeeze(2).cpu().numpy()
        for i, (mg16, pg16, wav_np, ml) in enumerate(gt_raws):
            cached_pairs.append((mf_np[i, :, :ml].astype(np.float16), pp_np[i, :, :ml].astype(np.float16), mg16, pg16, wav_np))

        if (i0 // gen_bs + 1) % 15 == 0 or i0 + gen_bs >= len(raw_items):
            print(f"  Generated {len(cached_pairs)}/{len(raw_items)} real Flow mels ({time.perf_counter()-t_gen:.1f}s)", flush=True)

    # Free frozen G2 models from VRAM before training G3!
    del voice_proj, spk_z_emb, g2a, pro_net, flow_net, aligner
    torch.cuda.empty_cache()

    # 3. Stage B: Fine-tune ONLY Graph 3 (AcousticVocosNet) with MPD + MRD + 256-FFT + NPU-exact QAT!
    g3 = AcousticVocosNet().to(device)
    disc = CombinedMPDMRD().to(device)
    g3_ck = torch.load(args.g3_ckpt, map_location=device, weights_only=False)
    g3.load_state_dict(g3_ck["model"])
    if "disc" in g3_ck:
        disc.load_state_dict(g3_ck["disc"])
    enable_weight_qat_hooks_v2(g3, exclude_substrings=("out_proj",))

    criterion = SharpTransientSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)
    opt_g = torch.optim.AdamW(g3.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)

    val_items = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    seg_f = args.seg_frames
    seg_s = (seg_f - 1) * HOP_LENGTH
    lead_pad = 8

    print(f"\nStage B: Fine-tuning ONLY Graph 3 De-Warbler for {args.steps} steps (75% real Flow mels / 25% studio GT)...", flush=True)
    t0 = time.perf_counter()
    acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

    for step in range(1, args.steps + 1):
        batch = random.choices(cached_pairs, k=args.batch_size)
        B = len(batch)
        mel_in = torch.zeros(B, 80, 1, seg_f, dtype=torch.float32)
        pro_in = torch.zeros(B, 4, 1, seg_f, dtype=torch.float32)
        pro_gt_seg = torch.zeros(B, 4, 1, seg_f, dtype=torch.float32)
        wav_gt = torch.zeros(B, seg_s, dtype=torch.float32)

        for i, (mf16, pp16, mg16, pg16, wav_np) in enumerate(batch):
            use_flow = random.random() < 0.75
            m_src = mf16.astype(np.float32) if use_flow else mg16.astype(np.float32)
            p_src = pp16.astype(np.float32) if use_flow else pg16.astype(np.float32)
            pg_src = pg16.astype(np.float32)
            T = m_src.shape[1]

            if T < seg_f or random.random() < 0.30:
                # Start-of-utterance crop with 8-frame -11.5 silence priming
                mp = np.pad(m_src, ((0, 0), (lead_pad, 0)), mode="constant", constant_values=-11.5)
                pp = np.pad(p_src, ((0, 0), (lead_pad, 0)), mode="constant", constant_values=0.0)
                gp = np.pad(pg_src, ((0, 0), (lead_pad, 0)), mode="constant", constant_values=0.0)
                wp = np.pad(wav_np, (lead_pad * HOP_LENGTH, 0), mode="constant", constant_values=0.0)
                Tp = mp.shape[1]
                if Tp >= seg_f:
                    ms, ps, gs = mp[:, :seg_f], pp[:, :seg_f], gp[:, :seg_f]
                else:
                    pf = seg_f - Tp
                    ms = np.pad(mp, ((0, 0), (0, pf)), mode="constant", constant_values=-11.5)
                    ps = np.pad(pp, ((0, 0), (0, pf)), mode="constant", constant_values=0.0)
                    gs = np.pad(gp, ((0, 0), (0, pf)), mode="constant", constant_values=0.0)
                ws = wp[:seg_s]
            else:
                st = random.randint(0, T - seg_f)
                ms = m_src[:, st : st + seg_f]
                ps = p_src[:, st : st + seg_f]
                gs = pg_src[:, st : st + seg_f]
                ws = wav_np[st * HOP_LENGTH : st * HOP_LENGTH + seg_s]

            if len(ws) < seg_s:
                ws = np.pad(ws, (0, seg_s - len(ws)))
            mel_in[i, :, 0, :] = torch.from_numpy(ms)
            pro_in[i, :, 0, :] = torch.from_numpy(ps)
            pro_gt_seg[i, :, 0, :] = torch.from_numpy(gs)
            wav_gt[i] = torch.from_numpy(ws)

        mel_in = mel_in.to(device, non_blocking=True)
        pro_in = pro_in.to(device, non_blocking=True)
        pro_gt_seg = pro_gt_seg.to(device, non_blocking=True)
        wav_gt = wav_gt.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(mel_in, pro_in)
        pred_wav, pred_log_mag, _ = vocos_head_to_wav_torch(stft_out, window=istft_win)
        min_l = min(pred_wav.shape[-1], wav_gt.shape[-1])
        pred_wav = pred_wav[..., :min_l]
        wav_gt_c = wav_gt[..., :min_l]

        # Update 5-period MPD + MRD discriminator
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

        # Update ONLY Graph 3 with STFT(256/512/1024/2048) + soft-speech mag + MPD+MRD adv + 1.8x FM + silence-echo!
        opt_g.zero_grad(set_to_none=True)
        gt_spec = torch.stft(wav_gt_c.float(), N_FFT, HOP_LENGTH, N_FFT, istft_win, center=True, return_complex=True)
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

        gt_env = F.avg_pool1d(wav_gt_c.abs().unsqueeze(1), kernel_size=240, stride=240)
        pr_env = F.avg_pool1d(pred_wav.abs().unsqueeze(1), kernel_size=240, stride=240)
        sil_mask = (gt_env < 0.008).float()
        sil_echo = ((pr_env - gt_env).abs() * sil_mask).sum() / sil_mask.sum().clamp(min=1.0)

        g_loss = stft_l + 2.5 * mel_l + 1.2 * mag_l1 + 0.18 * adv_l + 1.8 * fm_l + 6.0 * sil_echo
        g_loss.backward()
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
                f"dewarble {step:4d}/{args.steps} | stft={acc['stft']/n:.4f} | mel={acc['mel']/n:.4f} "
                f"| adv={acc['adv']/n:.3f} | d={acc['d']/n:.3f} | {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
            t0 = time.perf_counter()

        if step % 600 == 0 or step == args.steps:
            vm, echo = eval_onset_primed(g3, val_items, criterion, device, args.out_ckpt.parent / "dewarble_eval", step)
            print(f"  [EVAL step {step}] GT-mel val_mel_l1={vm:.4f} | val_0 pre-echo={echo:.2f}x", flush=True)

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": g3.state_dict(), "disc": disc.state_dict(), "step": args.steps}, args.out_ckpt)
    print(f"Saved de-warbled Graph 3 v3 -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
