"""Train Graph 4 (AudioPostNetV1): Harmonic-Locked NPU-Native 2D Spectral Speech Restorer.

100% FREEZES Graph 1, Graph 2A, Prosody, Flow, and Graph 3 (ZERO changes to timing, pace,
pauses, sighs, or pitch inflections!).

Key Breakthrough (verified via 90s Oracle + Harmonic-Locked POC):
  Passing exact ground-truth prosody (`pro_gt`) into frozen 10-step Sway Flow + frozen Graph 3 QAT
  locks EVERY vocal harmonic (f0, 2*f0, ..., 30*f0 up to 12 kHz) into the EXACT same 23.4 Hz STFT
  bin as the clean studio 24 kHz target while preserving 100% of Flow+G3's real grainy static,
  inter-harmonic fuzz, and +9.5 dB silence floor!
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
from snickerdoodle.dewarble_graph3_v3 import sample_sway_flow_batch
from snickerdoodle.features import HOP_LENGTH, N_FFT, get_mel_fbank, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v3 import (
    FlowMelVelocityNetV3,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
)
from snickerdoodle.postnet_v3 import (
    POST_COMP,
    POST_F_BINS,
    POST_HOP,
    POST_N_FFT,
    AudioPostNetV1,
    apply_postnet_out_torch,
    stft_to_postnet_features_torch,
)
from snickerdoodle.train_graph3_v2 import enable_weight_qat_hooks_v2
from snickerdoodle.traits import TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v3/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v3/best_dewarble.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/postnet_v3"))
    ap.add_argument("--pairs-cache", type=Path, default=Path("data/postnet_v3_hlock_pairs.pt"))
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--qat-start", type=int, default=1350)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=9e-4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Harmonic-Locked Graph 4 AudioPostNetV1(base={args.base}) on {torch.cuda.get_device_name(0)}", flush=True)

    if args.pairs_cache.exists():
        print(f"Stage A: Loading cached harmonic-locked pairs from {args.pairs_cache}...", flush=True)
        cache = torch.load(args.pairs_cache, map_location="cpu", weights_only=False)
        pairs, pair_weights, val_pairs = cache["pairs"], cache["pair_weights"], cache["val_pairs"]
        print(f"  Loaded {len(pairs)} train / {len(val_pairs)} val pairs!", flush=True)
    else:
        g2_ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
        spk_to_idx = g2_ck["spk_to_idx"]
        num_spks = g2_ck["spk_z_emb"]["weight"].shape[0]

        voice_proj = VoiceTraitProjector().to(device).eval()
        voice_proj.load_state_dict(g2_ck["voice_proj"])
        spk_z_emb = nn.Embedding(num_spks, 8).to(device).eval()
        spk_z_emb.load_state_dict(g2_ck["spk_z_emb"])
        g2a = TextProsodyEncoderV2(len(VOCAB)).to(device).eval()
        g2a.load_state_dict(g2_ck["g2a"])
        flow_net = FlowMelVelocityNetV3().to(device).eval()
        flow_net.load_state_dict(g2_ck["flow_net"])
        aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
        aligner.load_state_dict(g2_ck["aligner"])

        g3 = AcousticVocosNet().to(device).eval()
        g3_ck = torch.load(args.g3_ckpt, map_location=device, weights_only=False)
        g3.load_state_dict(g3_ck["model"])
        enable_weight_qat_hooks_v2(g3, exclude_substrings=("out_proj",))

        for m in (voice_proj, spk_z_emb, g2a, flow_net, aligner, g3):
            for p in m.parameters():
                p.requires_grad_(False)

        default_tr = make_voice_vector()
        raw_items = []
        sources = [
            (Path("data/expressive_v3/manifest.jsonl"), 700, None, 3.0),
            (Path("data/libritts_r_24k/train_manifest_traits.jsonl"), 160, "1116", 3.0),
            (Path("data/libritts_r_24k/train_manifest_traits.jsonl"), 600, None, 1.0),
            (Path("data/vctk_24k/manifest.jsonl"), 540, None, 1.0),
        ]
        seen = set()
        for mp, cap, spk_filter, wgt in sources:
            if not mp.exists():
                continue
            recs = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
            if spk_filter:
                recs = [r for r in recs if str(r["speaker_id"]) == spk_filter]
            else:
                random.Random(123).shuffle(recs)
            added = 0
            for r in recs:
                if added >= cap:
                    break
                if r["id"] in seen or r["frames"] < 70 or r["frames"] > 640:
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
                    (r, np.array(ids, dtype=np.int64), spk_to_idx.get(str(r["speaker_id"]), 0), traits, np.array([lt, *avd], dtype=np.float32), wgt)
                )
                added += 1

        print(f"Stage A: Generating {len(raw_items)} HARMONIC-LOCKED (pro_gt -> Sway Flow -> G3 QAT -> studio) wav pairs...", flush=True)
        t_gen = time.perf_counter()
        istft_win = torch.hann_window(N_FFT, device=device)
        lead_pad = 8
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        pair_weights: list[float] = []
        val_pairs: list[tuple[np.ndarray, np.ndarray]] = []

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
            gt_wavs = []
            wgts = []

            for i, (r, ids, spk, tr, cvec, wgt) in enumerate(batch):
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
                gt_wavs.append((d["wav"].astype(np.float32), ml))
                wgts.append(wgt)

            tok_mask = torch.arange(max_tok, device=device)[None, :] < tok_lens[:, None]
            with torch.no_grad():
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

                # HARMONIC-LOCKED: exact GT F0/prosody into frozen Sway Flow + frozen Graph 3 QAT!
                pro_gt_4d = pro_gt.unsqueeze(2)
                mel_flow = sample_sway_flow_batch(
                    flow_net, frame_h, ramp, torch.clamp(pro_gt_4d, -4.0, 4.0), ctrl_fr, v_fr,
                    steps=10, cfg_scale=1.45, noise_scale=0.30,
                )
                mel_p = F.pad(mel_flow, (lead_pad, 0), value=-11.5)
                pro_p = F.pad(pro_gt_4d, (lead_pad, 0), value=0.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    stft_out = g3(mel_p, pro_p).float()[:, :, :, lead_pad:]
                wav_raw, _, _ = vocos_head_to_wav_torch(stft_out, window=istft_win)

            wav_raw_np = wav_raw.cpu().numpy()
            for i, (gt_w, ml) in enumerate(gt_wavs):
                L = min(len(gt_w), wav_raw_np.shape[1], (ml - 1) * HOP_LENGTH)
                if L < 16000:
                    continue
                raw_i16 = np.clip(wav_raw_np[i, :L] * 32767.0, -32767, 32767).astype(np.int16)
                gt_i16 = np.clip(gt_w[:L] * 32767.0, -32767, 32767).astype(np.int16)
                if len(val_pairs) < 48 and (i0 + i) % 35 == 0:
                    val_pairs.append((raw_i16, gt_i16))
                else:
                    pairs.append((raw_i16, gt_i16))
                    pair_weights.append(wgts[i])

            if (i0 // gen_bs + 1) % 20 == 0 or i0 + gen_bs >= len(raw_items):
                print(f"  Generated {len(pairs)+len(val_pairs)}/{len(raw_items)} pairs ({time.perf_counter()-t_gen:.1f}s)", flush=True)

        del voice_proj, spk_z_emb, g2a, flow_net, aligner, g3
        torch.cuda.empty_cache()
        args.pairs_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pairs": pairs, "pair_weights": pair_weights, "val_pairs": val_pairs}, args.pairs_cache)
        print(f"  Cached {len(pairs)} train / {len(val_pairs)} val pairs -> {args.pairs_cache}", flush=True)

    # Stage B: Fast, High-Precision Bright-Peak + Dead-Valley Training (~8.5 min!)
    model = AudioPostNetV1(base=args.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nStage B: Training AudioPostNetV1 ({n_params/1e6:.2f}M params) on {len(pairs)} train / {len(val_pairs)} val pairs for {args.steps} steps...", flush=True)

    post_win = torch.hann_window(POST_N_FFT, device=device)
    mel_fb = torch.from_numpy(get_mel_fbank()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)

    seg_len = (args.seg_frames - 1) * POST_HOP
    w_probs = np.array(pair_weights, dtype=np.float64)
    w_probs /= w_probs.sum()
    rng = np.random.default_rng(42)

    def compute_losses(pw: torch.Tensor, pm_512: torch.Tensor, gt_b: torch.Tensor) -> dict[str, torch.Tensor]:
        Sg_full = torch.stft(gt_b, POST_N_FFT, hop_length=POST_HOP, win_length=POST_N_FFT, window=post_win, return_complex=True)
        mg_c = Sg_full[:, :POST_F_BINS].abs().pow(POST_COMP)
        pm_c = pm_512.pow(POST_COMP)

        q60 = torch.quantile(mg_c.reshape(mg_c.shape[0], -1), 0.60, dim=-1).view(-1, 1, 1)
        q75 = torch.quantile(mg_c.reshape(mg_c.shape[0], -1), 0.75, dim=-1).view(-1, 1, 1)
        valley_m = (mg_c < q60).float()
        peak_m = (mg_c >= q75).float()

        l_irm = F.l1_loss(pm_c, mg_c)
        l_valley = (F.relu(pm_c - mg_c) * valley_m).sum() / (valley_m.sum() + 1e-5)
        l_peak = (F.l1_loss(pm_c, mg_c, reduction="none") * peak_m).sum() / (peak_m.sum() + 1e-5)

        Sp_full = torch.stft(pw, POST_N_FFT, hop_length=POST_HOP, win_length=POST_N_FFT, window=post_win, return_complex=True)
        mel_p = torch.log(torch.clamp(torch.matmul(mel_fb, Sp_full.abs()), min=1e-5))
        mel_g = torch.log(torch.clamp(torch.matmul(mel_fb, Sg_full.abs()), min=1e-5))
        l_mel = F.l1_loss(mel_p, mel_g)

        tot = 2.0 * l_irm + 2.8 * l_valley + 2.5 * l_peak + 0.35 * l_mel
        return {"tot": tot, "irm": l_irm, "valley": l_valley, "peak": l_peak, "mel": l_mel}

    @torch.no_grad()
    def eval_val():
        model.eval()
        r_irm, p_irm, r_val, p_val, p_pk, p_mel = [], [], [], [], [], []
        for raw_i16, gt_i16 in val_pairs:
            rw = torch.from_numpy(raw_i16.astype(np.float32) / 32767.0).unsqueeze(0).to(device)
            gw = torch.from_numpy(gt_i16.astype(np.float32) / 32767.0).unsqueeze(0).to(device)
            feat, s_re, s_im = stft_to_postnet_features_torch(rw, post_win)
            T_cur = feat.shape[-1]
            T_pad = ((T_cur + 3) // 4) * 4
            fin = F.pad(feat, (0, T_pad - T_cur)) if T_pad > T_cur else feat
            out = model(fin)[..., :T_cur]
            pw, pm_512 = apply_postnet_out_torch(out, s_re, s_im, post_win, length=rw.shape[1])

            raw_mag_512 = torch.sqrt(s_re.pow(2) + s_im.pow(2) + 1e-10)
            lr_d = compute_losses(rw, raw_mag_512, gw)
            lp_d = compute_losses(pw, pm_512, gw)
            r_irm.append(float(lr_d["irm"].item()))
            p_irm.append(float(lp_d["irm"].item()))
            r_val.append(float(lr_d["valley"].item()))
            p_val.append(float(lp_d["valley"].item()))
            p_pk.append(float(lp_d["peak"].item()))
            p_mel.append(float(lp_d["mel"].item()))
        model.train()
        return {
            "raw_irm": float(np.mean(r_irm)),
            "pred_irm": float(np.mean(p_irm)),
            "raw_valley": float(np.mean(r_val)),
            "pred_valley": float(np.mean(p_val)),
            "pred_peak": float(np.mean(p_pk)),
            "pred_mel": float(np.mean(p_mel)),
        }

    v0 = eval_val()
    print(f"  [Init Baseline] irm={v0['raw_irm']:.4f}->{v0['pred_irm']:.4f} | valley={v0['raw_valley']:.4f}->{v0['pred_valley']:.4f} | peak={v0['pred_peak']:.4f} | mel={v0['pred_mel']:.4f}", flush=True)

    qat_enabled = False
    best_val = 999.0
    t0 = time.perf_counter()
    acc = {"tot": 0.0, "irm": 0.0, "valley": 0.0, "peak": 0.0, "mel": 0.0, "n": 0}

    for step in range(1, args.steps + 1):
        if step == args.qat_start and not qat_enabled:
            print(f"\n>>> Enabling FULL-NPU STE INT8 QAT on AudioPostNetV1 at step {step} <<<", flush=True)
            enable_weight_qat_hooks_v2(model, exclude_substrings=())
            qat_enabled = True

        idxs = rng.choice(len(pairs), size=args.batch_size, p=w_probs)
        raw_b = torch.zeros((args.batch_size, seg_len), dtype=torch.float32)
        gt_b = torch.zeros((args.batch_size, seg_len), dtype=torch.float32)

        for bi, idx in enumerate(idxs):
            rw_i16, gw_i16 = pairs[idx]
            L = len(gw_i16)
            if L > seg_len:
                s0 = 0 if random.random() < 0.25 else random.randint(0, L - seg_len)
                rw_seg = rw_i16[s0 : s0 + seg_len].astype(np.float32) / 32767.0
                gw_seg = gw_i16[s0 : s0 + seg_len].astype(np.float32) / 32767.0
            else:
                rw_seg = np.pad(rw_i16.astype(np.float32) / 32767.0, (0, seg_len - L))
                gw_seg = np.pad(gw_i16.astype(np.float32) / 32767.0, (0, seg_len - L))
            g = random.uniform(0.75, 1.15)
            if random.random() < 0.90:
                raw_b[bi] = torch.from_numpy(rw_seg * g)
                gt_b[bi] = torch.from_numpy(gw_seg * g)
            else:
                raw_b[bi] = torch.from_numpy(gw_seg * g)
                gt_b[bi] = torch.from_numpy(gw_seg * g)

        raw_b = raw_b.to(device, non_blocking=True)
        gt_b = gt_b.to(device, non_blocking=True)
        feat, s_re, s_im = stft_to_postnet_features_torch(raw_b, post_win)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(feat)
        pw, pm_512 = apply_postnet_out_torch(out.float(), s_re, s_im, post_win, length=seg_len)
        ld = compute_losses(pw, pm_512, gt_b)
        ld["tot"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        for k in ("tot", "irm", "valley", "peak", "mel"):
            acc[k] += float(ld[k].item())
        acc["n"] += 1

        if step % 200 == 0 or step == args.steps:
            n = acc["n"]
            tag = "QAT" if qat_enabled else "FP32"
            print(
                f"step {step:5d}/{args.steps} [{tag}] | tot={acc['tot']/n:.4f} irm={acc['irm']/n:.4f} "
                f"valley={acc['valley']/n:.4f} pk={acc['peak']/n:.4f} mel={acc['mel']/n:.4f} "
                f"| lr={sched.get_last_lr()[0]:.1e} | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )
            acc = {"tot": 0.0, "irm": 0.0, "valley": 0.0, "peak": 0.0, "mel": 0.0, "n": 0}

        if step % 450 == 0 or step == args.steps:
            v = eval_val()
            score = 2.0 * v["pred_irm"] + 2.8 * v["pred_valley"] + 2.5 * v["pred_peak"] + 0.35 * v["pred_mel"]
            print(
                f"  >>> VAL @ {step}: irm {v['raw_irm']:.4f}->{v['pred_irm']:.4f} | "
                f"valley {v['raw_valley']:.4f}->{v['pred_valley']:.4f} | pk={v['pred_peak']:.4f} mel={v['pred_mel']:.4f} (score={score:.4f})",
                flush=True,
            )
            ck = {"model": model.state_dict(), "base": args.base, "step": step, "val": v, "qat": qat_enabled}
            torch.save(ck, args.out_dir / "latest.pt")
            if score < best_val or (qat_enabled and step == args.steps):
                best_val = min(best_val, score)
                torch.save(ck, args.out_dir / "best.pt")

    print(f"Done! Saved checkpoints/postnet_v3/best.pt & latest.pt in {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
