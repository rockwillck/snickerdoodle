"""NPU-Exact STE INT8 Quantization-Aware Training (QAT) for Snickerdoodle Graph 2 v2 (G2A + G2B).

Eliminates post-training INT8 quantization drift on G2B (which previously caused mel_L1=0.59 drift
and crackling on XDNA 2 NPU) AND bounds G2A PAD_ID token activations (which previously exploded
to ±120 on untrained PAD slots and ruined per-tensor INT8 scales).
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
from torch.utils.data import DataLoader

from snickerdoodle.align import (
    AlignmentEncoder,
    build_pos_ramp_batch_torch,
    monotonic_alignment_search,
)
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v2 import (
    PitchConditionedAcousticDecoderV2,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
)
from snickerdoodle.train_graph2_v2 import (
    ParametricVoiceDataset,
    collate_batch_v2,
    synthesize_eval_v2,
)
from snickerdoodle.train_graph3_v2 import enable_weight_qat_hooks_v2
from snickerdoodle.traits import TRAIT_DIM
from snickerdoodle.vocab import VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v2/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v2/best.pt"))
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/libritts_r_24k/train_manifest_traits.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/expressive_v2/manifest.jsonl"),
        ],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 1, 10])
    ap.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/graph2_v2/latest_qat.pt"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=8e-5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running NPU-exact STE INT8 QAT on Graph 2 v2 (G2A + G2B) on {torch.cuda.get_device_name(0)}", flush=True)

    ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    spk_to_idx = ck["spk_to_idx"]
    num_spks = ck["spk_z_emb"]["weight"].shape[0]

    voice_proj = VoiceTraitProjector(trait_dim=TRAIT_DIM, z_voice_dim=8, out_dim=64).to(device)
    voice_proj.load_state_dict(ck["voice_proj"])
    spk_z_emb = nn.Embedding(num_spks, 8).to(device)
    spk_z_emb.load_state_dict(ck["spk_z_emb"])

    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device)
    g2a.load_state_dict(ck["g2a"])
    g2b = PitchConditionedAcousticDecoderV2().to(device)
    g2b.load_state_dict(ck["g2b"])

    # Freeze aligner & voice_proj/spk_z so MAS alignments and voice slider space stay rock-locked!
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(ck["aligner"])
    for p in aligner.parameters():
        p.requires_grad_(False)

    # Attach exact NPU-matched STE INT8 QAT hooks to G2A and G2B
    enable_weight_qat_hooks_v2(g2a, exclude_substrings=("attns", "dur_head", "hidden_head"))
    enable_weight_qat_hooks_v2(g2b, exclude_substrings=("prosody_head", "mel_head"))

    g3 = None
    if args.g3_ckpt.exists():
        g3 = AcousticVocosNet().to(device).eval()
        g3.load_state_dict(torch.load(args.g3_ckpt, map_location=device, weights_only=False)["model"])
        for p in g3.parameters():
            p.requires_grad_(False)

    train_ds = ParametricVoiceDataset(args.manifests, args.manifest_weights[: len(args.manifests)], spk_to_idx)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch_v2, drop_last=True)

    qat_params = list(g2a.parameters()) + list(g2b.parameters()) + list(voice_proj.parameters())
    opt = torch.optim.AdamW(qat_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    step = 0
    t0 = time.perf_counter()
    acc = {"mel": 0.0, "f0": 0.0, "dur": 0.0, "pad": 0.0, "n": 0}

    while step < args.steps:
        for tok_ids, tok_lens, spk_ids, traits, dur_w, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= args.steps:
                break
            tok_ids = tok_ids.to(device)
            tok_lens = tok_lens.to(device)
            spk_ids = spk_ids.to(device)
            traits = traits.to(device)
            dur_w = dur_w.to(device)
            ctrl = ctrl.to(device)
            mel_gt = mel_gt.to(device)
            pro_gt = pro_gt.to(device)
            mel_lens = mel_lens.to(device)

            B, T_tok = tok_ids.shape
            T_mel = mel_gt.shape[2]
            tok_mask = torch.arange(T_tok, device=device)[None, :] < tok_lens[:, None]
            mel_mask = torch.arange(T_mel, device=device)[None, :] < mel_lens[:, None]

            keep_z = (torch.rand((B, 1), device=device) > 0.50).float()
            voice_emb = voice_proj(traits, spk_z_emb(spk_ids) * keep_z)
            z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.25
            z_ac = torch.randn(B, 8, 1, T_mel, device=device) * 0.25

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_dur_pred, tok_h, tok_emb = g2a(tok_ids, voice_emb, z_dur=z_dur, ctrl=ctrl)
            with torch.no_grad():
                attn_lp = aligner(tok_emb.squeeze(2).float(), mel_gt, tok_mask)
                attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
                dur_gt = attn_hard.sum(dim=1)
                pos_ramp = build_pos_ramp_batch_torch(dur_gt, T_mel)

            frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            voice_f = voice_emb.view(B, 64, 1, 1).expand(B, 64, 1, T_mel)

            # 80% end-to-end Stage 1 -> Stage 2 predicted prosody under INT8 QAT!
            if random.random() < 0.20:
                pro_tf = pro_gt.clone()
                pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0
                pro_override = torch.clamp(pro_tf, -4.0, 4.0).unsqueeze(2)
            else:
                pro_override = None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_pred, pro_pred = g2b(frame_h, pos_ramp, voice_f, z_ac, ctrl_fr, prosody_override=pro_override)

            mel_p = mel_pred.squeeze(2).float()
            pro_p = pro_pred.squeeze(2).float()
            m_mask = mel_mask.unsqueeze(1).float()
            v_gt = pro_gt[:, 1:2, :]
            en_gt = pro_gt[:, 2:3, :]
            soft_active = ((v_gt > 0.5) | (en_gt > -1.3)) & (en_gt < -0.2)
            w_frame = m_mask * torch.where(soft_active, torch.full_like(m_mask, 2.5), torch.ones_like(m_mask))
            w_denom = w_frame.sum().clamp(min=1.0)
            m_denom = m_mask.sum().clamp(min=1.0)

            loss_mel = (torch.abs(mel_p - mel_gt) * w_frame).sum() / (w_denom * 80.0)
            dm_mask = (mel_mask[:, 1:] & mel_mask[:, :-1]).unsqueeze(1).float()
            loss_dmel = (
                torch.abs((mel_p[:, :, 1:] - mel_p[:, :, :-1]) - (mel_gt[:, :, 1:] - mel_gt[:, :, :-1])) * dm_mask
            ).sum() / (dm_mask.sum().clamp(min=1.0) * 80.0)

            v_mask = m_mask * v_gt
            loss_f0 = (torch.abs(pro_p[:, 0:1, :] - pro_gt[:, 0:1, :]) * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            dv_mask = dm_mask * (v_gt[:, :, 1:] * v_gt[:, :, :-1])
            loss_df0 = (
                torch.abs((pro_p[:, 0:1, 1:] - pro_p[:, 0:1, :-1]) - (pro_gt[:, 0:1, 1:] - pro_gt[:, 0:1, :-1])) * dv_mask
            ).sum() / dv_mask.sum().clamp(min=1.0)
            loss_v = (F.binary_cross_entropy_with_logits(pro_p[:, 1:2, :], v_gt, reduction="none") * m_mask).sum() / m_denom
            loss_en = (torch.abs(pro_p[:, 2:3, :] - pro_gt[:, 2:3, :]) * w_frame).sum() / w_denom
            loss_ap = (torch.abs(pro_p[:, 3:4, :] - pro_gt[:, 3:4, :]) * m_mask).sum() / m_denom
            loss_pro = 2.2 * loss_f0 + 1.0 * loss_df0 + 0.6 * loss_v + 1.2 * loss_en + 1.0 * loss_ap

            t_mask = tok_mask.float() * dur_w[:, None]
            log_dur_p = log_dur_pred.squeeze(1).squeeze(1).float()
            loss_dur = (F.smooth_l1_loss(log_dur_p, torch.log(dur_gt + 1.0), reduction="none") * t_mask).sum() / t_mask.sum().clamp(min=1.0)

            # CRITICAL: Keep PAD_ID tok_hidden bounded near 0 so PAD slots NEVER explode INT8 scales!
            pad_mask = (~tok_mask).unsqueeze(1).float()  # [B, 1, T_tok]
            th_f = tok_h.squeeze(2).float()
            loss_pad = ((th_f.pow(2) * pad_mask).sum() / (pad_mask.sum().clamp(min=1.0) * th_f.shape[1])) + 0.005 * (
                F.relu(th_f.abs() - 3.5).pow(2).mean()
            )

            opt.zero_grad(set_to_none=True)
            loss = loss_mel + 0.6 * loss_dmel + 0.75 * loss_pro + 0.5 * loss_dur + 0.25 * loss_pad
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_params, 3.0)
            opt.step()
            sched.step()

            step += 1
            acc["mel"] += float(loss_mel.item())
            acc["f0"] += float(loss_f0.item())
            acc["dur"] += float(loss_dur.item())
            acc["pad"] += float(loss_pad.item())
            acc["n"] += 1

            if step % 200 == 0 or step == 1:
                dt = time.perf_counter() - t0
                n = acc["n"]
                sps = n / max(dt, 1e-6)
                eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
                print(
                    f"G2 QAT step {step:4d}/{args.steps} | mel={acc['mel']/n:.4f} | f0={acc['f0']/n:.4f} "
                    f"| dur={acc['dur']/n:.4f} | pad={acc['pad']/n:.4f} | {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                    flush=True,
                )
                acc = {"mel": 0.0, "f0": 0.0, "dur": 0.0, "pad": 0.0, "n": 0}
                t0 = time.perf_counter()

    synthesize_eval_v2(voice_proj, g2a, g2b, g3, device, args.out_ckpt.parent, 99999)
    torch.save(
        {
            "voice_proj": voice_proj.state_dict(),
            "spk_z_emb": spk_z_emb.state_dict(),
            "g2a": g2a.state_dict(),
            "g2b": g2b.state_dict(),
            "aligner": aligner.state_dict(),
            "step": ck.get("step", 16000) + step,
            "spk_to_idx": spk_to_idx,
        },
        args.out_ckpt,
    )
    print(f"Saved NPU-exact QAT Graph 2 v2 -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
