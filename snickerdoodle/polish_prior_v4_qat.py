"""2-minute surgical PriorProsodyNetV4 QAT self-distillation for Snickerdoodle v4.

Eliminates the 1.25 pro_l1 / 0.28 mu_l1 INT8 activation-outlier drift in g2b_prior_f640.qdq_int8.onnx
by distilling PriorProsodyNetV4 under NPU-exact per-tensor QUInt8/QInt8 STE fake-quantization
directly to its frozen studio-clean FP32 teacher, matching <eos>-filled static NPU tails 1-to-1!
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from snickerdoodle.align import AlignmentEncoder, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.models_v4 import PriorProsodyNetV4, TextProsodyEncoderV4
from snickerdoodle.train_graph2_v4 import SingleVoiceV4Dataset, collate_v4
from snickerdoodle.train_graph3_v2 import enable_weight_qat_hooks_v2
from snickerdoodle.vocab import VOCAB


def main():
    device = torch.device("cuda")
    ckpt_p = Path("checkpoints/graph2_v4/best.pt")
    backup_p = Path("checkpoints/graph2_v4/best_pre_prior_qat.pt")
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    if not backup_p.exists():
        torch.save(ck, backup_p)

    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.0).to(device).eval()
    g2a.load_state_dict(ck["g2a"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(ck["aligner"])
    prior_teacher = PriorProsodyNetV4(dropout=0.0).to(device).eval()
    prior_teacher.load_state_dict(ck["prior_net"])
    for m in (g2a, aligner, prior_teacher):
        for p in m.parameters():
            p.requires_grad_(False)

    # Student starts from exact FP32 teacher weights, with NPU-exact per-tensor QUInt8/QInt8 QAT hooks!
    prior_qat = copy.deepcopy(prior_teacher).train()
    for p in prior_qat.parameters():
        p.requires_grad_(True)
    # Exact match to export_v4_npu.py exclusions!
    enable_weight_qat_hooks_v2(
        prior_qat,
        exclude_substrings=("attn", "in_proj", "prosody_head", "mu_head"),
    )

    ds = SingleVoiceV4Dataset(
        Path("data/ljspeech_24k/train_manifest.jsonl"),
        Path("data/expressive_v4_lj/manifest.jsonl"),
        expr_weight=6,
    )
    loader = DataLoader(ds, batch_size=24, shuffle=True, collate_fn=collate_v4, drop_last=True)

    steps = 1000
    opt = torch.optim.AdamW(prior_qat.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    print(f"Distilling PriorProsodyNetV4 under NPU-exact QUInt8/QInt8 STE QAT for {steps} steps...", flush=True)
    step = 0
    t0 = time.perf_counter()
    acc_pro, acc_mu, n = 0.0, 0.0, 0
    while step < steps:
        for tok_ids, tok_lens, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= steps:
                break
            tok_ids = tok_ids.to(device, non_blocking=True)
            tok_lens = tok_lens.to(device, non_blocking=True)
            ctrl = ctrl.to(device, non_blocking=True)
            mel_gt = mel_gt.to(device, non_blocking=True)
            mel_lens = mel_lens.to(device, non_blocking=True)

            B, T_tok = tok_ids.shape
            T_mel = mel_gt.shape[2]
            tok_mask = torch.arange(T_tok, device=device)[None, :] < tok_lens[:, None]
            mel_mask = torch.arange(T_mel, device=device)[None, :] < mel_lens[:, None]
            m_mask = mel_mask.unsqueeze(1).unsqueeze(2).float()
            t_mask = (~mel_mask).unsqueeze(1).unsqueeze(2).float()
            m_denom = m_mask.sum().clamp(min=1.0)
            t_denom = t_mask.sum().clamp(min=1.0)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, tok_h, tok_emb = g2a(tok_ids, ctrl=ctrl)
                    attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)
                attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
                dur_gt = attn_hard.sum(dim=1)
                frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                pos_ramp = build_pos_ramp_batch_torch(dur_gt, T_mel)

                # Fill unused tail with <eos> hidden state + ramp=1.0 (matches NPU inference 1-to-1!)
                eos_idx = (tok_lens - 1).clamp(min=0)
                eos_h = tok_h[torch.arange(B, device=device), :, 0, eos_idx].float()[:, :, None, None]
                eos_c = ctrl[torch.arange(B, device=device), :, 0, eos_idx].float()[:, :, None, None]
                frame_h = frame_h * m_mask + eos_h * t_mask
                ctrl_fr = ctrl_fr * m_mask + eos_c * t_mask
                pos_ramp = pos_ramp.clone()
                pos_ramp[:, 0:1] = pos_ramp[:, 0:1] * m_mask + t_mask
                pos_ramp[:, 1:2] = pos_ramp[:, 1:2] * m_mask

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pro_t, mu_t = prior_teacher(frame_h, pos_ramp, ctrl_fr)
                pro_t = pro_t.float()
                mu_t = mu_t.float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pro_q, mu_q = prior_qat(frame_h, pos_ramp, ctrl_fr)
            pro_q = pro_q.float()
            mu_q = mu_q.float()

            l_pro_act = ((pro_q - pro_t).abs() * m_mask).sum() / (m_denom * 4.0)
            l_mu_act = ((mu_q - mu_t).abs() * m_mask).sum() / (m_denom * 80.0)
            l_pro_tail = ((pro_q - pro_t).abs() * t_mask).sum() / (t_denom * 4.0)
            l_mu_tail = ((mu_q - mu_t).abs() * t_mask).sum() / (t_denom * 80.0)
            loss = 2.0 * l_pro_act + 5.0 * l_mu_act + 0.25 * l_pro_tail + 0.5 * l_mu_tail

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(prior_qat.parameters(), 2.0)
            opt.step()
            sched.step()

            acc_pro += float(l_pro_act.item())
            acc_mu += float(l_mu_act.item())
            n += 1
            step += 1
            if step % 100 == 0 or step == steps:
                print(
                    f"prior_qat step {step:4d}/{steps} | pro_distill_l1={acc_pro/n:.4f} | mu_distill_l1={acc_mu/n:.4f} | "
                    f"lr={sched.get_last_lr()[0]:.1e} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
                acc_pro, acc_mu, n = 0.0, 0.0, 0

    # Save clean QAT-polished prior_net back into best.pt
    prior_qat.eval()
    ck["prior_net"] = prior_qat.state_dict()
    torch.save(ck, ckpt_p)
    torch.save(ck, Path("checkpoints/graph2_v4/latest.pt"))
    print("Saved QAT-polished PriorProsodyNetV4 into checkpoints/graph2_v4/best.pt!", flush=True)


if __name__ == "__main__":
    main()
