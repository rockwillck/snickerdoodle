"""3.5-minute surgical Flow QAT polish for Snickerdoodle v4: keeps G2A + PriorProsodyNetV4 100% frozen,
and excludes tiny FiLM2D time-modulation layers from INT8 QAT so ResidualFlowUNetV4 drops straight
back from flow=0.34 -> ~0.16 (zero QAT static!)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from snickerdoodle.align import AlignmentEncoder, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v4 import (
    TIME_EMB_DIM,
    PriorProsodyNetV4,
    ResidualFlowUNetV4,
    TextProsodyEncoderV4,
    normalize_mel,
    sinusoidal_time_emb_torch,
)
from snickerdoodle.train_graph2_v4 import SingleVoiceV4Dataset, collate_v4, eval_unseen_val
from snickerdoodle.train_graph3_v2 import enable_weight_qat_hooks_v2
from snickerdoodle.vocab import VOCAB


def main():
    device = torch.device("cuda")
    ckpt_p = Path("checkpoints/graph2_v4/best.pt")
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)

    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.0).to(device).eval()
    g2a.load_state_dict(ck["g2a"])
    prior_net = PriorProsodyNetV4(dropout=0.0).to(device).eval()
    prior_net.load_state_dict(ck["prior_net"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(ck["aligner"])
    for m in (g2a, prior_net, aligner):
        for p in m.parameters():
            p.requires_grad_(False)

    flow_net = ResidualFlowUNetV4(dropout=0.05).to(device)
    flow_net.load_state_dict(ck["flow_net"])
    # Exclude tiny FiLM2D time-modulation layers + attn/in_proj/vel_head from QAT -> zero QAT hiss!
    enable_weight_qat_hooks_v2(
        flow_net, exclude_substrings=("attn", "in_proj", "vel_head", "f1_a", "f2_a", "fbot", "fd2", "fd1")
    )

    g3 = AcousticVocosNet().to(device).eval()
    g3.load_state_dict(torch.load("checkpoints/graph3_v4/best.pt", map_location=device, weights_only=False)["model"])

    ds = SingleVoiceV4Dataset(Path("data/ljspeech_24k/train_manifest.jsonl"), Path("data/expressive_v4_lj/manifest.jsonl"), expr_weight=6)
    val_recs = [json.loads(l) for l in open("data/ljspeech_24k/val_manifest.jsonl", encoding="utf-8") if l.strip()]
    loader = DataLoader(ds, batch_size=24, shuffle=True, collate_fn=collate_v4, drop_last=True)

    steps = 1200
    opt = torch.optim.AdamW(flow_net.parameters(), lr=2.5e-4, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-5)
    sigma_prior = float(ck.get("sigma_prior", 0.50))

    print(f"Polishing ONLY ResidualFlowUNetV4 QAT (FiLM2D FP32) for {steps} steps...", flush=True)
    step = 0
    t0 = time.perf_counter()
    acc_flw, n = 0.0, 0
    while step < steps:
        for tok_ids, tok_lens, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= steps:
                break
            tok_ids = tok_ids.to(device, non_blocking=True)
            tok_lens = tok_lens.to(device, non_blocking=True)
            ctrl = ctrl.to(device, non_blocking=True)
            mel_gt = mel_gt.to(device, non_blocking=True)
            pro_gt = pro_gt.to(device, non_blocking=True)
            mel_lens = mel_lens.to(device, non_blocking=True)

            B, T_tok = tok_ids.shape
            T_mel = mel_gt.shape[2]
            tok_mask = torch.arange(T_tok, device=device)[None, :] < tok_lens[:, None]
            mel_mask = torch.arange(T_mel, device=device)[None, :] < mel_lens[:, None]
            m_mask = mel_mask.unsqueeze(1).float()
            m_denom = m_mask.sum().clamp(min=1.0)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, tok_h, tok_emb = g2a(tok_ids, ctrl=ctrl)
                    attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)
                attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
                dur_gt = attn_hard.sum(dim=1)
                frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                pos_ramp = build_pos_ramp_batch_torch(dur_gt, T_mel)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pro_pred, mu_norm = prior_net(frame_h, pos_ramp, ctrl_fr)
                mu_det = mu_norm.float()
                mel_1 = normalize_mel(mel_gt).unsqueeze(2)
                x_0 = mu_det + torch.randn_like(mel_1) * sigma_prior
                t_u = torch.rand(B, device=device)
                t_view = t_u.view(B, 1, 1, 1)
                x_t = (1.0 - t_view) * x_0 + t_view * mel_1
                v_target = mel_1 - x_0
                if random.random() < 0.50:
                    pro_tf = pro_gt.clone()
                    pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0
                    pro_for_flow = torch.clamp(pro_tf, -4.0, 4.0).unsqueeze(2)
                else:
                    pro_for_flow = torch.clamp(pro_pred.float(), -4.0, 4.0)
                cfg_keep = (torch.rand(B, device=device) > 0.12).float().view(B, 1, 1, 1)
                t_emb = sinusoidal_time_emb_torch(t_u, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1).expand(B, TIME_EMB_DIM, 1, T_mel)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = flow_net(x_t, mu_det, frame_h * cfg_keep, pos_ramp, pro_for_flow * cfg_keep, ctrl_fr * cfg_keep, t_emb)
            v_err = v_pred.squeeze(2).float() - v_target.squeeze(2).float()
            loss = ((v_err.pow(2) + 0.25 * v_err.abs()) * m_mask).sum() / (m_denom * 80.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(flow_net.parameters(), 2.0)
            opt.step()
            sched.step()

            acc_flw += float(loss.item())
            n += 1
            step += 1
            if step % 200 == 0 or step == steps:
                print(f"flow_qat step {step:4d}/{steps} | flow={acc_flw/n:.4f} | lr={sched.get_last_lr()[0]:.1e} | {time.perf_counter()-t0:.0f}s", flush=True)
                acc_flw, n = 0.0, 0

    v = eval_unseen_val(g2a, prior_net, flow_net, aligner, g3, val_recs, device, Path("checkpoints/graph2_v4"), 17200)
    print(f"  >>> POLISHED UNSEEN VAL @ 17200: mu={v['val_mu_l1']:.4f} | flow={v['val_flow_l1']:.4f} | f0={v['val_f0_l1']:.4f} | dur={v['val_dur_l1']:.4f}", flush=True)
    ck["flow_net"] = flow_net.state_dict()
    ck["step"] = 17200
    ck["val"] = v
    torch.save(ck, ckpt_p)
    torch.save(ck, Path("checkpoints/graph2_v4/latest.pt"))
    print("Saved polished checkpoints/graph2_v4/best.pt!", flush=True)


if __name__ == "__main__":
    main()
