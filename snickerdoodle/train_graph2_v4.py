"""Train Snickerdoodle v4 Graph 2: Single-Voice 24h LJSpeech + Expressive Matcha-Style Prior + Residual Flow U-Net.

Directly eliminates unseen-sentence warbling via:
1. 24 hours (12,850 unique sentences) of ONE studio human voice (LJSpeech CC0) + ~600 matching LJSpeech-cloned
   expressive clips at a clean 4x ratio (ZERO 20x memorization!).
2. Regularization (0.12 dropout in G2A & Prior, 0.10 in ResidualFlowUNet, weight decay 1e-4).
3. Matcha-TTS Data-Dependent Prior Flow:
   - Graph 2B-1 (PriorProsodyNetV4, Multi-Scale U-Net + 2x GlobalAttn): predicts rock-solid base mel prior `mu` + prosody.
   - Graph 2B-2 (ResidualFlowUNetV4, Multi-Scale U-Net + GlobalAttn): flows from `x_0 = mu + 0.5*eps -> mel_1`
     with uniform `t ~ U[0, 1]` and 12% CFG dropout (keeps `mu` anchored!).
4. Strict UNSEEN-sentence validation gate every 3,000 steps (saves unseen audio clips for direct ear verification!)
   and NPU-exact STE INT8 QAT on the final 2,500 steps!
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from snickerdoodle.align import AlignmentEncoder, ForwardSumLoss, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v4 import (
    TIME_EMB_DIM,
    PriorProsodyNetV4,
    ResidualFlowUNetV4,
    TextProsodyEncoderV4,
    denormalize_mel,
    normalize_mel,
    sample_prior_flow_torch,
    sinusoidal_time_emb_torch,
)
from snickerdoodle.train_graph3_v2 import enable_weight_qat_hooks_v2
from snickerdoodle.vocab import PAD_ID, VOCAB


class SingleVoiceV4Dataset(Dataset):
    """RAM-cached 24h LJSpeech + LJSpeech-cloned expressive corpus (~2.8 GB RAM)."""

    def __init__(self, lj_manifest: Path, expr_manifest: Path | None, expr_weight: int = 4, max_frames: int = 624):
        self.items: list[dict] = []
        self.npz_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        sources = [(lj_manifest, 1, False)]
        if expr_manifest is not None and expr_manifest.exists():
            sources.append((expr_manifest, expr_weight, True))

        for mp, w, is_expr in sources:
            raw = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
            valid = []
            for rec in tqdm(raw, desc=f"Loading {mp.parent.name}/{mp.name}"):
                if rec["frames"] > max_frames or rec["frames"] < 35:
                    continue
                ids = text_to_ids(rec["text"])
                if len(ids) < 3 or rec["frames"] <= len(ids) + 2:
                    continue
                avd = rec.get("avd", [0.0, 0.0, 0.0])
                wps = float(rec.get("words_per_sec", 2.8))
                lt = float(np.clip(np.log(max(wps, 0.7) / 2.8), -0.65, 0.65)) if is_expr else 0.0
                if rec["npz"] not in self.npz_cache:
                    d = np.load(rec["npz"])
                    self.npz_cache[rec["npz"]] = (
                        d["mel"].astype(np.float16),
                        d["prosody"].astype(np.float16),
                    )
                valid.append(
                    {
                        "id": rec["id"],
                        "tok_ids": np.array(ids, dtype=np.int64),
                        "ctrl": np.array([lt, avd[0], avd[1], avd[2]], dtype=np.float32),
                        "npz": rec["npz"],
                    }
                )
            for _ in range(w):
                self.items.extend(valid)
            print(f"  Added {len(valid)} unique x{w} from {mp}", flush=True)

        ram_gb = sum(m.nbytes + p.nbytes for m, p in self.npz_cache.values()) / 1e9
        print(f"Total v4 dataset: {len(self.items)} weighted ({len(self.npz_cache)} unique, {ram_gb:.2f} GB RAM)", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x = self.items[idx]
        m16, p16 = self.npz_cache[x["npz"]]
        return {
            "tok_ids": x["tok_ids"],
            "ctrl": x["ctrl"],
            "mel": m16.astype(np.float32),
            "prosody": p16.astype(np.float32),
        }


def collate_v4(batch: list[dict]):
    B = len(batch)
    max_tok = ((max(len(x["tok_ids"]) for x in batch) + 31) // 32) * 32
    max_mel = ((max(x["mel"].shape[1] for x in batch) + 63) // 64) * 64

    tok_ids = torch.full((B, max_tok), PAD_ID, dtype=torch.long)
    tok_lens = torch.zeros(B, dtype=torch.long)
    ctrl = torch.zeros((B, 4, 1, max_tok), dtype=torch.float32)
    mel = torch.full((B, 80, max_mel), -11.5, dtype=torch.float32)
    pro = torch.zeros((B, 4, max_mel), dtype=torch.float32)
    mel_lens = torch.zeros(B, dtype=torch.long)

    for i, x in enumerate(batch):
        tl, ml = len(x["tok_ids"]), x["mel"].shape[1]
        tok_ids[i, :tl] = torch.from_numpy(x["tok_ids"])
        tok_lens[i] = tl
        ctrl[i, :, :, :tl] = torch.from_numpy(x["ctrl"]).view(4, 1, 1)
        mel[i, :, :ml] = torch.from_numpy(x["mel"])
        pro[i, :, :ml] = torch.from_numpy(x["prosody"])
        mel_lens[i] = ml
    return tok_ids, tok_lens, ctrl, mel, pro, mel_lens


@torch.no_grad()
def eval_unseen_val(
    g2a: TextProsodyEncoderV4,
    prior_net: PriorProsodyNetV4,
    flow_net: ResidualFlowUNetV4,
    aligner: AlignmentEncoder,
    g3: AcousticVocosNet | None,
    val_recs: list[dict],
    device: torch.device,
    out_dir: Path,
    step: int,
):
    """Evaluate strictly on UNSEEN val_manifest clips + save unseen free-text audio for ear verification!"""
    g2a.eval(); prior_net.eval(); flow_net.eval(); aligner.eval()
    mu_l1s, flow_l1s, f0_l1s, dur_l1s = [], [], [], []
    for r in val_recs[:32]:
        ids = text_to_ids(r["text"])
        if len(ids) < 3 or r["frames"] <= len(ids) + 2 or r["frames"] > 624:
            continue
        d = np.load(r["npz"])
        tl, ml = len(ids), d["mel"].shape[1]
        max_tok = ((tl + 31) // 32) * 32
        max_mel = ((ml + 63) // 64) * 64

        tok_ids = torch.full((1, max_tok), PAD_ID, dtype=torch.long, device=device)
        tok_ids[0, :tl] = torch.tensor(ids, device=device)
        tok_lens = torch.tensor([tl], device=device)
        mel_gt = torch.full((1, 80, max_mel), -11.5, device=device)
        mel_gt[0, :, :ml] = torch.from_numpy(d["mel"].astype(np.float32)).to(device)
        pro_gt = torch.zeros((1, 4, max_mel), device=device)
        pro_gt[0, :, :ml] = torch.from_numpy(d["prosody"].astype(np.float32)).to(device)
        mel_lens = torch.tensor([ml], device=device)
        tok_mask = torch.arange(max_tok, device=device)[None, :] < tok_lens[:, None]
        ctrl = torch.zeros((1, 4, 1, max_tok), device=device)

        ld, tok_h, tok_emb = g2a(tok_ids, ctrl=ctrl)
        attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)
        attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
        dur_gt = attn_hard.sum(dim=1)
        dur_l1s.append(float(F.l1_loss(ld[0, 0, 0, :tl], torch.log1p(dur_gt[0, :tl])).item()))

        fh = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
        cfr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
        ramp = build_pos_ramp_batch_torch(dur_gt, max_mel)
        pro_raw, mu_norm = prior_net(fh, ramp, cfr)
        mu_mel = denormalize_mel(mu_norm)
        mu_l1s.append(float(F.l1_loss(mu_mel[0, :, 0, :ml], mel_gt[0, :, :ml]).item()))

        v_m = pro_gt[0, 1, :ml] > 0.5
        if v_m.any():
            f0_l1s.append(float(F.l1_loss(pro_raw[0, 0, 0, :ml][v_m], pro_gt[0, 0, :ml][v_m]).item()))

        if len(flow_l1s) < 10:
            torch.manual_seed(42)
            mel_fl = sample_prior_flow_torch(flow_net, mu_norm, fh, ramp, torch.clamp(pro_raw, -4, 4), cfr, steps=6, cfg_scale=1.35, sigma=0.35)
            flow_l1s.append(float(F.l1_loss(mel_fl[0, :, 0, :ml], mel_gt[0, :, :ml]).item()))

    res = {
        "val_mu_l1": float(np.mean(mu_l1s)),
        "val_flow_l1": float(np.mean(flow_l1s)),
        "val_f0_l1": float(np.mean(f0_l1s)),
        "val_dur_l1": float(np.mean(dur_l1s)),
    }

    # Save UNSEEN free-text samples (using predicted durations — ZERO GT cheating!) so we can listen directly!
    if g3 is not None:
        sdir = out_dir / "samples"
        sdir.mkdir(parents=True, exist_ok=True)
        istft_win = torch.hann_window(N_FFT, device=device)
        unseen_prompts = [
            ("fox", "The quick brown fox jumped right over the lazy sleeping dog.", [0.0, 0.0, 0.1, 0.0]),
            ("sigh", "Finally... what a ridiculously long day that was.", [-0.22, -0.4, -0.2, -0.3]),
            ("question", "Wait, seriously? You actually got that running on the first try?", [0.05, 0.65, 0.5, 0.2]),
        ]
        for tag, txt, cvec in unseen_prompts:
            ids = text_to_ids(txt)
            tl = len(ids)
            max_tok = ((tl + 31) // 32) * 32
            tok_ids = torch.full((1, max_tok), PAD_ID, dtype=torch.long, device=device)
            tok_ids[0, :tl] = torch.tensor(ids, device=device)
            ctrl = torch.zeros((1, 4, 1, max_tok), device=device)
            ctrl[0, :, :, :tl] = torch.tensor(cvec, device=device).view(4, 1, 1)
            ld, tok_h, _ = g2a(tok_ids, ctrl=ctrl)
            durs = torch.clamp(torch.round(torch.expm1(ld[0, 0, 0, :tl])), 1, 45).long()
            tot_f = min(int(durs.sum().item()), 600)
            T_pad = max(64, ((tot_f + 3) // 4) * 4)
            fh = torch.zeros((1, 192, 1, T_pad), device=device)
            cfr = torch.zeros((1, 4, 1, T_pad), device=device)
            cur = 0
            for idx_t, dv in enumerate(durs.tolist()):
                end = min(cur + dv, T_pad)
                if cur < end:
                    fh[0, :, 0, cur:end] = tok_h[0, :, 0, idx_t : idx_t + 1]
                    cfr[0, :, 0, cur:end] = ctrl[0, :, 0, idx_t : idx_t + 1]
                cur = end
            ramp = build_pos_ramp_batch_torch(durs.float().unsqueeze(0), T_pad)
            pro_raw, mu_norm = prior_net(fh, ramp, cfr)
            torch.manual_seed(42)
            mel_fl = sample_prior_flow_torch(flow_net, mu_norm, fh, ramp, torch.clamp(pro_raw, -4, 4), cfr, steps=6, cfg_scale=1.35, sigma=0.35)
            pro_bin = pro_raw.clone()
            pro_bin[:, 1:2] = (torch.sigmoid(pro_bin[:, 1:2]) > 0.5).float()
            pro_bin[:, 0:1] *= pro_bin[:, 1:2]
            for mtag, m_t in [("flow", mel_fl), ("prior", denormalize_mel(mu_norm))]:
                mp = F.pad(m_t[..., :tot_f], (8, 0), value=-11.5)
                pp = F.pad(pro_bin[..., :tot_f], (8, 0), value=0.0)
                w, _, _ = vocos_head_to_wav_torch(g3(mp, pp).float()[..., 8:], window=istft_win)
                sf.write(sdir / f"step{step:05d}_{tag}_{mtag}.wav", np.clip(w[0].cpu().numpy(), -0.99, 0.99), SAMPLE_RATE)

    g2a.train(); prior_net.train(); flow_net.train(); aligner.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lj-manifest", type=Path, default=Path("data/ljspeech_24k/train_manifest.jsonl"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/ljspeech_24k/val_manifest.jsonl"))
    ap.add_argument("--expr-manifest", type=Path, default=Path("data/expressive_v4_lj/manifest.jsonl"))
    ap.add_argument("--expr-weight", type=int, default=4)
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v4/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph2_v4"))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--qat-start", type=int, default=13500)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--sigma-prior", type=float, default=0.50)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle v4 Graph 2 (Prior + Residual Flow U-Net) on {torch.cuda.get_device_name(0)}", flush=True)

    train_ds = SingleVoiceV4Dataset(args.lj_manifest, args.expr_manifest, expr_weight=args.expr_weight)
    val_recs = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_v4, drop_last=True)

    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.12).to(device)
    prior_net = PriorProsodyNetV4(dropout=0.12).to(device)
    flow_net = ResidualFlowUNetV4(dropout=0.10).to(device)
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device)
    fsum_loss_fn = ForwardSumLoss().to(device)

    n_g2a = sum(p.numel() for p in g2a.parameters()) / 1e6
    n_pri = sum(p.numel() for p in prior_net.parameters()) / 1e6
    n_flw = sum(p.numel() for p in flow_net.parameters()) / 1e6
    print(f"Params: G2A={n_g2a:.2f}M | Prior+Prosody={n_pri:.2f}M | ResidualFlowUNet={n_flw:.2f}M (Total={n_g2a+n_pri+n_flw:.2f}M)", flush=True)

    g3 = None
    g3_p = args.g3_ckpt if args.g3_ckpt.exists() else Path("checkpoints/graph3_v3/best.pt")
    if g3_p.exists():
        g3 = AcousticVocosNet().to(device).eval()
        g3.load_state_dict(torch.load(g3_p, map_location=device, weights_only=False)["model"])
        for p in g3.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen Graph 3 from {g3_p} for unseen audio verification.", flush=True)

    params = list(g2a.parameters()) + list(prior_net.parameters()) + list(flow_net.parameters()) + list(aligner.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-5)

    mas_start = 800
    qat_enabled = False
    best_val = 999.0
    step = 0
    t_log = time.perf_counter()
    acc = {"mu": 0.0, "flow": 0.0, "f0": 0.0, "dur": 0.0, "aln": 0.0, "pad": 0.0, "n": 0}

    while step < args.steps:
        for tok_ids, tok_lens, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= args.steps:
                break
            if not qat_enabled and step >= args.qat_start:
                enable_weight_qat_hooks_v2(g2a, exclude_substrings=("attns", "dur_head", "hidden_head"))
                enable_weight_qat_hooks_v2(prior_net, exclude_substrings=("attn", "prosody_head", "mu_head"))
                enable_weight_qat_hooks_v2(flow_net, exclude_substrings=("attn", "in_proj", "vel_head"))
                qat_enabled = True
                print(f"\n>>> [QAT] Enabled NPU-exact STE INT8 QAT on G2A + PriorProsody + ResidualFlowUNet at step {step}! <<<", flush=True)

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
            z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.20

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_dur_pred, tok_h, tok_emb = g2a(tok_ids, z_dur=z_dur, ctrl=ctrl)
                attn_logprob = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)

            loss_fsum = fsum_loss_fn(attn_logprob.float(), tok_lens, mel_lens)
            attn_hard = monotonic_alignment_search(attn_logprob, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)

            if step < mas_start:
                attn_soft = F.softmax(attn_logprob.float(), dim=-1)
                frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_soft.transpose(1, 2)).unsqueeze(2)
                ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_soft.transpose(1, 2)).unsqueeze(2)
                pos_ramp = torch.full((B, 2, 1, T_mel), 0.5, device=device)
                loss_bin = torch.tensor(0.0, device=device)
            else:
                frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                pos_ramp = build_pos_ramp_batch_torch(dur_gt, T_mel)
                log_soft = F.log_softmax(attn_logprob.float(), dim=-1)
                loss_bin = -(attn_hard * log_soft).sum() / mel_lens.sum().float()

            # Stage 1: Unified Multi-Scale Prior + Prosody U-Net (rock-solid deterministic base mel mu!)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pro_pred, mu_norm = prior_net(frame_h, pos_ramp, ctrl_fr)

            mel_1 = normalize_mel(mel_gt).unsqueeze(2)  # [B, 80, 1, T_mel]
            m_mask = mel_mask.unsqueeze(1).float()      # [B, 1, T_mel]
            m_denom = m_mask.sum().clamp(min=1.0)

            # Prior mel loss: L1 + temporal delta + spectral delta -> razor-stable base mel mu!
            mu_3d = mu_norm.squeeze(2).float()
            m1_3d = mel_1.squeeze(2).float()
            loss_mu = (torch.abs(mu_3d - m1_3d) * m_mask).sum() / (m_denom * 80.0)
            loss_mu_dt = (torch.abs((mu_3d[:, :, 1:] - mu_3d[:, :, :-1]) - (m1_3d[:, :, 1:] - m1_3d[:, :, :-1])) * m_mask[:, :, 1:]).sum() / (m_denom * 80.0)
            loss_mu_df = (torch.abs((mu_3d[:, 1:, :] - mu_3d[:, :-1, :]) - (m1_3d[:, 1:, :] - m1_3d[:, :-1, :])) * m_mask).sum() / (m_denom * 79.0)
            loss_prior_total = loss_mu + 0.4 * loss_mu_dt + 0.4 * loss_mu_df

            # Stage 2: Matcha-Style Data-Dependent Prior Flow (x_0 = mu_norm + sigma * eps -> mel_1!)
            mu_det = mu_norm.detach().float()
            x_0 = mu_det + torch.randn_like(mel_1) * args.sigma_prior
            t_u = torch.rand(B, device=device)  # Uniform U[0, 1] -> zero t=0 or t=1 OOD jump!
            t_view = t_u.view(B, 1, 1, 1)
            x_t = (1.0 - t_view) * x_0 + t_view * mel_1
            v_target = mel_1 - x_0

            if (step < 1500) or (random.random() < 0.50):
                pro_tf = pro_gt.clone()
                pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0
                pro_for_flow = torch.clamp(pro_tf, -4.0, 4.0).unsqueeze(2)
            else:
                pro_for_flow = torch.clamp(pro_pred.detach().float(), -4.0, 4.0)

            # 12% CFG dropout on (frame_h, pro, ctrl) while ALWAYS keeping mu_det anchored!
            cfg_keep = (torch.rand(B, device=device) > 0.12).float().view(B, 1, 1, 1)
            t_emb = sinusoidal_time_emb_torch(t_u, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1).expand(B, TIME_EMB_DIM, 1, T_mel)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = flow_net(
                    x_t,
                    mu_det,
                    frame_h * cfg_keep,
                    pos_ramp,
                    pro_for_flow * cfg_keep,
                    ctrl_fr * cfg_keep,
                    t_emb,
                )

            v_err = v_pred.squeeze(2).float() - v_target.squeeze(2).float()
            loss_flow = ((v_err.pow(2) + 0.25 * v_err.abs()) * m_mask).sum() / (m_denom * 80.0)

            # Prosody losses
            pro_p = pro_pred.squeeze(2).float()
            v_gt = pro_gt[:, 1:2, :]
            v_mask = (v_gt > 0.5).float() * m_mask
            loss_f0 = (F.smooth_l1_loss(pro_p[:, 0:1, :], pro_gt[:, 0:1, :], reduction="none") * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            loss_v = (F.binary_cross_entropy_with_logits(pro_p[:, 1:2, :], v_gt, reduction="none") * m_mask).sum() / m_denom
            loss_en = (F.smooth_l1_loss(pro_p[:, 2:3, :], pro_gt[:, 2:3, :], reduction="none") * m_mask).sum() / m_denom
            loss_ap = (F.smooth_l1_loss(pro_p[:, 3:4, :], pro_gt[:, 3:4, :], reduction="none") * m_mask).sum() / m_denom
            loss_pro = 1.5 * loss_f0 + 0.6 * loss_v + 0.8 * loss_en + 0.8 * loss_ap

            # Duration loss (clean SmoothL1 on log1p(dur_gt))
            t_mask_f = tok_mask.float()
            ld_p = log_dur_pred.squeeze(2).squeeze(1).float()
            loss_dur = (F.smooth_l1_loss(ld_p, torch.log1p(dur_gt.detach()), reduction="none") * t_mask_f).sum() / t_mask_f.sum().clamp(min=1.0)

            # PAD regularization so G2A INT8 quantization has zero activation blowup!
            pad_mask = (~tok_mask).float().unsqueeze(1)
            loss_pad = ((tok_h.squeeze(2).float().pow(2) * pad_mask).sum() / (pad_mask.sum().clamp(min=1.0) * g2a.dim))

            loss = 2.0 * loss_prior_total + 1.5 * loss_flow + loss_pro + 1.2 * loss_dur + 0.5 * loss_fsum + 0.5 * loss_bin + 0.1 * loss_pad

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()

            acc["mu"] += float(loss_mu.item())
            acc["flow"] += float(loss_flow.item())
            acc["f0"] += float(loss_f0.item())
            acc["dur"] += float(loss_dur.item())
            acc["aln"] += float(loss_fsum.item())
            acc["pad"] += float(loss_pad.item())
            acc["n"] += 1
            step += 1

            if step % 250 == 0 or step == args.steps:
                n = acc["n"]
                tag = "QAT" if qat_enabled else "FP32"
                print(
                    f"step {step:5d}/{args.steps} [{tag}] | mu={acc['mu']/n:.4f} flow={acc['flow']/n:.4f} "
                    f"f0={acc['f0']/n:.4f} dur={acc['dur']/n:.4f} aln={acc['aln']/n:.3f} pad={acc['pad']/n:.4f} "
                    f"| lr={sched.get_last_lr()[0]:.1e} | {time.perf_counter()-t_log:.0f}s",
                    flush=True,
                )
                acc = {"mu": 0.0, "flow": 0.0, "f0": 0.0, "dur": 0.0, "aln": 0.0, "pad": 0.0, "n": 0}

            if step % 3000 == 0 or step == args.steps:
                v = eval_unseen_val(g2a, prior_net, flow_net, aligner, g3, val_recs, device, args.out_dir, step)
                print(
                    f"  >>> UNSEEN VAL @ {step}: mu_mel_L1={v['val_mu_l1']:.4f} | flow_mel_L1={v['val_flow_l1']:.4f} "
                    f"| f0_L1={v['val_f0_l1']:.4f} | dur_L1={v['val_dur_l1']:.4f}",
                    flush=True,
                )
                ck = {
                    "g2a": g2a.state_dict(),
                    "prior_net": prior_net.state_dict(),
                    "flow_net": flow_net.state_dict(),
                    "aligner": aligner.state_dict(),
                    "step": step,
                    "val": v,
                    "qat": qat_enabled,
                    "sigma_prior": args.sigma_prior,
                }
                torch.save(ck, args.out_dir / "latest.pt")
                if v["val_flow_l1"] < best_val or (qat_enabled and step == args.steps):
                    best_val = min(best_val, v["val_flow_l1"])
                    torch.save(ck, args.out_dir / "best.pt")

    print(f"Snickerdoodle v4 Graph 2 training complete in {time.perf_counter()-t_log:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
