"""De-warble Graph 3 v5 (AcousticVocosNet) directly on frozen Snickerdoodle v5 EMA Flow mels + predicted prosody.

With Graph 2 v5 100% frozen, generates 1,000 real v5 Flow mels (740 LJSpeech + all 260 expressive clips)
paired with exact 24 kHz studio target waveforms, and fine-tunes Graph 3 for 1,600 steps using 5-period MPD
+ MRD + 256-FFT transient loss + NPU-exact STE INT8 QAT -> razor-sharp, studio-clean 24 kHz phase & harmonics!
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
from tqdm import tqdm

from snickerdoodle.align import AlignmentEncoder, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, MicroDirector
from snickerdoodle.models_v5 import (
    FastHybridFlowV5,
    FrameConditionerV5,
    TextProsodyEncoderV4,
    sample_flow_v5_torch,
)
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss
from snickerdoodle.runtime import vocos_istft
from snickerdoodle.train_graph2_v5 import _save_spec_png
from snickerdoodle.train_graph3_v2 import CombinedMPDMRD, enable_weight_qat_hooks_v2
from snickerdoodle.vocab import VOCAB


@torch.no_grad()
def precompute_v5_flow_pairs(
    g2_ckpt: Path,
    lj_manifest: Path,
    expr_manifest: Path,
    n_lj: int,
    device: torch.device,
) -> list[dict]:
    ck = torch.load(g2_ckpt, map_location=device, weights_only=False)
    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.0).to(device).eval()
    g2a.load_state_dict(ck["g2a"])
    cond_net = FrameConditionerV5().to(device).eval()
    cond_net.load_state_dict(ck["cond_net"])
    flow_net = FastHybridFlowV5().to(device).eval()
    flow_net.load_state_dict(ck["flow_net"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(ck["aligner"])

    lj_recs = [json.loads(l) for l in open(lj_manifest, encoding="utf-8") if l.strip()]
    random.seed(42)
    random.shuffle(lj_recs)
    lj_sel = [(r, False) for r in lj_recs[:n_lj]]
    expr_recs = [json.loads(l) for l in open(expr_manifest, encoding="utf-8") if l.strip()] if expr_manifest.exists() else []
    expr_sel = [(r, True) for r in expr_recs]
    sel = lj_sel + expr_sel

    pairs = []
    for r, is_expr in tqdm(sel, desc="Precomputing real v5 EMA Flow mels"):
        ids = text_to_ids(r["text"])
        if len(ids) < 3 or r["frames"] <= len(ids) + 2 or r["frames"] < 140:
            continue
        d = np.load(r["npz"])
        mel_gt = d["mel"].astype(np.float32)
        pro_gt = d["prosody"].astype(np.float32)
        wav_gt = d["wav"].astype(np.float32)
        T_mel = mel_gt.shape[1]

        avd = r.get("avd", [0.0, 0.0, 0.0])
        wps = float(r.get("words_per_sec", 2.8))
        lt = float(np.clip(np.log(max(wps, 0.7) / 2.8), -0.65, 0.65)) if is_expr else 0.0
        ctrl = torch.tensor([lt, avd[0], avd[1], avd[2]], dtype=torch.float32, device=device).view(1, 4, 1, 1).expand(1, 4, 1, len(ids))
        tid = torch.tensor([ids], dtype=torch.long, device=device)
        mg_t = torch.from_numpy(mel_gt).unsqueeze(0).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, tok_h, tok_emb = g2a(tid, ctrl=ctrl)
            attn_lp = aligner(tok_emb.squeeze(2), mg_t, torch.ones(1, len(ids), dtype=torch.bool, device=device))
        attn_h = monotonic_alignment_search(attn_lp, torch.tensor([T_mel], device=device), torch.tensor([len(ids)], device=device))
        fh = torch.bmm(tok_h.squeeze(2).float(), attn_h.transpose(1, 2)).unsqueeze(2)
        cfr = torch.bmm(ctrl.squeeze(2).float(), attn_h.transpose(1, 2)).unsqueeze(2)
        ramp = build_pos_ramp_batch_torch(attn_h.sum(dim=1), T_mel)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pro_raw, mu_norm = cond_net(fh, ramp, cfr)
            mel_fl = sample_flow_v5_torch(
                flow_net, mu_norm.float(), fh, ramp, torch.clamp(pro_raw.float(), -4.0, 4.0), cfr,
                steps=10, cfg_scale=1.30, sigma=0.25,
            )

        pro_g3 = pro_raw.float().clone()
        vb = (torch.sigmoid(pro_g3[:, 1:2]) > 0.5).float()
        pro_g3[:, 1:2] = vb
        pro_g3[:, 0:1] *= vb

        pairs.append(
            {
                "flow_mel": mel_fl[0, :, 0].cpu().numpy().astype(np.float16),
                "pred_pro": pro_g3[0, :, 0].cpu().numpy().astype(np.float16),
                "gt_mel": mel_gt.astype(np.float16),
                "gt_pro": pro_gt.astype(np.float16),
                "wav": wav_gt.astype(np.float32),
                "is_expr": is_expr,
            }
        )
    print(f"Precomputed {len(pairs)} real v5 Flow-to-Studio training pairs!", flush=True)
    return pairs


@torch.no_grad()
def render_v5_earcheck(g2_ckpt: Path, g3: AcousticVocosNet, g1_ckpt: Path, val_manifest: Path, device: torch.device, out_dir: Path):
    g3.eval()
    ck = torch.load(g2_ckpt, map_location=device, weights_only=False)
    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.0).to(device).eval(); g2a.load_state_dict(ck["g2a"])
    cond_net = FrameConditionerV5().to(device).eval(); cond_net.load_state_dict(ck["cond_net"])
    flow_net = FastHybridFlowV5().to(device).eval(); flow_net.load_state_dict(ck["flow_net"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval(); aligner.load_state_dict(ck["aligner"])
    g1 = MicroDirector(len(VOCAB)).to(device).eval()
    g1.load_state_dict(torch.load(g1_ckpt, map_location=device, weights_only=False)["model"])

    sdir = out_dir / "earcheck_fp32"
    sdir.mkdir(parents=True, exist_ok=True)

    # 1. Unseen val_0 (compare GT vs v5 Flow + dewarbled G3!)
    val_r = json.loads(open(val_manifest, encoding="utf-8").readline())
    d = np.load(val_r["npz"])
    ids = text_to_ids(val_r["text"])
    mel_gt = torch.from_numpy(d["mel"]).float().unsqueeze(0).to(device)
    pro_gt = torch.from_numpy(d["prosody"]).float().unsqueeze(0).to(device)
    T_mel = mel_gt.shape[2]
    _, th, te = g2a(torch.tensor([ids], dtype=torch.long, device=device))
    attn_h = monotonic_alignment_search(
        aligner(te.squeeze(2), mel_gt, torch.ones(1, len(ids), dtype=torch.bool, device=device)),
        torch.tensor([T_mel], device=device), torch.tensor([len(ids)], device=device),
    )
    fh = torch.bmm(th.squeeze(2), attn_h.transpose(1, 2)).unsqueeze(2)
    ramp = build_pos_ramp_batch_torch(attn_h.sum(dim=1), T_mel)
    cfr = torch.zeros(1, 4, 1, T_mel, device=device)
    pro_raw, mu_norm = cond_net(fh, ramp, cfr)
    torch.manual_seed(42)
    mel_fl = sample_flow_v5_torch(flow_net, mu_norm, fh, ramp, torch.clamp(pro_raw, -4.0, 4.0), cfr, steps=10, cfg_scale=1.30, sigma=0.25)
    pro_g3 = pro_raw.clone()
    vb = (torch.sigmoid(pro_g3[:, 1:2]) > 0.5).float()
    pro_g3[:, 1:2] = vb; pro_g3[:, 0:1] *= vb

    spec_wavs = [d["wav"].astype(np.float32)]
    for tag, mm, pp in [("v5_fp32_val0_predpro.wav", mel_fl, pro_g3)]:
        mi = torch.full((1, 80, 1, T_mel + 8), -11.5, device=device); mi[..., 8:] = mm
        pi = torch.zeros(1, 4, 1, T_mel + 8, device=device); pi[..., 8:] = pp
        w = vocos_istft(g3(mi, pi).cpu().numpy())[8 * HOP_LENGTH :]
        sf.write(sdir / tag, w, SAMPLE_RATE)
        spec_wavs.append(w)
    _save_spec_png(sdir / "v5_dewarbled_harmonics.png", spec_wavs)

    # 2. Free-text unseen expressive prompts
    for tag, txt in [
        ("v5_fp32_fox.wav", "The quick brown fox jumped right over the lazy sleeping dog."),
        ("v5_fp32_sigh.wav", "Finally... what a ridiculously long day that was."),
        ("v5_fp32_question.wav", "Wait, seriously? You actually got that running on the first try?"),
        ("v5_fp32_amused.wav", "Wait, you really thought nobody was going to notice that?"),
    ]:
        ids = text_to_ids(txt)
        tid = torch.tensor([ids], dtype=torch.long, device=device)
        _, _, _, tm, av = g1(tid)
        ctrl = torch.zeros(1, 4, 1, len(ids), device=device)
        ctrl[0, 0, 0, :] = float(np.clip(tm[0, 0, 0].mean().item(), -0.45, 0.45))
        ctrl[0, 1:4, 0, :] = torch.clamp(av[0, :, 0].mean(dim=-1, keepdim=True), -0.58, 0.58)
        ld, th, _ = g2a(tid, ctrl=ctrl)
        durs = torch.clamp(torch.round(torch.exp(ld[0, 0, 0]) - 1.0), 1, 40).long()
        T_sp = int(durs.sum().item())
        fh = torch.zeros(1, 192, 1, T_sp, device=device)
        cfr = torch.zeros(1, 4, 1, T_sp, device=device)
        cur = 0
        for idx_t, dv in enumerate(durs.tolist()):
            fh[0, :, 0, cur : cur + dv] = th[0, :, 0, idx_t : idx_t + 1]
            cfr[0, :, 0, cur : cur + dv] = ctrl[0, :, 0, idx_t : idx_t + 1]
            cur += dv
        ramp = build_pos_ramp_batch_torch(durs.unsqueeze(0).float(), T_sp)
        pro_raw, mu_norm = cond_net(fh, ramp, cfr)
        torch.manual_seed(42)
        mel_fl = sample_flow_v5_torch(flow_net, mu_norm, fh, ramp, torch.clamp(pro_raw, -4.0, 4.0), cfr, steps=10, cfg_scale=1.30, sigma=0.25)
        pro_g3 = pro_raw.clone()
        vb = (torch.sigmoid(pro_g3[:, 1:2]) > 0.5).float()
        pro_g3[:, 1:2] = vb; pro_g3[:, 0:1] *= vb
        mi = torch.full((1, 80, 1, T_sp + 8), -11.5, device=device); mi[..., 8:] = mel_fl
        pi = torch.zeros(1, 4, 1, T_sp + 8, device=device); pi[..., 8:] = pro_g3
        w = vocos_istft(g3(mi, pi).cpu().numpy())[8 * HOP_LENGTH :]
        sf.write(sdir / tag, w, SAMPLE_RATE)
    print(f"Saved 5 FP32 ear-check clips + harmonics PNG in {sdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v5/best.pt"))
    ap.add_argument("--init-g3", type=Path, default=Path("checkpoints/graph3_v4/best.pt"))
    ap.add_argument("--g1-ckpt", type=Path, default=Path("checkpoints/graph1_v4/latest.pt"))
    ap.add_argument("--lj-manifest", type=Path, default=Path("data/ljspeech_24k/train_manifest.jsonl"))
    ap.add_argument("--expr-manifest", type=Path, default=Path("data/expressive_v4_lj/manifest.jsonl"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/ljspeech_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph3_v5"))
    ap.add_argument("--n-lj", type=int, default=750)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-5)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = precompute_v5_flow_pairs(args.g2_ckpt, args.lj_manifest, args.expr_manifest, args.n_lj, device)
    # Weight expressive pairs 2x so expressive voices stay crisp
    pool = [p for p in pairs if not p["is_expr"]] + [p for p in pairs if p["is_expr"]] * 2

    g3 = AcousticVocosNet().to(device)
    disc = CombinedMPDMRD().to(device)
    ck = torch.load(args.init_g3, map_location=device, weights_only=False)
    g3.load_state_dict(ck["model"])
    if "disc" in ck:
        disc.load_state_dict(ck["disc"])
    enable_weight_qat_hooks_v2(g3, exclude_substrings=("out_proj",))

    criterion = SharpTransientSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)
    opt_g = torch.optim.AdamW(g3.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)

    seg_f, lead_pad = args.seg_frames, 8
    seg_s = (seg_f - 1) * HOP_LENGTH
    t0 = time.perf_counter()
    acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
    print(f"De-warbling Graph 3 v5 on real v5 EMA Flow mels for {args.steps} steps...", flush=True)

    for step in range(1, args.steps + 1):
        batch = random.choices(pool, k=args.batch_size)
        B = len(batch)
        mel_in = torch.full((B, 80, 1, seg_f + lead_pad), -11.5, dtype=torch.float32)
        pro_in = torch.zeros((B, 4, 1, seg_f + lead_pad), dtype=torch.float32)
        wav_gt = torch.zeros((B, seg_s), dtype=torch.float32)

        for i, item in enumerate(batch):
            use_flow = random.random() < 0.80
            m = (item["flow_mel"] if use_flow else item["gt_mel"]).astype(np.float32)
            p = (item["pred_pro"] if (use_flow and random.random() < 0.65) else item["gt_pro"]).astype(np.float32)
            w = item["wav"]
            T = m.shape[1]
            s0 = 0 if random.random() < 0.25 else random.randint(0, max(0, T - seg_f))
            m_seg = m[:, s0 : s0 + seg_f]
            p_seg = p[:, s0 : s0 + seg_f]
            w_seg = w[s0 * HOP_LENGTH : s0 * HOP_LENGTH + seg_s]
            if m_seg.shape[1] < seg_f:
                m_seg = np.pad(m_seg, ((0, 0), (0, seg_f - m_seg.shape[1])), constant_values=-11.5)
                p_seg = np.pad(p_seg, ((0, 0), (0, seg_f - p_seg.shape[1])), constant_values=0.0)
            if len(w_seg) < seg_s:
                w_seg = np.pad(w_seg, (0, seg_s - len(w_seg)))
            mel_in[i, :, 0, lead_pad:] = torch.from_numpy(m_seg)
            pro_in[i, :, 0, lead_pad:] = torch.from_numpy(p_seg)
            wav_gt[i] = torch.from_numpy(w_seg)

        mel_in = mel_in.to(device, non_blocking=True)
        pro_in = pro_in.to(device, non_blocking=True)
        wav_gt = wav_gt.to(device, non_blocking=True)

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
        loss_g = 2.5 * stft_l + 45.0 * mel_l + 1.2 * loss_adv + 2.0 * loss_fm
        loss_g.backward()
        nn.utils.clip_grad_norm_(g3.parameters(), 2.0)
        opt_g.step()
        sched_g.step()

        acc["stft"] += float(stft_l.item())
        acc["mel"] += float(mel_l.item())
        acc["adv"] += float(loss_adv.item())
        acc["d"] += float(loss_d.item())
        acc["n"] += 1

        if step % 200 == 0 or step == args.steps:
            n = acc["n"]
            print(
                f"g3_v5 step {step:4d}/{args.steps} | stft={acc['stft']/n:.4f} mel={acc['mel']/n:.4f} "
                f"adv={acc['adv']/n:.4f} d={acc['d']/n:.4f} | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )
            acc = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

    ck_out = {"model": g3.state_dict(), "disc": disc.state_dict(), "step": args.steps}
    torch.save(ck_out, args.out_dir / "best.pt")
    torch.save(ck_out, args.out_dir / "latest.pt")
    print(f"Saved checkpoints/graph3_v5/best.pt in {time.perf_counter()-t0:.0f}s!", flush=True)
    render_v5_earcheck(args.g2_ckpt, g3, args.g1_ckpt, args.val_manifest, device, args.out_dir)


if __name__ == "__main__":
    main()
