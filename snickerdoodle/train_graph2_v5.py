"""Train Snickerdoodle v5 Graph 2: Full 24h LJSpeech + Expressive 0-Dropout Hybrid 2D-Harmonic Flow.

12-minute FP32 Gate Design:
- Uses ALL 100% of LJSpeech (12,834 clips, 23.47 hrs, up to 1024 frames) + 260 expressive clips (6x weight).
- Warm-starts converged G2A + MAS Aligner from checkpoints/graph2_v4/best_pre_prior_qat.pt (sharp alignment from step 0).
- Runs FrameConditionerV5 on full utterances, then slices a STATIC 256-frame (2.56s) speech crop per sample into
  FastHybridFlowV5 -> ZERO MIOpen recompiles -> ~5-6 it/s (~4,000 steps = 96,000 windows in ~12 minutes!).
- Velocity MSE+L1 loss PLUS implied clean-endpoint 2D harmonic sharpness loss (df + dt on x1_hat = x_t + (1-t)*v).
- Automatically writes 0-5 kHz harmonic spectrogram PNG + unseen FP32 audio clips at every eval checkpoint!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import struct
import time
import zlib

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from snickerdoodle.align import AlignmentEncoder, ForwardSumLoss, build_pos_ramp_batch_torch, monotonic_alignment_search
from snickerdoodle.features import HOP_LENGTH, SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, MicroDirector
from snickerdoodle.models_v5 import (
    TIME_EMB_DIM,
    FastHybridFlowV5,
    FrameConditionerV5,
    TextProsodyEncoderV4,
    denormalize_mel,
    normalize_mel,
    sample_flow_v5_torch,
    sinusoidal_time_emb_torch,
)
from snickerdoodle.runtime import vocos_istft
from snickerdoodle.vocab import PAD_ID, VOCAB


class FullLJSpeechV5Dataset(Dataset):
    """RAM-cached FULL 24h LJSpeech (12,834 clips <= 1024 frames) + 260 expressive clips (~1.2 GB fp16 RAM)."""

    def __init__(self, lj_manifest: Path, expr_manifest: Path | None, expr_weight: int = 6, max_frames: int = 1024):
        self.items: list[dict] = []
        self.lengths: list[int] = []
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
                        "tok_ids": np.array(ids, dtype=np.int64),
                        "ctrl": np.array([lt, avd[0], avd[1], avd[2]], dtype=np.float32),
                        "npz": rec["npz"],
                        "frames": int(rec["frames"]),
                    }
                )
            for _ in range(w):
                self.items.extend(valid)
                self.lengths.extend(v["frames"] for v in valid)
            print(f"  Added {len(valid)} unique x{w} from {mp}", flush=True)

        ram_gb = sum(m.nbytes + p.nbytes for m, p in self.npz_cache.values()) / 1e9
        print(f"Total v5 dataset: {len(self.items)} weighted ({len(self.npz_cache)} unique, {ram_gb:.2f} GB RAM)", flush=True)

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


class BucketBatchSampler(Sampler[list[int]]):
    def __init__(self, lengths: list[int], batch_size: int, pool_mult: int = 32):
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = batch_size * pool_mult

    def __iter__(self):
        idxs = list(range(len(self.lengths)))
        random.shuffle(idxs)
        batches = []
        for i in range(0, len(idxs), self.pool_size):
            pool = idxs[i : i + self.pool_size]
            pool.sort(key=lambda j: self.lengths[j])
            for k in range(0, len(pool) - self.batch_size + 1, self.batch_size):
                batches.append(pool[k : k + self.batch_size])
        random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size


def collate_v5(batch: list[dict]):
    B = len(batch)
    max_tok = ((max(len(x["tok_ids"]) for x in batch) + 31) // 32) * 32
    max_mel = max(256, ((max(x["mel"].shape[1] for x in batch) + 63) // 64) * 64)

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


def _crop_256(tensors: list[torch.Tensor], mel_lens: torch.Tensor, crop_len: int = 256):
    """Slice a random static crop_len window per batch item along the last dim -> zero MIOpen recompiles!"""
    B = mel_lens.shape[0]
    dev = mel_lens.device
    starts = []
    for b in range(B):
        ml = int(mel_lens[b].item())
        starts.append(random.randint(0, max(0, ml - crop_len)))
    out = []
    for t in tensors:
        slices = [t[b : b + 1, ..., s : s + crop_len] for b, s in enumerate(starts)]
        out.append(torch.cat(slices, dim=0).contiguous())
    return out


def _save_spec_png(path: Path, wavs: list[np.ndarray]):
    rows = []
    for w in wavs:
        seg = w[int(0.5 * SAMPLE_RATE) : min(int(2.5 * SAMPLE_RATE), len(w))].astype(np.float32)
        if len(seg) < 2048:
            seg = w.astype(np.float32)
        S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=120))
        S_db = librosa.amplitude_to_db(S, ref=np.max, top_db=65)[:215, :]
        norm = np.repeat(np.clip((S_db + 65.0) / 65.0, 0.0, 1.0)[::-1], 3, axis=1)
        r = np.clip(norm * 2.2, 0, 1)
        g = np.clip((norm - 0.35) * 2.0, 0, 1)
        b = np.clip(np.sin(norm * np.pi) * 0.8 + (norm - 0.75) * 4.0, 0, 1)
        rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
        rows.append(np.full((8, rgb.shape[1], 3), 240, dtype=np.uint8))
        rows.append(rgb)
    min_w = min(x.shape[1] for x in rows)
    full = np.concatenate([x[:, :min_w, :] for x in rows], axis=0)
    h, w, _ = full.shape
    raw = b"".join(b"\x00" + full[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack("!I", len(d)) + t + d + struct.pack("!I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(data)


@torch.no_grad()
def eval_unseen_v5(
    g2a: TextProsodyEncoderV4,
    cond_net: FrameConditionerV5,
    flow_net: FastHybridFlowV5,
    aligner: AlignmentEncoder,
    g1: MicroDirector | None,
    g3: AcousticVocosNet | None,
    val_recs: list[dict],
    device: torch.device,
    out_dir: Path,
    step: int,
):
    g2a.eval(); cond_net.eval(); flow_net.eval(); aligner.eval()
    mu_l1s, fl_l1s, fl_df_ratios, f0_l1s = [], [], [], []
    spec_wavs = []

    for idx_v, r in enumerate(val_recs[:20]):
        ids = text_to_ids(r["text"])
        if len(ids) < 3 or r["frames"] <= len(ids) + 2:
            continue
        d = np.load(r["npz"])
        mel_gt = torch.from_numpy(d["mel"]).float().unsqueeze(0).to(device)
        pro_gt = torch.from_numpy(d["prosody"]).float().unsqueeze(0).to(device)
        T_mel = mel_gt.shape[2]
        tid = torch.tensor([ids], dtype=torch.long, device=device)

        _, tok_h, tok_emb = g2a(tid)
        attn_lp = aligner(tok_emb.squeeze(2), mel_gt, torch.ones(1, len(ids), dtype=torch.bool, device=device))
        attn_h = monotonic_alignment_search(attn_lp, torch.tensor([T_mel], device=device), torch.tensor([len(ids)], device=device))
        fh = torch.bmm(tok_h.squeeze(2), attn_h.transpose(1, 2)).unsqueeze(2)
        ramp = build_pos_ramp_batch_torch(attn_h.sum(dim=1), T_mel)
        cfr = torch.zeros(1, 4, 1, T_mel, device=device)

        pro_raw, mu_norm = cond_net(fh, ramp, cfr)
        pro_c = torch.clamp(pro_raw, -4.0, 4.0)
        mel_mu = denormalize_mel(mu_norm).squeeze(2)
        torch.manual_seed(42)
        mel_fl = sample_flow_v5_torch(flow_net, mu_norm, fh, ramp, pro_c, cfr, steps=10, cfg_scale=1.30, sigma=0.25).squeeze(2)

        mu_l1s.append(float((mel_mu - mel_gt).abs().mean().item()))
        fl_l1s.append(float((mel_fl - mel_gt).abs().mean().item()))
        v_mask = pro_gt[0, 1] > 0.5
        if v_mask.any():
            df_fl = float((mel_fl[0, 1:, v_mask] - mel_fl[0, :-1, v_mask]).abs().mean().item())
            df_gt = float((mel_gt[0, 1:, v_mask] - mel_gt[0, :-1, v_mask]).abs().mean().item())
            fl_df_ratios.append(df_fl / (df_gt + 1e-6))
            f0_l1s.append(float((pro_raw[0, 0, 0, v_mask] - pro_gt[0, 0, v_mask]).abs().mean().item()))

        if idx_v == 0 and g3 is not None:
            sdir = out_dir / "samples"
            sdir.mkdir(parents=True, exist_ok=True)
            pro_g3 = pro_raw.clone()
            vb = (torch.sigmoid(pro_g3[:, 1:2]) > 0.5).float()
            pro_g3[:, 1:2] = vb; pro_g3[:, 0:1] *= vb
            for tag, mm, pp in [
                ("gt", mel_gt.unsqueeze(2), pro_gt.unsqueeze(2)),
                ("val0_flow_gtpro", mel_fl.unsqueeze(2), pro_gt.unsqueeze(2)),
                ("val0_flow_predpro", mel_fl.unsqueeze(2), pro_g3),
            ]:
                mi = torch.full((1, 80, 1, T_mel + 8), -11.5, device=device); mi[..., 8:] = mm
                pi = torch.zeros(1, 4, 1, T_mel + 8, device=device); pi[..., 8:] = pp
                w = vocos_istft(g3(mi, pi).cpu().numpy())[8 * HOP_LENGTH :]
                spec_wavs.append(w)
                if tag != "gt":
                    sf.write(sdir / f"step{step}_{tag}.wav", w, SAMPLE_RATE)
            _save_spec_png(sdir / f"step{step}_harmonics.png", spec_wavs)

    if g3 is not None:
        sdir = out_dir / "samples"
        sdir.mkdir(parents=True, exist_ok=True)
        for tag, txt in [
            ("fox", "The quick brown fox jumped right over the lazy sleeping dog."),
            ("sigh", "Finally... what a ridiculously long day that was."),
        ]:
            ids = text_to_ids(txt)
            tid = torch.tensor([ids], dtype=torch.long, device=device)
            ctrl = torch.zeros(1, 4, 1, len(ids), device=device)
            if g1 is not None:
                _, _, _, tm, av = g1(tid)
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
            sf.write(sdir / f"step{step}_{tag}_v5.wav", w, SAMPLE_RATE)

    g2a.train(); cond_net.train(); flow_net.train(); aligner.train()
    return {
        "val_mu_l1": float(np.mean(mu_l1s)),
        "val_flow_l1": float(np.mean(fl_l1s)),
        "val_df_ratio": float(np.mean(fl_df_ratios)),
        "val_f0_l1": float(np.mean(f0_l1s)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lj-manifest", type=Path, default=Path("data/ljspeech_24k/train_manifest.jsonl"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/ljspeech_24k/val_manifest.jsonl"))
    ap.add_argument("--expr-manifest", type=Path, default=Path("data/expressive_v4_lj/manifest.jsonl"))
    ap.add_argument("--warm-v4", type=Path, default=Path("checkpoints/graph2_v4/best_pre_prior_qat.pt"))
    ap.add_argument("--g1-ckpt", type=Path, default=Path("checkpoints/graph1_v4/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v4/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph2_v5"))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--crop-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--sigma-prior", type=float, default=0.35)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle v5 (0-Dropout Hybrid 2D-Harmonic Flow) on {torch.cuda.get_device_name(0)}", flush=True)

    train_ds = FullLJSpeechV5Dataset(args.lj_manifest, args.expr_manifest, expr_weight=6, max_frames=1024)
    val_recs = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    sampler = BucketBatchSampler(train_ds.lengths, batch_size=args.batch_size)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_v5)

    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.10).to(device)
    cond_net = FrameConditionerV5().to(device)
    flow_net = FastHybridFlowV5().to(device)
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device)
    fsum_loss_fn = ForwardSumLoss().to(device)

    start_step = 0
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        g2a.load_state_dict(ck["g2a"])
        cond_net.load_state_dict(ck["cond_net"])
        flow_net.load_state_dict(ck["flow_net"])
        aligner.load_state_dict(ck["aligner"])
        start_step = int(ck.get("step", 0))
        print(f"Resumed v5 from {args.resume} at step {start_step}", flush=True)
    elif args.warm_v4.exists():
        ck4 = torch.load(args.warm_v4, map_location=device, weights_only=False)
        g2a.load_state_dict(ck4["g2a"])
        aligner.load_state_dict(ck4["aligner"])
        print(f"Warm-started converged G2A + MAS Aligner from {args.warm_v4}!", flush=True)

    n_g2a = sum(p.numel() for p in g2a.parameters()) / 1e6
    n_cnd = sum(p.numel() for p in cond_net.parameters()) / 1e6
    n_flw = sum(p.numel() for p in flow_net.parameters()) / 1e6
    print(f"Params: G2A={n_g2a:.2f}M | FrameCond={n_cnd:.2f}M | HybridFlow2D={n_flw:.2f}M (Total={n_g2a+n_cnd+n_flw:.2f}M)", flush=True)

    g1 = None
    if args.g1_ckpt.exists():
        g1 = MicroDirector(len(VOCAB)).to(device).eval()
        g1.load_state_dict(torch.load(args.g1_ckpt, map_location=device, weights_only=False)["model"])
    g3 = None
    if args.g3_ckpt.exists():
        g3 = AcousticVocosNet().to(device).eval()
        g3.load_state_dict(torch.load(args.g3_ckpt, map_location=device, weights_only=False)["model"])
        for p in g3.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": list(g2a.parameters()) + list(aligner.parameters()), "lr": args.lr * 0.25},
            {"params": list(cond_net.parameters()) + list(flow_net.parameters()), "lr": args.lr},
        ],
        betas=(0.9, 0.98),
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps - start_step, 1), eta_min=2e-5)

    # EMA copies for ultra-smooth, grain-free Flow Matching inference!
    cond_ema = copy.deepcopy(cond_net).eval()
    flow_ema = copy.deepcopy(flow_net).eval()
    for p in list(cond_ema.parameters()) + list(flow_ema.parameters()):
        p.requires_grad_(False)
    ema_decay = 0.998

    # Upper-harmonic frequency weight (1.0 for bins 0..24, 1.5 for bins 25..78) -> crisp upper harmonics!
    f_weight = torch.ones((1, 79, 1, 1), device=device)
    f_weight[:, 25:, :, :] = 1.5

    step = start_step
    best_val = 999.0
    t_start = time.perf_counter()
    acc = {"mu": 0.0, "flow": 0.0, "sharp": 0.0, "f0": 0.0, "dur": 0.0, "n": 0}

    while step < args.steps:
        for tok_ids, tok_lens, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= args.steps:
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
            z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.20

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_dur_pred, tok_h, tok_emb = g2a(tok_ids, z_dur=z_dur, ctrl=ctrl)
                attn_lp = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)

            loss_fsum = fsum_loss_fn(attn_lp.float(), tok_lens, mel_lens)
            attn_hard = monotonic_alignment_search(attn_lp, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)
            log_soft = F.log_softmax(attn_lp.float(), dim=-1)
            loss_bin = -(attn_hard * log_soft).sum() / mel_lens.sum().float()

            frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ctrl_fr = torch.bmm(ctrl.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            pos_ramp = build_pos_ramp_batch_torch(dur_gt, T_mel)

            # Stage 1: Local 100 Hz FrameConditionerV5 -> (pro_raw, mu_norm)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pro_pred, mu_norm = cond_net(frame_h, pos_ramp, ctrl_fr)

            mel_1 = normalize_mel(mel_gt)  # [B, 80, T_mel]
            m_mask = mel_mask.unsqueeze(1).float()
            m_denom = m_mask.sum().clamp(min=1.0)

            mu_3d = mu_norm.squeeze(2).float()
            loss_mu = (torch.abs(mu_3d - mel_1) * m_mask).sum() / (m_denom * 80.0)

            pro_3d = pro_pred.squeeze(2).float()
            v_gt = pro_gt[:, 1:2, :]
            v_mask = (v_gt > 0.5).float() * m_mask
            loss_f0 = (torch.abs(pro_3d[:, 0:1, :] - pro_gt[:, 0:1, :]) * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            loss_v = (F.binary_cross_entropy_with_logits(pro_3d[:, 1:2, :], v_gt, reduction="none") * m_mask).sum() / m_denom
            loss_ea = (torch.abs(pro_3d[:, 2:4, :] - pro_gt[:, 2:4, :]) * m_mask).sum() / (m_denom * 2.0)

            t_mask_f = tok_mask.float()
            loss_dur = (torch.abs(log_dur_pred.squeeze(2).squeeze(1).float() - torch.log1p(dur_gt)) * t_mask_f).sum() / t_mask_f.sum().clamp(min=1.0)

            # Stage 2: STATIC 256-frame crop into 0-Dropout FastHybridFlowV5 (zero MIOpen recompile!)
            if random.random() < 0.50:
                pro_tf = pro_gt.clone()
                pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0
                pro_for_flow = torch.clamp(pro_tf, -4.0, 4.0).unsqueeze(2)
            else:
                pro_for_flow = torch.clamp(pro_pred.detach().float(), -4.0, 4.0)

            c_mel1, c_mu, c_fh, c_rm, c_pr, c_ct, c_mk = _crop_256(
                [mel_1.unsqueeze(2), mu_norm.detach().float(), frame_h, pos_ramp, pro_for_flow, ctrl_fr, m_mask.unsqueeze(2)],
                mel_lens,
                crop_len=args.crop_len,
            )
            c_denom = c_mk.sum().clamp(min=1.0)

            x_0 = c_mu + torch.randn_like(c_mel1) * args.sigma_prior
            t_u = torch.rand(B, device=device)
            t_view = t_u.view(B, 1, 1, 1)
            x_t = (1.0 - t_view) * x_0 + t_view * c_mel1
            v_target = c_mel1 - x_0

            cfg_keep = (torch.rand(B, device=device) > 0.10).float().view(B, 1, 1, 1)
            t_emb = sinusoidal_time_emb_torch(t_u, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = flow_net(x_t, c_mu, c_fh * cfg_keep, c_rm, c_pr * cfg_keep, c_ct * cfg_keep, t_emb)

            v_err = v_pred.float() - v_target
            loss_flow = ((v_err.pow(2) + 0.25 * v_err.abs()) * c_mk).sum() / (c_denom * 80.0)

            # Implied clean-endpoint 2D harmonic sharpness loss (with 1.5x upper-harmonic boost!)
            x1_hat = x_t + (1.0 - t_view) * v_pred.float()
            w_t = (0.25 + 0.75 * t_view)
            df_err = (x1_hat[:, 1:, :, :] - x1_hat[:, :-1, :, :]) - (c_mel1[:, 1:, :, :] - c_mel1[:, :-1, :, :])
            dt_err = (x1_hat[:, :, :, 1:] - x1_hat[:, :, :, :-1]) - (c_mel1[:, :, :, 1:] - c_mel1[:, :, :, :-1])
            loss_df = (df_err.abs() * f_weight * w_t * c_mk).sum() / (c_denom * 79.0)
            loss_dt = (dt_err.abs() * w_t * c_mk[:, :, :, 1:]).sum() / (c_denom * 80.0)
            loss_sharp = 0.75 * loss_df + 0.45 * loss_dt

            loss = (
                2.5 * loss_flow
                + 1.3 * loss_sharp
                + 1.2 * loss_mu
                + 0.8 * loss_f0
                + 0.4 * loss_v
                + 0.4 * loss_ea
                + 0.6 * loss_dur
                + 0.3 * (loss_fsum + 0.1 * loss_bin)
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(g2a.parameters()) + list(cond_net.parameters()) + list(flow_net.parameters()) + list(aligner.parameters()),
                2.0,
            )
            opt.step()
            sched.step()

            # Update EMA parameters & buffers
            with torch.no_grad():
                for pe, p in zip(cond_ema.parameters(), cond_net.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for be, b in zip(cond_ema.buffers(), cond_net.buffers()):
                    be.copy_(b)
                for pe, p in zip(flow_ema.parameters(), flow_net.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for be, b in zip(flow_ema.buffers(), flow_net.buffers()):
                    be.copy_(b)

            acc["mu"] += float(loss_mu.item())
            acc["flow"] += float(loss_flow.item())
            acc["sharp"] += float(loss_sharp.item())
            acc["f0"] += float(loss_f0.item())
            acc["dur"] += float(loss_dur.item())
            acc["n"] += 1
            step += 1

            if step % 200 == 0 or step == args.steps:
                n = max(acc["n"], 1)
                el = time.perf_counter() - t_start
                sps = (step - start_step) / max(el, 1e-3)
                eta = (args.steps - step) / max(sps, 1e-3) / 60.0
                print(
                    f"step {step:5d}/{args.steps} | flow={acc['flow']/n:.4f} sharp={acc['sharp']/n:.4f} "
                    f"mu={acc['mu']/n:.4f} f0={acc['f0']/n:.4f} dur={acc['dur']/n:.3f} | "
                    f"{sps:.2f} it/s | {el/60:.1f}m (ETA {eta:.1f}m)",
                    flush=True,
                )
                acc = {"mu": 0.0, "flow": 0.0, "sharp": 0.0, "f0": 0.0, "dur": 0.0, "n": 0}

            if step % args.eval_every == 0 or step == args.steps:
                v = eval_unseen_v5(g2a, cond_ema, flow_ema, aligner, g1, g3, val_recs, device, args.out_dir, step)
                print(
                    f"  >>> UNSEEN VAL (EMA) @ {step}: flow_mel_L1={v['val_flow_l1']:.4f} | mu_L1={v['val_mu_l1']:.4f} | "
                    f"df_ratio={v['val_df_ratio']:.3f} | f0_L1={v['val_f0_l1']:.4f} <<<",
                    flush=True,
                )
                ck_out = {
                    "step": step,
                    "g2a": g2a.state_dict(),
                    "cond_net": cond_ema.state_dict(),
                    "flow_net": flow_ema.state_dict(),
                    "cond_raw": cond_net.state_dict(),
                    "flow_raw": flow_net.state_dict(),
                    "aligner": aligner.state_dict(),
                    "sigma_prior": args.sigma_prior,
                    "val": v,
                }
                torch.save(ck_out, args.out_dir / "latest.pt")
                if v["val_flow_l1"] < best_val:
                    best_val = v["val_flow_l1"]
                    torch.save(ck_out, args.out_dir / "best.pt")


if __name__ == "__main__":
    main()
