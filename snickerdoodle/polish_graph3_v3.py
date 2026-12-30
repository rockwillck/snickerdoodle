"""Polish Snickerdoodle Graph 3 v3 (AcousticVocosNet) to eliminate start-of-utterance distortion.

Fixes the 60-80ms onset pre-echo & phase-lock distortion found in val_0_step008000:
1. 35% start-of-utterance (t=0) crops (up from ~5%) so Vocos locks phase cleanly from dead silence.
2. Adds 256-FFT (10.6 ms) sharp transient STFT resolution to catch onset pre-echo & plosives.
3. Leading 8-frame silence priming (-11.5) during eval/inference so Conv2d zero-padding never leaks into frame 0.
4. Keeps full 5-period MPD + MRD + NPU-exact STE INT8 QAT (excl. out_proj) active throughout!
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
from torch.utils.data import DataLoader

from snickerdoodle.features import (
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    get_mel_fbank,
    vocos_head_to_wav_torch,
)
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.train_graph3 import AcousticChunkDataset
from snickerdoodle.train_graph3_v2 import (
    CombinedMPDMRD,
    compute_soft_speech_frame_weights,
    enable_weight_qat_hooks_v2,
)


class OnsetAwareAcousticDataset(AcousticChunkDataset):
    """AcousticChunkDataset with 35% start-of-utterance (t=0) crops + leading silence priming."""

    def __init__(self, *args, onset_prob: float = 0.35, lead_pad_frames: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.onset_prob = onset_prob
        self.lead_pad_frames = lead_pad_frames

    def __getitem__(self, idx: int):
        mel, prosody, wav = self._load(self.items[idx]["npz"])
        T = mel.shape[1]
        is_onset = (T < self.seg_frames) or (random.random() < self.onset_prob)
        if is_onset:
            # Start right at t=0 with leading -11.5 silence priming so Conv2d zero-pad never hits speech!
            lp = self.lead_pad_frames
            mel_p = np.pad(mel, ((0, 0), (lp, 0)), mode="constant", constant_values=-11.5)
            pro_p = np.pad(prosody, ((0, 0), (lp, 0)), mode="constant", constant_values=0.0)
            wav_p = np.pad(wav, (lp * HOP_LENGTH, 0), mode="constant", constant_values=0.0)
            Tp = mel_p.shape[1]
            if Tp >= self.seg_frames:
                mel_seg = mel_p[:, : self.seg_frames].copy()
                pro_seg = pro_p[:, : self.seg_frames].copy()
                wav_seg = wav_p[: self.seg_samples]
            else:
                pad_f = self.seg_frames - Tp
                mel_seg = np.pad(mel_p, ((0, 0), (0, pad_f)), mode="constant", constant_values=-11.5)
                pro_seg = np.pad(pro_p, ((0, 0), (0, pad_f)), mode="constant", constant_values=0.0)
                wav_seg = wav_p[: self.seg_samples]
            if len(wav_seg) < self.seg_samples:
                wav_seg = np.pad(wav_seg, (0, self.seg_samples - len(wav_seg)))
        else:
            start = random.randint(0, T - self.seg_frames)
            mel_seg = mel[:, start : start + self.seg_frames].copy()
            pro_seg = prosody[:, start : start + self.seg_frames].copy()
            wav_start = start * HOP_LENGTH
            wav_seg = wav[wav_start : wav_start + self.seg_samples]
            if len(wav_seg) < self.seg_samples:
                wav_seg = np.pad(wav_seg, (0, self.seg_samples - len(wav_seg)))

        if self.mel_aug_prob > 0 and random.random() < self.mel_aug_prob:
            alpha = random.uniform(0.04, 0.18)
            sm = (np.roll(mel_seg, 1, axis=1) + mel_seg + np.roll(mel_seg, -1, axis=1)) / 3.0
            mel_seg = (1.0 - alpha) * mel_seg + alpha * sm
            mel_seg = mel_seg + np.random.normal(0.0, random.uniform(0.02, 0.08), mel_seg.shape).astype(np.float32)

        return (
            torch.from_numpy(mel_seg).unsqueeze(1),
            torch.from_numpy(pro_seg).unsqueeze(1),
            torch.from_numpy(wav_seg.astype(np.float32)),
        )


class SharpTransientSTFTMelLoss(nn.Module):
    """Multi-resolution STFT + Mel loss including ultra-short 256-FFT (10.6ms) onset transient resolution."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.configs = [
            (256, 60, 256),    # 10.6 ms sharp onset / pre-echo killer!
            (512, 120, 512),
            (1024, 240, 1024),
            (2048, 480, 2048),
        ]
        for n_fft, _, win_len in self.configs:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(win_len, device=device))
        self.register_buffer("mel_fb", torch.from_numpy(get_mel_fbank()).to(device))

    def forward(self, pred_wav: torch.Tensor, gt_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        min_len = min(pred_wav.shape[-1], gt_wav.shape[-1])
        pred_wav = pred_wav[..., :min_len].float()
        gt_wav = gt_wav[..., :min_len].float()

        stft_loss = torch.tensor(0.0, device=pred_wav.device)
        mel_loss = torch.tensor(0.0, device=pred_wav.device)

        for n_fft, hop, win_len in self.configs:
            win = getattr(self, f"win_{n_fft}")
            p_stft = torch.stft(pred_wav, n_fft, hop, win_len, win, center=True, return_complex=True)
            g_stft = torch.stft(gt_wav, n_fft, hop, win_len, win, center=True, return_complex=True)
            p_mag = torch.sqrt(p_stft.real.pow(2) + p_stft.imag.pow(2) + 1e-7)
            g_mag = torch.sqrt(g_stft.real.pow(2) + g_stft.imag.pow(2) + 1e-7)

            sc = torch.norm(g_mag - p_mag, p="fro", dim=(-2, -1)) / (torch.norm(g_mag, p="fro", dim=(-2, -1)) + 1e-7)
            log_l1 = F.l1_loss(torch.log(p_mag + 1e-5), torch.log(g_mag + 1e-5))
            # Extra 1.3x weight on 256-FFT transient resolution
            w_res = 1.3 if n_fft == 256 else 1.0
            stft_loss = stft_loss + w_res * (sc.mean() + log_l1)

            if n_fft == N_FFT:
                p_mel = torch.matmul(self.mel_fb, p_mag)
                g_mel = torch.matmul(self.mel_fb, g_mag)
                mel_loss = F.l1_loss(torch.log(p_mel + 1e-5), torch.log(g_mel + 1e-5))

        return stft_loss / len(self.configs), mel_loss


@torch.no_grad()
def eval_onset_primed(
    model: AcousticVocosNet,
    val_items: list[dict],
    criterion: SharpTransientSTFTMelLoss,
    device: torch.device,
    out_dir: Path,
    step: int,
    lead_pad: int = 8,
) -> tuple[float, float]:
    model.eval()
    win = torch.hann_window(N_FFT, device=device)
    mel_losses, pre_echo_ratios = [], []
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    for i, rec in enumerate(val_items[:24]):
        d = np.load(rec["npz"])
        m = np.pad(d["mel"].astype(np.float32), ((0, 0), (lead_pad, 4)), mode="constant", constant_values=-11.5)
        p = np.pad(d["prosody"].astype(np.float32), ((0, 0), (lead_pad, 4)), mode="constant", constant_values=0.0)
        gt_np = d["wav"].astype(np.float32)

        mel_t = torch.from_numpy(m).unsqueeze(0).unsqueeze(2).to(device)
        pro_t = torch.from_numpy(p).unsqueeze(0).unsqueeze(2).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = model(mel_t, pro_t)
        pw, _, _ = vocos_head_to_wav_torch(stft_out, window=win)
        s0 = lead_pad * HOP_LENGTH
        pw_trim = pw[:, s0 : s0 + len(gt_np)]
        gt_t = torch.from_numpy(gt_np).unsqueeze(0).to(device)
        _, ml = criterion(pw_trim, gt_t)
        mel_losses.append(float(ml.item()))

        if i == 0:
            pw_np = pw_trim[0].cpu().numpy()
            # Measure exact 60-80ms pre-echo peak on val_0!
            pre_peak = float(np.max(np.abs(pw_np[1440:1920])))
            gt_pre = float(np.max(np.abs(gt_np[1440:1920])))
            pre_echo_ratios.append(pre_peak / max(gt_pre, 1e-5))
            sf.write(sample_dir / "val_0_gt.wav", gt_np, SAMPLE_RATE)
            sf.write(sample_dir / f"val_0_onset_step{step:05d}.wav", pw_np, SAMPLE_RATE)
        elif i < 3:
            sf.write(sample_dir / f"val_{i}_gt.wav", gt_np, SAMPLE_RATE)
            sf.write(sample_dir / f"val_{i}_onset_step{step:05d}.wav", pw_trim[0].cpu().numpy(), SAMPLE_RATE)

    model.train()
    return float(np.mean(mel_losses)), float(pre_echo_ratios[0]) if pre_echo_ratios else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", type=Path, default=Path("checkpoints/graph3_v2/best.pt"))
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/libritts_r_24k/train_manifest.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/expressive_voxcpm2/manifest.jsonl"),
        ],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 1, 4])
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph3_v3"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Polishing Graph 3 v3 (Onset Phase-Lock + 256-FFT Transient + MPD + QAT) on {torch.cuda.get_device_name(0)}", flush=True)

    train_ds = OnsetAwareAcousticDataset(
        args.manifests,
        weights=args.manifest_weights[: len(args.manifests)],
        seg_frames=128,
        mel_aug_prob=0.25,
        onset_prob=0.35,
        lead_pad_frames=8,
        preload_max_mb=24000,
    )
    val_items = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    model = AcousticVocosNet().to(device)
    disc = CombinedMPDMRD().to(device)
    ck = torch.load(args.init_from, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    if "disc" in ck:
        disc.load_state_dict(ck["disc"])
    print(f"Loaded Graph 3 v2 best.pt (val_mel={ck.get('best_val', 0):.4f}) + warm MPD+MRD!", flush=True)

    # Keep NPU-exact STE INT8 QAT active throughout onset polish!
    enable_weight_qat_hooks_v2(model, exclude_substrings=("out_proj",))

    criterion = SharpTransientSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)
    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=5e-6)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_mel, base_echo = eval_onset_primed(model, val_items, criterion, device, args.out_dir, 0)
    print(f"  [BASE step 0] val_mel_l1={base_mel:.4f} | val_0 60-80ms pre-echo ratio={base_echo:.2f}x", flush=True)
    best_val = base_mel

    step = 0
    t0 = time.perf_counter()
    acc = {"stft": 0.0, "mel": 0.0, "d": 0.0, "n": 0}

    while step < args.steps:
        for mel, pro, gt_wav in loader:
            if step >= args.steps:
                break
            mel = mel.to(device, non_blocking=True)
            pro = pro.to(device, non_blocking=True)
            gt_wav = gt_wav.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stft_out = model(mel, pro)
            pred_wav, pred_log_mag, _ = vocos_head_to_wav_torch(stft_out, window=istft_win)
            min_l = min(pred_wav.shape[-1], gt_wav.shape[-1])
            pred_wav = pred_wav[..., :min_l]
            gt_wav_c = gt_wav[..., :min_l]

            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_outs, r_fms_raw = disc(gt_wav_c)
                f_outs, _ = disc(pred_wav.detach())
            r_fms = [[rf.detach() for rf in fms] for fms in r_fms_raw]
            d_loss = sum(
                torch.mean((r.float() - 1.0).pow(2)) + torch.mean(f.float().pow(2)) for r, f in zip(r_outs, f_outs)
            ) / len(r_outs)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            gt_spec = torch.stft(gt_wav_c.float(), N_FFT, HOP_LENGTH, N_FFT, istft_win, center=True, return_complex=True)
            gt_log_mag = torch.log(torch.sqrt(gt_spec.real.pow(2) + gt_spec.imag.pow(2) + 1e-7) + 1e-5)
            t_min = min(pred_log_mag.shape[-1], gt_log_mag.shape[-1], pro.shape[-1])
            w_soft = compute_soft_speech_frame_weights(pro, t_min)
            # Also boost silence-to-speech onset frames (first 24 frames of crop) by 2.0x to kill pre-echo!
            w_onset = torch.ones_like(w_soft)
            w_onset[..., : min(24, t_min)] = 2.0
            w_tot = w_soft * w_onset
            direct_mag = (torch.abs(pred_log_mag[..., :t_min] - gt_log_mag[..., :t_min]) * w_tot).sum() / (
                w_tot.sum() * pred_log_mag.shape[1]
            )
            stft_l, mel_l = criterion(pred_wav, gt_wav_c)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f_outs, f_fms = disc(pred_wav)
            adv_l = sum(torch.mean((f.float() - 1.0).pow(2)) for f in f_outs) / len(f_outs)
            fm_terms = [
                F.l1_loss(ff.float(), rf.float()) for fms_f, fms_r in zip(f_fms, r_fms) for ff, rf in zip(fms_f, fms_r)
            ]
            fm_l = sum(fm_terms) / len(fm_terms)

            # Direct silence-envelope penalty on silent frames (gt_rms < 0.006 -> kill pre-echo spikes!)
            gt_env = F.avg_pool1d(gt_wav_c.abs().unsqueeze(1), kernel_size=240, stride=240)
            pr_env = F.avg_pool1d(pred_wav.abs().unsqueeze(1), kernel_size=240, stride=240)
            sil_mask = (gt_env < 0.008).float()
            sil_echo_loss = ((pr_env - gt_env).abs() * sil_mask).sum() / sil_mask.sum().clamp(min=1.0)

            g_loss = stft_l + 2.5 * mel_l + 1.5 * direct_mag + 0.15 * adv_l + 1.5 * fm_l + 6.0 * sil_echo_loss
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt_g.step()
            sched_g.step()

            step += 1
            acc["stft"] += float(stft_l.item())
            acc["mel"] += float(mel_l.item())
            acc["d"] += float(d_loss.item())
            acc["n"] += 1

            if step % 150 == 0 or step == 1:
                dt = time.perf_counter() - t0
                n = acc["n"]
                sps = n / max(dt, 1e-6)
                eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
                print(
                    f"G3 v3 polish {step:4d}/{args.steps} | stft={acc['stft']/n:.4f} | mel={acc['mel']/n:.4f} "
                    f"| d={acc['d']/n:.3f} | sil_echo={sil_echo_loss.item():.5f} | {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                    flush=True,
                )
                acc = {"stft": 0.0, "mel": 0.0, "d": 0.0, "n": 0}
                t0 = time.perf_counter()

            if step % 500 == 0 or step == args.steps:
                vm, echo = eval_onset_primed(model, val_items, criterion, device, args.out_dir, step)
                print(
                    f"  [EVAL step {step}] val_mel_l1={vm:.4f} (best={best_val:.4f}) | val_0 pre-echo={echo:.2f}x",
                    flush=True,
                )
                state = {"model": model.state_dict(), "disc": disc.state_dict(), "step": step, "best_val": min(best_val, vm)}
                torch.save(state, args.out_dir / "latest.pt")
                if vm <= best_val + 0.005:
                    best_val = min(best_val, vm)
                    torch.save(state, args.out_dir / "best.pt")

    print(f"Graph 3 v3 onset polish complete! Best val_mel_l1={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
