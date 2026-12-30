"""Train Snickerdoodle Graph 3 v2 (100% XDNA 2 NPU-fused AcousticVocosNet, k<=9, dilation=1).

Key v2 upgrades to eliminate warbling/noise and keep soft under-the-breath speech crystal clear:
- True Multi-Period Waveform Discriminator (MPD, periods=[2, 3, 5, 7, 11]) + Multi-Resolution
  Spectral Discriminator (MRD) — penalizes glottal phase jitter & breathy sigh warble directly!
- Low-energy active-speech loss boost (2.5x weight on soft voiced/active frames) so whispered or
  post-sigh under-the-breath words stay clean and clearly audible.
- Multi-accent + multi-voice training mix: LibriTTS-R + VCTK (CC-BY-4.0) + expressive_v2 (Apache-2.0).
- NPU-exact STE INT8 QAT (excluding out_proj, matching export_v2_npu.py).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.train_graph3 import (
    AcousticChunkDataset,
    MultiResSTFTMelLoss,
    MultiResolutionDiscriminator,
    evaluate_and_save,
    fake_quant_ste_sym,
)


def enable_weight_qat_hooks_v2(model: nn.Module, exclude_substrings: tuple[str, ...] = ("out_proj",)) -> list:
    """Attach STE INT8 fake-quant hooks to Conv2d layers, excluding FP32-kept heads like out_proj."""
    handles = []

    def pre_hook(mod, inp):
        x = inp[0]
        if mod.training and x.is_floating_point():
            x_min = x.detach().amin()
            x_max = x.detach().amax()
            scale = (x_max - x_min).clamp(min=1e-6) / 255.0
            xq = torch.clamp(torch.round((x - x_min) / scale), 0.0, 255.0) * scale + x_min
            x = x + (xq - x).detach()
            return (x, *inp[1:])
        return inp

    def fwd_weight_hook(mod, inp):
        if mod.training:
            mod._orig_w = mod.weight.data.clone()
            mod.weight.data.copy_(fake_quant_ste_sym(mod.weight.data, 8))

    def post_weight_hook(mod, inp, out):
        if mod.training and hasattr(mod, "_orig_w"):
            mod.weight.data.copy_(mod._orig_w)
            delattr(mod, "_orig_w")

    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and not any(ex in name for ex in exclude_substrings):
            handles.append(m.register_forward_pre_hook(pre_hook))
            handles.append(m.register_forward_pre_hook(fwd_weight_hook))
            handles.append(m.register_forward_hook(post_weight_hook))
    return handles


class PeriodDiscBlock(nn.Module):
    """HiFi-GAN / BigVGAN-style 2D Multi-Period Waveform Discriminator (ROCm/MIOpen-fast)."""

    def __init__(self, period: int):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(1, 16, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)),
                nn.Conv2d(16, 64, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)),
                nn.Conv2d(64, 128, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)),
                nn.Conv2d(128, 256, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)),
                nn.Conv2d(256, 256, kernel_size=(5, 1), stride=(1, 1), padding=(2, 0)),
            ]
        )
        self.post = nn.Conv2d(256, 1, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))

    def forward(self, wav: torch.Tensor):
        # wav: [B, T]
        B, T = wav.shape
        x = wav.float().unsqueeze(1)
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            T = T + n_pad
        x = x.view(B, 1, T // self.period, self.period)
        fmaps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        out = self.post(x)
        fmaps.append(out)
        return out, fmaps


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([PeriodDiscBlock(p) for p in periods])

    def forward(self, wav: torch.Tensor):
        outs, fmaps = [], []
        for d in self.discs:
            o, fm = d(wav)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps


class CombinedMPDMRD(nn.Module):
    """Joint Multi-Period (phase/pitch) + Multi-Resolution Spectral (timbre) Discriminator."""

    def __init__(self):
        super().__init__()
        self.mpd = MultiPeriodDiscriminator((2, 3, 5, 7, 11))
        self.mrd = MultiResolutionDiscriminator()

    def forward(self, wav: torch.Tensor):
        o_p, fm_p = self.mpd(wav)
        o_r, fm_r = self.mrd(wav)
        return o_p + o_r, fm_p + fm_r


def compute_soft_speech_frame_weights(prosody: torch.Tensor, t_len: int) -> torch.Tensor:
    """Boost loss weight (2.5x) on soft/breathy active speech frames so quiet words stay crisp."""
    # prosody: [B, 4, 1, T] -> [log_f0, voiced, norm_energy, norm_ap]
    p = prosody[:, :, 0, :t_len].float()
    voiced = p[:, 1, :] > 0.5
    norm_en = p[:, 2, :]
    active = voiced | (norm_en > -1.3)
    soft_active = active & (norm_en < -0.2)
    w = torch.ones_like(norm_en)
    w = torch.where(soft_active, torch.full_like(w, 2.5), w)
    return w.unsqueeze(1)  # [B, 1, t_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/libritts_r_24k/train_manifest.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/expressive_v2/manifest.jsonl"),
        ],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 1, 6])
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--init-from", type=Path, default=Path("checkpoints/graph3_v1/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph3_v2"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--disc-start", type=int, default=100, help="Start updating MPD+MRD before feeding G adv loss")
    ap.add_argument("--gan-start", type=int, default=400, help="Start MPD+MRD adversarial + FM loss on G")
    ap.add_argument("--qat-start", type=int, default=9500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--mel-aug-prob", type=float, default=0.35)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle Graph 3 v2 (MPD+MRD + Soft-Speech Boost + QAT) on {torch.cuda.get_device_name(0)}", flush=True)

    train_ds = AcousticChunkDataset(
        args.manifests,
        weights=args.manifest_weights[: len(args.manifests)],
        seg_frames=args.seg_frames,
        mel_aug_prob=args.mel_aug_prob,
        preload_max_mb=24000,
    )
    val_items = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    model = AcousticVocosNet().to(device)
    disc = CombinedMPDMRD().to(device)
    criterion = MultiResSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)

    start_step = 0
    best_val = 1e9
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "disc" in ckpt:
            disc.load_state_dict(ckpt["disc"])
        start_step = ckpt.get("step", 0)
        best_val = ckpt.get("best_val", 1e9)
        print(f"Resumed Graph 3 v2 from {args.resume} at step {start_step} (best_val={best_val:.4f})", flush=True)
    elif args.init_from and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "disc" in ckpt:
            try:
                disc.mrd.load_state_dict(ckpt["disc"])
                print("  Also warm-started MRD weights from v1 checkpoint!", flush=True)
            except Exception:
                pass
        print(f"Warm-started Graph 3 v2 weights from {args.init_from} (v1 best_val={ckpt.get('best_val', 0):.4f})", flush=True)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)

    qat_enabled = False
    step = start_step
    t_log = time.perf_counter()
    running = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "fm": 0.0, "d": 0.0, "n": 0}

    while step < args.steps:
        for mel, pro, gt_wav in loader:
            if step >= args.steps:
                break
            if not qat_enabled and step >= args.qat_start:
                enable_weight_qat_hooks_v2(model, exclude_substrings=("out_proj",))
                qat_enabled = True
                print(f"  [QAT] Enabled NPU-exact STE INT8 QAT (excl. out_proj) at step {step}!", flush=True)

            mel = mel.to(device, non_blocking=True)
            pro = pro.to(device, non_blocking=True)
            gt_wav = gt_wav.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                stft_out = model(mel, pro)
            pred_wav, pred_log_mag, _ = vocos_head_to_wav_torch(stft_out, window=istft_win)
            min_len = min(pred_wav.shape[-1], gt_wav.shape[-1])
            pred_wav = pred_wav[..., :min_len]
            gt_wav_c = gt_wav[..., :min_len]

            gt_spec = torch.stft(gt_wav_c.float(), N_FFT, HOP_LENGTH, N_FFT, istft_win, center=True, return_complex=True)
            gt_log_mag = torch.log(torch.sqrt(gt_spec.real.pow(2) + gt_spec.imag.pow(2) + 1e-7) + 1e-5)
            t_min = min(pred_log_mag.shape[-1], gt_log_mag.shape[-1], pro.shape[-1])
            w_soft = compute_soft_speech_frame_weights(pro, t_min)
            direct_mag_loss = (
                torch.abs(pred_log_mag[..., :t_min] - gt_log_mag[..., :t_min]) * w_soft
            ).sum() / (w_soft.sum() * pred_log_mag.shape[1])

            use_disc = step >= args.disc_start
            use_gan = step >= args.gan_start
            d_loss_val = 0.0
            real_fmaps = None
            if use_disc:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    real_outs, real_fmaps_raw = disc(gt_wav_c)
                    fake_outs, _ = disc(pred_wav.detach())
                if use_gan:
                    real_fmaps = [[rf.detach() for rf in fms] for fms in real_fmaps_raw]
                d_loss = sum(
                    torch.mean((r.float() - 1.0).pow(2)) + torch.mean(f.float().pow(2))
                    for r, f in zip(real_outs, fake_outs)
                ) / len(real_outs)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                opt_d.step()
                d_loss_val = float(d_loss.item())

            opt_g.zero_grad(set_to_none=True)
            stft_loss, mel_loss = criterion(pred_wav, gt_wav_c)
            g_loss = stft_loss + 2.5 * mel_loss + 1.5 * direct_mag_loss
            adv_val = 0.0
            fm_val = 0.0
            if use_gan:
                if real_fmaps is None:
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, real_fmaps = disc(gt_wav_c)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fake_outs, fake_fmaps = disc(pred_wav)
                adv_loss = sum(torch.mean((f.float() - 1.0).pow(2)) for f in fake_outs) / len(fake_outs)
                fm_terms = [
                    F.l1_loss(ff.float(), rf.float())
                    for fms_f, fms_r in zip(fake_fmaps, real_fmaps)
                    for ff, rf in zip(fms_f, fms_r)
                ]
                fm_loss = sum(fm_terms) / len(fm_terms)
                g_loss = g_loss + 0.15 * adv_loss + 1.5 * fm_loss
                adv_val = float(adv_loss.item())
                fm_val = float(fm_loss.item())

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt_g.step()
            sched_g.step()

            step += 1
            running["stft"] += float(stft_loss.item())
            running["mel"] += float(mel_loss.item())
            running["adv"] += adv_val
            running["fm"] += fm_val
            running["d"] += d_loss_val
            running["n"] += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.perf_counter() - t_log
                n = running["n"]
                tag = "QAT" if qat_enabled else ("MPD" if use_gan else "PRE")
                sps = n / max(dt, 1e-6)
                eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
                print(
                    f"step {step:6d}/{args.steps} [{tag}] | stft={running['stft']/n:.4f} | mel={running['mel']/n:.4f} "
                    f"| adv={running['adv']/n:.3f} | fm={running['fm']/n:.3f} | d={running['d']/n:.3f} "
                    f"| {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                    flush=True,
                )
                running = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "fm": 0.0, "d": 0.0, "n": 0}
                t_log = time.perf_counter()

            if step % args.eval_every == 0 or step == args.steps:
                val_mel = evaluate_and_save(model, val_items, criterion, device, args.out_dir, step)
                print(f"  [EVAL step {step}] val_mel_l1 = {val_mel:.4f} (best={best_val:.4f})", flush=True)
                state = {
                    "model": model.state_dict(),
                    "disc": disc.state_dict(),
                    "step": step,
                    "best_val": min(best_val, val_mel),
                }
                torch.save(state, args.out_dir / "latest.pt")
                if val_mel < best_val:
                    best_val = val_mel
                    torch.save(state, args.out_dir / "best.pt")

    print(f"Graph 3 v2 training complete! Best val_mel_l1 = {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
