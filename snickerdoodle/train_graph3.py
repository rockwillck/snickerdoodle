"""Train Snickerdoodle Graph 3 v1 (100% XDNA 2 NPU-fused AcousticVocosNet, strict k<=9, dilation=1).

Upgrades over v0:
- Multi-manifest support (CC-BY-4.0 LibriTTS-R + Apache-2.0 VoxCPM2 expressive corpus)
- Mel-blur / jitter augmentation (p=0.3) so Graph 3 cleans up Graph 2B mel imperfections instead of warbling
- Quantization-Aware Training (QAT) via Straight-Through Estimator fake-quantization in final phase
  to eliminate INT8 PTQ noise floor on the AMD XDNA 2 NPU.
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

from snickerdoodle.features import (
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    get_mel_fbank,
    vocos_head_to_wav_torch,
)
from snickerdoodle.models import AcousticVocosNet


def fake_quant_ste_sym(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric per-tensor INT8 Straight-Through Estimator fake-quantization (QAT)."""
    qmax = (1 << (bits - 1)) - 1
    scale = x.detach().abs().amax().clamp(min=1e-6) / qmax
    xq = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    return x + (xq - x).detach()


def enable_weight_qat_hooks(model: nn.Module) -> list:
    """Attach lightweight STE weight + output activation fake-quant hooks to all Conv2d layers."""
    handles = []

    def pre_hook(mod, inp):
        # Quantize activation input (asymmetric U8 approx via symmetric range clip)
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

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_pre_hook(pre_hook))
            handles.append(m.register_forward_pre_hook(fwd_weight_hook))
            handles.append(m.register_forward_hook(post_weight_hook))
    return handles


class AcousticChunkDataset(Dataset):
    """Random fixed-length frame chunks from one or more preprocessed manifests."""

    def __init__(
        self,
        manifest_paths: list[Path],
        weights: list[int] | None = None,
        seg_frames: int = 128,
        mel_aug_prob: float = 0.30,
        preload_max_mb: int = 12000,
    ):
        self.items: list[dict] = []
        weights = weights or [1] * len(manifest_paths)
        for mp, w in zip(manifest_paths, weights):
            if not mp.exists():
                continue
            recs = [json.loads(line) for line in open(mp, encoding="utf-8") if line.strip()]
            for _ in range(w):
                self.items.extend(recs)
        self.seg_frames = seg_frames
        self.seg_samples = (seg_frames - 1) * HOP_LENGTH
        self.mel_aug_prob = mel_aug_prob

        # Deduplicate preload cache by npz path (fits comfortably in 128 GB unified RAM!)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        unique_paths = list({r["npz"] for r in self.items})
        total_bytes = 0
        limit_bytes = preload_max_mb * 1024 * 1024
        for p in unique_paths:
            if total_bytes >= limit_bytes:
                break
            d = np.load(p)
            mel = d["mel"].astype(np.float16)
            pro = d["prosody"].astype(np.float16)
            wav = d["wav"].astype(np.float32)
            total_bytes += mel.nbytes + pro.nbytes + wav.nbytes
            self.cache[p] = (mel, pro, wav)
        print(
            f"Dataset: {len(self.items)} weighted entries ({len(unique_paths)} unique) | "
            f"preloaded {len(self.cache)} in RAM ({total_bytes / 1e9:.2f} GB)",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, p: str):
        if p in self.cache:
            mel, pro, wav = self.cache[p]
            return mel.astype(np.float32), pro.astype(np.float32), wav
        d = np.load(p)
        return d["mel"].astype(np.float32), d["prosody"].astype(np.float32), d["wav"].astype(np.float32)

    def __getitem__(self, idx: int):
        mel, prosody, wav = self._load(self.items[idx]["npz"])
        T = mel.shape[1]
        if T >= self.seg_frames:
            start = random.randint(0, T - self.seg_frames)
            mel_seg = mel[:, start : start + self.seg_frames].copy()
            pro_seg = prosody[:, start : start + self.seg_frames].copy()
            wav_start = start * HOP_LENGTH
            wav_seg = wav[wav_start : wav_start + self.seg_samples]
            if len(wav_seg) < self.seg_samples:
                wav_seg = np.pad(wav_seg, (0, self.seg_samples - len(wav_seg)))
        else:
            pad_f = self.seg_frames - T
            mel_seg = np.pad(mel, ((0, 0), (0, pad_f)), mode="edge")
            pro_seg = np.pad(prosody, ((0, 0), (0, pad_f)), mode="edge")
            wav_seg = wav[: self.seg_samples]
            if len(wav_seg) < self.seg_samples:
                wav_seg = np.pad(wav_seg, (0, self.seg_samples - len(wav_seg)))

        # Mild mel-blur + noise augmentation makes Graph 3 robust to Graph 2B's predicted mels
        if self.mel_aug_prob > 0 and random.random() < self.mel_aug_prob:
            # 3-tap temporal smoothing blend + mild Gaussian jitter
            alpha = random.uniform(0.05, 0.25)
            sm = (np.roll(mel_seg, 1, axis=1) + mel_seg + np.roll(mel_seg, -1, axis=1)) / 3.0
            mel_seg = (1.0 - alpha) * mel_seg + alpha * sm
            mel_seg = mel_seg + np.random.normal(0.0, random.uniform(0.03, 0.12), mel_seg.shape).astype(np.float32)

        return (
            torch.from_numpy(mel_seg).unsqueeze(1),
            torch.from_numpy(pro_seg).unsqueeze(1),
            torch.from_numpy(wav_seg.astype(np.float32)),
        )


class MultiResSTFTMelLoss(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.configs = [(512, 120, 512), (1024, 240, 1024), (2048, 480, 2048)]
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
            stft_loss = stft_loss + sc.mean() + log_l1

            if n_fft == N_FFT:
                p_mel = torch.matmul(self.mel_fb, p_mag)
                g_mel = torch.matmul(self.mel_fb, g_mag)
                mel_loss = F.l1_loss(torch.log(p_mel + 1e-5), torch.log(g_mel + 1e-5))

        return stft_loss / len(self.configs), mel_loss


class SpectrogramDiscBlock(nn.Module):
    """MIOpen-fast Multi-Resolution Spectral Discriminator using temporal Conv2d(1x5)."""

    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        n_bins = n_fft // 2 + 1
        self.register_buffer("win", torch.hann_window(n_fft))
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(n_bins, 128, kernel_size=(1, 5), stride=(1, 1), padding=(0, 2)),
                nn.Conv2d(128, 128, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
                nn.Conv2d(128, 256, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
                nn.Conv2d(256, 256, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
                nn.Conv2d(256, 128, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            ]
        )
        self.post = nn.Conv2d(128, 1, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))

    def forward(self, wav: torch.Tensor):
        spec = torch.stft(wav.float(), self.n_fft, self.hop, self.n_fft, self.win, center=True, return_complex=True)
        mag = torch.log(torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7) + 1e-5)
        x = mag.unsqueeze(2)
        fmaps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        out = self.post(x)
        fmaps.append(out)
        return out, fmaps


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList(
            [
                SpectrogramDiscBlock(512, 120),
                SpectrogramDiscBlock(1024, 240),
                SpectrogramDiscBlock(2048, 480),
            ]
        )

    def forward(self, wav: torch.Tensor):
        outs, fmaps = [], []
        for d in self.discs:
            o, fm = d(wav)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps


@torch.no_grad()
def evaluate_and_save(
    model: AcousticVocosNet,
    val_items: list[dict],
    criterion: MultiResSTFTMelLoss,
    device: torch.device,
    out_dir: Path,
    step: int,
    n_samples: int = 3,
) -> float:
    model.eval()
    win = torch.hann_window(N_FFT, device=device)
    mel_losses = []
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    for i, rec in enumerate(val_items[:24]):
        d = np.load(rec["npz"])
        mel = torch.from_numpy(d["mel"].astype(np.float32)).unsqueeze(0).unsqueeze(2).to(device)
        pro = torch.from_numpy(d["prosody"].astype(np.float32)).unsqueeze(0).unsqueeze(2).to(device)
        gt_wav = torch.from_numpy(d["wav"].astype(np.float32)).unsqueeze(0).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = model(mel, pro)
        pred_wav, _, _ = vocos_head_to_wav_torch(stft_out, window=win)
        _, ml = criterion(pred_wav, gt_wav)
        mel_losses.append(float(ml.item()))

        if i < n_samples:
            gt_path = sample_dir / f"val_{i}_gt.wav"
            if not gt_path.exists():
                sf.write(gt_path, d["wav"].astype(np.float32), SAMPLE_RATE)
            sf.write(sample_dir / f"val_{i}_step{step:06d}.wav", pred_wav[0].cpu().numpy(), SAMPLE_RATE)

    model.train()
    return float(np.mean(mel_losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[Path("data/libritts_r_24k/train_manifest.jsonl"), Path("data/expressive_voxcpm2/manifest.jsonl")],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph3_v1"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--gan-start", type=int, default=2000)
    ap.add_argument("--qat-start", type=int, default=9500, help="Enable STE INT8 QAT in final steps")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mel-aug-prob", type=float, default=0.30)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle Graph 3 v1 (100% NPU k<=9) on {torch.cuda.get_device_name(0)}", flush=True)

    train_ds = AcousticChunkDataset(
        args.manifests,
        weights=args.manifest_weights[: len(args.manifests)],
        seg_frames=args.seg_frames,
        mel_aug_prob=args.mel_aug_prob,
    )
    val_items = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()]
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    model = AcousticVocosNet().to(device)
    disc = MultiResolutionDiscriminator().to(device)
    criterion = MultiResSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)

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
        print(f"Resumed from {args.resume} at step {start_step} (best_val={best_val:.4f})", flush=True)

    qat_enabled = False
    step = start_step
    t_log = time.perf_counter()
    running = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

    while step < args.steps:
        for mel, pro, gt_wav in loader:
            if step >= args.steps:
                break
            if not qat_enabled and step >= args.qat_start:
                enable_weight_qat_hooks(model)
                qat_enabled = True
                print(f"  [QAT] Enabled STE INT8 Quantization-Aware Training at step {step}!", flush=True)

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
            t_min = min(pred_log_mag.shape[-1], gt_log_mag.shape[-1])
            direct_mag_loss = F.l1_loss(pred_log_mag[..., :t_min], gt_log_mag[..., :t_min])

            use_gan = step >= args.gan_start
            d_loss_val = 0.0
            if use_gan:
                opt_d.zero_grad(set_to_none=True)
                real_outs, _ = disc(gt_wav_c)
                fake_outs, _ = disc(pred_wav.detach())
                d_loss = sum(
                    torch.mean((r - 1.0).pow(2)) + torch.mean(f.pow(2)) for r, f in zip(real_outs, fake_outs)
                ) / len(real_outs)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                opt_d.step()
                d_loss_val = float(d_loss.item())

            opt_g.zero_grad(set_to_none=True)
            stft_loss, mel_loss = criterion(pred_wav, gt_wav_c)
            g_loss = stft_loss + 2.5 * mel_loss + 1.5 * direct_mag_loss
            adv_val = 0.0
            if use_gan:
                with torch.no_grad():
                    _, real_fmaps = disc(gt_wav_c)
                fake_outs, fake_fmaps = disc(pred_wav)
                adv_loss = sum(torch.mean((f - 1.0).pow(2)) for f in fake_outs) / len(fake_outs)
                fm_loss = sum(
                    F.l1_loss(ff, rf) for fms_f, fms_r in zip(fake_fmaps, real_fmaps) for ff, rf in zip(fms_f, fms_r)
                ) / (len(fake_fmaps) * len(fake_fmaps[0]))
                g_loss = g_loss + 0.1 * adv_loss + 1.0 * fm_loss
                adv_val = float(adv_loss.item())

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt_g.step()
            sched_g.step()

            step += 1
            running["stft"] += float(stft_loss.item())
            running["mel"] += float(mel_loss.item())
            running["adv"] += adv_val
            running["d"] += d_loss_val
            running["n"] += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.perf_counter() - t_log
                n = running["n"]
                tag = "QAT" if qat_enabled else ("GAN" if use_gan else "PRE")
                print(
                    f"step {step:6d}/{args.steps} [{tag}] | stft={running['stft']/n:.4f} | mel={running['mel']/n:.4f} "
                    f"| adv={running['adv']/n:.3f} | d={running['d']/n:.3f} | {n/max(dt,1e-6):.2f} steps/s",
                    flush=True,
                )
                running = {"stft": 0.0, "mel": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
                t_log = time.perf_counter()

            if step % args.eval_every == 0 or step == args.steps:
                val_mel = evaluate_and_save(model, val_items, criterion, device, args.out_dir, step)
                print(f"  [EVAL step {step}] val_mel_l1 = {val_mel:.4f} (best={best_val:.4f})", flush=True)
                state = {"model": model.state_dict(), "disc": disc.state_dict(), "step": step, "best_val": min(best_val, val_mel)}
                torch.save(state, args.out_dir / "latest.pt")
                if val_mel < best_val:
                    best_val = val_mel
                    torch.save(state, args.out_dir / "best.pt")

    print(f"Graph 3 v1 training complete! Best val_mel_l1 = {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
