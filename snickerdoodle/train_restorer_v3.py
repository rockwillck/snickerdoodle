"""Train Snickerdoodle v3 Generative Phase+Harmonic De-Warbler (`GenerativeDeWarblerV3`).

Sample-exact clean -> TTS-warbled/smeared/phase-jittered -> clean studio 24 kHz restoration:
- Uses all existing studio datasets on disk (Hero 1116 6x + expressive_v3 4x + LibriTTS-R + LJSpeech).
- Warm-starts MelOnlyVocosNet from clean checkpoints/graph3_v3/best.pt (studio quality from step 0!).
- Jointly supervises:
    (1) MelDeWarbler2D against exact clean studio mel + 2D harmonic df/dt sharpness
    (2) Regenerated 24 kHz waveform against exact clean studio wav via SharpTransientSTFT + 5-period MPD + MRD + STE INT8 QAT
- Immediately tests on actual expressive Snickerdoodle v3 clips (sigh, question, excited, amused, unseen test1)
  and renders a before/after 0-5 kHz harmonic spectrogram PNG!
"""

from __future__ import annotations

import argparse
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
import pyworld as pw
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss
from snickerdoodle.restorer_v3 import GenerativeDeWarblerV3, TTSWarbleCorruptorGPU, restore_wav_torch
from snickerdoodle.train_graph3_v2 import CombinedMPDMRD, enable_weight_qat_hooks_v2


def _save_before_after_png(path: Path, pairs: list[tuple[np.ndarray, np.ndarray]]):
    rows = []
    for w_before, w_after in pairs:
        for w in (w_before, w_after):
            seg = w[int(0.3 * SAMPLE_RATE) : min(int(2.3 * SAMPLE_RATE), len(w))].astype(np.float32)
            if len(seg) < 2048:
                seg = w.astype(np.float32)
            S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=120))
            S_db = librosa.amplitude_to_db(S, ref=np.max, top_db=65)[:215, :]
            norm = np.repeat(np.clip((S_db + 65.0) / 65.0, 0.0, 1.0)[::-1], 3, axis=1)
            r = np.clip(norm * 2.2, 0, 1)
            g = np.clip((norm - 0.35) * 2.0, 0, 1)
            b = np.clip(np.sin(norm * np.pi) * 0.8 + (norm - 0.75) * 4.0, 0, 1)
            rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
            rows.append(np.full((6, rgb.shape[1], 3), 240, dtype=np.uint8))
            rows.append(rgb)
        rows.append(np.full((12, rgb.shape[1], 3), 80, dtype=np.uint8))
    min_w = min(x.shape[1] for x in rows)
    full = np.concatenate([x[:, :min_w, :] for x in rows], axis=0)
    h, w, _ = full.shape
    raw = b"".join(b"\x00" + full[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack("!I", len(d)) + t + d + struct.pack("!I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _metrics(wav: np.ndarray) -> tuple[float, float, float]:
    w64 = wav.astype(np.float64)
    f0, _ = pw.harvest(w64, SAMPLE_RATE, frame_period=10.0)
    v = f0 > 40.0
    jit = float(np.median(np.abs(np.diff(np.log(f0[v])))) * 100.0) if v.sum() > 5 else 99.0
    flat = float(np.mean(librosa.feature.spectral_flatness(y=wav, n_fft=1024, hop_length=240)))
    sc = float(np.mean(librosa.feature.spectral_contrast(y=wav, sr=SAMPLE_RATE, n_fft=1024, hop_length=240)[:4]))
    return jit, flat, sc


def load_studio_pool() -> list[str]:
    """Build weighted list of clean studio .npz paths emphasizing Hero 1116 + expressive_v3 + multi-speaker diversity."""
    pool: list[str] = []
    libri = [json.loads(l) for l in open("data/libritts_r_24k/train_manifest.jsonl", encoding="utf-8") if l.strip()]
    hero = [r["npz"] for r in libri if str(r.get("speaker_id", r.get("speaker", ""))) == "1116" and r.get("frames", 0) >= 80]
    other_libri = [r["npz"] for r in libri if r.get("frames", 0) >= 80]
    expr_p = Path("data/expressive_v3/manifest.jsonl")
    expr = [json.loads(l)["npz"] for l in open(expr_p, encoding="utf-8") if l.strip()] if expr_p.exists() else []
    lj = [json.loads(l)["npz"] for l in open("data/ljspeech_24k/train_manifest.jsonl", encoding="utf-8") if l.strip()]

    # Weighted studio pool: strong Hero 1116 + expressive focus, backed by 44h clean studio generalization!
    pool.extend(hero * 8)
    pool.extend(expr * 5)
    pool.extend(other_libri)
    pool.extend(lj[:6000])
    print(f"Studio pool: hero1116={len(hero)}x8 | expr_v3={len(expr)}x5 | libri={len(other_libri)} | lj=6000 -> total={len(pool)}", flush=True)
    return pool


@torch.no_grad()
def evaluate_on_real_v3(model: GenerativeDeWarblerV3, device: torch.device, out_dir: Path):
    model.eval()
    v3_dir = Path("exports/snickerdoodle_v3/qa_samples")
    sdir = out_dir / "earcheck_fp32"
    sdir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("v3_restored_sigh.wav",      v3_dir / "v3_raw_nopost_hero_sigh.wav"),
        ("v3_restored_unseen1.wav",   v3_dir / "test1_fp32_abl.wav"),
        ("v3_restored_question.wav",  v3_dir / "v3_npu_hero_question.wav"),
        ("v3_restored_excited.wav",   v3_dir / "v3_npu_hero_excited.wav"),
        ("v3_restored_amused.wav",    v3_dir / "v3_npu_hero_amused.wav"),
        ("v3_restored_statement.wav", v3_dir / "v3_npu_hero_statement.wav"),
    ]
    spec_pairs = []
    print("\n=== REAL SNICKERDOODLE V3 BEFORE -> AFTER GENERATIVE DE-WARBLER ===", flush=True)
    for out_name, src in targets:
        if not src.exists():
            continue
        w_in, _ = sf.read(src)
        w_in = w_in.astype(np.float32)
        w_out = restore_wav_torch(model, w_in, device=device, lead_pad=8)
        sf.write(sdir / out_name, w_out, SAMPLE_RATE)
        j0, f0, c0 = _metrics(w_in)
        j1, f1, c1 = _metrics(w_out)
        print(
            f"  {out_name:26s} | flat: {f0:.4f} -> {f1:.4f} | contrast: {c0:.1f} -> {c1:.1f} dB | jit: {j0:.2f}% -> {j1:.2f}%",
            flush=True,
        )
        if out_name in ("v3_restored_sigh.wav", "v3_restored_unseen1.wav", "v3_restored_question.wav"):
            spec_pairs.append((w_in, w_out))
    if spec_pairs:
        _save_before_after_png(sdir / "before_after_harmonics.png", spec_pairs)
        print(f"Saved before/after harmonics PNG -> {sdir / 'before_after_harmonics.png'}", flush=True)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-g3", type=Path, default=Path("checkpoints/graph3_v3/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/restorer_v3"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--qat-start", type=int, default=1500)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle v3 Generative De-Warbler on {torch.cuda.get_device_name(0)}", flush=True)

    pool = load_studio_pool()
    model = GenerativeDeWarblerV3().to(device)
    disc = CombinedMPDMRD().to(device)

    ck = torch.load(args.init_g3, map_location=device, weights_only=False)
    model.vocos.load_from_acoustic_vocos(ck["model"])
    if "disc" in ck:
        disc.load_state_dict(ck["disc"])
    print(f"Warm-started MelOnlyVocosNet + MPD/MRD discriminator from {args.init_g3}!", flush=True)

    corruptor = TTSWarbleCorruptorGPU(device).to(device)
    criterion = SharpTransientSTFTMelLoss(device).to(device)
    istft_win = torch.hann_window(N_FFT, device=device)

    opt_g = torch.optim.AdamW(
        [
            {"params": model.mel_restorer.parameters(), "lr": args.lr * 3.0},
            {"params": model.vocos.parameters(), "lr": args.lr},
        ],
        betas=(0.8, 0.99),
        weight_decay=1e-4,
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)

    seg_f, lead_pad = args.seg_frames, 8
    seg_s = (seg_f - 1) * HOP_LENGTH
    qat_on = False
    t0 = time.perf_counter()
    acc = {"mel2d": 0.0, "stft": 0.0, "mel_w": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

    for step in range(1, args.steps + 1):
        if not qat_on and step >= args.qat_start:
            enable_weight_qat_hooks_v2(model, exclude_substrings=("out_proj",))
            qat_on = True
            print(f"\n>>> [QAT] Enabled NPU-exact STE INT8 QAT on GenerativeDeWarblerV3 at step {step}! <<<", flush=True)

        batch_paths = random.choices(pool, k=args.batch_size)
        B = len(batch_paths)
        mel_gt_b = torch.full((B, 80, seg_f), -11.5, dtype=torch.float32)
        wav_gt_b = torch.zeros((B, seg_s), dtype=torch.float32)

        for i, p in enumerate(batch_paths):
            d = np.load(p)
            m = d["mel"].astype(np.float32)
            w = d["wav"].astype(np.float32)
            T = m.shape[1]
            if T > seg_f:
                s0 = 0 if random.random() < 0.20 else random.randint(0, T - seg_f)
                m_seg = m[:, s0 : s0 + seg_f]
                w_seg = w[s0 * HOP_LENGTH : s0 * HOP_LENGTH + seg_s]
            else:
                m_seg = np.pad(m, ((0, 0), (0, seg_f - T)), constant_values=-11.5)
                w_seg = w[:seg_s]
            if len(w_seg) < seg_s:
                w_seg = np.pad(w_seg, (0, seg_s - len(w_seg)))
            mel_gt_b[i] = torch.from_numpy(m_seg)
            wav_gt_b[i] = torch.from_numpy(w_seg)

        mel_gt = mel_gt_b.to(device, non_blocking=True)
        wav_gt = wav_gt_b.to(device, non_blocking=True)

        # Sample-exact GPU TTS-warble corruption!
        mel_corrupt = corruptor.corrupt_batch(wav_gt, mel_gt)
        mel_in = torch.full((B, 80, 1, seg_f + lead_pad), -11.5, device=device)
        mel_in[:, :, 0, lead_pad:] = mel_corrupt

        # Forward Restorer (2D Mel De-Warbler + Fresh-Phase Vocos!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out, mel_clean_full = model(mel_in)
        mel_clean = mel_clean_full[:, :, 0, lead_pad:].float()
        wav_pred, _, _ = vocos_head_to_wav_torch(stft_out.float()[:, :, :, lead_pad:], window=istft_win)
        wav_pred = wav_pred[:, :seg_s]

        # 1. Update MPD + MRD Discriminator
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_outs, _ = disc(wav_gt)
            f_outs, _ = disc(wav_pred.detach())
            loss_d = sum(F.mse_loss(ro, torch.ones_like(ro)) + F.mse_loss(fo, torch.zeros_like(fo)) for ro, fo in zip(r_outs, f_outs)) / len(r_outs)
        loss_d.backward()
        nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt_d.step()

        # 2. Update Generator (2D mel restoration + harmonic df/dt + waveform STFT/mel + MPD/MRD adv+fm!)
        opt_g.zero_grad(set_to_none=True)
        l_mel2d = F.l1_loss(mel_clean, mel_gt)
        l_df = F.l1_loss(mel_clean[:, 1:, :] - mel_clean[:, :-1, :], mel_gt[:, 1:, :] - mel_gt[:, :-1, :])
        l_dt = F.l1_loss(mel_clean[:, :, 1:] - mel_clean[:, :, :-1], mel_gt[:, :, 1:] - mel_gt[:, :, :-1])
        stft_l, mel_wl = criterion(wav_pred, wav_gt)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_outs, r_fmaps = disc(wav_gt)
            f_outs, f_fmaps = disc(wav_pred)
            loss_adv = sum(F.mse_loss(fo, torch.ones_like(fo)) for fo in f_outs) / len(f_outs)
            loss_fm = sum(F.l1_loss(ff, rf.detach()) for r_fs, f_fs in zip(r_fmaps, f_fmaps) for rf, ff in zip(r_fs, f_fs)) / sum(len(x) for x in r_fmaps)

        loss_g = 12.0 * (l_mel2d + 0.6 * l_df + 0.4 * l_dt) + 2.5 * stft_l + 45.0 * mel_wl + 1.2 * loss_adv + 2.0 * loss_fm
        loss_g.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_g.step()
        sched_g.step()

        acc["mel2d"] += float(l_mel2d.item())
        acc["stft"] += float(stft_l.item())
        acc["mel_w"] += float(mel_wl.item())
        acc["adv"] += float(loss_adv.item())
        acc["d"] += float(loss_d.item())
        acc["n"] += 1

        if step % 200 == 0 or step == args.steps:
            n = acc["n"]
            el = time.perf_counter() - t0
            eta = (args.steps - step) / max(step / el, 1e-3) / 60.0
            print(
                f"restorer step {step:4d}/{args.steps} | mel2d={acc['mel2d']/n:.4f} stft={acc['stft']/n:.4f} "
                f"mel_w={acc['mel_w']/n:.4f} adv={acc['adv']/n:.4f} d={acc['d']/n:.4f} | {el/60:.1f}m (ETA {eta:.1f}m)",
                flush=True,
            )
            acc = {"mel2d": 0.0, "stft": 0.0, "mel_w": 0.0, "adv": 0.0, "d": 0.0, "n": 0}

    ck_out = {"model": model.state_dict(), "disc": disc.state_dict(), "step": args.steps}
    torch.save(ck_out, args.out_dir / "best.pt")
    torch.save(ck_out, args.out_dir / "latest.pt")
    print(f"\nSaved checkpoints/restorer_v3/best.pt in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
    evaluate_on_real_v3(model, device, args.out_dir)


if __name__ == "__main__":
    main()
