"""Train Snickerdoodle Graph 2 v1 (G2A w/ GlobalAttn2DNPU + G2B w/ Adversarial Mel Sharpening).

Upgrades over v0:
- Multi-manifest training: ~22h CC-BY-4.0 LibriTTS-R + upsampled Apache-2.0 VoxCPM2 expressive corpus
- 2x NPU-fused Global Self-Attention blocks in G2A so every word sees ending ? / ! / ...
- Expressive 4-ch control input ([log_tempo, arousal, valence, dominance]) with 30% conditioning
  dropout so G2A both reacts to MicroDirector AND infers natural punctuation prosody standalone
- MIOpen-fast Conv2d(1x5) Adversarial Mel Discriminator on G2B to eliminate blurry/warbly mels
"""

from __future__ import annotations

import argparse
from collections import Counter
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

from snickerdoodle.align import (
    AlignmentEncoder,
    ForwardSumLoss,
    build_pos_ramp_batch_torch,
    expand_by_durations_torch,
    monotonic_alignment_search,
)
from snickerdoodle.features import N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, FrameAcousticDecoder, TextProsodyEncoder
from snickerdoodle.vocab import PAD_ID, VOCAB


class MelPatchDiscriminator(nn.Module):
    """MIOpen-fast Conv2d(1x5) adversarial mel sharpener (training-only, discarded at NPU export)."""

    def __init__(self, n_mels: int = 80):
        super().__init__()
        self.net = nn.ModuleList(
            [
                nn.Conv2d(n_mels, 128, kernel_size=(1, 5), stride=(1, 1), padding=(0, 2)),
                nn.Conv2d(128, 128, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
                nn.Conv2d(128, 256, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)),
                nn.Conv2d(256, 256, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            ]
        )
        self.post = nn.Conv2d(256, 1, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))

    def forward(self, mel: torch.Tensor):
        # mel: [B, 80, T] -> [B, 80, 1, T]
        x = mel.unsqueeze(2).float()
        fmaps = []
        for conv in self.net:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        out = self.post(x)
        fmaps.append(out)
        return out, fmaps


class MultiManifestTextAudioDataset(Dataset):
    def __init__(
        self,
        manifest_paths: list[Path],
        weights: list[int],
        spk_to_idx: dict[str, int],
        max_frames: int = 800,
    ):
        self.items: list[dict] = []
        self.npz_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for mp, w in zip(manifest_paths, weights):
            if not mp.exists():
                continue
            raw = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
            valid = []
            for rec in tqdm(raw, desc=f"Indexing {mp.parent.name}/{mp.name}"):
                if rec["frames"] > max_frames or rec["frames"] < 30:
                    continue
                ids = text_to_ids(rec["text"])
                if len(ids) < 3 or rec["frames"] <= len(ids) + 2:
                    continue
                spk = spk_to_idx.get(str(rec["speaker_id"]), 0)
                avd = rec.get("avd", [0.0, 0.0, 0.0])
                wps = float(rec.get("words_per_sec", 2.8))
                log_tempo = float(np.clip(np.log(max(wps, 0.8) / 2.8), -0.6, 0.6)) if "avd" in rec else 0.0
                entry = {
                    "id": rec["id"],
                    "text": rec["text"],
                    "tok_ids": np.array(ids, dtype=np.int64),
                    "spk_idx": spk,
                    "ctrl": np.array([log_tempo, avd[0], avd[1], avd[2]], dtype=np.float32),
                    "npz": rec["npz"],
                }
                if rec["npz"] not in self.npz_cache:
                    d = np.load(rec["npz"])
                    self.npz_cache[rec["npz"]] = (
                        d["mel"].astype(np.float16),
                        d["prosody"].astype(np.float16),
                    )
                valid.append(entry)
            for _ in range(w):
                self.items.extend(valid)
            print(f"  Added {len(valid)} unique x{w} from {mp}", flush=True)

        ram_gb = sum(m.nbytes + p.nbytes for m, p in self.npz_cache.values()) / 1e9
        print(f"Total Graph 2 dataset: {len(self.items)} weighted entries ({len(self.npz_cache)} unique, {ram_gb:.2f} GB RAM)", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x = self.items[idx]
        mel16, pro16 = self.npz_cache[x["npz"]]
        return {
            "tok_ids": x["tok_ids"],
            "spk_idx": x["spk_idx"],
            "ctrl": x["ctrl"],
            "mel": mel16.astype(np.float32),
            "prosody": pro16.astype(np.float32),
        }


def collate_batch(batch: list[dict]):
    B = len(batch)
    raw_tok = max(len(x["tok_ids"]) for x in batch)
    raw_mel = max(x["mel"].shape[1] for x in batch)
    max_tok = ((raw_tok + 31) // 32) * 32
    max_mel = ((raw_mel + 63) // 64) * 64

    tok_ids = torch.full((B, max_tok), PAD_ID, dtype=torch.long)
    tok_lens = torch.zeros(B, dtype=torch.long)
    spk_ids = torch.zeros(B, dtype=torch.long)
    ctrl = torch.zeros((B, 4, 1, max_tok), dtype=torch.float32)
    mel = torch.full((B, 80, max_mel), -11.5, dtype=torch.float32)
    prosody = torch.zeros((B, 4, max_mel), dtype=torch.float32)
    mel_lens = torch.zeros(B, dtype=torch.long)

    for i, x in enumerate(batch):
        tl = len(x["tok_ids"])
        ml = x["mel"].shape[1]
        tok_ids[i, :tl] = torch.from_numpy(x["tok_ids"])
        tok_lens[i] = tl
        spk_ids[i] = x["spk_idx"]
        # 30% conditioning dropout so G2A also infers inflection directly from plain text/?/!
        if random.random() > 0.30:
            c = torch.from_numpy(x["ctrl"]).view(4, 1, 1)
            ctrl[i, :, :, :tl] = c
        mel[i, :, :ml] = torch.from_numpy(x["mel"])
        prosody[i, :, :ml] = torch.from_numpy(x["prosody"])
        mel_lens[i] = ml

    return tok_ids, tok_lens, spk_ids, ctrl, mel, prosody, mel_lens


@torch.no_grad()
def synthesize_eval_sentences(
    g2a: TextProsodyEncoder,
    g2b: FrameAcousticDecoder,
    g3: AcousticVocosNet | None,
    device: torch.device,
    out_dir: Path,
    step: int,
    spk_idx: int = 0,
):
    if g3 is None:
        return
    g2a.eval()
    g2b.eval()
    win = torch.hann_window(N_FFT, device=device)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Test diverse plain-text prompts: question, exclamation, laugh/amused, sigh/slow
    prompts = [
        ("question", "Wait, seriously? You actually got that running on the chip?", [0.0, 0.35, 0.15, -0.10]),
        ("excited", "No way! That worked on the very first try!", [0.15, 0.85, 0.80, 0.55]),
        ("laugh", "Haha, wait—you actually thought I was being serious just now?", [0.05, 0.70, 0.90, 0.25]),
        ("thoughtful", "Hmm... take your time, let's think carefully about this.", [-0.25, -0.40, 0.10, 0.10]),
    ]
    for i, (tag, text, cvec) in enumerate(prompts):
        ids = torch.tensor([text_to_ids(text)], dtype=torch.long, device=device)
        spk = torch.tensor([spk_idx], dtype=torch.long, device=device)
        B, T_tok = ids.shape
        z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.25
        ctrl = torch.tensor(cvec, dtype=torch.float32, device=device).view(1, 4, 1, 1).expand(1, 4, 1, T_tok)
        log_dur, tok_h, _ = g2a(ids, spk, z_dur=z_dur, ctrl=ctrl)
        durs = torch.clamp(torch.round(torch.exp(log_dur.squeeze(1).squeeze(1)) - 1.0), min=1.0, max=60.0)
        total_f = max(16, min(int(durs.sum().item()), 1000))
        fh, ramp = expand_by_durations_torch(tok_h.squeeze(2), durs, total_f)
        spk_f = g2a.spk_emb(spk).view(1, g2a.spk_dim, 1, 1).expand(1, g2a.spk_dim, 1, total_f)
        z_ac = torch.randn(1, 8, 1, total_f, device=device) * 0.25
        mel_pred, pro_raw = g2b(fh, ramp, spk_f, z_ac)
        pro = pro_raw.clone()
        pro[:, 1:2] = (torch.sigmoid(pro[:, 1:2]) > 0.5).float()
        pro[:, 0:1] = pro[:, 0:1] * pro[:, 1:2]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(mel_pred, pro)
        wav, _, _ = vocos_head_to_wav_torch(stft_out, window=win)
        sf.write(sample_dir / f"v1_{tag}_step{step:06d}.wav", wav[0].cpu().numpy(), SAMPLE_RATE)

    g2a.train()
    g2b.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[Path("data/libritts_r_24k/train_manifest.jsonl"), Path("data/expressive_voxcpm2/manifest.jsonl")],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 6])
    ap.add_argument("--anchor-speaker", type=str, default="1116")
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v1/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph2_v1"))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--mas-start", type=int, default=500)
    ap.add_argument("--gan-start", type=int, default=3000, help="Enable adversarial mel sharpener after MAS stabilizes")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle Graph 2 v1 on {torch.cuda.get_device_name(0)}", flush=True)

    # Collect all speakers across manifests
    all_spks = set()
    for mp in args.manifests:
        if mp.exists():
            for l in open(mp, encoding="utf-8"):
                if l.strip():
                    all_spks.add(str(json.loads(l)["speaker_id"]))
    speakers = sorted(all_spks)
    spk_to_idx = {s: i for i, s in enumerate(speakers)}
    anchor_idx = spk_to_idx.get(args.anchor_speaker, 0)
    print(f"Total speakers: {len(speakers)} | anchor speaker='{args.anchor_speaker}' (idx={anchor_idx})", flush=True)

    train_ds = MultiManifestTextAudioDataset(
        args.manifests, args.manifest_weights[: len(args.manifests)], spk_to_idx
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch, drop_last=True)

    g2a = TextProsodyEncoder(len(VOCAB), num_speakers=max(256, len(speakers))).to(device)
    g2b = FrameAcousticDecoder().to(device)
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device)
    mel_disc = MelPatchDiscriminator(80).to(device)
    fsum_loss_fn = ForwardSumLoss().to(device)

    g3 = None
    if args.g3_ckpt.exists():
        g3 = AcousticVocosNet().to(device).eval()
        g3.load_state_dict(torch.load(args.g3_ckpt, map_location=device, weights_only=False)["model"])
        for p in g3.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen Graph 3 v1 from {args.g3_ckpt} for live eval.", flush=True)

    gen_params = list(g2a.parameters()) + list(g2b.parameters()) + list(aligner.parameters())
    opt_g = torch.optim.AdamW(gen_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(mel_disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1.5e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "speakers.json", "w", encoding="utf-8") as f:
        json.dump({"spk_to_idx": spk_to_idx, "anchor_speaker": args.anchor_speaker, "anchor_idx": anchor_idx}, f, indent=2)

    step = 0
    t_log = time.perf_counter()
    running = {"mel": 0.0, "dur": 0.0, "pro": 0.0, "aln": 0.0, "adv": 0.0, "n": 0}

    while step < args.steps:
        for tok_ids, tok_lens, spk_ids, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= args.steps:
                break
            tok_ids = tok_ids.to(device)
            tok_lens = tok_lens.to(device)
            spk_ids = spk_ids.to(device)
            ctrl = ctrl.to(device)
            mel_gt = mel_gt.to(device)
            pro_gt = pro_gt.to(device)
            mel_lens = mel_lens.to(device)

            B, T_tok = tok_ids.shape
            T_mel = mel_gt.shape[2]
            tok_mask = torch.arange(T_tok, device=device)[None, :] < tok_lens[:, None]
            mel_mask = torch.arange(T_mel, device=device)[None, :] < mel_lens[:, None]

            z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.35
            z_ac = torch.randn(B, 8, 1, T_mel, device=device) * 0.35

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_dur_pred, tok_h, tok_emb = g2a(tok_ids, spk_ids, z_dur=z_dur, ctrl=ctrl)
                attn_logprob = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)

            loss_fsum = fsum_loss_fn(attn_logprob.float(), tok_lens, mel_lens)
            attn_hard = monotonic_alignment_search(attn_logprob, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)

            if step < args.mas_start:
                attn_soft = F.softmax(attn_logprob.float(), dim=-1)
                frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_soft.transpose(1, 2)).unsqueeze(2)
                pos_ramp = torch.full((B, 2, 1, T_mel), 0.5, device=device)
                loss_bin = torch.tensor(0.0, device=device)
            else:
                frame_h = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
                pos_ramp = build_pos_ramp_batch_torch(dur_gt, T_mel)
                log_soft = F.log_softmax(attn_logprob.float(), dim=-1)
                loss_bin = -(attn_hard * log_soft).sum() / mel_lens.sum().float()

            spk_f = g2a.spk_emb(spk_ids).view(B, g2a.spk_dim, 1, 1).expand(B, g2a.spk_dim, 1, T_mel)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_pred, pro_pred = g2b(frame_h, pos_ramp, spk_f, z_ac)

            mel_p = mel_pred.squeeze(2).float()
            pro_p = pro_pred.squeeze(2).float()
            m_mask = mel_mask.unsqueeze(1).float()
            m_denom = m_mask.sum().clamp(min=1.0)

            # Optional adversarial mel sharpener after MAS has locked
            use_gan = step >= args.gan_start
            if use_gan:
                opt_d.zero_grad(set_to_none=True)
                mel_gt_m = mel_gt * m_mask
                mel_p_det = mel_p.detach() * m_mask
                r_out, _ = mel_disc(mel_gt_m)
                f_out, _ = mel_disc(mel_p_det)
                d_loss = torch.mean((r_out - 1.0).pow(2)) + torch.mean(f_out.pow(2))
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(mel_disc.parameters(), 5.0)
                opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            loss_mel = (torch.abs(mel_p - mel_gt) * m_mask).sum() / (m_denom * 80.0)
            dm_mask = (mel_mask[:, 1:] & mel_mask[:, :-1]).unsqueeze(1).float()
            loss_dmel = (
                torch.abs((mel_p[:, :, 1:] - mel_p[:, :, :-1]) - (mel_gt[:, :, 1:] - mel_gt[:, :, :-1])) * dm_mask
            ).sum() / (dm_mask.sum().clamp(min=1.0) * 80.0)

            v_gt = pro_gt[:, 1:2, :]
            v_mask = m_mask * v_gt
            loss_f0 = (torch.abs(pro_p[:, 0:1, :] - pro_gt[:, 0:1, :]) * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            loss_v = (F.binary_cross_entropy_with_logits(pro_p[:, 1:2, :], v_gt, reduction="none") * m_mask).sum() / m_denom
            loss_en = (torch.abs(pro_p[:, 2:3, :] - pro_gt[:, 2:3, :]) * m_mask).sum() / m_denom
            loss_ap = (torch.abs(pro_p[:, 3:4, :] - pro_gt[:, 3:4, :]) * m_mask).sum() / m_denom
            loss_pro = 1.5 * loss_f0 + 0.5 * loss_v + loss_en + loss_ap

            t_mask = tok_mask.float()
            log_dur_p = log_dur_pred.squeeze(1).squeeze(1).float()
            loss_dur = (F.smooth_l1_loss(log_dur_p, torch.log(dur_gt + 1.0), reduction="none") * t_mask).sum() / t_mask.sum().clamp(min=1.0)

            loss_aln = loss_fsum + 0.2 * loss_bin
            total_loss = loss_mel + 0.6 * loss_dmel + 0.6 * loss_pro + 0.5 * loss_dur + 0.5 * loss_aln

            adv_val = 0.0
            if use_gan:
                with torch.no_grad():
                    _, r_fms = mel_disc(mel_gt * m_mask)
                f_out, f_fms = mel_disc(mel_p * m_mask)
                adv_loss = torch.mean((f_out - 1.0).pow(2))
                fm_loss = sum(F.l1_loss(ff, rf) for ff, rf in zip(f_fms, r_fms)) / len(f_fms)
                total_loss = total_loss + 0.08 * adv_loss + 0.4 * fm_loss
                adv_val = float(adv_loss.item())

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(gen_params, 5.0)
            opt_g.step()
            sched_g.step()

            step += 1
            running["mel"] += float(loss_mel.item())
            running["dur"] += float(loss_dur.item())
            running["pro"] += float(loss_pro.item())
            running["aln"] += float(loss_aln.item())
            running["adv"] += adv_val
            running["n"] += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.perf_counter() - t_log
                n = running["n"]
                mode = "GAN" if use_gan else ("MAS" if step >= args.mas_start else "SOFT")
                print(
                    f"step {step:5d}/{args.steps} [{mode}] | mel={running['mel']/n:.4f} | dur={running['dur']/n:.4f} "
                    f"| pro={running['pro']/n:.4f} | aln={running['aln']/n:.4f} | adv={running['adv']/n:.3f} "
                    f"| {n/max(dt,1e-6):.2f} steps/s",
                    flush=True,
                )
                running = {"mel": 0.0, "dur": 0.0, "pro": 0.0, "aln": 0.0, "adv": 0.0, "n": 0}
                t_log = time.perf_counter()

            if step % args.eval_every == 0 or step == args.steps:
                synthesize_eval_sentences(g2a, g2b, g3, device, args.out_dir, step, spk_idx=anchor_idx)
                torch.save(
                    {
                        "g2a": g2a.state_dict(),
                        "g2b": g2b.state_dict(),
                        "aligner": aligner.state_dict(),
                        "step": step,
                        "spk_to_idx": spk_to_idx,
                        "anchor_idx": anchor_idx,
                    },
                    args.out_dir / "latest.pt",
                )
                print(f"  [EVAL step {step}] Saved Graph 2 v1 checkpoint + 4 expressive samples.", flush=True)

    print("Graph 2 v1 training complete!", flush=True)


if __name__ == "__main__":
    main()
