"""Train Snickerdoodle Graph 2 v2: Parametric Voice Designer + Explicit F0-Before-Mel.

Upgrades over v1:
- VoiceTraitProjector (12 continuous voice traits/accents + 8-dim regularized z_voice with 50% dropout)
  so users can dial femininity, gravel, breathiness, brightness, projection & blendable accents
  (american, british, scottish_irish, south_asian, australian, east_asian, french) with NO fixed speaker lock!
- PitchConditionedAcousticDecoderV2 (explicit F0/voiced/energy/ap Stage 1 -> FiLM into Stage 2 mel)
  with 50/50 scheduled teacher forcing + boosted F0 & F0-slope losses for unmistakable ? / ! inflection!
- Low-energy active-speech loss boost (2.5x) so under-the-breath words after sighs stay crisp & audible.
- Balanced multi-accent + clean no-literal-'haha' expressive dataset mix (~260+ speakers, 7 accents).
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

from snickerdoodle.align import (
    AlignmentEncoder,
    ForwardSumLoss,
    build_pos_ramp_batch_torch,
    expand_by_durations_torch,
    monotonic_alignment_search,
)
from snickerdoodle.features import N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v2 import (
    PitchConditionedAcousticDecoderV2,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
)
from snickerdoodle.train_graph2 import MelPatchDiscriminator
from snickerdoodle.traits import TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


class ParametricVoiceDataset(Dataset):
    """Multi-manifest dataset with continuous 12-dim voice traits + speaker IDs + expressive AVD/tempo."""

    def __init__(
        self,
        manifest_paths: list[Path],
        weights: list[int],
        spk_to_idx: dict[str, int],
        max_frames: int = 800,
    ):
        self.items: list[dict] = []
        self.npz_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        default_traits = make_voice_vector()

        for mp, w in zip(manifest_paths, weights):
            if not mp.exists():
                continue
            is_real = 0.0 if "expressive" in str(mp).lower() else 1.0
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
                tr = rec.get("traits", None)
                traits = np.array(tr, dtype=np.float32) if tr is not None and len(tr) == TRAIT_DIM else default_traits.copy()
                # Protect natural human phone-length/pacing: real studio humans get 1.0 duration weight;
                # synthetic Voice Design clips get 0.20 (or 0.0 if stretched > 8.5 frames/char) while keeping
                # 100% weight on F0 pitch, accent phonetics, timbre, and mel acoustics!
                fpc = rec["frames"] / max(len(rec["text"]), 1)
                dur_w = 1.0 if is_real > 0.5 else (0.20 if 4.0 <= fpc <= 8.5 else 0.0)
                entry = {
                    "id": rec["id"],
                    "text": rec["text"],
                    "tok_ids": np.array(ids, dtype=np.int64),
                    "spk_idx": spk,
                    "traits": traits,
                    "dur_w": np.float32(dur_w),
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
        print(
            f"Total Graph 2 v2 dataset: {len(self.items)} weighted entries ({len(self.npz_cache)} unique, {ram_gb:.2f} GB RAM)",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x = self.items[idx]
        mel16, pro16 = self.npz_cache[x["npz"]]
        return {
            "tok_ids": x["tok_ids"],
            "spk_idx": x["spk_idx"],
            "traits": x["traits"],
            "dur_w": x["dur_w"],
            "ctrl": x["ctrl"],
            "mel": mel16.astype(np.float32),
            "prosody": pro16.astype(np.float32),
        }


def collate_batch_v2(batch: list[dict]):
    B = len(batch)
    raw_tok = max(len(x["tok_ids"]) for x in batch)
    raw_mel = max(x["mel"].shape[1] for x in batch)
    max_tok = ((raw_tok + 31) // 32) * 32
    max_mel = ((raw_mel + 63) // 64) * 64

    tok_ids = torch.full((B, max_tok), PAD_ID, dtype=torch.long)
    tok_lens = torch.zeros(B, dtype=torch.long)
    spk_ids = torch.zeros(B, dtype=torch.long)
    traits = torch.zeros((B, TRAIT_DIM), dtype=torch.float32)
    dur_w = torch.ones(B, dtype=torch.float32)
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
        dur_w[i] = float(x["dur_w"])
        tr = x["traits"].copy()
        # Mild trait jitter on the 5 continuous timbre dims keeps slider interpolation silky smooth
        tr[:5] = tr[:5] + np.random.normal(0.0, 0.025, size=5).astype(np.float32)
        traits[i] = torch.from_numpy(tr)
        # 25% expressive conditioning dropout so G2A infers ? / ! prosody directly from plain text too
        if random.random() > 0.25:
            ctrl[i, :, :, :tl] = torch.from_numpy(x["ctrl"]).view(4, 1, 1)
        mel[i, :, :ml] = torch.from_numpy(x["mel"])
        prosody[i, :, :ml] = torch.from_numpy(x["prosody"])
        mel_lens[i] = ml

    return tok_ids, tok_lens, spk_ids, traits, dur_w, ctrl, mel, prosody, mel_lens


@torch.no_grad()
def synthesize_eval_v2(
    voice_proj: VoiceTraitProjector,
    g2a: TextProsodyEncoderV2,
    g2b: PitchConditionedAcousticDecoderV2,
    g3: AcousticVocosNet | None,
    device: torch.device,
    out_dir: Path,
    step: int,
):
    if g3 is None:
        return
    voice_proj.eval()
    g2a.eval()
    g2b.eval()
    win = torch.hann_window(N_FFT, device=device)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Test BOTH voice design sliders AND expressive modes (ZERO literal 'haha'!)
    tests = [
        (
            "question_us_fem",
            "Wait, seriously? You actually got that running on the first try?",
            [0.05, 0.45, 0.20, -0.10],
            make_voice_vector(femininity=0.75, gravel=0.10, breathiness=0.25, brightness=0.20, projection=0.20, accent="american"),
        ),
        (
            "excited_uk_grav_male",
            "No way! That worked on the very first run!",
            [0.15, 0.90, 0.85, 0.60],
            make_voice_vector(femininity=-0.85, gravel=0.75, breathiness=0.20, brightness=-0.10, projection=0.40, accent="british"),
        ),
        (
            "amused_fr_fem",
            "Wait—you really thought nobody was going to notice that?",
            [0.05, 0.65, 0.88, 0.25],
            make_voice_vector(femininity=0.60, gravel=0.15, breathiness=0.35, brightness=0.10, projection=0.10, accent="french"),
        ),
        (
            "sigh_ea_male",
            "Finally... what a ridiculously long day that was.",
            [-0.25, -0.35, -0.10, -0.25],
            make_voice_vector(femininity=-0.50, gravel=0.25, breathiness=0.45, brightness=-0.10, projection=-0.15, accent="east_asian"),
        ),
    ]
    for tag, text, cvec, tvec in tests:
        ids = torch.tensor([text_to_ids(text)], dtype=torch.long, device=device)
        B, T_tok = ids.shape
        tr = torch.from_numpy(tvec).unsqueeze(0).to(device)
        v_emb = voice_proj(tr, None)  # pure sliders, z_voice = 0!
        z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.20
        ctrl_tok = torch.tensor(cvec, dtype=torch.float32, device=device).view(1, 4, 1, 1).expand(1, 4, 1, T_tok)
        log_dur, tok_h, _ = g2a(ids, v_emb, z_dur=z_dur, ctrl=ctrl_tok)
        durs = torch.clamp(torch.round(torch.exp(log_dur.squeeze(1).squeeze(1)) - 1.0), min=1.0, max=60.0)
        total_f = max(16, min(int(durs.sum().item()), 1000))
        fh, ramp = expand_by_durations_torch(tok_h.squeeze(2), durs, total_f)
        v_fr = v_emb.view(1, 64, 1, 1).expand(1, 64, 1, total_f)
        ctrl_fr = torch.tensor(cvec, dtype=torch.float32, device=device).view(1, 4, 1, 1).expand(1, 4, 1, total_f)
        z_ac = torch.randn(1, 8, 1, total_f, device=device) * 0.20
        mel_pred, pro_raw = g2b(fh, ramp, v_fr, z_ac, ctrl_fr, prosody_override=None)
        pro = pro_raw.clone()
        pro[:, 1:2] = (torch.sigmoid(pro[:, 1:2]) > 0.5).float()
        pro[:, 0:1] = pro[:, 0:1] * pro[:, 1:2]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(mel_pred, pro)
        wav, _, _ = vocos_head_to_wav_torch(stft_out, window=win)
        sf.write(sample_dir / f"v2_{tag}_step{step:06d}.wav", wav[0].cpu().numpy(), SAMPLE_RATE)

    voice_proj.train()
    g2a.train()
    g2b.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/libritts_r_24k/train_manifest_traits.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/expressive_v2/manifest.jsonl"),
        ],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 1, 10])
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v2/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph2_v2"))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--mas-start", type=int, default=500)
    ap.add_argument("--gan-start", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle Graph 2 v2 (Parametric Voice Designer + F0-Before-Mel) on {torch.cuda.get_device_name(0)}", flush=True)

    all_spks = set()
    for mp in args.manifests:
        if mp.exists():
            for l in open(mp, encoding="utf-8"):
                if l.strip():
                    all_spks.add(str(json.loads(l)["speaker_id"]))
    speakers = sorted(all_spks)
    spk_to_idx = {s: i for i, s in enumerate(speakers)}
    print(f"Total unique speakers across all clean corpora: {len(speakers)}", flush=True)

    train_ds = ParametricVoiceDataset(args.manifests, args.manifest_weights[: len(args.manifests)], spk_to_idx)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch_v2, drop_last=True)

    voice_proj = VoiceTraitProjector(trait_dim=TRAIT_DIM, z_voice_dim=8, out_dim=64).to(device)
    spk_z_emb = nn.Embedding(max(512, len(speakers)), 8).to(device)
    nn.init.normal_(spk_z_emb.weight, mean=0.0, std=0.05)

    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device)
    g2b = PitchConditionedAcousticDecoderV2().to(device)
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device)
    mel_disc = MelPatchDiscriminator(80).to(device)
    fsum_loss_fn = ForwardSumLoss().to(device)

    g3 = None
    if args.g3_ckpt.exists():
        g3 = AcousticVocosNet().to(device).eval()
        g3.load_state_dict(torch.load(args.g3_ckpt, map_location=device, weights_only=False)["model"])
        for p in g3.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen Graph 3 v2 from {args.g3_ckpt} for live eval.", flush=True)

    gen_params = (
        list(voice_proj.parameters())
        + list(spk_z_emb.parameters())
        + list(g2a.parameters())
        + list(g2b.parameters())
        + list(aligner.parameters())
    )
    opt_g = torch.optim.AdamW(gen_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(mel_disc.parameters(), lr=args.lr * 0.4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1.5e-5)

    start_step = 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        voice_proj.load_state_dict(ck["voice_proj"])
        spk_z_emb.load_state_dict(ck["spk_z_emb"])
        g2a.load_state_dict(ck["g2a"])
        g2b.load_state_dict(ck["g2b"])
        aligner.load_state_dict(ck["aligner"])
        start_step = ck.get("step", 0)
        print(f"Resumed Graph 2 v2 from {args.resume} at step {start_step}", flush=True)

    with open(args.out_dir / "speakers.json", "w", encoding="utf-8") as f:
        json.dump({"spk_to_idx": spk_to_idx}, f, indent=2)

    step = start_step
    t_log = time.perf_counter()
    running = {"mel": 0.0, "dur": 0.0, "f0": 0.0, "pro": 0.0, "aln": 0.0, "adv": 0.0, "n": 0}

    while step < args.steps:
        for tok_ids, tok_lens, spk_ids, traits, dur_w, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= args.steps:
                break
            tok_ids = tok_ids.to(device)
            tok_lens = tok_lens.to(device)
            spk_ids = spk_ids.to(device)
            traits = traits.to(device)
            dur_w = dur_w.to(device)
            ctrl = ctrl.to(device)
            mel_gt = mel_gt.to(device)
            pro_gt = pro_gt.to(device)
            mel_lens = mel_lens.to(device)

            B, T_tok = tok_ids.shape
            T_mel = mel_gt.shape[2]
            tok_mask = torch.arange(T_tok, device=device)[None, :] < tok_lens[:, None]
            mel_mask = torch.arange(T_mel, device=device)[None, :] < mel_lens[:, None]

            # 50% z_voice dropout forces the 12 interpretable sliders to carry the primary voice & accent!
            z_voice = spk_z_emb(spk_ids)
            keep_z = (torch.rand((B, 1), device=device) > 0.50).float()
            voice_emb = voice_proj(traits, z_voice * keep_z)  # [B, 64]

            z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.30
            z_ac = torch.randn(B, 8, 1, T_mel, device=device) * 0.30

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_dur_pred, tok_h, tok_emb = g2a(tok_ids, voice_emb, z_dur=z_dur, ctrl=ctrl)
                attn_logprob = aligner(tok_emb.squeeze(2), mel_gt, tok_mask)

            loss_fsum = fsum_loss_fn(attn_logprob.float(), tok_lens, mel_lens)
            attn_hard = monotonic_alignment_search(attn_logprob, mel_lens, tok_lens)
            dur_gt = attn_hard.sum(dim=1)

            if step < args.mas_start:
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

            voice_f = voice_emb.view(B, 64, 1, 1).expand(B, 64, 1, T_mel)

            # Scheduled prosody teacher-forcing for Stage 2 F0-before-mel coupling:
            # First 1,000 steps: always GT prosody (in logit-matched space) -> fast clean harmonic coupling.
            # After 1,000 steps: 50% GT prosody / 50% Stage 1's own predicted prosody!
            use_tf = (step < 1000) or (random.random() < 0.50)
            if use_tf:
                pro_tf = pro_gt.clone()
                pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0  # match Stage 1 voiced logit scale
                pro_override = torch.clamp(pro_tf, -4.0, 4.0).unsqueeze(2)
            else:
                pro_override = None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_pred, pro_pred = g2b(frame_h, pos_ramp, voice_f, z_ac, ctrl_fr, prosody_override=pro_override)

            mel_p = mel_pred.squeeze(2).float()
            pro_p = pro_pred.squeeze(2).float()
            m_mask = mel_mask.unsqueeze(1).float()

            # Boost soft active speech frames (2.5x) so quiet under-the-breath words stay clear!
            v_gt = pro_gt[:, 1:2, :]
            en_gt = pro_gt[:, 2:3, :]
            soft_active = ((v_gt > 0.5) | (en_gt > -1.3)) & (en_gt < -0.2)
            w_frame = m_mask * torch.where(soft_active, torch.full_like(m_mask, 2.5), torch.ones_like(m_mask))
            w_denom = w_frame.sum().clamp(min=1.0)
            m_denom = m_mask.sum().clamp(min=1.0)

            use_gan = step >= args.gan_start
            if use_gan:
                opt_d.zero_grad(set_to_none=True)
                r_out, _ = mel_disc(mel_gt * m_mask)
                f_out, _ = mel_disc(mel_p.detach() * m_mask)
                d_loss = torch.mean((r_out - 1.0).pow(2)) + torch.mean(f_out.pow(2))
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(mel_disc.parameters(), 5.0)
                opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            loss_mel = (torch.abs(mel_p - mel_gt) * w_frame).sum() / (w_denom * 80.0)
            dm_mask = (mel_mask[:, 1:] & mel_mask[:, :-1]).unsqueeze(1).float()
            loss_dmel = (
                torch.abs((mel_p[:, :, 1:] - mel_p[:, :, :-1]) - (mel_gt[:, :, 1:] - mel_gt[:, :, :-1])) * dm_mask
            ).sum() / (dm_mask.sum().clamp(min=1.0) * 80.0)

            # Strong F0 + F0-slope loss for unmistakable rising ? and energetic ! contours
            v_mask = m_mask * v_gt
            loss_f0 = (torch.abs(pro_p[:, 0:1, :] - pro_gt[:, 0:1, :]) * v_mask).sum() / v_mask.sum().clamp(min=1.0)
            dv_mask = dm_mask * (v_gt[:, :, 1:] * v_gt[:, :, :-1])
            loss_df0 = (
                torch.abs((pro_p[:, 0:1, 1:] - pro_p[:, 0:1, :-1]) - (pro_gt[:, 0:1, 1:] - pro_gt[:, 0:1, :-1])) * dv_mask
            ).sum() / dv_mask.sum().clamp(min=1.0)
            loss_v = (F.binary_cross_entropy_with_logits(pro_p[:, 1:2, :], v_gt, reduction="none") * m_mask).sum() / m_denom
            loss_en = (torch.abs(pro_p[:, 2:3, :] - pro_gt[:, 2:3, :]) * w_frame).sum() / w_denom
            loss_ap = (torch.abs(pro_p[:, 3:4, :] - pro_gt[:, 3:4, :]) * m_mask).sum() / m_denom
            loss_pro = 2.2 * loss_f0 + 1.0 * loss_df0 + 0.6 * loss_v + 1.2 * loss_en + 1.0 * loss_ap

            t_mask = tok_mask.float() * dur_w[:, None]
            log_dur_p = log_dur_pred.squeeze(1).squeeze(1).float()
            loss_dur = (F.smooth_l1_loss(log_dur_p, torch.log(dur_gt + 1.0), reduction="none") * t_mask).sum() / t_mask.sum().clamp(min=1.0)

            # Gentle L2 prior on speaker residual z_voice so traits stay primary & z_voice stays unit-Gaussian-like
            loss_zreg = 0.02 * z_voice.pow(2).mean()

            loss_aln = loss_fsum + 0.2 * loss_bin
            total_loss = loss_mel + 0.6 * loss_dmel + 0.75 * loss_pro + 0.5 * loss_dur + 0.5 * loss_aln + loss_zreg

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
            running["f0"] += float(loss_f0.item())
            running["pro"] += float(loss_pro.item())
            running["aln"] += float(loss_aln.item())
            running["adv"] += adv_val
            running["n"] += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.perf_counter() - t_log
                n = running["n"]
                mode = "GAN" if use_gan else ("MAS" if step >= args.mas_start else "SOFT")
                sps = n / max(dt, 1e-6)
                eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
                print(
                    f"step {step:5d}/{args.steps} [{mode}] | mel={running['mel']/n:.4f} | f0={running['f0']/n:.4f} "
                    f"| dur={running['dur']/n:.4f} | pro={running['pro']/n:.4f} | aln={running['aln']/n:.4f} "
                    f"| adv={running['adv']/n:.3f} | {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                    flush=True,
                )
                running = {"mel": 0.0, "dur": 0.0, "f0": 0.0, "pro": 0.0, "aln": 0.0, "adv": 0.0, "n": 0}
                t_log = time.perf_counter()

            if step % args.eval_every == 0 or step == args.steps:
                synthesize_eval_v2(voice_proj, g2a, g2b, g3, device, args.out_dir, step)
                torch.save(
                    {
                        "voice_proj": voice_proj.state_dict(),
                        "spk_z_emb": spk_z_emb.state_dict(),
                        "g2a": g2a.state_dict(),
                        "g2b": g2b.state_dict(),
                        "aligner": aligner.state_dict(),
                        "step": step,
                        "spk_to_idx": spk_to_idx,
                    },
                    args.out_dir / "latest.pt",
                )
                print(f"  [EVAL step {step}] Saved Graph 2 v2 checkpoint + 4 multi-voice/accent expressive samples.", flush=True)

    print("Graph 2 v2 training complete!", flush=True)


if __name__ == "__main__":
    main()
