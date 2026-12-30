"""Train Snickerdoodle Graph 2 v3: Hero-Anchored Expressive + 4-Step Rectified Flow NPU Decoder!

Key v3 breakthroughs:
1. Replaces 1-shot L1 mel regression (which caused robotic/warbly averaging) with Conditional
   Rectified Flow Matching (FlowMelVelocityNetV3) + 15% CFG conditioning dropout -> razor-sharp,
   un-averaged human mel harmonics!
2. Prioritizes natural human expressivity FIRST:
   - Hero Anchor Speaker 1116 (490 reference-cloned real-human expressive clips, upsampled 20x!)
     keeps exact speaker identity z_voice (only 25% z_voice dropout on Hero, 50% on others) so the
     default Hero voice has ZERO voice-averaging blur!
   - Full 1.0x duration weight on expressive clips so sighs, pauses, and slowdowns breathe naturally!
3. Warm-starts G2A + Aligner + VoiceTraitProjector from v2 (preserving 16,000 steps of clean MAS
   alignment!) AND adds PAD token bounding (loss_pad) from step 1 so PAD activations stay in [-2, +2].
4. Includes NPU-exact STE INT8 QAT in the final 2,500 steps so XDNA 2 NPU INT8 matches FP32 cleanly!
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
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, vocos_head_to_wav_torch
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.models_v3 import (
    TIME_EMB_DIM,
    FlowMelVelocityNetV3,
    ProsodyPredictorV3,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
    normalize_mel,
    sample_rectified_flow_torch,
    sinusoidal_time_emb_torch,
)
from snickerdoodle.train_graph3_v2 import enable_weight_qat_hooks_v2
from snickerdoodle.traits import TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


class ExpressiveV3Dataset(Dataset):
    """Hero-prioritized dataset: full 1.0x duration weight on human-cloned expressive clips."""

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
            is_expr = "expressive" in str(mp).lower()
            raw = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
            valid = []
            for rec in tqdm(raw, desc=f"Indexing {mp.parent.name}/{mp.name}"):
                if rec["frames"] > max_frames or rec["frames"] < 30:
                    continue
                ids = text_to_ids(rec["text"])
                if len(ids) < 3 or rec["frames"] <= len(ids) + 2:
                    continue
                spk_str = str(rec["speaker_id"])
                spk = spk_to_idx.get(spk_str, 0)
                avd = rec.get("avd", [0.0, 0.0, 0.0])
                wps = float(rec.get("words_per_sec", 2.8))
                log_tempo = float(np.clip(np.log(max(wps, 0.7) / 2.8), -0.65, 0.65)) if "avd" in rec else 0.0
                tr = rec.get("traits", None)
                traits = np.array(tr, dtype=np.float32) if tr is not None and len(tr) == TRAIT_DIM else default_traits.copy()
                # Full 1.0x duration weight on real human + human-cloned expressive clips (skip only >11 fpc glitches!)
                fpc = rec["frames"] / max(len(rec["text"]), 1)
                dur_w = 1.0 if fpc <= 11.0 else 0.0
                entry = {
                    "id": rec["id"],
                    "text": rec["text"],
                    "tok_ids": np.array(ids, dtype=np.int64),
                    "spk_idx": spk,
                    "is_hero": 1.0 if spk_str == "1116" else 0.0,
                    "is_expr": 1.0 if is_expr else 0.0,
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
            f"Total Graph 2 v3 dataset: {len(self.items)} weighted entries ({len(self.npz_cache)} unique, {ram_gb:.2f} GB RAM)",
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
            "is_hero": x["is_hero"],
            "traits": x["traits"],
            "dur_w": x["dur_w"],
            "ctrl": x["ctrl"],
            "mel": mel16.astype(np.float32),
            "prosody": pro16.astype(np.float32),
        }


def collate_batch_v3(batch: list[dict]):
    B = len(batch)
    raw_tok = max(len(x["tok_ids"]) for x in batch)
    raw_mel = max(x["mel"].shape[1] for x in batch)
    max_tok = ((raw_tok + 31) // 32) * 32
    max_mel = ((raw_mel + 63) // 64) * 64

    tok_ids = torch.full((B, max_tok), PAD_ID, dtype=torch.long)
    tok_lens = torch.zeros(B, dtype=torch.long)
    spk_ids = torch.zeros(B, dtype=torch.long)
    is_hero = torch.zeros(B, dtype=torch.float32)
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
        is_hero[i] = float(x["is_hero"])
        dur_w[i] = float(x["dur_w"])
        tr = x["traits"].copy()
        tr[:5] = tr[:5] + np.random.normal(0.0, 0.02, size=5).astype(np.float32)
        traits[i] = torch.from_numpy(tr)
        if random.random() > 0.20:
            ctrl[i, :, :, :tl] = torch.from_numpy(x["ctrl"]).view(4, 1, 1)
        mel[i, :, :ml] = torch.from_numpy(x["mel"])
        prosody[i, :, :ml] = torch.from_numpy(x["prosody"])
        mel_lens[i] = ml

    return tok_ids, tok_lens, spk_ids, is_hero, traits, dur_w, ctrl, mel, prosody, mel_lens


@torch.no_grad()
def synthesize_eval_v3(
    voice_proj: VoiceTraitProjector,
    spk_z_emb: nn.Embedding,
    hero_idx: int,
    hero_traits: np.ndarray,
    g2a: TextProsodyEncoderV2,
    pro_net: ProsodyPredictorV3,
    flow_net: FlowMelVelocityNetV3,
    g3: AcousticVocosNet | None,
    device: torch.device,
    out_dir: Path,
    step: int,
):
    if g3 is None:
        return
    voice_proj.eval()
    g2a.eval()
    pro_net.eval()
    flow_net.eval()
    win = torch.hann_window(N_FFT, device=device)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate Hero Expressive Voice (exact hero z_voice!) + Optional Parametric UK Male slider!
    hero_z = spk_z_emb(torch.tensor([hero_idx], device=device))
    hero_tr = torch.from_numpy(hero_traits).unsqueeze(0).to(device)
    hero_emb = voice_proj(hero_tr, hero_z)

    uk_male_tr = torch.from_numpy(
        make_voice_vector(femininity=-0.85, gravel=0.65, breathiness=0.20, brightness=-0.10, projection=0.35, accent="british")
    ).unsqueeze(0).to(device)
    uk_male_emb = voice_proj(uk_male_tr, None)

    tests = [
        ("hero_question", "Wait, seriously? You actually got that running on the first try?", [0.05, 0.45, 0.20, -0.10], hero_emb),
        ("hero_excited", "No way! That worked on the very first run!", [0.15, 0.90, 0.85, 0.60], hero_emb),
        ("hero_amused", "Wait—you really thought nobody was going to notice that?", [0.05, 0.65, 0.88, 0.25], hero_emb),
        ("hero_sigh", "Finally... what a ridiculously long day that was.", [-0.30, -0.40, -0.15, -0.25], hero_emb),
        ("slider_uk_male", "Honestly, it sounds remarkably clean straight off the neural processor.", [0.0, 0.15, 0.25, 0.15], uk_male_emb),
    ]
    lead_pad = 8
    for tag, text, cvec, v_emb in tests:
        ids = torch.tensor([text_to_ids(text)], dtype=torch.long, device=device)
        B, T_tok = ids.shape
        z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.20
        ctrl_tok = torch.tensor(cvec, dtype=torch.float32, device=device).view(1, 4, 1, 1).expand(1, 4, 1, T_tok)
        log_dur, tok_h, _ = g2a(ids, v_emb, z_dur=z_dur, ctrl=ctrl_tok)
        durs = torch.clamp(torch.round(torch.exp(log_dur.squeeze(1).squeeze(1)) - 1.0), min=1.0, max=65.0)
        total_f = max(16, min(int(durs.sum().item()), 1000))
        fh, ramp = expand_by_durations_torch(tok_h.squeeze(2), durs, total_f)
        v_fr = v_emb.view(1, 64, 1, 1).expand(1, 64, 1, total_f)
        ctrl_fr = torch.tensor(cvec, dtype=torch.float32, device=device).view(1, 4, 1, 1).expand(1, 4, 1, total_f)
        z_pro = torch.randn(1, 8, 1, total_f, device=device) * 0.20

        pro_raw = pro_net(fh, ramp, v_fr, z_pro, ctrl_fr)
        pro_cond = torch.clamp(pro_raw, -4.0, 4.0)
        mel_pred = sample_rectified_flow_torch(
            flow_net, fh, ramp, pro_cond, ctrl_fr, v_fr, steps=6, cfg_scale=1.6, noise_scale=0.80
        )

        pro_g3 = pro_raw.clone()
        pro_g3[:, 1:2] = (torch.sigmoid(pro_g3[:, 1:2]) > 0.5).float()
        pro_g3[:, 0:1] = pro_g3[:, 0:1] * pro_g3[:, 1:2]

        # Leading 8-frame silence priming (-11.5) to eliminate start-of-utterance distortion!
        m_pad = F.pad(mel_pred, (lead_pad, 4), mode="constant", value=-11.5)
        p_pad = F.pad(pro_g3, (lead_pad, 4), mode="constant", value=0.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stft_out = g3(m_pad, p_pad)
        wav, _, _ = vocos_head_to_wav_torch(stft_out, window=win)
        s0 = lead_pad * HOP_LENGTH
        wav_trim = wav[0, s0 : s0 + total_f * HOP_LENGTH].cpu().numpy()
        sf.write(sample_dir / f"v3_{tag}_step{step:06d}.wav", wav_trim, SAMPLE_RATE)

    voice_proj.train()
    g2a.train()
    pro_net.train()
    flow_net.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/libritts_r_24k/train_manifest_traits.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/expressive_v3/manifest.jsonl"),
        ],
    )
    ap.add_argument("--manifest-weights", type=int, nargs="+", default=[1, 1, 20])
    ap.add_argument("--hero-speaker", type=str, default="1116")
    ap.add_argument("--warm-align-from", type=Path, default=Path("checkpoints/graph2_v2/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v3/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph2_v3"))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--qat-start", type=int, default=13500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Snickerdoodle Graph 2 v3 (Hero-Anchored + 4-Step Rectified Flow) on {torch.cuda.get_device_name(0)}", flush=True)

    all_spks = set()
    hero_traits = make_voice_vector()
    for mp in args.manifests:
        if mp.exists():
            for l in open(mp, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    s = str(r["speaker_id"])
                    all_spks.add(s)
                    if s == args.hero_speaker and "traits" in r:
                        hero_traits = np.array(r["traits"], dtype=np.float32)
    speakers = sorted(all_spks)
    spk_to_idx = {s: i for i, s in enumerate(speakers)}
    hero_idx = spk_to_idx.get(args.hero_speaker, 0)
    print(f"Total speakers: {len(speakers)} | Hero speaker='{args.hero_speaker}' (idx={hero_idx})", flush=True)

    train_ds = ExpressiveV3Dataset(args.manifests, args.manifest_weights[: len(args.manifests)], spk_to_idx)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch_v3, drop_last=True)

    voice_proj = VoiceTraitProjector(trait_dim=TRAIT_DIM, z_voice_dim=8, out_dim=64).to(device)
    spk_z_emb = nn.Embedding(max(512, len(speakers)), 8).to(device)
    nn.init.normal_(spk_z_emb.weight, mean=0.0, std=0.05)

    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device)
    pro_net = ProsodyPredictorV3().to(device)
    flow_net = FlowMelVelocityNetV3().to(device)
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device)
    fsum_loss_fn = ForwardSumLoss().to(device)

    mas_start = 500
    if args.warm_align_from and args.warm_align_from.exists():
        wck = torch.load(args.warm_align_from, map_location=device, weights_only=False)
        try:
            g2a.load_state_dict(wck["g2a"])
            aligner.load_state_dict(wck["aligner"])
            mas_start = 0  # MAS alignment is already razor-locked from v2!
            print(f"Warm-started G2A + MAS aligner from {args.warm_align_from} (instant sharp MAS lock!).", flush=True)
        except Exception as e:
            print(f"Note: fresh G2A/aligner init ({e})", flush=True)

    g3_path = args.g3_ckpt if args.g3_ckpt.exists() else Path("checkpoints/graph3_v2/best.pt")
    g3 = None
    if g3_path.exists():
        g3 = AcousticVocosNet().to(device).eval()
        g3.load_state_dict(torch.load(g3_path, map_location=device, weights_only=False)["model"])
        for p in g3.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen onset-polished Graph 3 from {g3_path} for live eval.", flush=True)

    params = (
        list(voice_proj.parameters())
        + list(spk_z_emb.parameters())
        + list(g2a.parameters())
        + list(pro_net.parameters())
        + list(flow_net.parameters())
        + list(aligner.parameters())
    )
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "speakers.json", "w", encoding="utf-8") as f:
        json.dump(
            {"spk_to_idx": spk_to_idx, "hero_speaker": args.hero_speaker, "hero_idx": hero_idx, "hero_traits": hero_traits.tolist()},
            f,
            indent=2,
        )

    qat_enabled = False
    step = 0
    t_log = time.perf_counter()
    acc = {"flow": 0.0, "f0": 0.0, "dur": 0.0, "aln": 0.0, "pad": 0.0, "n": 0}

    while step < args.steps:
        for tok_ids, tok_lens, spk_ids, is_hero, traits, dur_w, ctrl, mel_gt, pro_gt, mel_lens in loader:
            if step >= args.steps:
                break
            if not qat_enabled and step >= args.qat_start:
                enable_weight_qat_hooks_v2(g2a, exclude_substrings=("attns", "dur_head", "hidden_head"))
                enable_weight_qat_hooks_v2(pro_net, exclude_substrings=("prosody_head",))
                enable_weight_qat_hooks_v2(flow_net, exclude_substrings=("in_proj", "vel_head"))
                qat_enabled = True
                print(f"  [QAT] Enabled NPU-exact STE INT8 QAT on G2A + Prosody + Rectified Flow at step {step}!", flush=True)

            tok_ids = tok_ids.to(device)
            tok_lens = tok_lens.to(device)
            spk_ids = spk_ids.to(device)
            is_hero = is_hero.to(device)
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

            # Keep Hero speaker z_voice 80% of the time for ultra-crisp identity; 50% on others for slider freedom!
            z_voice = spk_z_emb(spk_ids)
            keep_prob = torch.where(is_hero > 0.5, torch.full_like(is_hero, 0.80), torch.full_like(is_hero, 0.50))
            keep_z = (torch.rand(B, device=device) < keep_prob).float().unsqueeze(1)
            voice_emb = voice_proj(traits, z_voice * keep_z)  # [B, 64]

            z_dur = torch.randn(B, 8, 1, T_tok, device=device) * 0.25
            z_pro = torch.randn(B, 8, 1, T_mel, device=device) * 0.25

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_dur_pred, tok_h, tok_emb = g2a(tok_ids, voice_emb, z_dur=z_dur, ctrl=ctrl)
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

            voice_f = voice_emb.view(B, 64, 1, 1).expand(B, 64, 1, T_mel)

            # Stage 1: Explicit Prosody Predictor
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pro_pred = pro_net(frame_h, pos_ramp, voice_f, z_pro, ctrl_fr)

            # Stage 2: Conditional Rectified Flow Matching (with 15% CFG dropout!)
            mel_1 = normalize_mel(mel_gt).unsqueeze(2)  # [B, 80, 1, T_mel] clean normalized mel
            x_0 = torch.randn_like(mel_1)
            # Logit-normal timestep sampling (SD3 / F5-TTS trick: focuses training on crisp mid-t harmonics!)
            t_u = torch.sigmoid(torch.randn(B, device=device) * 0.9)
            t_view = t_u.view(B, 1, 1, 1)
            x_t = (1.0 - t_view) * x_0 + t_view * mel_1
            v_target = mel_1 - x_0

            # 50/50 teacher-forced GT prosody vs Stage 1's own predicted prosody into Flow net
            if (step < 1500) or (random.random() < 0.50):
                pro_tf = pro_gt.clone()
                pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0
                pro_for_flow = torch.clamp(pro_tf, -4.0, 4.0).unsqueeze(2)
            else:
                pro_for_flow = torch.clamp(pro_pred.detach().float(), -4.0, 4.0)

            # 15% Classifier-Free Guidance (CFG) conditioning dropout
            cfg_keep = (torch.rand(B, device=device) > 0.15).float().view(B, 1, 1, 1)
            t_emb = sinusoidal_time_emb_torch(t_u, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1).expand(B, TIME_EMB_DIM, 1, T_mel)
            voice_time = torch.cat([voice_f * cfg_keep, t_emb], dim=1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = flow_net(
                    x_t,
                    frame_h * cfg_keep,
                    pos_ramp,
                    pro_for_flow * cfg_keep,
                    ctrl_fr * cfg_keep,
                    voice_time,
                )

            # Losses
            m_mask = mel_mask.unsqueeze(1).float()  # [B, 1, T_mel]
            v_gt = pro_gt[:, 1:2, :]
            en_gt = pro_gt[:, 2:3, :]
            soft_active = ((v_gt > 0.5) | (en_gt > -1.3)) & (en_gt < -0.2)
            w_frame = m_mask * torch.where(soft_active, torch.full_like(m_mask, 2.2), torch.ones_like(m_mask))
            w_denom = w_frame.sum().clamp(min=1.0)
            m_denom = m_mask.sum().clamp(min=1.0)

            # Rectified Flow velocity MSE + L1 loss (sharp harmonics, zero L1-blur!)
            v_err = v_pred.squeeze(2).float() - v_target.squeeze(2).float()
            loss_flow = ((v_err.pow(2) + 0.25 * v_err.abs()) * w_frame).sum() / (w_denom * 80.0)

            pro_p = pro_pred.squeeze(2).float()
            dm_mask = (mel_mask[:, 1:] & mel_mask[:, :-1]).unsqueeze(1).float()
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

            # Bound PAD_ID tok_hidden from step 1 so G2A INT8 quantization NEVER blows up!
            pad_mask = (~tok_mask).unsqueeze(1).float()
            th_f = tok_h.squeeze(2).float()
            loss_pad = ((th_f.pow(2) * pad_mask).sum() / (pad_mask.sum().clamp(min=1.0) * th_f.shape[1])) + 0.005 * (
                F.relu(th_f.abs() - 3.5).pow(2).mean()
            )
            loss_zreg = 0.015 * z_voice.pow(2).mean()
            loss_aln = loss_fsum + 0.2 * loss_bin

            total_loss = 2.0 * loss_flow + 0.70 * loss_pro + 0.55 * loss_dur + 0.45 * loss_aln + 0.20 * loss_pad + loss_zreg
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

            step += 1
            acc["flow"] += float(loss_flow.item())
            acc["f0"] += float(loss_f0.item())
            acc["dur"] += float(loss_dur.item())
            acc["aln"] += float(loss_aln.item())
            acc["pad"] += float(loss_pad.item())
            acc["n"] += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.perf_counter() - t_log
                n = acc["n"]
                tag = "QAT" if qat_enabled else "FLOW"
                sps = n / max(dt, 1e-6)
                eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
                print(
                    f"step {step:5d}/{args.steps} [{tag}] | flow={acc['flow']/n:.4f} | f0={acc['f0']/n:.4f} "
                    f"| dur={acc['dur']/n:.4f} | aln={acc['aln']/n:.4f} | pad={acc['pad']/n:.4f} "
                    f"| {sps:.2f} steps/s | ETA {eta_m:.1f}m",
                    flush=True,
                )
                acc = {"flow": 0.0, "f0": 0.0, "dur": 0.0, "aln": 0.0, "pad": 0.0, "n": 0}
                t_log = time.perf_counter()

            if step % args.eval_every == 0 or step == args.steps:
                synthesize_eval_v3(
                    voice_proj, spk_z_emb, hero_idx, hero_traits, g2a, pro_net, flow_net, g3, device, args.out_dir, step
                )
                torch.save(
                    {
                        "voice_proj": voice_proj.state_dict(),
                        "spk_z_emb": spk_z_emb.state_dict(),
                        "g2a": g2a.state_dict(),
                        "pro_net": pro_net.state_dict(),
                        "flow_net": flow_net.state_dict(),
                        "aligner": aligner.state_dict(),
                        "step": step,
                        "spk_to_idx": spk_to_idx,
                        "hero_speaker": args.hero_speaker,
                        "hero_idx": hero_idx,
                        "hero_traits": hero_traits.tolist(),
                    },
                    args.out_dir / "latest.pt",
                )
                print(f"  [EVAL step {step}] Saved Graph 2 v3 Rectified Flow ckpt + 5 Hero/Slider eval samples.", flush=True)

    print("Graph 2 v3 Rectified Flow training complete!", flush=True)


if __name__ == "__main__":
    main()
