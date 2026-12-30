"""Cache REAL frame-aligned Snickerdoodle v3 10-step Sway CFG Flow outputs for Option 2 Mel-GAN Refiner.

Runs `checkpoints/graph2_v3/latest.pt` (`aligner`, `g2a`, `voice_proj`, `flow_net`) on GPU across:
- ALL Hero Speaker 1116 studio clips (LibriTTS-R)
- ALL `expressive_v3` Hero-cloned expressive studio clips (sighs, questions, excited, amused, etc.)
- 600 clean multi-speaker LibriTTS-R clips (keeps parametric sliders & generalization sharp!)

Uses exact MAS alignment (`durs_gt`) and ground-truth prosody conditioning so every single frame `t`
of `mel_flow` matches frame `t` of `mel_gt` AND sample `240*t` of `wav_gt` bit-for-bit!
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
import torch
from tqdm import tqdm

from snickerdoodle.align import (
    AlignmentEncoder,
    build_pos_ramp_batch_torch,
    expand_by_durations_torch,
    monotonic_alignment_search,
)
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import (
    TIME_EMB_DIM,
    FlowMelVelocityNetV3,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
    denormalize_mel,
    sinusoidal_time_emb_torch,
)
from snickerdoodle.traits import TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


@torch.no_grad()
def sample_sway_cfg_batch(
    flow_net: FlowMelVelocityNetV3,
    fh: torch.Tensor,
    ramp: torch.Tensor,
    pro_cond: torch.Tensor,
    ctrl_fr: torch.Tensor,
    voice_fr: torch.Tensor,
    steps: int = 10,
    cfg_scale: float = 1.45,
    noise_scale: float = 0.30,
) -> torch.Tensor:
    """Exact GPU batch match to `speak_v3.py`'s 10-step Sway CFG Rectified Flow integration!"""
    B, _, _, T = fh.shape
    dev = fh.device
    u_grid = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    t_sched = 1.0 - (1.0 - u_grid) ** 1.6
    x = torch.randn((B, 80, 1, T), device=dev, dtype=torch.float32) * noise_scale

    z_fh = torch.zeros_like(fh)
    z_pr = torch.zeros_like(pro_cond)
    z_ct = torch.zeros_like(ctrl_fr)
    z_vv = torch.zeros_like(voice_fr)

    for s in range(steps):
        t_val = torch.full((B,), float(t_sched[s]), device=dev, dtype=torch.float32)
        dt = float(t_sched[s + 1] - t_sched[s])
        t_emb = sinusoidal_time_emb_torch(t_val, TIME_EMB_DIM).view(B, TIME_EMB_DIM, 1, 1).expand(B, TIME_EMB_DIM, 1, T)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_c = flow_net(x, fh, ramp, pro_cond, ctrl_fr, torch.cat([voice_fr, t_emb], dim=1))
            v_u = flow_net(x, z_fh, ramp, z_pr, z_ct, torch.cat([z_vv, t_emb], dim=1))
        v = v_u.float() + cfg_scale * (v_c.float() - v_u.float())
        x = x + dt * v
    return denormalize_mel(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v3/latest.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/v3_flow_pairs_opt2"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-other", type=int, default=700)
    ap.add_argument("--max-frames", type=int, default=620)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Caching REAL v3 10-step Sway CFG Flow pairs on {torch.cuda.get_device_name(0)}", flush=True)

    ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    spk_to_idx: dict[str, int] = ck.get("spk_to_idx", {})
    hero_idx = int(ck.get("hero_idx", spk_to_idx.get("1116", 0)))

    voice_proj = VoiceTraitProjector().to(device).eval()
    voice_proj.load_state_dict(ck["voice_proj"])
    spk_z_w = ck["spk_z_emb"]["weight"].to(device)
    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device).eval()
    g2a.load_state_dict(ck["g2a"])
    aligner = AlignmentEncoder().to(device).eval()
    aligner.load_state_dict(ck["aligner"])
    flow_net = FlowMelVelocityNetV3().to(device).eval()
    flow_net.load_state_dict(ck["flow_net"])

    default_traits = make_voice_vector()
    records = []

    def add_manifest(path: Path, only_hero: bool = False, limit: int | None = None, tag: str = ""):
        if not path.exists():
            return
        raw = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        if limit is not None:
            random.Random(42).shuffle(raw)
        added = 0
        for rec in raw:
            if rec.get("frames", 0) < 40 or rec.get("frames", 0) > args.max_frames:
                continue
            spk_str = str(rec.get("speaker_id", ""))
            if only_hero and spk_str != "1116":
                continue
            if (not only_hero) and limit is not None and spk_str == "1116":
                continue
            ids = text_to_ids(rec["text"])
            if len(ids) < 3 or rec["frames"] <= len(ids) + 2:
                continue
            avd = rec.get("avd", [0.0, 0.0, 0.0])
            wps = float(rec.get("words_per_sec", 2.8))
            log_tempo = float(np.clip(np.log(max(wps, 0.7) / 2.8), -0.65, 0.65)) if "avd" in rec else 0.0
            tr = rec.get("traits", None)
            traits = np.array(tr, dtype=np.float32) if tr is not None and len(tr) == TRAIT_DIM else default_traits.copy()
            records.append(
                {
                    "id": f"{tag}_{rec['id']}",
                    "npz": rec["npz"],
                    "tok_ids": ids,
                    "spk_idx": hero_idx if spk_str == "1116" else spk_to_idx.get(spk_str, 0),
                    "is_hero": spk_str == "1116",
                    "is_expr": tag == "expr",
                    "traits": traits,
                    "ctrl": np.array([log_tempo, avd[0], avd[1], avd[2]], dtype=np.float32),
                }
            )
            added += 1
            if limit is not None and added >= limit:
                break
        print(f"  Indexed {added} clips ({tag}) from {path}", flush=True)

    add_manifest(Path("data/libritts_r_24k/train_manifest.jsonl"), only_hero=True, tag="hero")
    add_manifest(Path("data/expressive_v3/manifest.jsonl"), only_hero=False, tag="expr")
    add_manifest(Path("data/libritts_r_24k/train_manifest.jsonl"), only_hero=False, limit=args.max_other, tag="libri")
    print(f"Total clips to synthesize with real v3 10-step Sway CFG Flow: {len(records)}", flush=True)

    out_manifest = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for b0 in tqdm(range(0, len(records), args.batch_size), desc="Caching v3 Flow pairs"):
            batch = records[b0 : b0 + args.batch_size]
            B = len(batch)
            mels, pros, tok_lens, mel_lens = [], [], [], []
            for r in batch:
                d = np.load(r["npz"])
                m = d["mel"].astype(np.float32)
                p = d["prosody"].astype(np.float32)
                T = min(m.shape[1], p.shape[1])
                mels.append(m[:, :T])
                pros.append(p[:, :T])
                tok_lens.append(len(r["tok_ids"]))
                mel_lens.append(T)
            max_tok = max(tok_lens)
            max_fr = max(mel_lens)

            tok_t = torch.full((B, max_tok), PAD_ID, dtype=torch.long, device=device)
            mel_t = torch.full((B, 80, max_fr), -11.5, dtype=torch.float32, device=device)
            pro_t = torch.zeros((B, 4, max_fr), dtype=torch.float32, device=device)
            traits_t = torch.zeros((B, TRAIT_DIM), dtype=torch.float32, device=device)
            ctrl_t = torch.zeros((B, 4, 1, max_tok), dtype=torch.float32, device=device)
            spk_idx_t = torch.zeros((B,), dtype=torch.long, device=device)

            for i, r in enumerate(batch):
                tok_t[i, : tok_lens[i]] = torch.tensor(r["tok_ids"], dtype=torch.long, device=device)
                mel_t[i, :, : mel_lens[i]] = torch.from_numpy(mels[i]).to(device)
                pro_t[i, :, : mel_lens[i]] = torch.from_numpy(pros[i]).to(device)
                traits_t[i] = torch.from_numpy(r["traits"]).to(device)
                ctrl_t[i, :, 0, : tok_lens[i]] = torch.from_numpy(r["ctrl"]).to(device).unsqueeze(1)
                spk_idx_t[i] = r["spk_idx"]

            z_v = spk_z_w[spk_idx_t]
            voice_emb = voice_proj(traits_t, z_v)  # [B, 64]
            e2 = g2a.emb(tok_t).transpose(1, 2).unsqueeze(2)
            v_tok = voice_emb.view(B, 64, 1, 1).expand(B, 64, 1, max_tok)
            zd = torch.randn((B, 8, 1, max_tok), device=device) * 0.20
            _, tok_h = g2a.forward_embedded(e2, v_tok, zd, ctrl_t)

            # Exact MAS alignment -> frame-exact alignment matrix [B, max_fr, max_tok]!
            tok_lens_t = torch.tensor(tok_lens, dtype=torch.long, device=device)
            mel_lens_t = torch.tensor(mel_lens, dtype=torch.long, device=device)
            tok_mask = torch.arange(max_tok, device=device)[None, :] < tok_lens_t[:, None]
            attn_logprob = aligner(e2.squeeze(2), mel_t, tok_mask)
            attn_hard = monotonic_alignment_search(attn_logprob, mel_lens_t, tok_lens_t)
            dur_gt = attn_hard.sum(dim=1)

            fh = torch.bmm(tok_h.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ctrl_fr = torch.bmm(ctrl_t.squeeze(2).float(), attn_hard.transpose(1, 2)).unsqueeze(2)
            ramp = build_pos_ramp_batch_torch(dur_gt, max_fr)
            v_fr = voice_emb.view(B, 64, 1, 1).expand(B, 64, 1, max_fr)

            # Exact logit parameterization expected by FlowMelVelocityNetV3!
            pro_tf = pro_t.clone()
            pro_tf[:, 1:2, :] = pro_tf[:, 1:2, :] * 4.0 - 2.0
            pro_cond = pro_tf.unsqueeze(2).clamp(-4.0, 4.0)

            # Run EXACT 10-step Sway CFG Flow (generate 2 independent stochastic draws for Hero/Expr clips!)
            mel_flow_1 = sample_sway_cfg_batch(flow_net, fh, ramp, pro_cond, ctrl_fr, v_fr)
            mel_flow_1_np = mel_flow_1.squeeze(2).cpu().numpy()

            need_draw2 = any(r["is_hero"] or r["is_expr"] for r in batch)
            mel_flow_2_np = sample_sway_cfg_batch(flow_net, fh, ramp, pro_cond, ctrl_fr, v_fr).squeeze(2).cpu().numpy() if need_draw2 else None

            for i, r in enumerate(batch):
                T = mel_lens[i]
                safe_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in r["id"])
                out_p = args.out_dir / f"{safe_id}.npz"
                mf1 = mel_flow_1_np[i, :, :T].astype(np.float16)
                if mel_flow_2_np is not None and (r["is_hero"] or r["is_expr"]):
                    mf2 = mel_flow_2_np[i, :, :T].astype(np.float16)
                    np.savez(out_p, mel_flow_1=mf1, mel_flow_2=mf2)
                else:
                    np.savez(out_p, mel_flow_1=mf1)
                out_manifest.append(
                    {
                        "id": r["id"],
                        "pair_npz": str(out_p),
                        "gt_npz": r["npz"],
                        "frames": T,
                        "is_hero": r["is_hero"],
                        "is_expr": r["is_expr"],
                    }
                )

    man_path = args.out_dir / "manifest.jsonl"
    with open(man_path, "w", encoding="utf-8") as f:
        for row in out_manifest:
            f.write(json.dumps(row) + "\n")
    print(f"Cached {len(out_manifest)} REAL v3 Flow->GT pairs in {(time.perf_counter()-t0)/60:.1f} min -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
