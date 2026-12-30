"""Train Snickerdoodle Graph 1 v2 (MicroDirector — 100% NPU-native Plain-Text Expressivity Planner).

Trained on 100% pure plain English text (ZERO literal 'haha'/'hehe'/'sigh' crutches):
- Learns to infer rising ? curiosity, punchy ! excitement, subtle amused/bemused warmth,
  relieved/thoughtful slows & pauses, and natural conversational cadence purely from plain text!
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from snickerdoodle.align import AlignmentEncoder, monotonic_alignment_search
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import MicroDirector
from snickerdoodle.models_v2 import TextProsodyEncoderV2
from snickerdoodle.train_graph1 import DirectorDataset, PAUSE_TOKENS, collate_director
from snickerdoodle.vocab import TOKEN_TO_ID, VOCAB


def infer_event_label_v2(text: str, style: str) -> int:
    """Map v2 acoustic style (NO literal 'haha'/'sigh' word dependency!) into internal event class."""
    low = text.lower()
    if style in ("amused_chuckle", "bemused_dry"):
        return 4  # subtle amused / chuckle warmth
    if style == "sigh_clear":
        return 7  # audible exhale / relieved breath
    if style == "hesitate" or re.search(r"\b(um|uh|hmm)\b", low) or re.search(r"\b[a-z]-[a-z]", low):
        return 11  # hesitate / slight pause
    if style == "warm_intimate":
        return 1  # soft breathy close tone
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v2/latest.pt"))
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/expressive_v2/manifest.jsonl"),
            Path("data/vctk_24k/manifest.jsonl"),
            Path("data/libritts_r_24k/train_manifest_traits.jsonl"),
        ],
    )
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph1_v2"))
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Extracting automatic MAS timing/pause/tempo labels for Graph 1 v2 (MicroDirector)...", flush=True)

    g2_ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    g2a = TextProsodyEncoderV2(len(VOCAB)).to(device).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(g2_ck["aligner"])

    raw_records = []
    # Expressive v2 upsampled 5x (~4.5k), VCTK 2.5k, LibriTTS-R 3.0k -> rich real-human pacing anchor!
    caps_and_reps = [(None, 5, 0.30), (2500, 1, 1.0), (3000, 1, 1.0)]
    for idx_m, mp in enumerate(args.manifests):
        if not mp.exists():
            continue
        lines = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
        cap, rep, pace_w = caps_and_reps[min(idx_m, len(caps_and_reps) - 1)]
        if cap is not None:
            lines = lines[:cap]
        for r in lines:
            raw_records.append((r, rep, pace_w))

    dataset_rows = []
    with torch.no_grad():
        for r, rep, pace_w in raw_records:
            ids = text_to_ids(r["text"])
            if len(ids) < 3 or len(ids) > 128 or r["frames"] <= len(ids) + 2 or r["frames"] > 800:
                continue
            d = np.load(r["npz"])
            mel = torch.from_numpy(d["mel"].astype(np.float32)).unsqueeze(0).to(device)
            t_ids = torch.tensor([ids], dtype=torch.long, device=device)
            tok_e = g2a.emb(t_ids).transpose(1, 2)
            tok_mask = torch.ones((1, len(ids)), dtype=torch.bool, device=device)
            lp = aligner(tok_e, mel, tok_mask)
            hard = monotonic_alignment_search(
                lp,
                torch.tensor([mel.shape[2]], device=device),
                torch.tensor([len(ids)], device=device),
            )
            durs = hard.sum(dim=1)[0].cpu().numpy()

            pause = []
            for tid, dur in zip(ids, durs):
                if tid in PAUSE_TOKENS:
                    if dur >= 60:
                        pause.append(4)
                    elif dur >= 35:
                        pause.append(3)
                    elif dur >= 18:
                        pause.append(2)
                    elif dur >= 9:
                        pause.append(1)
                    else:
                        pause.append(0)
                else:
                    pause.append(0)

            speech_durs = np.clip(durs, 1.0, 30.0)
            local_log_tempo = np.clip(np.log(7.5 / speech_durs), -0.6, 0.6)
            kernel = np.ones(5, dtype=np.float32) / 5.0
            smooth_tempo = np.convolve(local_log_tempo, kernel, mode="same").astype(np.float32)

            avd = r.get("avd", [0.0, 0.0, 0.0])
            style = r.get("style", "neutral")
            ev_cls = infer_event_label_v2(r["text"], style)
            event = [0] * len(ids)
            if ev_cls > 0 and len(ids) > 2:
                event[1] = ev_cls
            stutter = [1 if (tid == TOKEN_TO_ID["-"] and style == "hesitate") else 0 for tid in ids]

            row = {
                "ids": ids,
                "pause": pause,
                "tempo": smooth_tempo.tolist(),
                "avd": avd,
                "event": event,
                "stutter": stutter,
                "pace_w": float(pace_w),
            }
            for _ in range(rep):
                dataset_rows.append(row)

    print(f"Prepared {len(dataset_rows)} weighted plain-text training examples for MicroDirector v2.", flush=True)

    def collate_director_v2(batch: list[dict]):
        ids, mask, pause_t, tempo_t, avd_t, event_t, stutter_t = collate_director(batch)
        pw = torch.tensor([x["pace_w"] for x in batch], dtype=torch.float32)
        return ids, mask, pause_t, tempo_t, avd_t, event_t, stutter_t, pw

    loader = DataLoader(DirectorDataset(dataset_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate_director_v2, drop_last=True)

    director = MicroDirector(len(VOCAB)).to(device)
    print(f"MicroDirector v2 (Graph 1) params: {sum(p.numel() for p in director.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(director.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    t0 = time.perf_counter()
    acc = {"loss": 0.0, "avd": 0.0, "tempo": 0.0, "pause": 0.0, "n": 0}

    while step < args.steps:
        for ids, mask, pause_t, tempo_t, avd_t, event_t, stutter_t, pace_w in loader:
            if step >= args.steps:
                break
            ids = ids.to(device)
            mask = mask.to(device)
            pause_t = pause_t.to(device)
            tempo_t = tempo_t.to(device)
            avd_t = avd_t.to(device)
            event_t = event_t.to(device)
            stutter_t = stutter_t.to(device)
            pace_w = pace_w.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ev_p, st_p, pa_p, tm_p, av_p = director(ids)

            m_f = mask.float()
            m_den = m_f.sum().clamp(min=1.0)
            p_f = m_f * pace_w[:, None]
            p_den = p_f.sum().clamp(min=1.0)
            ev_p = ev_p.squeeze(2).float()
            st_p = st_p.squeeze(2).float()
            pa_p = pa_p.squeeze(2).float()
            tm_p = tm_p.squeeze(2).float()
            av_p = av_p.squeeze(2).float()

            l_pause = (F.cross_entropy(pa_p, pause_t, reduction="none") * p_f).sum() / p_den
            l_event = (F.cross_entropy(ev_p, event_t, reduction="none") * m_f).sum() / m_den
            l_stut = (F.cross_entropy(st_p, stutter_t, reduction="none") * m_f).sum() / m_den
            l_tempo = (F.smooth_l1_loss(tm_p, tempo_t, reduction="none") * p_f.unsqueeze(1)).sum() / p_den
            l_avd = (F.smooth_l1_loss(av_p, avd_t, reduction="none") * m_f.unsqueeze(1)).sum() / (m_den * 3.0)

            loss = l_avd * 2.5 + l_tempo * 1.5 + l_pause + 0.5 * l_event + 0.5 * l_stut
            loss.backward()
            torch.nn.utils.clip_grad_norm_(director.parameters(), 3.0)
            opt.step()
            sched.step()

            step += 1
            acc["loss"] += float(loss.item())
            acc["avd"] += float(l_avd.item())
            acc["tempo"] += float(l_tempo.item())
            acc["pause"] += float(l_pause.item())
            acc["n"] += 1

            if step % 350 == 0 or step == 1:
                dt = time.perf_counter() - t0
                n = acc["n"]
                print(
                    f"G1 v2 step {step:4d}/{args.steps} | loss={acc['loss']/n:.4f} | avd={acc['avd']/n:.4f} "
                    f"| tempo={acc['tempo']/n:.4f} | pause={acc['pause']/n:.4f} | {n/max(dt,1e-6):.1f} steps/s",
                    flush=True,
                )
                acc = {"loss": 0.0, "avd": 0.0, "tempo": 0.0, "pause": 0.0, "n": 0}
                t0 = time.perf_counter()

    torch.save({"director": director.state_dict(), "step": step}, args.out_dir / "latest.pt")
    print(f"Saved Graph 1 v2 (MicroDirector) -> {args.out_dir / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
