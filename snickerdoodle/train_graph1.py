"""Train Snickerdoodle Graph 1 (MicroDirector — 100% NPU-native Plain-Text Expressivity Planner).

Takes PURE PLAIN ENGLISH TEXT (no user paralinguistic markup) and learns from aligned
real + expressive audio to automatically predict per-token:
- Pause duration buckets (none / 100 / 250 / 500 / 900 ms) from actual acoustic silence durations
- Local tempo multiplier (speed up / slow down) from actual MAS phoneme durations
- Continuous expressivity trajectory (arousal, valence, dominance)
- Paralinguistic event & stutter cues directly from plain-text context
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from snickerdoodle.align import AlignmentEncoder, monotonic_alignment_search
from snickerdoodle.g2p import text_to_ids, text_to_tokens
from snickerdoodle.models import MicroDirector, TextProsodyEncoder
from snickerdoodle.vocab import PAD_ID, SP_ID, TOKEN_TO_ID, VOCAB

PAUSE_TOKENS = {SP_ID, TOKEN_TO_ID[","], TOKEN_TO_ID["."], TOKEN_TO_ID["!"], TOKEN_TO_ID["?"], TOKEN_TO_ID["-"], TOKEN_TO_ID[";"], TOKEN_TO_ID[":"]}


def infer_event_label(text: str, style: str) -> int:
    """Map plain-text + acoustic style into internal paralinguistic event class (0=none, 1..16)."""
    low = text.lower()
    if style == "laugh" or any(w in low for w in ("haha", "hehe", "hilarious", "laughing")):
        return 4  # chuckle/laugh
    if style == "sigh" or any(w in low for w in ("ugh", "whew", "sigh", "deep breath")):
        return 7  # sigh/breath
    if style == "hesitate" or re.search(r"\b(um|uh|hmm)\b", low) or re.search(r"\b[a-z]-[a-z]", low):
        return 11  # hesitate/stutter
    if style == "whisper" or "shh" in low or "psst" in low:
        return 1  # breathy/whisper
    return 0


class DirectorDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        return self.records[idx]


def collate_director(batch: list[dict]):
    B = len(batch)
    max_t = ((max(len(x["ids"]) for x in batch) + 31) // 32) * 32
    ids = torch.full((B, max_t), PAD_ID, dtype=torch.long)
    mask = torch.zeros((B, max_t), dtype=torch.bool)
    pause_tgt = torch.zeros((B, max_t), dtype=torch.long)
    tempo_tgt = torch.zeros((B, 1, max_t), dtype=torch.float32)
    avd_tgt = torch.zeros((B, 3, max_t), dtype=torch.float32)
    event_tgt = torch.zeros((B, max_t), dtype=torch.long)
    stutter_tgt = torch.zeros((B, max_t), dtype=torch.long)

    for i, x in enumerate(batch):
        t = len(x["ids"])
        ids[i, :t] = torch.tensor(x["ids"], dtype=torch.long)
        mask[i, :t] = True
        pause_tgt[i, :t] = torch.tensor(x["pause"], dtype=torch.long)
        tempo_tgt[i, 0, :t] = torch.tensor(x["tempo"], dtype=torch.float32)
        avd_tgt[i, :, :t] = torch.tensor(x["avd"], dtype=torch.float32).unsqueeze(-1)
        event_tgt[i, :t] = torch.tensor(x["event"], dtype=torch.long)
        stutter_tgt[i, :t] = torch.tensor(x["stutter"], dtype=torch.long)

    return ids, mask, pause_tgt, tempo_tgt, avd_tgt, event_tgt, stutter_tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v1/latest.pt"))
    ap.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[Path("data/expressive_voxcpm2/manifest.jsonl"), Path("data/libritts_r_24k/train_manifest.jsonl")],
    )
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph1_v1"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting automatic MAS timing/pause/tempo labels for Graph 1 (MicroDirector)...", flush=True)

    g2_ckpt = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    num_spks = g2_ckpt["g2a"]["spk_emb.weight"].shape[0]
    g2a = TextProsodyEncoder(len(VOCAB), num_speakers=num_spks).to(device).eval()
    g2a.load_state_dict(g2_ckpt["g2a"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(g2_ckpt["aligner"])

    raw_records = []
    # Upsample expressive manifest 5x so MicroDirector learns rich expressive cues strongly
    for idx_m, mp in enumerate(args.manifests):
        if not mp.exists():
            continue
        lines = [json.loads(l) for l in open(mp, encoding="utf-8") if l.strip()]
        if idx_m == 1:
            lines = lines[:2500]  # balanced neutral read speech anchor
        for r in lines:
            raw_records.append((r, 5 if idx_m == 0 else 1))

    # Extract per-token real durations via MAS to derive real pause & tempo targets!
    dataset_rows = []
    with torch.no_grad():
        for r, rep in raw_records:
            ids = text_to_ids(r["text"])
            if len(ids) < 3 or len(ids) > 128 or r["frames"] <= len(ids) + 2 or r["frames"] > 800:
                continue
            d = np.load(r["npz"])
            mel = torch.from_numpy(d["mel"].astype(np.float32)).unsqueeze(0).to(device)  # [1, 80, T_m]
            t_ids = torch.tensor([ids], dtype=torch.long, device=device)
            tok_e = g2a.emb(t_ids).transpose(1, 2)  # [1, 256, T_tok]
            tok_mask = torch.ones((1, len(ids)), dtype=torch.bool, device=device)
            lp = aligner(tok_e, mel, tok_mask)
            hard = monotonic_alignment_search(
                lp,
                torch.tensor([mel.shape[2]], device=device),
                torch.tensor([len(ids)], device=device),
            )
            durs = hard.sum(dim=1)[0].cpu().numpy()  # [T_tok]

            # Derive pause bucket per token from real aligned durations on space/punctuation slots
            pause = []
            for tid, dur in zip(ids, durs):
                if tid in PAUSE_TOKENS:
                    if dur >= 60:
                        pause.append(4)  # ~900ms
                    elif dur >= 35:
                        pause.append(3)  # ~500ms
                    elif dur >= 18:
                        pause.append(2)  # ~250ms
                    elif dur >= 9:
                        pause.append(1)  # ~100ms
                    else:
                        pause.append(0)
                else:
                    pause.append(0)

            # Derive utterance + local smoothed log-tempo delta (positive = faster, negative = slower)
            # Average phoneme duration ~ 7.5 frames (75 ms)
            speech_durs = np.clip(durs, 1.0, 30.0)
            local_log_tempo = np.clip(np.log(7.5 / speech_durs), -0.6, 0.6)
            # Smooth locally with 5-token moving average
            kernel = np.ones(5, dtype=np.float32) / 5.0
            smooth_tempo = np.convolve(local_log_tempo, kernel, mode="same").astype(np.float32)

            avd = r.get("avd", [0.0, 0.0, 0.0])
            style = r.get("style", "neutral")
            ev_cls = infer_event_label(r["text"], style)
            event = [0] * len(ids)
            if ev_cls > 0 and len(ids) > 2:
                event[1] = ev_cls  # cue near utterance onset / break
            stutter = [1 if (tid == TOKEN_TO_ID["-"] and style == "hesitate") else 0 for tid in ids]

            row = {
                "ids": ids,
                "pause": pause,
                "tempo": smooth_tempo.tolist(),
                "avd": avd,
                "event": event,
                "stutter": stutter,
            }
            for _ in range(rep):
                dataset_rows.append(row)

    print(f"Prepared {len(dataset_rows)} weighted plain-text training examples for MicroDirector.", flush=True)
    loader = DataLoader(DirectorDataset(dataset_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate_director, drop_last=True)

    director = MicroDirector(len(VOCAB)).to(device)
    print(f"MicroDirector (Graph 1) params: {sum(p.numel() for p in director.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(director.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    t0 = time.perf_counter()
    acc = {"loss": 0.0, "avd": 0.0, "tempo": 0.0, "pause": 0.0, "n": 0}

    while step < args.steps:
        for ids, mask, pause_t, tempo_t, avd_t, event_t, stutter_t in loader:
            if step >= args.steps:
                break
            ids = ids.to(device)
            mask = mask.to(device)
            pause_t = pause_t.to(device)
            tempo_t = tempo_t.to(device)
            avd_t = avd_t.to(device)
            event_t = event_t.to(device)
            stutter_t = stutter_t.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ev_p, st_p, pa_p, tm_p, av_p = director(ids)

            m_f = mask.float()
            m_den = m_f.sum().clamp(min=1.0)
            ev_p = ev_p.squeeze(2).float()
            st_p = st_p.squeeze(2).float()
            pa_p = pa_p.squeeze(2).float()
            tm_p = tm_p.squeeze(2).float()
            av_p = av_p.squeeze(2).float()

            l_pause = (F.cross_entropy(pa_p, pause_t, reduction="none") * m_f).sum() / m_den
            l_event = (F.cross_entropy(ev_p, event_t, reduction="none") * m_f).sum() / m_den
            l_stut = (F.cross_entropy(st_p, stutter_t, reduction="none") * m_f).sum() / m_den
            l_tempo = (F.smooth_l1_loss(tm_p, tempo_t, reduction="none") * m_f.unsqueeze(1)).sum() / m_den
            l_avd = (F.smooth_l1_loss(av_p, avd_t, reduction="none") * m_f.unsqueeze(1)).sum() / (m_den * 3.0)

            loss = l_avd * 2.0 + l_tempo * 1.5 + l_pause + 0.5 * l_event + 0.5 * l_stut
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

            if step % 300 == 0 or step == 1:
                dt = time.perf_counter() - t0
                n = acc["n"]
                print(
                    f"G1 step {step:4d}/{args.steps} | loss={acc['loss']/n:.4f} | avd={acc['avd']/n:.4f} "
                    f"| tempo={acc['tempo']/n:.4f} | pause={acc['pause']/n:.4f} | {n/max(dt,1e-6):.1f} steps/s",
                    flush=True,
                )
                acc = {"loss": 0.0, "avd": 0.0, "tempo": 0.0, "pause": 0.0, "n": 0}
                t0 = time.perf_counter()

    torch.save({"director": director.state_dict(), "step": step}, args.out_dir / "latest.pt")
    print(f"Saved Graph 1 (MicroDirector) checkpoint -> {args.out_dir / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
