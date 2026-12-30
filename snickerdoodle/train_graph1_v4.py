"""Train Snickerdoodle Graph 1 v4 (MicroDirector for Single-Voice 24h LJSpeech + Expressive v4)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from snickerdoodle.align import AlignmentEncoder, monotonic_alignment_search
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import MicroDirector
from snickerdoodle.models_v4 import TextProsodyEncoderV4
from snickerdoodle.train_graph1 import DirectorDataset, PAUSE_TOKENS, collate_director
from snickerdoodle.train_graph1_v2 import infer_event_label_v2
from snickerdoodle.vocab import TOKEN_TO_ID, VOCAB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v4/best.pt"))
    ap.add_argument("--lj-manifest", type=Path, default=Path("data/ljspeech_24k/train_manifest.jsonl"))
    ap.add_argument("--expr-manifest", type=Path, default=Path("data/expressive_v4_lj/manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/graph1_v4"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Extracting MAS timing/pause/tempo labels for Graph 1 v4 (LJSpeech MicroDirector)...", flush=True)

    g2_ck = torch.load(args.g2_ckpt, map_location=device, weights_only=False)
    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.0).to(device).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    aligner = AlignmentEncoder(tok_dim=g2a.dim, mel_dim=80).to(device).eval()
    aligner.load_state_dict(g2_ck["aligner"])

    raw_records = []
    if args.expr_manifest.exists():
        for l in open(args.expr_manifest, encoding="utf-8"):
            if l.strip():
                raw_records.append((json.loads(l), 6, True))
    lj_lines = [json.loads(l) for l in open(args.lj_manifest, encoding="utf-8") if l.strip()]
    for r in lj_lines[:3500]:
        raw_records.append((r, 1, False))

    dataset_rows = []
    with torch.no_grad():
        for r, rep, is_expr in raw_records:
            ids = text_to_ids(r["text"])
            if len(ids) < 3 or len(ids) > 128 or r["frames"] <= len(ids) + 2 or r["frames"] > 624:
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
                    if dur >= 50:
                        pause.append(4)
                    elif dur >= 28:
                        pause.append(3)
                    elif dur >= 15:
                        pause.append(2)
                    elif dur >= 8:
                        pause.append(1)
                    else:
                        pause.append(0)
                else:
                    pause.append(0)

            # Match train_graph2_v4.py's smooth utterance-level log_tempo (ZERO per-token oscillation!)
            wps = float(r.get("words_per_sec", 2.8))
            lt = float(np.clip(np.log(max(wps, 0.7) / 2.8), -0.65, 0.65)) if is_expr else 0.0
            smooth_tempo = [lt] * len(ids)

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
                "tempo": smooth_tempo,
                "avd": avd,
                "event": event,
                "stutter": stutter,
            }
            for _ in range(rep):
                dataset_rows.append(row)

    print(f"Prepared {len(dataset_rows)} weighted plain-text examples for MicroDirector v4.", flush=True)
    loader = DataLoader(DirectorDataset(dataset_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate_director, drop_last=True)

    director = MicroDirector(len(VOCAB)).to(device)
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
            denom = m_f.sum().clamp(min=1.0)
            l_pa = (F.cross_entropy(pa_p.squeeze(2).float(), pause_t, reduction="none") * m_f).sum() / denom
            l_ev = (F.cross_entropy(ev_p.squeeze(2).float(), event_t, reduction="none") * m_f).sum() / denom
            l_st = (F.cross_entropy(st_p.squeeze(2).float(), stutter_t, reduction="none") * m_f).sum() / denom
            l_tm = (F.smooth_l1_loss(tm_p.squeeze(2).float(), tempo_t, reduction="none") * m_f.unsqueeze(1)).sum() / denom
            l_av = (F.smooth_l1_loss(av_p.squeeze(2).float(), avd_t, reduction="none") * m_f.unsqueeze(1)).sum() / (denom * 3.0)

            loss = l_pa + 0.5 * l_ev + 0.5 * l_st + 2.0 * l_tm + 2.5 * l_av
            loss.backward()
            torch.nn.utils.clip_grad_norm_(director.parameters(), 2.0)
            opt.step()
            sched.step()

            acc["loss"] += float(loss.item())
            acc["avd"] += float(l_av.item())
            acc["tempo"] += float(l_tm.item())
            acc["pause"] += float(l_pa.item())
            acc["n"] += 1
            step += 1

            if step % 500 == 0 or step == args.steps:
                n = acc["n"]
                print(
                    f"step {step:4d}/{args.steps} | loss={acc['loss']/n:.4f} avd={acc['avd']/n:.4f} "
                    f"tempo={acc['tempo']/n:.4f} pause={acc['pause']/n:.4f} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
                acc = {"loss": 0.0, "avd": 0.0, "tempo": 0.0, "pause": 0.0, "n": 0}

    torch.save({"model": director.state_dict(), "step": step}, args.out_dir / "latest.pt")
    print(f"Saved checkpoints/graph1_v4/latest.pt in {time.perf_counter()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
