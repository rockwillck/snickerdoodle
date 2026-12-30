"""Download and preprocess commercially clean CC-BY-4.0 LibriTTS-R shards for Snickerdoodle.

Extracts 24 kHz mono audio, 100 Hz 80-bin log-mel, and 4-channel WORLD prosody
(log-F0, voiced flag, log-energy, D4C aperiodicity) across multiple CPU workers.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

from snickerdoodle.features import SAMPLE_RATE, extract_features_np, resample_to_24k

REPO_ID = "parler-tts/libritts_r_filtered"


def _process_one(args: tuple[str, str, str, bytes, str, float, float]) -> dict | None:
    utt_id, speaker_id, text, audio_bytes, out_dir, min_sec, max_sec = args
    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        wav = resample_to_24k(wav, sr)
        dur = len(wav) / SAMPLE_RATE
        if dur < min_sec or dur > max_sec:
            return None
        feats = extract_features_np(wav, use_pyworld=True)
        out_path = Path(out_dir) / f"{utt_id}.npz"
        np.savez(
            out_path,
            mel=feats["mel"].astype(np.float16),
            prosody=feats["prosody"].astype(np.float16),
            wav=feats["wav"].astype(np.float32),
        )
        return {
            "id": utt_id,
            "speaker_id": str(speaker_id),
            "text": text,
            "duration": round(dur, 3),
            "frames": int(feats["mel"].shape[1]),
            "npz": str(out_path),
        }
    except Exception:
        return None


def process_shards(
    shard_names: list[str],
    out_dir: Path,
    manifest_path: Path,
    max_utts: int | None,
    workers: int,
    min_sec: float,
    max_sec: float,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for shard in shard_names:
        print(f"Downloading/loading {shard}...", flush=True)
        pq_path = hf_hub_download(REPO_ID, shard, repo_type="dataset")
        table = pq.read_table(pq_path, columns=["id", "speaker_id", "text_normalized", "audio"])
        n_rows = table.num_rows
        if max_utts is not None:
            remaining = max_utts - len(records)
            if remaining <= 0:
                break
            n_rows = min(n_rows, remaining)

        tasks = []
        ids = table["id"].to_pylist()[:n_rows]
        spks = table["speaker_id"].to_pylist()[:n_rows]
        texts = table["text_normalized"].to_pylist()[:n_rows]
        audios = table["audio"].to_pylist()[:n_rows]

        for utt_id, spk, txt, aud in zip(ids, spks, texts, audios):
            out_path = out_dir / f"{utt_id}.npz"
            if out_path.exists():
                # Skip already-extracted utterance
                d = np.load(out_path)
                records.append(
                    {
                        "id": utt_id,
                        "speaker_id": str(spk),
                        "text": txt,
                        "duration": round(len(d["wav"]) / SAMPLE_RATE, 3),
                        "frames": int(d["mel"].shape[1]),
                        "npz": str(out_path),
                    }
                )
                continue
            audio_bytes = aud["bytes"] if isinstance(aud, dict) else aud
            tasks.append((utt_id, str(spk), txt, audio_bytes, str(out_dir), min_sec, max_sec))

        if tasks:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_process_one, t) for t in tasks]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=Path(shard).name):
                    rec = fut.result()
                    if rec is not None:
                        records.append(rec)

    total_hrs = sum(r["duration"] for r in records) / 3600.0
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} utterances ({total_hrs:.2f} hrs) -> {manifest_path}", flush=True)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/libritts_r_24k"))
    ap.add_argument("--train-shards", type=int, default=2, help="Number of train.clean.100 shards (18 total = ~54h)")
    ap.add_argument("--val-utts", type=int, default=120, help="Validation utterances from dev.clean-00000")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--min-sec", type=float, default=1.5)
    ap.add_argument("--max-sec", type=float, default=12.0)
    args = ap.parse_args()

    train_shards = [f"clean/train.clean.100-{i:05d}-of-00018.parquet" for i in range(args.train_shards)]
    val_shards = ["clean/dev.clean-00000-of-00004.parquet"]

    process_shards(
        val_shards,
        args.data_dir / "val",
        args.data_dir / "val_manifest.jsonl",
        max_utts=args.val_utts,
        workers=args.workers,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
    )
    process_shards(
        train_shards,
        args.data_dir / "train",
        args.data_dir / "train_manifest.jsonl",
        max_utts=None,
        workers=args.workers,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
    )


if __name__ == "__main__":
    main()
