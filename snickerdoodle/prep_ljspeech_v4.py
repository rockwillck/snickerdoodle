"""Download and preprocess LJSpeech-1.1 (24 hrs, 13,100 studio clips, CC0 Public Domain) -> data/ljspeech_24k/.

Extracts exact 24 kHz 100 Hz (hop=240, n_fft=1024) 80-bin log-mel + 4-ch prosody + waveform
using multiprocessing across all CPU cores. Holds out 250 unseen validation clips.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import tarfile
import time
import urllib.request

import numpy as np
import soundfile as sf
from tqdm import tqdm

from snickerdoodle.features import SAMPLE_RATE, extract_features_np, resample_to_24k

LJSPEECH_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"


def _process_one(args_tuple: tuple[str, str, str, str]) -> dict | None:
    clip_id, wav_path, norm_text, out_npz_str = args_tuple
    out_npz = Path(out_npz_str)
    try:
        wav_raw, orig_sr = sf.read(wav_path, dtype="float32")
        wav = resample_to_24k(wav_raw, orig_sr)
        dur = len(wav) / SAMPLE_RATE
        if dur < 0.8 or dur > 11.5:
            return None
        if not out_npz.exists():
            feats = extract_features_np(wav, use_pyworld=True)
            np.savez_compressed(
                out_npz,
                mel=feats["mel"].astype(np.float16),
                prosody=feats["prosody"].astype(np.float16),
                wav=wav.astype(np.float32),
            )
            frames = int(feats["mel"].shape[1])
        else:
            d = np.load(out_npz)
            frames = int(d["mel"].shape[1])
        return {
            "id": clip_id,
            "speaker_id": "lj",
            "text": norm_text.strip(),
            "duration": round(dur, 3),
            "frames": frames,
            "npz": str(out_npz),
        }
    except Exception:
        return None


def download_ljspeech(raw_dir: Path) -> Path:
    extracted = raw_dir / "LJSpeech-1.1"
    if (extracted / "metadata.csv").exists():
        print(f"Found existing LJSpeech-1.1 at {extracted}", flush=True)
        return extracted

    raw_dir.mkdir(parents=True, exist_ok=True)
    tar_path = raw_dir / "LJSpeech-1.1.tar.bz2"
    if not tar_path.exists() or tar_path.stat().st_size < 2_500_000_000:
        print(f"Downloading LJSpeech-1.1 (2.6 GB, CC0 Public Domain) from {LJSPEECH_URL}...", flush=True)
        t0 = time.perf_counter()

        def _hook(blocks, bsize, total):
            done = blocks * bsize
            if total > 0 and blocks % 4000 == 0:
                mb = done / 1e6
                tot_mb = total / 1e6
                spd = mb / max(time.perf_counter() - t0, 1e-3)
                print(f"  {mb:6.1f} / {tot_mb:6.1f} MB ({100*done/total:4.1f}%, {spd:5.1f} MB/s)", flush=True)

        urllib.request.urlretrieve(LJSPEECH_URL, tar_path, reporthook=_hook)
        print(f"Download complete in {time.perf_counter()-t0:.1f}s!", flush=True)

    print(f"Extracting {tar_path}...", flush=True)
    t0 = time.perf_counter()
    with tarfile.open(tar_path, "r:bz2") as tf:
        tf.extractall(raw_dir)
    print(f"Extracted in {time.perf_counter()-t0:.1f}s!", flush=True)
    return extracted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw_ljspeech"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/ljspeech_24k"))
    ap.add_argument("--val-count", type=int, default=250)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    args = ap.parse_args()

    extracted = download_ljspeech(args.raw_dir)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    with open(extracted / "metadata.csv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        for row in reader:
            if len(row) < 3:
                continue
            cid, _, norm_txt = row[0].strip(), row[1].strip(), row[2].strip()
            wp = extracted / "wavs" / f"{cid}.wav"
            if wp.exists() and norm_txt:
                tasks.append((cid, str(wp), norm_txt, str(clips_dir / f"{cid}.npz")))

    print(f"Extracting 24 kHz mel + prosody for {len(tasks)} LJSpeech clips across {args.workers} CPU workers...", flush=True)
    t0 = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in tqdm(ex.map(_process_one, tasks, chunksize=32), total=len(tasks)):
            if res is not None:
                records.append(res)

    records.sort(key=lambda r: r["id"])
    rng = random.Random(42)
    val_ids = set(r["id"] for r in rng.sample(records, min(args.val_count, len(records) // 20)))
    train_recs = [r for r in records if r["id"] not in val_ids]
    val_recs = [r for r in records if r["id"] in val_ids]

    train_m = args.out_dir / "train_manifest.jsonl"
    val_m = args.out_dir / "val_manifest.jsonl"
    with open(train_m, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r) + "\n")
    with open(val_m, "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(json.dumps(r) + "\n")

    tot_hrs = sum(r["duration"] for r in records) / 3600.0
    print(
        f"Done in {time.perf_counter()-t0:.1f}s! {len(train_recs)} train + {len(val_recs)} val clips ({tot_hrs:.2f} hrs) -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
