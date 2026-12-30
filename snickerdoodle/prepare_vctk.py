"""Download & extract CC-BY-4.0 VCTK multi-accent corpus AND annotate continuous voice traits
for both VCTK and existing LibriTTS-R manifests.

All data is 100% commercially clean (CC-BY-4.0).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from snickerdoodle.traits import accent_vector, extract_timbre_traits

VCTK_REPO = "diffunity/cstr-vctk-accents-mini"
VCTK_SHARDS = [f"data/train-{i:05d}-of-00004.parquet" for i in range(4)]


def gentle_audible_floor(wav: np.ndarray, target_min_rms: float = 0.055) -> np.ndarray:
    """Gently lift ultra-quiet studio clips so soft speech stays clear without clipping."""
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-9))
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if 0.005 < rms < target_min_rms and peak > 1e-4:
        gain = min(target_min_rms / rms, 0.92 / peak)
        wav = (wav * gain).astype(np.float32)
    return wav


def _process_vctk_row(args: tuple[str, str, str, str, bytes, str]) -> dict | None:
    utt_id, spk_id, text, accent_raw, audio_bytes, out_dir = args
    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        wav = gentle_audible_floor(resample_to_24k(wav, sr))
        dur = len(wav) / SAMPLE_RATE
        if dur < 1.2 or dur > 12.0 or not text or len(text.strip()) < 4:
            return None
        feats = extract_features_np(wav, use_pyworld=True)
        timbre = extract_timbre_traits(feats["mel"], feats["prosody"], feats["wav"])
        acc = accent_vector(accent_raw)
        traits = np.concatenate([timbre, acc], axis=0).tolist()
        out_path = Path(out_dir) / f"{utt_id}.npz"
        np.savez(
            out_path,
            mel=feats["mel"].astype(np.float16),
            prosody=feats["prosody"].astype(np.float16),
            wav=feats["wav"].astype(np.float32),
        )
        return {
            "id": utt_id,
            "speaker_id": f"vctk_{spk_id}",
            "text": text.strip(),
            "accent": accent_raw,
            "traits": [round(float(x), 4) for x in traits],
            "duration": round(dur, 3),
            "frames": int(feats["mel"].shape[1]),
            "npz": str(out_path),
        }
    except Exception:
        return None


def prepare_vctk(out_dir: Path, workers: int) -> Path:
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    records: list[dict] = []
    for shard in VCTK_SHARDS:
        print(f"Downloading/loading VCTK {shard}...", flush=True)
        pq_path = hf_hub_download(VCTK_REPO, shard, repo_type="dataset")
        t = pq.read_table(pq_path, columns=["audio_id", "text", "accents", "audio"])
        tasks = []
        aids = t["audio_id"].to_pylist()
        txts = t["text"].to_pylist()
        accs = t["accents"].to_pylist()
        auds = t["audio"].to_pylist()
        for aid, txt, acc, aud in zip(aids, txts, accs, auds):
            spk = str(aid).split("_")[0]
            utt_id = f"vctk_{aid}"
            out_path = clips_dir / f"{utt_id}.npz"
            if out_path.exists():
                d = np.load(out_path)
                timbre = extract_timbre_traits(d["mel"], d["prosody"], d["wav"])
                traits = np.concatenate([timbre, accent_vector(str(acc))], axis=0).tolist()
                records.append(
                    {
                        "id": utt_id,
                        "speaker_id": f"vctk_{spk}",
                        "text": str(txt).strip(),
                        "accent": str(acc),
                        "traits": [round(float(x), 4) for x in traits],
                        "duration": round(len(d["wav"]) / SAMPLE_RATE, 3),
                        "frames": int(d["mel"].shape[1]),
                        "npz": str(out_path),
                    }
                )
                continue
            ab = aud["bytes"] if isinstance(aud, dict) else aud
            tasks.append((utt_id, spk, str(txt), str(acc), ab, str(clips_dir)))

        if tasks:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_process_vctk_row, task) for task in tasks]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=Path(shard).name):
                    rec = fut.result()
                    if rec is not None:
                        records.append(rec)

    # Smooth traits per speaker (averages out per-sentence emotion noise to capture true vocal anatomy!)
    by_spk = defaultdict(list)
    for r in records:
        by_spk[r["speaker_id"]].append(np.array(r["traits"], dtype=np.float32))
    spk_mean = {s: np.mean(vs, axis=0) for s, vs in by_spk.items()}
    for r in records:
        r["traits"] = [round(float(x), 4) for x in spk_mean[r["speaker_id"]]]

    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    tot_h = sum(r["duration"] for r in records) / 3600.0
    print(f"VCTK ready: {len(records)} clips ({tot_h:.2f} hrs) | accents: {Counter(r['accent'] for r in records)}", flush=True)
    return manifest_path


def _annotate_libri_one(rec: dict) -> tuple[str, list[float]]:
    d = np.load(rec["npz"])
    timbre = extract_timbre_traits(d["mel"], d["prosody"], d["wav"])
    traits = np.concatenate([timbre, accent_vector("american")], axis=0).tolist()
    return str(rec["speaker_id"]), traits


def annotate_libritts_traits(manifest_in: Path, manifest_out: Path, workers: int) -> Path:
    """Compute speaker-averaged continuous 12-dim voice traits for all 14,063 LibriTTS-R clips."""
    recs = [json.loads(l) for l in open(manifest_in, encoding="utf-8") if l.strip()]
    # Sample up to 25 utterances per speaker to compute rock-solid speaker vocal anatomy in ~5 seconds!
    by_spk = defaultdict(list)
    for r in recs:
        by_spk[str(r["speaker_id"])].append(r)
    sample_recs = []
    for spk, arr in by_spk.items():
        sample_recs.extend(arr[:25])

    spk_traits = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_annotate_libri_one, r) for r in sample_recs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Computing LibriTTS-R speaker traits"):
            spk, tr = fut.result()
            spk_traits[spk].append(np.array(tr, dtype=np.float32))

    spk_mean = {s: [round(float(x), 4) for x in np.mean(vs, axis=0)] for s, vs in spk_traits.items()}
    with open(manifest_out, "w", encoding="utf-8") as f:
        for r in recs:
            r["accent"] = "american"
            r["traits"] = spk_mean[str(r["speaker_id"])]
            f.write(json.dumps(r) + "\n")
    print(f"Annotated {len(recs)} LibriTTS-R utterances across {len(spk_mean)} speakers -> {manifest_out}", flush=True)
    return manifest_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vctk-dir", type=Path, default=Path("data/vctk_24k"))
    ap.add_argument("--libri-in", type=Path, default=Path("data/libritts_r_24k/train_manifest.jsonl"))
    ap.add_argument("--libri-out", type=Path, default=Path("data/libritts_r_24k/train_manifest_traits.jsonl"))
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()

    prepare_vctk(args.vctk_dir, args.workers)
    annotate_libritts_traits(args.libri_in, args.libri_out, args.workers)


if __name__ == "__main__":
    main()
