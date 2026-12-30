"""Snickerdoodle v3 Hero-Anchored Expressive Conversational Data Engine (Apache-2.0 VoxCPM2).

Prioritizes 100% genuine human naturalness & expressivity FIRST while preserving multi-voice capability:
- 70% (490 clips) reference-cloned from our Hero real studio human (CC-BY-4.0 LibriTTS-R Speaker 1116)
  so sighs, pauses, slowdowns, subtle chuckles (ZERO literal 'haha'!), rising ? questions, and punchy !
  exclamations have dense, consistent, deeply human naturalness!
- 30% (210 clips) reference-cloned across 4 diverse real studio humans (deep gravelly US male,
  crisp British female, baritone British male, warm Scottish male) so voice sliders & accents stay alive.
- Gentle loudness floor so soft under-the-breath words after sighs remain clearly audible.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf

from snickerdoodle.features import SAMPLE_RATE, extract_features_np, resample_to_24k
from snickerdoodle.generate_expressive import analyze_expressive_acoustics
from snickerdoodle.generate_expressive_v2 import STYLES_V2, build_clean_v2_prompts
from snickerdoodle.prepare_vctk import gentle_audible_floor

# 5 verified CC-BY-4.0 real studio human anchor speakers: (speaker_id, accent, source_npz, share_weight)
# 70% Hero Speaker 1116 + 30% diverse real studio human voices!
HUMAN_ANCHORS: list[tuple[str, str, str, int]] = [
    ("1116", "american", "data/libritts_r_24k/train/1116_137572_000030_000000.npz", 14),
    ("60", "american", "data/libritts_r_24k/train/60_121082_000052_000001.npz", 2),
    ("vctk_p276", "british", "data/vctk_24k/clips/vctk_p276_252_mic2.npz", 2),
    ("vctk_p256", "british", "data/vctk_24k/clips/vctk_p256_223_mic2.npz", 1),
    ("vctk_p237", "scottish_irish", "data/vctk_24k/clips/vctk_p237_345_mic2.npz", 1),
]


def load_speaker_trait_table() -> dict[str, list[float]]:
    table: dict[str, list[float]] = {}
    for mp in (Path("data/libritts_r_24k/train_manifest_traits.jsonl"), Path("data/vctk_24k/manifest.jsonl")):
        if not mp.exists():
            continue
        for line in open(mp, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            spk = str(r["speaker_id"])
            if spk not in table and "traits" in r:
                table[spk] = r["traits"]
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libritts-manifest", type=Path, default=Path("data/libritts_r_24k/train_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/expressive_v3"))
    ap.add_argument("--count", type=int, default=700)
    ap.add_argument("--timesteps", type=int, default=7)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir = args.out_dir / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.jsonl"

    trait_table = load_speaker_trait_table()
    # Export 24 kHz reference wavs for each real human anchor speaker
    anchor_pool: list[tuple[str, str, Path, list[float]]] = []
    for spk_id, acc, npz_str, weight in HUMAN_ANCHORS:
        ref_wav = anchors_dir / f"ref_{spk_id}.wav"
        if not ref_wav.exists():
            d = np.load(npz_str)
            sf.write(ref_wav, d["wav"].astype(np.float32), SAMPLE_RATE)
        tr = trait_table[spk_id]
        for _ in range(weight):
            anchor_pool.append((spk_id, acc, ref_wav, tr))

    prompts = build_clean_v2_prompts(args.libritts_manifest, target_count=args.count, seed=3030)
    print(
        f"Prepared {len(prompts)} pure plain-English prompts (70% Hero spk 1116 + 30% 4 real human anchors).",
        flush=True,
    )

    done: dict[str, dict] = {}
    if manifest_path.exists():
        for line in open(manifest_path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    print(f"Resuming: {len(done)}/{len(prompts)} already generated.", flush=True)
    if len(done) >= len(prompts):
        return

    from voxcpm import VoxCPM

    print("Loading openbmb/VoxCPM2 (Apache 2.0 Reference-Cloned mode) on Radeon 8060S...", flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)

    t_start = time.perf_counter()
    new_audio_sec = 0.0
    gen_now = 0

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for i, item in enumerate(prompts):
            utt_id = f"v3expr_{i:05d}"
            if utt_id in done:
                continue
            plain_text = item["text"]
            style = item["style"]
            style_dir, avd = STYLES_V2[style]
            spk_id, acc_key, ref_wav, traits = anchor_pool[i % len(anchor_pool)]

            # Real human reference cloning + pure delivery style direction (stripped from saved text!)
            teacher_prompt = f"({style_dir}) {plain_text}"

            try:
                wav48 = model.generate(
                    text=teacher_prompt,
                    reference_wav_path=str(ref_wav),
                    cfg_value=2.0,
                    inference_timesteps=args.timesteps,
                    retry_badcase=True,
                    retry_badcase_max_times=2,
                )
                wav24 = gentle_audible_floor(resample_to_24k(wav48, 48000), target_min_rms=0.068)
                dur = len(wav24) / SAMPLE_RATE
                if dur < 0.8 or dur > 13.5 or np.isnan(wav24).any():
                    continue

                feats = extract_features_np(wav24, use_pyworld=True)
                npz_path = clips_dir / f"{utt_id}.npz"
                np.savez(
                    npz_path,
                    mel=feats["mel"].astype(np.float16),
                    prosody=feats["prosody"].astype(np.float16),
                    wav=feats["wav"].astype(np.float32),
                )
                stats = analyze_expressive_acoustics(feats["prosody"], plain_text)
                rec = {
                    "id": utt_id,
                    "speaker_id": spk_id,
                    "text": plain_text,  # PURE PLAIN ENGLISH — zero markup, zero literal 'haha'!
                    "style": style,
                    "accent": acc_key,
                    "avd": list(avd),
                    "traits": traits,
                    "duration": round(dur, 3),
                    "frames": int(feats["mel"].shape[1]),
                    "npz": str(npz_path),
                    **stats,
                }
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                done[utt_id] = rec
                new_audio_sec += dur
                gen_now += 1

                if i < 8:
                    sf.write(args.out_dir / f"preview_{i:02d}_{spk_id}_{style}.wav", wav24, SAMPLE_RATE)

                if gen_now % 25 == 0 or gen_now <= 3:
                    elapsed = time.perf_counter() - t_start
                    rate = gen_now / max(elapsed, 1e-6)
                    rem = len(prompts) - len(done)
                    eta_min = (rem / max(rate, 1e-6)) / 60.0
                    tot_h = sum(r["duration"] for r in done.values()) / 3600.0
                    print(
                        f"[{len(done):4d}/{len(prompts)}] {tot_h:.2f}h | spk={spk_id:9s} | {style:18s} "
                        f"| wps={stats['words_per_sec']:.1f} | end_f0={stats['end_f0_slope']:+.2f} "
                        f"| {new_audio_sec/max(elapsed,1e-6):.2f}x RT | ETA {eta_min:.1f} min",
                        flush=True,
                    )
            except Exception as e:
                print(f"[WARN] Skipped {utt_id}: {e}", flush=True)

    tot_h = sum(r["duration"] for r in done.values()) / 3600.0
    print(f"v3 Hero-anchored expressive corpus complete: {len(done)} clips ({tot_h:.2f} hrs) -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
