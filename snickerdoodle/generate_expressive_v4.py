"""Generate ~600 Pure Single-Voice LJSpeech-Cloned Expressive Clips (Apache-2.0 VoxCPM2).

Uses a real studio LJSpeech clip (CC0) as the voice reference + pure plain-English prompts across
all 12 expressive styles (sighs, rising ? questions, punchy ! excitement, warm subtle amusement,
hesitations, soft whispers, etc. — ZERO literal 'haha'/'sigh' markup!).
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


def pick_clean_ljspeech_ref(lj_manifest: Path, out_wav: Path) -> Path:
    """Select a crisp, median-pitch, ~5-6s real studio LJSpeech clip as the exact voice anchor."""
    if out_wav.exists():
        return out_wav
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in open(lj_manifest, encoding="utf-8") if l.strip()]
    # Prefer LJ001-LJ005 clean declarative sentences around 5.0-6.5s
    cands = [r for r in recs if 5.0 <= r["duration"] <= 6.5 and not r["text"].endswith("?")]
    chosen = cands[10] if len(cands) > 10 else recs[0]
    d = np.load(chosen["npz"])
    sf.write(out_wav, d["wav"].astype(np.float32), SAMPLE_RATE)
    print(f"Selected LJSpeech reference anchor: {chosen['id']} ({chosen['duration']:.2f}s) -> {out_wav}", flush=True)
    return out_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lj-manifest", type=Path, default=Path("data/ljspeech_24k/train_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/expressive_v4_lj"))
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--timesteps", type=int, default=7)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.jsonl"

    ref_wav = pick_clean_ljspeech_ref(args.lj_manifest, args.out_dir / "ref_ljspeech.wav")
    prompts = build_clean_v2_prompts(args.lj_manifest, target_count=args.count, seed=4040)
    print(f"Prepared {len(prompts)} pure plain-English LJSpeech-cloned expressive prompts.", flush=True)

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
            utt_id = f"v4lj_{i:05d}"
            if utt_id in done:
                continue
            plain_text = item["text"]
            style = item["style"]
            style_dir, avd = STYLES_V2[style]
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
                if dur < 0.8 or dur > 11.5 or np.isnan(wav24).any():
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
                    "speaker_id": "lj",
                    "text": plain_text,
                    "style": style,
                    "avd": list(avd),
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

                if i < 6:
                    sf.write(args.out_dir / f"preview_{i:02d}_{style}.wav", wav24, SAMPLE_RATE)

                if gen_now % 25 == 0 or gen_now <= 3:
                    elapsed = time.perf_counter() - t_start
                    rate = gen_now / max(elapsed, 1e-6)
                    rem = len(prompts) - len(done)
                    eta_min = (rem / max(rate, 1e-6)) / 60.0
                    tot_h = sum(r["duration"] for r in done.values()) / 3600.0
                    print(
                        f"[{len(done):4d}/{len(prompts)}] {tot_h:.2f}h | {style:18s} "
                        f"| wps={stats['words_per_sec']:.1f} | end_f0={stats['end_f0_slope']:+.2f} "
                        f"| {new_audio_sec/max(elapsed,1e-6):.2f}x RT | ETA {eta_min:.1f} min",
                        flush=True,
                    )
            except Exception as e:
                print(f"[WARN] Skipped {utt_id}: {e}", flush=True)

    tot_h = sum(r["duration"] for r in done.values()) / 3600.0
    print(f"v4 LJSpeech expressive corpus complete: {len(done)} clips ({tot_h:.2f} hrs) -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
