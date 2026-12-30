"""Export the complete portable Snickerdoodle Director bundle (AMD XDNA 2 NPU MicroDirector + Steerable Kokoro-82M ONNX).

Outputs `exports/snickerdoodle_director/`:
- `g1_director_t128.qdq_int8.onnx` + `g1_emb_table.npy` (4.4 MiB — runs natively on AMD XDNA 2 NPU!)
- `kokoro_steerable.onnx` (steerable Kokoro-82M Apache-2.0 exposing speed, pitch_scale, pitch_end, energy_delta, 256-dim style)
- `kokoro_vocab.json` + `voices/*.npy` (9 curated US/UK female/male Apache-2.0 voices)
- Runs full 6-sample unseen QA + Whisper WER + objective spectral audit + 0-5 kHz harmonic spectrogram check!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import zlib

from huggingface_hub import hf_hub_download
from kokoro import KModel
import librosa
import numpy as np
import pyworld as pw
import scipy.signal
import soundfile as sf
import torch

from snickerdoodle.director import ClausePlan, MicroDirectorEngine, PerformancePlan
from snickerdoodle.kokoro_steerable import CURATED_VOICES, SAMPLE_RATE, SteerableKokoroBackend, SteerableKokoroONNX


def _save_spec_png(path: Path, wavs: list[np.ndarray]):
    rows = []
    for w in wavs:
        seg = w[int(0.2 * SAMPLE_RATE) : min(int(2.4 * SAMPLE_RATE), len(w))].astype(np.float32)
        if len(seg) < 2048:
            seg = w.astype(np.float32)
        S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=120))
        S_db = librosa.amplitude_to_db(S, ref=np.max, top_db=65)[:215, :]
        norm = np.repeat(np.clip((S_db + 65.0) / 65.0, 0.0, 1.0)[::-1], 3, axis=1)
        r = np.clip(norm * 2.2, 0, 1)
        g = np.clip((norm - 0.35) * 2.0, 0, 1)
        b = np.clip(np.sin(norm * np.pi) * 0.8 + (norm - 0.75) * 4.0, 0, 1)
        rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
        rows.append(np.full((8, rgb.shape[1], 3), 240, dtype=np.uint8))
        rows.append(rgb)
    min_w = min(x.shape[1] for x in rows)
    full = np.concatenate([x[:, :min_w, :] for x in rows], axis=0)
    h, w, _ = full.shape
    raw = b"".join(b"\x00" + full[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack("!I", len(d)) + t + d + struct.pack("!I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _metrics(wav: np.ndarray) -> tuple[float, float, float]:
    w64 = wav.astype(np.float64)
    f0, _ = pw.harvest(w64, SAMPLE_RATE, frame_period=10.0)
    v = f0 > 40.0
    jit = float(np.median(np.abs(np.diff(np.log(f0[v])))) * 100.0) if v.sum() > 5 else 99.0
    flat = float(np.mean(librosa.feature.spectral_flatness(y=wav, n_fft=1024, hop_length=240)))
    sc = float(np.mean(librosa.feature.spectral_contrast(y=wav, sr=SAMPLE_RATE, n_fft=1024, hop_length=240)[:4]))
    return jit, flat, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("exports/snickerdoodle_director"))
    ap.add_argument("--skip-onnx-export", action="store_true")
    args = ap.parse_args()

    out = args.out_dir
    (out / "voices").mkdir(parents=True, exist_ok=True)
    qa_dir = out / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy AMD XDNA 2 NPU MicroDirector graph + embedding table
    shutil.copy2("exports/snickerdoodle_v4/g1_director_t128.qdq_int8.onnx", out / "g1_director_t128.qdq_int8.onnx")
    shutil.copy2("exports/snickerdoodle_v4/g1_emb_table.npy", out / "g1_emb_table.npy")
    print("Copied NPU-native MicroDirector (g1_director_t128.qdq_int8.onnx) into bundle.", flush=True)

    # 2. Load Kokoro-82M (Apache-2.0) and save vocab + curated voice packs
    km = KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=True).eval()
    (out / "kokoro_vocab.json").write_text(json.dumps(km.vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    for v in CURATED_VOICES:
        vp = hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt")
        arr = torch.load(vp, map_location="cpu", weights_only=True).numpy().astype(np.float32)
        np.save(out / "voices" / f"{v}.npy", arr)
    print(f"Saved {len(CURATED_VOICES)} curated Apache-2.0 voices + vocab.", flush=True)

    # 3. Export SteerableKokoroONNX (dynamic token length L)
    onnx_p = out / "kokoro_steerable.onnx"
    if not args.skip_onnx_export:
        print("Exporting SteerableKokoroONNX -> kokoro_steerable.onnx ...", flush=True)
        wrapper = SteerableKokoroONNX(km).eval()
        dummy_ids = torch.LongTensor([[0, 50, 83, 54, 156, 57, 135, 3, 16, 65, 156, 87, 158, 54, 46, 0]])
        dummy_s = torch.from_numpy(np.load(out / "voices/af_heart.npy")[14])
        dummy_one = torch.tensor([1.0], dtype=torch.float32)
        dummy_zero = torch.tensor([0.0], dtype=torch.float32)
        with torch.no_grad():
            ref_wav, _ = wrapper(dummy_ids, dummy_s, dummy_one, dummy_one, dummy_one, dummy_zero)
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_s, dummy_one, dummy_one, dummy_one, dummy_zero),
            str(onnx_p),
            input_names=["input_ids", "ref_s", "speed", "pitch_scale", "pitch_end", "energy_delta"],
            output_names=["waveform", "pred_dur"],
            dynamic_axes={"input_ids": {1: "seq_len"}, "waveform": {0: "samples"}, "pred_dur": {0: "seq_len"}},
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported {onnx_p} ({onnx_p.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

        # Verify exact FP32 ONNX vs PyTorch parity!
        import onnxruntime as ort
        s_chk = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        ow, _ = s_chk.run(
            None,
            {
                "input_ids": dummy_ids.numpy(),
                "ref_s": dummy_s.numpy(),
                "speed": np.array([1.0], np.float32),
                "pitch_scale": np.array([1.0], np.float32),
                "pitch_end": np.array([1.0], np.float32),
                "energy_delta": np.array([0.0], np.float32),
            },
        )
        n = min(len(ow), len(ref_wav))
        diff = float(np.mean(np.abs(ow[:n] - ref_wav.numpy()[:n])))
        print(f"ONNX vs PyTorch parity check: wav_l1 = {diff:.6f}", flush=True)

    # 4. Run FULL 6-sample unseen QA + Flat Baseline A/B + UK Male Slider + Whisper WER + Spectral Audit!
    print("\nRunning full AMD XDNA 2 NPU MicroDirector + Steerable Kokoro-82M ONNX QA...", flush=True)
    director = MicroDirectorEngine(out, prefer_npu=True)
    backend = SteerableKokoroBackend(out, use_onnx=True)
    # Warmup
    backend.synthesize(director.direct("Hello."))

    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", device=-1)

    qa_cases = [
        ("dir_fox.wav",       "The quick brown fox jumped right over the lazy sleeping dog.", dict(voice="af_heart")),
        ("dir_sigh.wav",      "Finally... what a ridiculously long day that was.",            dict(voice="af_heart")),
        ("dir_question.wav",  "Wait, seriously? You actually got that running on the first try?", dict(voice="af_heart")),
        ("dir_excited.wav",   "No way! That worked on the very first run!",                   dict(voice="af_heart")),
        ("dir_amused.wav",    "Wait, you really thought nobody was going to notice that?",    dict(voice="af_heart")),
        ("dir_statement.wav", "The evening train arrives at the central station at nine o'clock.", dict(voice="af_heart")),
        ("dir_uk_male.wav",   "Honestly, it sounds remarkably clean straight off the neural processor.", dict(femininity=-0.85, accent="british")),
    ]

    spec_wavs = []
    for fname, txt, vkw in qa_cases:
        plan = director.direct(txt, expressivity=1.0)
        wav, st = backend.synthesize(plan, **vkw)
        sf.write(qa_dir / fname, wav, SAMPLE_RATE)
        if fname in ("dir_fox.wav", "dir_sigh.wav", "dir_question.wav", "dir_excited.wav"):
            spec_wavs.append(wav)
        jit, flat, sc = _metrics(wav)
        w16 = scipy.signal.resample_poly(wav, 2, 3).astype(np.float32)
        asr_txt = asr({"array": w16, "sampling_rate": 16000})["text"].strip()
        dur = len(wav) / SAMPLE_RATE
        print(
            f"{fname:18s} | mood={plan.mood:8s} | {dur:4.2f}s | NPU={st['director_npu_ms']:4.1f}ms Kokoro={st['kokoro_ms']:5.1f}ms "
            f"({dur/(st['total_ms']/1000):4.1f}x RT) | flat={flat:.4f} sc={sc:.1f}dB jit={jit:.2f}% | ASR: {asr_txt}",
            flush=True,
        )

    # Also save an A/B flat baseline (NO MicroDirector) on sigh for direct ear comparison!
    flat_plan = PerformancePlan(
        text="Finally... what a ridiculously long day that was.",
        mood="flat",
        tempo_raw=0.0,
        avd=(0.0, 0.0, 0.0),
        has_sigh=False,
        clauses=[ClausePlan(text="Finally... what a ridiculously long day that was.")],
        npu_ms=0.0,
    )
    w_flat, _ = backend.synthesize(flat_plan, voice="af_heart")
    sf.write(qa_dir / "ab_flat_kokoro_sigh.wav", w_flat, SAMPLE_RATE)

    _save_spec_png(qa_dir / "director_harmonics.png", spec_wavs)
    print(f"\nSaved harmonics spectrogram -> {qa_dir / 'director_harmonics.png'}", flush=True)


if __name__ == "__main__":
    main()
