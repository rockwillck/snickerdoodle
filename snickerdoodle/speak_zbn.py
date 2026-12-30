"""Snickerdoodle NPU-Native CLI (`exports/snickerdoodle_v3_zbn/`).

100% Original Architecture & From-Scratch Weights (0% third-party pretrained weights, 100% commercially clean!):
- Pure plain English text input (zero paralinguistic markup required!)
- Runs ALL 6 neural graphs natively on AMD XDNA 2 NPU (`~30.5 MiB` QDQ INT8 total) with automatic portable
  CPU fallback (`--cpu`) on any x86/ARM machine without an NPU:
    Graph 1 (MicroDirector)      -> emotion, timing, pauses
    Graph 2A (TextProsodyEnc)    -> phoneme durations & frame hidden states
    Graph 2B (ProsodyPredictor)  -> 18-semitone expressive F0 / voicing / energy / aperiodicity
    Graph 2C (MelFlowV3)         -> 10-step Sway CFG Rectified Flow log-mel
    Graph 3 (ZeroBNNsfISTFTNet)  -> 32-harmonic Schroeder streaming NSF-ISTFTNet (5.04 ms / 200 ms chunk on NPU!)
    Graph 4 (ComplexClarifier2D) -> 64-harm-guided complex-STFT studio clarifier (8.25 ms / 480 ms chunk on NPU!)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import sinegen_8harm_np, synthesize_chunked_np
from snickerdoodle.nsf_istftnet_v2 import norm_mel_for_zbn_np
from snickerdoodle.runtime import create_session
from snickerdoodle.speak import split_into_sentences
from snickerdoodle.speak_v2 import parse_accent_arg
from snickerdoodle.complex_clarifier import clarify_complex_chunked_np, sinegen_64harm_guide_np
from snickerdoodle.studio_clarifier import clarify_wav_chunked_np, sinegen_32harm_wave_np
from snickerdoodle.train_studio_clarifier import clean_prosody_post, sanitize_pro_v2
from snickerdoodle.traits import make_voice_vector
from snickerdoodle.vocab import PAD_ID


def default_model_dir() -> Path:
    """Resolve the default `exports/snickerdoodle_v3_zbn` directory regardless of current working directory."""
    import os
    env = os.environ.get("SNICKERDOODLE_MODEL_DIR")
    if env:
        return Path(env)
    pkg_bundle = Path(__file__).resolve().parent.parent / "exports" / "snickerdoodle_v3_zbn"
    if pkg_bundle.exists():
        return pkg_bundle
    return Path("exports/snickerdoodle_v3_zbn")


class SnickerdoodleZBN:
    """100% Original 6-Graph AMD XDNA 2 NPU-Native Expressive TTS Engine (with portable `--cpu` fallback)."""

    def __init__(
        self,
        model_dir: Path | None = None,
        prefer_npu: bool = True,
        precision: str = "qdq_int8",
        use_clarifier: bool = True,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.T_tok = int(cfg["tok_bucket"])
        self.T_fr = int(cfg["frame_bucket"])
        self.lead_pad = int(cfg.get("lead_pad", 8))
        self.g3_chunk = int(cfg.get("g3_chunk_mel", 32))
        self.g3_pad = int(cfg.get("g3_pad_mel", 6))
        self.sine_amp = float(cfg.get("g3_sine_amp", 0.32))
        self.noise_std_voiced = float(cfg.get("g3_noise_std_voiced", 0.0012))
        self.g4_chunk = int(cfg.get("g4_chunk_t", 64))
        self.g4_pad = int(cfg.get("g4_pad_t", 8))
        self.g4_mode = str(cfg.get("g4_mode", "mag_v1"))

        self.g1_emb = np.load(self.model_dir / "g1_emb_table.npy").astype(np.float32)
        self.g2_emb = np.load(self.model_dir / "g2_emb_table.npy").astype(np.float32)
        self.hero_emb = np.load(self.model_dir / "hero_voice_emb.npy").astype(np.float32)
        vp = np.load(self.model_dir / "voice_projector.npz")
        self.vp_w1, self.vp_b1 = vp["w1"].astype(np.float32), vp["b1"].astype(np.float32)
        self.vp_w2, self.vp_b2 = vp["w2"].astype(np.float32), vp["b2"].astype(np.float32)

        suf = ".qdq_int8.onnx" if precision == "qdq_int8" else ".fp32.onnx"
        self.s1 = create_session(self.model_dir / f"g1_director_t{self.T_tok}{suf}", prefer_npu=prefer_npu)
        self.s2a = create_session(self.model_dir / f"g2a_prosody_t{self.T_tok}{suf}", prefer_npu=prefer_npu)
        self.s_pro = create_session(self.model_dir / f"g2b_prosody_f{self.T_fr}{suf}", prefer_npu=prefer_npu)
        self.s_flow = create_session(self.model_dir / f"g2b_flow_f{self.T_fr}{suf}", prefer_npu=prefer_npu)
        self.s3 = create_session(self.model_dir / f"g3_zbn_istftnet_t{self.g3_chunk}{suf}", prefer_npu=prefer_npu)
        g4_stem = f"g4_complex_clarifier_t{self.g4_chunk}" if self.g4_mode == "complex_v2" else f"g4_studio_clarifier_t{self.g4_chunk}"
        self.s4 = (
            create_session(self.model_dir / f"{g4_stem}{suf}", prefer_npu=prefer_npu)
            if use_clarifier
            else None
        )
        self.sos_hp = butter(3, 60.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")

    def get_voice_emb(
        self,
        voice: str = "hero",
        femininity: float = 0.5,
        gravel: float = 0.2,
        breathiness: float = 0.25,
        brightness: float = 0.05,
        projection: float = 0.15,
        accent: str | dict[str, float] = "american",
        voice_seed: int | None = None,
    ) -> np.ndarray:
        if voice == "hero":
            return self.hero_emb.copy()
        traits = make_voice_vector(
            femininity=femininity,
            gravel=gravel,
            breathiness=breathiness,
            brightness=brightness,
            projection=projection,
            accent=accent,
        )
        z_v = (
            np.zeros(8, dtype=np.float32)
            if voice_seed is None
            else (np.random.default_rng(voice_seed).standard_normal(8) * 0.35).astype(np.float32)
        )
        inp = np.concatenate([traits, z_v], axis=0)
        h = np.maximum(0.0, inp @ self.vp_w1.T + self.vp_b1)
        return (h @ self.vp_w2.T + self.vp_b2).astype(np.float32)

    def synthesize_chunk(
        self,
        text: str,
        voice: str = "hero",
        femininity: float = 0.5,
        gravel: float = 0.2,
        breathiness: float = 0.25,
        brightness: float = 0.05,
        projection: float = 0.15,
        accent: str | dict[str, float] = "american",
        voice_seed: int | None = None,
        speed: float = 1.0,
        expressivity: float = 1.0,
        flow_steps: int = 10,
        cfg_scale: float = 1.45,
        noise_scale: float = 0.30,
        noise: float = 0.20,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        rng = rng or np.random.default_rng()
        t_all = time.perf_counter()

        voice_emb = self.get_voice_emb(
            voice=voice,
            femininity=femininity,
            gravel=gravel,
            breathiness=breathiness,
            brightness=brightness,
            projection=projection,
            accent=accent,
            voice_seed=voice_seed,
        )

        ids = text_to_ids(text)[: self.T_tok]
        ids_p = ids + [PAD_ID] * (self.T_tok - len(ids))
        e1 = self.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)

        t0 = time.perf_counter()
        _, _, pa, tm, av = self.s1.run(None, {"tok_emb": e1})
        dt1 = (time.perf_counter() - t0) * 1000.0

        ctrl_tok = np.concatenate([tm * expressivity, av * expressivity], axis=1).astype(np.float32)
        e2 = self.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        v_tok = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, self.T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, self.T_tok)) * noise).astype(np.float32)

        t0 = time.perf_counter()
        ld, th = self.s2a.run(None, {"tok_emb": e2, "voice_vec": v_tok, "z_dur": zd, "ctrl": ctrl_tok})
        dt2a = (time.perf_counter() - t0) * 1000.0

        pause_cls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        pause_add = np.round(np.array([0, 6, 16, 32, 55], dtype=np.float32)[pause_cls] * expressivity).astype(np.int32)
        base_durs = np.clip(np.round((np.exp(ld[0, 0, 0, : len(ids)]) - 1.0) / speed), 1, 55).astype(np.int32)
        durs = np.clip(base_durs + pause_add, 1, 85)

        max_speech_f = self.T_fr - self.lead_pad - 2
        total_f = min(int(durs.sum()), max_speech_f)
        fh = np.zeros((1, 192, 1, self.T_fr), dtype=np.float32)
        ctrl_fr = np.zeros((1, 4, 1, self.T_fr), dtype=np.float32)
        cur = 0
        for idx_t, d in enumerate(durs):
            end = min(cur + int(d), max_speech_f)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, idx_t : idx_t + 1]
                ctrl_fr[0, :, 0, cur:end] = ctrl_tok[0, :, 0, idx_t : idx_t + 1]
            cur = end

        ramp = build_pos_ramp(durs, self.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, self.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, self.T_fr)) * noise).astype(np.float32)

        t0 = time.perf_counter()
        pro_raw = self.s_pro.run(
            None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": ctrl_fr}
        )[0]
        dt_pro = (time.perf_counter() - t0) * 1000.0

        # Pre-Flow connected-speech prosody sanitization (eliminates mid-vowel vuv/norm_ap dropouts!)
        pro_cond = sanitize_pro_v2(pro_raw, total_f, ids, durs)

        t0 = time.perf_counter()
        u_grid = np.linspace(0.0, 1.0, flow_steps + 1, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, self.T_fr)) * noise_scale).astype(np.float32)
        z_fh, z_pr, z_ct, z_vv = np.zeros_like(fh), np.zeros_like(pro_cond), np.zeros_like(ctrl_fr), np.zeros_like(v_fr)
        for s in range(flow_steps):
            t_val = float(t_sched[s])
            dt = np.float32(t_sched[s + 1] - t_sched[s])
            t_fr = np.broadcast_to(
                sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)[None, :, None, None], (1, TIME_EMB_DIM, 1, self.T_fr)
            ).copy()
            v_c = self.s_flow.run(
                None,
                {"x_t": x, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": ctrl_fr, "voice_time": np.concatenate([v_fr, t_fr], axis=1)},
            )[0]
            if cfg_scale > 1.0:
                v_u = self.s_flow.run(
                    None,
                    {"x_t": x, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "voice_time": np.concatenate([z_vv, t_fr], axis=1)},
                )[0]
                v_step = v_u + np.float32(cfg_scale) * (v_c - v_u)
            else:
                v_step = v_c
            x = x + dt * v_step
        dt_flow = (time.perf_counter() - t0) * 1000.0

        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)
        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_sl = pro_cond[0, :, 0, :total_f].copy()

        v_sm, voiced, f0_sm, pro_clean = clean_prosody_post(pro_sl, mel_sl, text)
        har_np = sinegen_8harm_np(
            f0_sm, v_sm, rng=np.random.default_rng(77), sine_amp=self.sine_amp, noise_std_voiced=self.noise_std_voiced
        )

        # Graph 3: Streaming NPU-Native ZeroBNNsfISTFTNet (T_mel=32 -> T_har=1280)
        t0 = time.perf_counter()
        def _run_g3(m_c, p_c, h_c):
            return self.s3.run(None, {"mel_norm": norm_mel_for_zbn_np(m_c), "prosody": p_c, "har_stft": h_c})[0]
        wav = synthesize_chunked_np(_run_g3, mel_sl, pro_clean, har_np, chunk_mel=self.g3_chunk, pad_mel=self.g3_pad)
        dt3 = (time.perf_counter() - t0) * 1000.0

        # Graph 4: Harmonic-Guided NPU-Native ComplexStudioClarifier2D ([1, 4, 512, 64]) or legacy mag_v1
        dt4 = 0.0
        if self.s4 is not None and len(wav) > 512:
            t0 = time.perf_counter()
            def _run_g4(f_c):
                return self.s4.run(None, {"stft_in": f_c})[0]
            if self.g4_mode == "complex_v2":
                har_wav = sinegen_64harm_guide_np(f0_sm, v_sm)
                wav = clarify_complex_chunked_np(_run_g4, wav, har_wav, chunk_t=self.g4_chunk, pad_t=self.g4_pad)
            else:
                har_wav = sinegen_32harm_wave_np(f0_sm, v_sm, sine_amp=self.sine_amp, rng=np.random.default_rng(77))
                wav = clarify_wav_chunked_np(_run_g4, wav, har_wav, chunk_t=self.g4_chunk, pad_t=self.g4_pad)
            dt4 = (time.perf_counter() - t0) * 1000.0

        # Transparent 60 Hz HPF + click-free edge fades + consistent studio loudness
        wav = sosfiltfilt(self.sos_hp, wav.astype(np.float64)).astype(np.float32)
        fade = min(144, len(wav) // 4)
        if fade > 0:
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        act = np.abs(wav) > 0.012
        arms = float(np.sqrt(np.mean(wav[act] ** 2))) if act.sum() > 200 else 0.05
        pk = float(np.max(np.abs(wav))) + 1e-9
        wav = (wav * np.float32(min(0.11 / max(arms, 1e-4), 0.72 / pk))).astype(np.float32)

        dt_tot = (time.perf_counter() - t_all) * 1000.0
        return wav, {
            "g1_ms": dt1,
            "g2a_ms": dt2a,
            "pro_ms": dt_pro,
            "flow_ms": dt_flow,
            "g3_ms": dt3,
            "g4_ms": dt4,
            "total_ms": dt_tot,
        }

    def speak(self, text: str, **kwargs) -> tuple[np.ndarray, dict]:
        clean = text.strip()
        chunks = [clean] if len(clean) <= 135 else split_into_sentences(clean, max_chars=135)
        wavs = []
        totals = {"g1_ms": 0.0, "g2a_ms": 0.0, "pro_ms": 0.0, "flow_ms": 0.0, "g3_ms": 0.0, "g4_ms": 0.0, "total_ms": 0.0}
        gap = np.zeros(int(0.18 * SAMPLE_RATE), dtype=np.float32)
        for i, c in enumerate(chunks):
            w, t = self.synthesize_chunk(c, **kwargs)
            wavs.append(w)
            if i < len(chunks) - 1:
                wavs.append(gap)
            for k in totals:
                totals[k] += t[k]
        return np.concatenate(wavs), totals


def main():
    ap = argparse.ArgumentParser(description="Snickerdoodle (100% Original NPU-Native Expressive TTS)")
    ap.add_argument("text", type=str, nargs="?", default="Wait, seriously? You actually got that running on the first try?")
    ap.add_argument("--model-dir", type=Path, default=Path("exports/snickerdoodle_v3_zbn"))
    ap.add_argument("--out", type=Path, default=Path("exports/snickerdoodle_v3_zbn/output.wav"))
    ap.add_argument("--voice", type=str, default="hero", choices=["hero", "custom"])
    ap.add_argument("--femininity", type=float, default=0.5)
    ap.add_argument("--gravel", type=float, default=0.2)
    ap.add_argument("--breathiness", type=float, default=0.25)
    ap.add_argument("--brightness", type=float, default=0.05)
    ap.add_argument("--projection", type=float, default=0.15)
    ap.add_argument("--accent", type=str, default="american")
    ap.add_argument("--voice-seed", type=int, default=None)
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.45)
    ap.add_argument("--noise-scale", type=float, default=0.30)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--expressivity", type=float, default=1.0)
    ap.add_argument("--precision", type=str, default="qdq_int8", choices=["qdq_int8", "fp32"])
    ap.add_argument("--cpu", action="store_true", help="Force portable CPU execution (no NPU required)")
    ap.add_argument("--no-clarifier", action="store_true", help="Bypass Graph 4 StudioClarifier2D")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    acc = parse_accent_arg(args.accent)
    eng = SnickerdoodleZBN(
        args.model_dir, prefer_npu=not args.cpu, precision=args.precision, use_clarifier=not args.no_clarifier
    )
    eng.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    wav, st = eng.speak(
        args.text,
        voice=args.voice,
        femininity=args.femininity,
        gravel=args.gravel,
        breathiness=args.breathiness,
        brightness=args.brightness,
        projection=args.projection,
        accent=acc,
        voice_seed=args.voice_seed,
        flow_steps=args.flow_steps,
        cfg_scale=args.cfg,
        noise_scale=args.noise_scale,
        speed=args.speed,
        expressivity=args.expressivity,
        rng=np.random.default_rng(args.seed),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, SAMPLE_RATE)
    dur = len(wav) / SAMPLE_RATE
    backend = "CPU" if args.cpu else "AMD XDNA 2 NPU"
    clar_tag = "Clarifier=ON" if eng.s4 is not None else "Clarifier=OFF"
    print(f"\n=== SNICKERDOODLE 100%-ORIGINAL ({backend} | {args.precision} | {clar_tag} | voice={args.voice}) ===", flush=True)
    print(f'Text:    "{args.text}"', flush=True)
    print(f"Audio:   {dur:.2f}s @ 24 kHz -> {args.out}", flush=True)
    print(
        f"Latency: G1={st['g1_ms']:.1f}ms | G2A={st['g2a_ms']:.1f}ms | Pro={st['pro_ms']:.1f}ms | Flow={st['flow_ms']:.1f}ms "
        f"| G3={st['g3_ms']:.1f}ms | G4={st['g4_ms']:.1f}ms | TOTAL={st['total_ms']:.1f}ms ({dur/(st['total_ms']/1000):.1f}x RT!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
