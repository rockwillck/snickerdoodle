"""Snickerdoodle v3 CLI: Ultra-Natural Hero Expressive Voice + Optional Parametric Sliders (4-Step Rectified Flow NPU TTS).

Default mode (`--voice hero`) uses our crisp, deeply expressive Hero human voice (zero speaker-averaging blur,
zero literal 'haha'/'sigh' markup required, zero onset pop via 8-frame silence priming).
Optional `--voice custom` unlocks continuous voice sliders & accent blending!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import HOP_LENGTH, SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.postnet_v3 import apply_postnet_output_np, wav_to_postnet_input_np
from snickerdoodle.runtime import create_session, vocos_istft
from snickerdoodle.speak import split_into_sentences
from snickerdoodle.speak_v2 import parse_accent_arg
from snickerdoodle.traits import make_voice_vector
from snickerdoodle.vocab import PAD_ID


class SnickerdoodleV3:
    """Portable 5-graph Rectified Flow Snickerdoodle v3 engine (XDNA 2 NPU by default, CPU fallback)."""

    def __init__(
        self,
        model_dir: Path = Path("exports/snickerdoodle_v3"),
        prefer_npu: bool = True,
        precision: str = "qdq_int8",
        use_postnet: bool = True,
    ):
        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.T_tok = int(cfg["tok_bucket"])
        self.T_fr = int(cfg["frame_bucket"])
        self.lead_pad = int(cfg.get("lead_pad", 8))

        self.g1_emb = np.load(self.model_dir / "g1_emb_table.npy")
        self.g2_emb = np.load(self.model_dir / "g2_emb_table.npy")
        self.hero_emb = np.load(self.model_dir / "hero_voice_emb.npy")
        vp = np.load(self.model_dir / "voice_projector.npz")
        self.vp_w1, self.vp_b1 = vp["w1"], vp["b1"]
        self.vp_w2, self.vp_b2 = vp["w2"], vp["b2"]

        ext = f"{precision}.onnx"
        self.s1 = create_session(self.model_dir / f"g1_director_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v3d_g1_t{self.T_tok}")
        self.s2a = create_session(self.model_dir / f"g2a_prosody_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v3d_g2a_t{self.T_tok}")
        self.s_pro = create_session(self.model_dir / f"g2b_prosody_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v3d_pro_f{self.T_fr}")
        self.s_flow = create_session(self.model_dir / f"g2b_flow_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v3d_flow_f{self.T_fr}")
        self.s3 = create_session(self.model_dir / f"g3_vocos_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v3d_g3_f{self.T_fr}")
        g4_path = self.model_dir / f"g4_postnet_f{self.T_fr}.{ext}"
        self.s4 = (
            create_session(g4_path, prefer_npu=prefer_npu, cache_key=f"v3e_g4_f{self.T_fr}")
            if (use_postnet and g4_path.exists())
            else None
        )
        self.providers = self.s1.get_providers()

    def get_voice_emb(
        self,
        voice: str = "hero",
        femininity: float = 0.2,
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
        femininity: float = 0.2,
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
            end = min(cur + d, max_speech_f)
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

        pro_cond = np.clip(pro_raw, -4.0, 4.0).astype(np.float32)

        # Sway-Scheduled Rectified Flow Integration with Classifier-Free Guidance (CFG)!
        t0 = time.perf_counter()
        u_grid = np.linspace(0.0, 1.0, flow_steps + 1, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, self.T_fr)) * noise_scale).astype(np.float32)
        z_fh = np.zeros_like(fh)
        z_pr = np.zeros_like(pro_cond)
        z_ct = np.zeros_like(ctrl_fr)
        z_vv = np.zeros_like(v_fr)

        for s in range(flow_steps):
            t_val = float(t_sched[s])
            dt = np.float32(t_sched[s + 1] - t_sched[s])
            t_emb = sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)
            t_fr = np.broadcast_to(t_emb[None, :, None, None], (1, TIME_EMB_DIM, 1, self.T_fr)).copy()
            vt_c = np.concatenate([v_fr, t_fr], axis=1)
            v_c = self.s_flow.run(
                None,
                {"x_t": x, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": ctrl_fr, "voice_time": vt_c},
            )[0]
            if cfg_scale > 1.0:
                vt_u = np.concatenate([z_vv, t_fr], axis=1)
                v_u = self.s_flow.run(
                    None,
                    {"x_t": x, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "voice_time": vt_u},
                )[0]
                v_step = v_u + np.float32(cfg_scale) * (v_c - v_u)
            else:
                v_step = v_c
            x = x + dt * v_step
        dt_flow = (time.perf_counter() - t0) * 1000.0

        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)

        # Prepare Graph 3 input WITH leading 8-frame -11.5 silence priming (eliminates start-of-utterance distortion!)
        pro_g3 = pro_raw.copy()
        voiced = (1.0 / (1.0 + np.exp(-np.clip(pro_g3[:, 1:2], -20, 20))) > 0.5).astype(np.float32)
        pro_g3[:, 1:2] = voiced
        pro_g3[:, 0:1] = pro_g3[:, 0:1] * voiced

        mel_in = np.full((1, 80, 1, self.T_fr), -11.5, dtype=np.float32)
        pro_in = np.zeros((1, 4, 1, self.T_fr), dtype=np.float32)
        lp = self.lead_pad
        mel_in[..., lp : lp + total_f] = mel_pred[..., :total_f]
        pro_in[..., lp : lp + total_f] = pro_g3[..., :total_f]

        t0 = time.perf_counter()
        stft_out = self.s3.run(None, {"mel": mel_in, "prosody": pro_in})[0]
        dt3 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        wav_full = vocos_istft(stft_out[..., : lp + total_f + 2])
        s0 = lp * HOP_LENGTH
        wav = wav_full[s0 : s0 + total_f * HOP_LENGTH]
        dt_i = (time.perf_counter() - t0) * 1000.0

        dt_post = 0.0
        if self.s4 is not None and len(wav) > 512:
            t0 = time.perf_counter()
            feat4, re_c, im_c, n_use = wav_to_postnet_input_np(wav, T_bucket=self.T_fr)
            out4 = self.s4.run(None, {"stft_in": feat4})[0]
            wav = apply_postnet_output_np(out4, re_c, im_c, n_use, len(wav))
            dt_post = (time.perf_counter() - t0) * 1000.0

        # Gentle 5 ms fade-in to guarantee zero click + transparent loudness floor
        fade = min(120, len(wav) // 4)
        if fade > 0:
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-9))
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if rms > 1e-3 and peak > 1e-3:
            gain = min(0.085 / rms, 0.88 / peak, 2.2)
            wav = (wav * gain).astype(np.float32)
        dt_tot = (time.perf_counter() - t_all) * 1000.0
        return wav, {
            "g1_ms": dt1,
            "g2a_ms": dt2a,
            "pro_ms": dt_pro,
            "flow_ms": dt_flow,
            "g3_ms": dt3,
            "post_ms": dt_post,
            "istft_ms": dt_i,
            "total_ms": dt_tot,
        }

    def speak(self, text: str, **kwargs) -> tuple[np.ndarray, dict]:
        # Keep short expressive prompts (<= 135 chars) as ONE chunk so 'Finally...' or 'Wait, seriously?'
        # is never chopped into noisy 8-token stubs! Only split longer paragraphs.
        clean = text.strip()
        chunks = [clean] if len(clean) <= 135 else split_into_sentences(clean, max_chars=135)
        wavs = []
        totals = {"g1_ms": 0.0, "g2a_ms": 0.0, "pro_ms": 0.0, "flow_ms": 0.0, "g3_ms": 0.0, "post_ms": 0.0, "istft_ms": 0.0, "total_ms": 0.0}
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
    ap = argparse.ArgumentParser(description="Snickerdoodle v3: 4-Step Rectified Flow NPU Expressive TTS")
    ap.add_argument("text", type=str, nargs="?", default="Wait, seriously? You actually got that running on the first try? No way!")
    ap.add_argument("--model-dir", type=Path, default=Path("exports/snickerdoodle_v3"))
    ap.add_argument("--out", type=Path, default=Path("exports/snickerdoodle_v3/output.wav"))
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
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-postnet", action="store_true", help="Bypass Graph 4 AudioPostNetV1 for A/B comparison")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    acc = parse_accent_arg(args.accent)
    engine = SnickerdoodleV3(args.model_dir, prefer_npu=not args.cpu, precision=args.precision, use_postnet=not args.no_postnet)
    engine.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    wav, st = engine.speak(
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
    backend = "CPU" if args.cpu else "XDNA 2 NPU"
    post_tag = "PostNet=ON" if engine.s4 is not None else "PostNet=OFF"
    print(f"\n=== SNICKERDOODLE V3 ({backend} | {args.precision} | {post_tag} | voice={args.voice} | flow={args.flow_steps} steps CFG={args.cfg}) ===", flush=True)
    print(f'Text:    "{args.text}"', flush=True)
    print(f"Audio:   {dur:.2f}s @ 24 kHz -> {args.out}", flush=True)
    print(
        f"Latency: G1={st['g1_ms']:.1f}ms | G2A={st['g2a_ms']:.1f}ms | Pro={st['pro_ms']:.1f}ms | Flow={st['flow_ms']:.1f}ms "
        f"| G3={st['g3_ms']:.1f}ms | Post={st['post_ms']:.1f}ms | iSTFT={st['istft_ms']:.1f}ms | TOTAL={st['total_ms']:.1f}ms ({dur/(st['total_ms']/1000):.1f}x RT!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
