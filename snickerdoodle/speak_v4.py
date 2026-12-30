"""Snickerdoodle v4 CLI: Single-Voice 24h Studio Foundation + Prior-Anchored Residual Flow on XDNA 2 NPU.

Pure plain English input (zero user markup, zero literal 'haha'/'sigh').
Runs natively on AMD XDNA 2 NPU (`VitisAIExecutionProvider`) with zero-change CPU fallback (`--cpu`).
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
from snickerdoodle.models_v4 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.runtime import create_session, vocos_istft
from snickerdoodle.speak import split_into_sentences
from snickerdoodle.vocab import ID_TO_TOKEN, PAD_ID

_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


class SnickerdoodleV4:
    """Portable 5-graph Matcha-Style Prior + Residual Flow Snickerdoodle v4 engine (NPU default, CPU fallback)."""

    def __init__(
        self,
        model_dir: Path = Path("exports/snickerdoodle_v4"),
        prefer_npu: bool = True,
        precision: str = "qdq_int8",
    ):
        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.T_tok = int(cfg["tok_bucket"])
        self.T_fr = int(cfg["frame_bucket"])
        self.lead_pad = int(cfg.get("lead_pad", 8))

        self.g1_emb = np.load(self.model_dir / "g1_emb_table.npy")
        self.g2_emb = np.load(self.model_dir / "g2_emb_table.npy")

        ext = f"{precision}.onnx"
        self.s1 = create_session(self.model_dir / f"g1_director_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v4d_g1_t{self.T_tok}")
        self.s2a = create_session(self.model_dir / f"g2a_prosody_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v4d_g2a_t{self.T_tok}")
        self.s_prior = create_session(self.model_dir / f"g2b_prior_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v4d_pri_f{self.T_fr}")
        self.s_flow = create_session(self.model_dir / f"g2b_flow_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v4d_flw_f{self.T_fr}")
        self.s3 = create_session(self.model_dir / f"g3_vocos_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v4d_g3_f{self.T_fr}")
        self.providers = self.s1.get_providers()

    def synthesize_chunk(
        self,
        text: str,
        speed: float = 1.0,
        expressivity: float = 1.0,
        flow_steps: int = 6,
        cfg_scale: float = 1.35,
        sigma: float = 0.35,
        noise: float = 0.15,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        rng = rng or np.random.default_rng()
        t_all = time.perf_counter()

        ids = text_to_ids(text)[: self.T_tok]
        toks = [ID_TO_TOKEN[i] for i in ids]
        ids_p = ids + [PAD_ID] * (self.T_tok - len(ids))
        e1 = self.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)

        t0 = time.perf_counter()
        _, _, pa, tm, av = self.s1.run(None, {"tok_emb": e1})
        dt1 = (time.perf_counter() - t0) * 1000.0

        # Smooth utterance-level controls with gentle AVD envelope guard (prevents F0 overdrive on '!')
        n_id = len(ids)
        tm_u = float(np.clip(np.mean(tm[0, 0, 0, :n_id]) * expressivity, -0.45, 0.45))
        av_u = np.clip(np.mean(av[0, :, 0, :n_id], axis=-1) * expressivity, -0.58, 0.58)
        ctrl_tok = np.zeros((1, 4, 1, self.T_tok), dtype=np.float32)
        ctrl_tok[0, 0, 0, :n_id] = tm_u
        ctrl_tok[0, 1:4, 0, :n_id] = av_u[:, None]

        e2 = self.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        zd = (rng.standard_normal((1, 8, 1, self.T_tok)) * noise).astype(np.float32)

        t0 = time.perf_counter()
        ld, th = self.s2a.run(None, {"tok_emb": e2, "z_dur": zd, "ctrl": ctrl_tok})
        dt2a = (time.perf_counter() - t0) * 1000.0

        pause_cls = np.argmax(pa[0, :, 0, :n_id], axis=0)
        pause_tgt = np.round(np.array([0, 8, 16, 28, 48], dtype=np.float32)[pause_cls] * expressivity).astype(np.int32)
        base_durs = np.clip(np.round((np.exp(ld[0, 0, 0, :n_id]) - 1.0) / speed), 1, 55).astype(np.int32)

        # Clean duration assembly: never double-count pauses, and gently bound pathological consonant spikes
        durs_list = []
        for t_str, b, p in zip(toks, base_durs, pause_tgt):
            if t_str[0].isalpha():
                cap = 18 if t_str[:2] in _VOWELS else 14
                durs_list.append(int(min(b, cap)))
            else:
                durs_list.append(int(min(max(b, p), 60)))
        durs = np.array(durs_list, dtype=np.int32)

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
        # Fill unused tail with <eos> hidden state (in-distribution!) -> prevents 80x INT8 activation blowup!
        if cur < self.T_fr:
            fh[0, :, 0, cur:] = th[0, :, 0, n_id - 1 : n_id]
            ctrl_fr[0, :, 0, cur:] = ctrl_tok[0, :, 0, n_id - 1 : n_id]

        ramp = build_pos_ramp(durs, self.T_fr)[None, :, None, :]
        if cur < self.T_fr:
            ramp[0, 0, 0, cur:] = 1.0

        # Graph 2B-1: Unified Multi-Scale Prior + Prosody U-Net (rock-solid base mel mu + prosody in 1 pass!)
        t0 = time.perf_counter()
        pro_raw, mu_norm = self.s_prior.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "ctrl_frame": ctrl_fr})
        dt_pri = (time.perf_counter() - t0) * 1000.0

        # Graph 2B-2: Matcha-Style Data-Dependent Prior Flow (x_0 = mu_norm + sigma * eps -> crisp mel!)
        t0 = time.perf_counter()
        if flow_steps > 0:
            pro_cond = np.clip(pro_raw, -4.0, 4.0).astype(np.float32)
            x = (mu_norm + rng.standard_normal(mu_norm.shape) * sigma).astype(np.float32)
            dt = np.float32(1.0 / flow_steps)
            z_fh = np.zeros_like(fh)
            z_pr = np.zeros_like(pro_cond)
            z_ct = np.zeros_like(ctrl_fr)
            for s in range(flow_steps):
                t_val = float(s) / float(flow_steps)
                t_emb = sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)
                t_fr = np.broadcast_to(t_emb[None, :, None, None], (1, TIME_EMB_DIM, 1, self.T_fr)).copy()
                v_c = self.s_flow.run(
                    None,
                    {"x_t": x, "mu_norm": mu_norm, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": ctrl_fr, "t_emb": t_fr},
                )[0]
                if cfg_scale > 1.0:
                    v_u = self.s_flow.run(
                        None,
                        {"x_t": x, "mu_norm": mu_norm, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "t_emb": t_fr},
                    )[0]
                    v_step = v_u + np.float32(cfg_scale) * (v_c - v_u)
                else:
                    v_step = v_c
                x = x + dt * v_step
            mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)
        else:
            mel_pred = mu_norm * np.float32(MEL_STD) + np.float32(MEL_MEAN)
        dt_flow = (time.perf_counter() - t0) * 1000.0

        # Graph 3: Leading 8-frame -11.5 silence priming -> Vocos STFT -> exact FP32 iSTFT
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
        fade = min(120, len(wav) // 4)
        if fade > 0:
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        rms = float(np.sqrt(np.mean(wav**2) + 1e-9))
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if rms > 1e-3 and peak > 1e-3:
            gain = min(0.088 / rms, 0.88 / peak, 2.2)
            wav = (wav * gain).astype(np.float32)
        dt_i = (time.perf_counter() - t0) * 1000.0
        dt_tot = (time.perf_counter() - t_all) * 1000.0
        return wav, {
            "g1_ms": dt1,
            "g2a_ms": dt2a,
            "prior_ms": dt_pri,
            "flow_ms": dt_flow,
            "g3_ms": dt3,
            "istft_ms": dt_i,
            "total_ms": dt_tot,
        }

    def speak(self, text: str, **kwargs) -> tuple[np.ndarray, dict]:
        clean = text.strip()
        chunks = [clean] if len(clean) <= 135 else split_into_sentences(clean, max_chars=135)
        wavs = []
        totals = {"g1_ms": 0.0, "g2a_ms": 0.0, "prior_ms": 0.0, "flow_ms": 0.0, "g3_ms": 0.0, "istft_ms": 0.0, "total_ms": 0.0}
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
    ap = argparse.ArgumentParser(description="Snickerdoodle v4: 24h Single-Voice Prior-Anchored Flow NPU TTS")
    ap.add_argument("text", type=str, nargs="?", default="The quick brown fox jumped right over the lazy sleeping dog.")
    ap.add_argument("--model-dir", type=Path, default=Path("exports/snickerdoodle_v4"))
    ap.add_argument("--out", type=Path, default=Path("exports/snickerdoodle_v4/output.wav"))
    ap.add_argument("--flow-steps", type=int, default=6)
    ap.add_argument("--cfg", type=float, default=1.35)
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--expressivity", type=float, default=1.0)
    ap.add_argument("--precision", type=str, default="qdq_int8", choices=["qdq_int8", "fp32"])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    engine = SnickerdoodleV4(args.model_dir, prefer_npu=not args.cpu, precision=args.precision)
    engine.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    wav, st = engine.speak(
        args.text,
        flow_steps=args.flow_steps,
        cfg_scale=args.cfg,
        sigma=args.sigma,
        speed=args.speed,
        expressivity=args.expressivity,
        rng=np.random.default_rng(args.seed),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, SAMPLE_RATE)
    dur = len(wav) / SAMPLE_RATE
    backend = "CPU" if args.cpu else "XDNA 2 NPU"
    print(f"\n=== SNICKERDOODLE V4 ({backend} | {args.precision} | flow={args.flow_steps} steps CFG={args.cfg}) ===", flush=True)
    print(f'Text:    "{args.text}"', flush=True)
    print(f"Audio:   {dur:.2f}s @ 24 kHz -> {args.out}", flush=True)
    print(
        f"Latency: G1={st['g1_ms']:.1f}ms | G2A={st['g2a_ms']:.1f}ms | Prior={st['prior_ms']:.1f}ms | Flow={st['flow_ms']:.1f}ms "
        f"| G3={st['g3_ms']:.1f}ms | iSTFT={st['istft_ms']:.1f}ms | TOTAL={st['total_ms']:.1f}ms ({dur/(st['total_ms']/1000):.1f}x RT!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
