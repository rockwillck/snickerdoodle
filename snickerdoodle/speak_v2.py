"""Snickerdoodle v2 CLI: Parametric Voice Designer + Plain-Text Expressive NPU TTS.

Zero fixed speaker IDs & zero paralinguistic markup required!
Dial any voice continuously via sliders:
  --femininity  (-1.0 deep masculine  .. +1.0 bright feminine)
  --gravel      ( 0.0 smooth          .. +1.0 gravelly / raspy)
  --breathiness ( 0.0 crisp / modal   .. +1.0 airy / breathy)
  --brightness  (-1.0 warm / dark     .. +1.0 bright / crisp)
  --projection  (-1.0 soft / intimate .. +1.0 bold / projected)
  --accent      american | british | scottish_irish | south_asian | australian | east_asian | french
                OR blend weights like: --accent british:0.6,french:0.4
  --voice-seed  Optional integer seed to sample an 8-dim unique vocal identity z_voice at the same sliders
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.runtime import create_session, vocos_istft
from snickerdoodle.speak import split_into_sentences
from snickerdoodle.traits import make_voice_vector
from snickerdoodle.vocab import PAD_ID


def parse_accent_arg(accent_str: str) -> str | dict[str, float]:
    """Parse either 'british' or a weighted blend like 'british:0.6,french:0.4'."""
    if ":" not in accent_str and "," not in accent_str:
        return accent_str.strip()
    out: dict[str, float] = {}
    for part in accent_str.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = float(v.strip())
        else:
            out[part] = 1.0
    return out


class SnickerdoodleV2:
    """Portable 4-graph Snickerdoodle v2 engine with Parametric Voice Designer (XDNA 2 NPU or CPU)."""

    def __init__(
        self,
        model_dir: Path = Path("exports/snickerdoodle_v2"),
        prefer_npu: bool = True,
        precision: str = "qdq_int8",
    ):
        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.T_tok = int(cfg["tok_bucket"])
        self.T_fr = int(cfg["frame_bucket"])

        self.g1_emb = np.load(self.model_dir / "g1_emb_table.npy")
        self.g2_emb = np.load(self.model_dir / "g2_emb_table.npy")
        vp = np.load(self.model_dir / "voice_projector.npz")
        self.vp_w1, self.vp_b1 = vp["w1"], vp["b1"]
        self.vp_w2, self.vp_b2 = vp["w2"], vp["b2"]

        ext = f"{precision}.onnx"
        self.s1 = create_session(self.model_dir / f"g1_director_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v2c_g1_t{self.T_tok}")
        self.s2a = create_session(self.model_dir / f"g2a_prosody_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v2c_g2a_t{self.T_tok}")
        self.s2b = create_session(self.model_dir / f"g2b_decoder_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v2c_g2b_f{self.T_fr}")
        self.s3 = create_session(self.model_dir / f"g3_vocos_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v2c_g3_f{self.T_fr}")
        self.providers = self.s1.get_providers()

    def project_voice(
        self,
        femininity: float = 0.2,
        gravel: float = 0.2,
        breathiness: float = 0.25,
        brightness: float = 0.05,
        projection: float = 0.15,
        accent: str | dict[str, float] = "american",
        voice_seed: int | None = None,
        voice_var: float = 0.35,
    ) -> np.ndarray:
        """Compute 64-dim voice embedding from continuous sliders + optional seed in <0.02 ms."""
        traits = make_voice_vector(
            femininity=femininity,
            gravel=gravel,
            breathiness=breathiness,
            brightness=brightness,
            projection=projection,
            accent=accent,
        )
        if voice_seed is None:
            z_v = np.zeros(8, dtype=np.float32)
        else:
            z_v = (np.random.default_rng(voice_seed).standard_normal(8) * voice_var).astype(np.float32)
        inp = np.concatenate([traits, z_v], axis=0)
        h = np.maximum(0.0, inp @ self.vp_w1.T + self.vp_b1)
        return (h @ self.vp_w2.T + self.vp_b2).astype(np.float32)

    def synthesize_chunk(
        self,
        text: str,
        femininity: float = 0.2,
        gravel: float = 0.2,
        breathiness: float = 0.25,
        brightness: float = 0.05,
        projection: float = 0.15,
        accent: str | dict[str, float] = "american",
        voice_seed: int | None = None,
        speed: float = 1.0,
        expressivity: float = 1.0,
        noise: float = 0.20,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        rng = rng or np.random.default_rng()
        t_all = time.perf_counter()

        voice_emb = self.project_voice(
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
        base_durs = np.clip(np.round((np.exp(ld[0, 0, 0, : len(ids)]) - 1.0) / speed), 1, 50).astype(np.int32)
        durs = np.clip(base_durs + pause_add, 1, 80)

        total_f = min(int(durs.sum()), self.T_fr)
        fh = np.zeros((1, 192, 1, self.T_fr), dtype=np.float32)
        ctrl_fr = np.zeros((1, 4, 1, self.T_fr), dtype=np.float32)
        cur = 0
        for idx_t, d in enumerate(durs):
            end = min(cur + d, self.T_fr)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, idx_t : idx_t + 1]
                ctrl_fr[0, :, 0, cur:end] = ctrl_tok[0, :, 0, idx_t : idx_t + 1]
            cur = end

        ramp = build_pos_ramp(durs, self.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, self.T_fr)).copy()
        za = (rng.standard_normal((1, 8, 1, self.T_fr)) * noise).astype(np.float32)

        t0 = time.perf_counter()
        mel, pro_raw = self.s2b.run(
            None,
            {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_ac": za, "ctrl_frame": ctrl_fr},
        )
        dt2b = (time.perf_counter() - t0) * 1000.0

        pro = pro_raw.copy()
        voiced = (1.0 / (1.0 + np.exp(-np.clip(pro[:, 1:2], -20, 20))) > 0.5).astype(np.float32)
        pro[:, 1:2] = voiced
        pro[:, 0:1] = pro[:, 0:1] * voiced
        # Cleanly mask padded trailing frames to studio silence before Graph 3 vocoder
        mel = mel.copy()
        if total_f < self.T_fr:
            mel[..., total_f:] = -11.5
            pro[..., total_f:] = 0.0

        t0 = time.perf_counter()
        stft_out = self.s3.run(None, {"mel": mel, "prosody": pro})[0]
        dt3 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        wav = vocos_istft(stft_out[..., :total_f])
        # Transparent studio loudness leveling (-19 dBFS target, peak-capped at 0.88, <0.1 ms)
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-9))
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if rms > 1e-3 and peak > 1e-3:
            gain = min(0.085 / rms, 0.88 / peak, 3.0)
            wav = (wav * gain).astype(np.float32)
        dt_i = (time.perf_counter() - t0) * 1000.0
        dt_tot = (time.perf_counter() - t_all) * 1000.0
        return wav, {"g1_ms": dt1, "g2a_ms": dt2a, "g2b_ms": dt2b, "g3_ms": dt3, "istft_ms": dt_i, "total_ms": dt_tot}

    def speak(self, text: str, **kwargs) -> tuple[np.ndarray, dict]:
        chunks = split_into_sentences(text)
        wavs = []
        totals = {"g1_ms": 0.0, "g2a_ms": 0.0, "g2b_ms": 0.0, "g3_ms": 0.0, "istft_ms": 0.0, "total_ms": 0.0}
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
    ap = argparse.ArgumentParser(description="Snickerdoodle v2: Parametric Voice Designer NPU TTS")
    ap.add_argument("text", type=str, nargs="?", default="Wait, seriously? You actually got that running on the first try? No way!")
    ap.add_argument("--model-dir", type=Path, default=Path("exports/snickerdoodle_v2"))
    ap.add_argument("--out", type=Path, default=Path("exports/snickerdoodle_v2/output.wav"))
    ap.add_argument("--femininity", type=float, default=0.5, help="-1.0 deep masculine .. +1.0 bright feminine")
    ap.add_argument("--gravel", type=float, default=0.2, help="0.0 smooth .. 1.0 gravelly/raspy")
    ap.add_argument("--breathiness", type=float, default=0.25, help="0.0 crisp .. 1.0 airy/breathy")
    ap.add_argument("--brightness", type=float, default=0.05, help="-1.0 warm/dark .. +1.0 bright/crisp")
    ap.add_argument("--projection", type=float, default=0.15, help="-1.0 soft/intimate .. +1.0 bold/projected")
    ap.add_argument("--accent", type=str, default="american", help="Accent name or blend like british:0.6,french:0.4")
    ap.add_argument("--voice-seed", type=int, default=None, help="Optional seed for unique vocal identity z_voice")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--expressivity", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.20)
    ap.add_argument("--precision", type=str, default="qdq_int8", choices=["qdq_int8", "fp32"])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    acc = parse_accent_arg(args.accent)
    engine = SnickerdoodleV2(args.model_dir, prefer_npu=not args.cpu, precision=args.precision)
    engine.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    wav, stats = engine.speak(
        args.text,
        femininity=args.femininity,
        gravel=args.gravel,
        breathiness=args.breathiness,
        brightness=args.brightness,
        projection=args.projection,
        accent=acc,
        voice_seed=args.voice_seed,
        speed=args.speed,
        expressivity=args.expressivity,
        noise=args.noise,
        rng=np.random.default_rng(args.seed),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, SAMPLE_RATE)
    dur = len(wav) / SAMPLE_RATE
    backend = "CPU" if args.cpu else "XDNA 2 NPU"
    print(f"\n=== SNICKERDOODLE V2 ({backend} | {args.precision}) ===", flush=True)
    print(f'Text:    "{args.text}"', flush=True)
    print(
        f"Voice:   fem={args.femininity:+.2f} gravel={args.gravel:.2f} breath={args.breathiness:.2f} "
        f"bright={args.brightness:+.2f} proj={args.projection:+.2f} accent={args.accent}",
        flush=True,
    )
    print(f"Audio:   {dur:.2f}s @ 24 kHz -> {args.out}", flush=True)
    print(
        f"Latency: G1={stats['g1_ms']:.1f}ms | G2A={stats['g2a_ms']:.1f}ms | G2B={stats['g2b_ms']:.1f}ms "
        f"| G3={stats['g3_ms']:.1f}ms | iSTFT={stats['istft_ms']:.1f}ms | TOTAL={stats['total_ms']:.1f}ms "
        f"({dur/(stats['total_ms']/1000):.1f}x real-time!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
