"""Snickerdoodle v1 CLI: Pure plain English text -> expressive 24 kHz speech on AMD XDNA 2 NPU (or CPU).

Zero paralinguistic markup required: Graph 1 (MicroDirector) automatically predicts pauses,
local speaking-rate shifts, laughs/sighs/breaths, and emotional trajectory directly from plain text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.g2p import normalize_plain_text, text_to_ids
from snickerdoodle.runtime import create_session, vocos_istft
from snickerdoodle.vocab import PAD_ID


def split_into_sentences(text: str, max_chars: int = 160) -> list[str]:
    """Split arbitrary plain text into natural sentence chunks fitting the static token/frame bucket."""
    norm = normalize_plain_text(text)
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm) if s.strip()]
    chunks: list[str] = []
    for p in parts:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            # Split long sentences cleanly on commas/dashes
            sub = [x.strip() for x in re.split(r"(?<=[,;—-])\s+", p) if x.strip()]
            buf = ""
            for s in sub:
                if len(buf) + len(s) + 1 <= max_chars:
                    buf = f"{buf} {s}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = s
            if buf:
                chunks.append(buf)
    return chunks or [norm]


class SnickerdoodleV1:
    """Portable 4-graph Snickerdoodle v1 engine (XDNA 2 NPU by default, CPU fallback)."""

    def __init__(self, model_dir: Path = Path("exports/snickerdoodle_v1"), prefer_npu: bool = True, precision: str = "qdq_int8"):
        self.model_dir = Path(model_dir)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.T_tok = int(cfg["tok_bucket"])
        self.T_fr = int(cfg["frame_bucket"])
        self.default_speaker = int(cfg["anchor_speaker_idx"])

        self.g1_emb = np.load(self.model_dir / "g1_emb_table.npy")
        self.g2_emb = np.load(self.model_dir / "g2_emb_table.npy")
        self.spk_tbl = np.load(self.model_dir / "spk_emb_table.npy")

        ext = f"{precision}.onnx"
        self.s1 = create_session(self.model_dir / f"g1_director_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v1_g1_t{self.T_tok}")
        self.s2a = create_session(self.model_dir / f"g2a_prosody_t{self.T_tok}.{ext}", prefer_npu=prefer_npu, cache_key=f"v1_g2a_t{self.T_tok}")
        self.s2b = create_session(self.model_dir / f"g2b_decoder_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v1_g2b_f{self.T_fr}")
        self.s3 = create_session(self.model_dir / f"g3_vocos_f{self.T_fr}.{ext}", prefer_npu=prefer_npu, cache_key=f"v1_g3_f{self.T_fr}")
        self.providers = self.s1.get_providers()

    def synthesize_chunk(
        self,
        text: str,
        speaker: int | None = None,
        speed: float = 1.0,
        expressivity: float = 1.0,
        noise: float = 0.22,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        rng = rng or np.random.default_rng()
        spk_idx = self.default_speaker if speaker is None else speaker
        t_all = time.perf_counter()

        ids = text_to_ids(text)[: self.T_tok]
        ids_p = ids + [PAD_ID] * (self.T_tok - len(ids))
        e1 = self.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)

        t0 = time.perf_counter()
        _, _, pa, tm, av = self.s1.run(None, {"tok_emb": e1})
        dt1 = (time.perf_counter() - t0) * 1000.0

        ctrl = np.concatenate([tm * expressivity, av * expressivity], axis=1).astype(np.float32)
        e2 = self.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        spk_v = np.broadcast_to(self.spk_tbl[spk_idx][None, :, None, None], (1, 64, 1, self.T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, self.T_tok)) * noise).astype(np.float32)

        t0 = time.perf_counter()
        ld, th = self.s2a.run(None, {"tok_emb": e2, "spk_vec": spk_v, "z_dur": zd, "ctrl": ctrl})
        dt2a = (time.perf_counter() - t0) * 1000.0

        pause_cls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        pause_add = np.round(np.array([0, 6, 16, 32, 55], dtype=np.float32)[pause_cls] * expressivity).astype(np.int32)
        base_durs = np.clip(np.round((np.exp(ld[0, 0, 0, : len(ids)]) - 1.0) / speed), 1, 50).astype(np.int32)
        durs = np.clip(base_durs + pause_add, 1, 80)

        total_f = min(int(durs.sum()), self.T_fr)
        fh = np.zeros((1, 192, 1, self.T_fr), dtype=np.float32)
        cur = 0
        for idx_t, d in enumerate(durs):
            end = min(cur + d, self.T_fr)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, idx_t : idx_t + 1]
            cur = end
        ramp = build_pos_ramp(durs, self.T_fr)[None, :, None, :]
        spk_f = np.broadcast_to(self.spk_tbl[spk_idx][None, :, None, None], (1, 64, 1, self.T_fr)).copy()
        za = (rng.standard_normal((1, 8, 1, self.T_fr)) * noise).astype(np.float32)

        t0 = time.perf_counter()
        mel, pro_raw = self.s2b.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "spk_vec": spk_f, "z_ac": za})
        dt2b = (time.perf_counter() - t0) * 1000.0

        pro = pro_raw.copy()
        voiced = (1.0 / (1.0 + np.exp(-np.clip(pro[:, 1:2], -20, 20))) > 0.5).astype(np.float32)
        pro[:, 1:2] = voiced
        pro[:, 0:1] = pro[:, 0:1] * voiced

        t0 = time.perf_counter()
        stft_out = self.s3.run(None, {"mel": mel, "prosody": pro})[0]
        dt3 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        wav = vocos_istft(stft_out[..., :total_f])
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
    ap = argparse.ArgumentParser(description="Snickerdoodle v1: Plain-Text Expressive NPU TTS")
    ap.add_argument("text", type=str, nargs="?", default="Wait, seriously? You actually got that running on the chip? No way!")
    ap.add_argument("--model-dir", type=Path, default=Path("exports/snickerdoodle_v1"))
    ap.add_argument("--out", type=Path, default=Path("exports/snickerdoodle_v1/output.wav"))
    ap.add_argument("--speaker", type=int, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--expressivity", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.22)
    ap.add_argument("--precision", type=str, default="qdq_int8", choices=["qdq_int8", "fp32"])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    engine = SnickerdoodleV1(args.model_dir, prefer_npu=not args.cpu, precision=args.precision)
    rng = np.random.default_rng(args.seed)
    # Warmup
    engine.synthesize_chunk("Hello.", speaker=args.speaker, rng=rng)
    wav, stats = engine.speak(
        args.text,
        speaker=args.speaker,
        speed=args.speed,
        expressivity=args.expressivity,
        noise=args.noise,
        rng=np.random.default_rng(args.seed),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, SAMPLE_RATE)
    dur = len(wav) / SAMPLE_RATE
    backend = "CPU" if args.cpu else "XDNA 2 NPU"
    print(f"\n=== SNICKERDOODLE V1 ({backend} | {args.precision}) ===", flush=True)
    print(f'Text:    "{args.text}"', flush=True)
    print(f"Audio:   {dur:.2f}s @ 24 kHz -> {args.out}", flush=True)
    print(
        f"Latency: G1={stats['g1_ms']:.1f}ms | G2A={stats['g2a_ms']:.1f}ms | G2B={stats['g2b_ms']:.1f}ms "
        f"| G3={stats['g3_ms']:.1f}ms | iSTFT={stats['istft_ms']:.1f}ms | TOTAL={stats['total_ms']:.1f}ms "
        f"({dur/(stats['total_ms']/1000):.1f}x real-time!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
