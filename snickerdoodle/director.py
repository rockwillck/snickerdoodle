"""Snickerdoodle Universal Expressive Director (AMD XDNA 2 NPU-native Graph 1 -> backend-agnostic PerformancePlan).

Takes PURE PLAIN ENGLISH text (zero user markup, zero literal 'haha'/'sigh') and runs our 4.37 MiB QDQ INT8
MicroDirector on the AMD XDNA 2 NPU (~5 ms, with zero-change CPU fallback) to emit a structured PerformancePlan
that can drive any duration/prosody/style-steerable TTS backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import time

import numpy as np

from snickerdoodle.g2p import text_to_ids
from snickerdoodle.runtime import create_session
from snickerdoodle.vocab import PAD_ID

# MicroDirector internal paralinguistic event IDs learned during training
EVENT_SIGH = 7


@dataclass
class ClausePlan:
    """Backend-agnostic expressive performance instructions for one spoken clause."""

    text: str
    speed: float = 1.0                 # Local speaking pace multiplier (<1 slower, >1 faster)
    pitch_scale: float = 1.0           # Overall F0 multiplier (e.g. 1.06 brighter, 0.96 lower)
    pitch_end_lift: float = 1.0        # Tail F0 multiplier on final 25% of clause (>1 rising ?, <1 falling sigh)
    energy_delta: float = 0.0          # Acoustic energy/intimacy shift inside vocoder (-1.8 soft/intimate .. +1.2 projected)
    breathiness: float = 0.0           # 0..1 soft/breathy vocal quality blend (e.g. sigh / under-the-breath)
    brightness: float = 0.0            # 0..1 bright/upbeat vocal quality blend (e.g. excited / amused)
    pause_after_ms: int = 0            # Natural pause / breath gap after this clause
    gain_db: float = 0.0               # Gentle loudness contour shaping in dB (keeps soft speech clearly audible!)


@dataclass
class PerformancePlan:
    """Complete plain-text expressive performance plan emitted by MicroDirector."""

    text: str
    mood: str
    tempo_raw: float
    avd: tuple[float, float, float]
    has_sigh: bool
    clauses: list[ClausePlan] = field(default_factory=list)
    npu_ms: float = 0.0


def _split_clauses(text: str) -> list[tuple[str, str]]:
    """Split plain English into natural spoken clauses while preserving trailing punctuation cues."""
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return []
    # Split on ellipsis, sentence boundaries, or strong clause pauses (e.g. 'Wait, seriously?')
    parts = re.split(r"(\.\.\.|[?!]+|(?<!\d)\.(?!\d))", clean)
    raw_clauses: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        seg = parts[i].strip()
        punct = parts[i + 1].strip() if i + 1 < len(parts) else ""
        i += 2
        if seg:
            raw_clauses.append((seg, punct))
        elif punct and raw_clauses:
            prev_s, prev_p = raw_clauses[-1]
            raw_clauses[-1] = (prev_s, prev_p + punct)

    # Also split a leading interjection before a comma (e.g. 'Wait, you really thought...') for crisp beat timing
    out: list[tuple[str, str]] = []
    for seg, punct in raw_clauses:
        m = re.match(r"^(Wait|Honestly|Seriously|Well|Actually|Look|Listen|Oh|Ugh|Whoa|Hey),\s+(.+)$", seg, re.IGNORECASE)
        if m and len(m.group(2).split()) >= 4:
            out.append((m.group(1), ","))
            out.append((m.group(2), punct))
        else:
            out.append((seg, punct))
    return out


class MicroDirectorEngine:
    """Portable AMD XDNA 2 NPU-native plain-text expressive director (falls back seamlessly to CPU)."""

    def __init__(
        self,
        model_dir: Path = Path("exports/snickerdoodle_director"),
        prefer_npu: bool = True,
    ):
        self.model_dir = Path(model_dir)
        g1_onnx = self.model_dir / "g1_director_t128.qdq_int8.onnx"
        g1_emb = self.model_dir / "g1_emb_table.npy"
        # Fallback to v4 export if director bundle hasn't been copied yet
        if not g1_onnx.exists():
            g1_onnx = Path("exports/snickerdoodle_v4/g1_director_t128.qdq_int8.onnx")
            g1_emb = Path("exports/snickerdoodle_v4/g1_emb_table.npy")
        self.T_tok = 128
        self.emb = np.load(g1_emb)
        self.sess = create_session(g1_onnx, prefer_npu=prefer_npu, cache_key="sd_dir_g1_t128")
        self.providers = self.sess.get_providers()

    def direct(self, text: str, expressivity: float = 1.0) -> PerformancePlan:
        """Analyze plain English on AMD XDNA 2 NPU -> backend-agnostic PerformancePlan."""
        ids = text_to_ids(text)[: self.T_tok]
        n_id = len(ids)
        ids_p = ids + [PAD_ID] * (self.T_tok - n_id)
        e1 = self.emb[ids_p].T[None, :, None, :].astype(np.float32)

        t0 = time.perf_counter()
        ev, _st, pa, tm, av = self.sess.run(None, {"tok_emb": e1})
        npu_ms = (time.perf_counter() - t0) * 1000.0

        tm_u = float(np.mean(tm[0, 0, 0, :n_id]))
        av_u = np.mean(av[0, :, 0, :n_id], axis=-1)
        arousal, valence, dominance = float(av_u[0]), float(av_u[1]), float(av_u[2])
        ev_cls = np.argmax(ev[0, :, 0, :n_id], axis=0)
        has_sigh = bool(np.any(ev_cls == EVENT_SIGH)) or ("..." in text and arousal < -0.15)

        # Classify dominant continuous mood from NPU MicroDirector's (A, V, D) + event head
        if has_sigh or (arousal < -0.20 and tm_u < -0.18):
            mood = "sigh"
        elif arousal > 0.72 and valence > 0.65 and dominance > 0.35:
            mood = "excited"
        elif arousal > 0.50 and valence > 0.32 and dominance < 0.35:
            mood = "amused"
        elif arousal > 0.25 and "?" in text:
            mood = "question"
        elif arousal < -0.15:
            mood = "reflective"
        else:
            mood = "neutral"

        e = float(np.clip(expressivity, 0.0, 1.5))
        clauses_raw = _split_clauses(text)
        plans: list[ClausePlan] = []

        for idx, (seg, punct) in enumerate(clauses_raw):
            is_last = idx == len(clauses_raw) - 1
            full_seg = f"{seg}{punct}" if punct else seg
            is_q = "?" in punct
            is_ex = "!" in punct
            is_ell = "..." in punct
            is_comma_lead = punct == ","

            # Start from smooth MicroDirector baseline
            spd = 1.0 + float(np.clip(tm_u * 0.28, -0.12, 0.10)) * e
            p_scale = 1.0
            p_end = 1.0
            en_delta = 0.0
            breath = 0.0
            bright = 0.0
            gain_db = 0.0
            pause_ms = 0

            if mood == "sigh":
                if is_ell or idx == 0:
                    # Drawn-out relieved/weary opening ('Finally...') with falling pitch & soft exhale
                    spd = 1.0 - 0.14 * e
                    p_scale = 1.0 - 0.03 * e
                    p_end = 1.0 - 0.09 * e
                    en_delta = -0.75 * e
                    breath = 0.26 * e
                    pause_ms = int(380 * e) if not is_last else 0
                else:
                    # Under-the-breath reflective follow-up (intimate & soft, still cleanly audible!)
                    spd = 1.0 - 0.11 * e
                    p_scale = 1.0 - 0.04 * e
                    p_end = 1.0 - 0.06 * e
                    en_delta = -1.35 * e
                    breath = 0.32 * e
                    gain_db = -1.6 * e
                    pause_ms = int(180 * e) if not is_last else 0

            elif mood == "excited":
                spd = 1.0 + (0.04 if idx == 0 else 0.07) * e
                p_scale = 1.0 + (0.07 if is_ex else 0.05) * e
                p_end = 1.0 + (0.05 if is_ex else 0.02) * e
                en_delta = 0.90 * e
                bright = 0.28 * e
                gain_db = 0.9 * e
                pause_ms = int(170 * e) if not is_last else 0

            elif mood == "amused":
                if is_comma_lead:
                    # Light cheeky beat on leading 'Wait,'
                    spd = 1.0 - 0.04 * e
                    p_scale = 1.0 + 0.04 * e
                    p_end = 1.0 + 0.06 * e
                    bright = 0.20 * e
                    pause_ms = int(165 * e)
                else:
                    # Playful, warm bemused tone with gentle rising curiosity (zero literal 'haha'!)
                    spd = 1.0 + 0.02 * e
                    p_scale = 1.0 + 0.045 * e
                    p_end = 1.0 + (0.11 if is_q else 0.03) * e
                    en_delta = 0.35 * e
                    bright = 0.24 * e
                    pause_ms = int(160 * e) if not is_last else 0

            elif mood == "question" or is_q:
                if is_comma_lead:
                    spd = 1.0 - 0.04 * e
                    p_scale = 1.0 + 0.03 * e
                    p_end = 1.0 + 0.05 * e
                    pause_ms = int(140 * e)
                else:
                    spd = 1.0 + (0.01 if idx == 0 else 0.03) * e
                    p_scale = 1.0 + 0.035 * e
                    p_end = 1.0 + (0.13 if is_q else 0.04) * e
                    en_delta = 0.40 * e
                    bright = 0.16 * e
                    pause_ms = int(230 * e) if not is_last else 0

            elif mood == "reflective":
                spd = 1.0 - 0.07 * e
                p_scale = 1.0 - 0.02 * e
                en_delta = -0.55 * e
                breath = 0.15 * e
                pause_ms = int(220 * e) if not is_last else 0

            else:
                # Neutral / natural statement: let Kokoro's clean natural prosody shine!
                if is_ell:
                    pause_ms = int(280 * e) if not is_last else 0
                elif is_comma_lead:
                    pause_ms = int(110 * e)
                elif not is_last:
                    pause_ms = int(170 * e)

            plans.append(
                ClausePlan(
                    text=full_seg,
                    speed=float(np.clip(spd, 0.78, 1.18)),
                    pitch_scale=float(np.clip(p_scale, 0.88, 1.15)),
                    pitch_end_lift=float(np.clip(p_end, 0.86, 1.18)),
                    energy_delta=float(np.clip(en_delta, -1.8, 1.3)),
                    breathiness=float(np.clip(breath, 0.0, 0.45)),
                    brightness=float(np.clip(bright, 0.0, 0.40)),
                    pause_after_ms=pause_ms,
                    gain_db=float(np.clip(gain_db, -2.5, 1.5)),
                )
            )

        return PerformancePlan(
            text=text,
            mood=mood,
            tempo_raw=tm_u,
            avd=(arousal, valence, dominance),
            has_sigh=has_sigh,
            clauses=plans,
            npu_ms=npu_ms,
        )
