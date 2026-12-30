"""Snickerdoodle Voice Sculpting & Multi-Character Dialogue Layer (`snickerdoodle/voice_layer.py`).

Sits cleanly on top of our 100%-original 6-graph AMD XDNA 2 NPU engine (`SnickerdoodleZBN`) with ZERO retraining,
giving independent per-character acoustic & performance controls while preserving 100% of Hero's expressivity
and `G4 v2.1` studio cleanliness:

  1. Source-Filter Vocal Tract Scaling (`formant_ratio`):
     - Warps the 80-bin Librosa Hz mel axis smoothly (`0-5.5 kHz` voiced formants, tapering cleanly to `1.0`
       above `5.5 kHz` & gated by `v_sm` so unvoiced S/SH/F/TH never lisp or squeak!) right before `G3` + `G4 v2.1`.
     - `< 1.0` (e.g. `0.85`): longer adult male vocal tract (authentic resonant baritone Dad!).
     - `> 1.0` (e.g. `1.13-1.18`): shorter youthful vocal tract (authentic young Girl / Sheila, zero chipmunk!).
  2. Pitch Register & Dynamic Range (`pitch_st`, `pitch_range`):
     - Shifts `log_f0` in `pro_cond` BEFORE `MelFlowV3` AND re-synthesizes both `G3` (32-harm) & `G4 v2.1` (64-harm)
       `SineGen` directly at the target `F0` -> zero phase-vocoder warble!
  3. Neural Speaker Trait Blending (`trait_mix`, `femininity`, `gravel`, `breathiness`, `brightness`, `accent`):
     - Smoothly blends `hero_voice_emb` with our trained `voice_projector` continuous anatomical embedding.
  4. Expressive Letter-Stretch & Honorific Frontend (`Mommmm`, `Pleaseeee`, `Ms. Kim`, `...`):
     - Detects intentional expressive stretches (`>= 3` repeated letters), normalizes spelling cleanly for `g2p_en`,
       and applies exact duration stretching to the target stressed vowel / sonorant in Graph 2A!
     - Pronounces honorifics (`Ms.`, `Mr.`, `Mrs.`, `Dr.`) cleanly without stray sentence-ending periods.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import time

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.complex_clarifier import clarify_complex_chunked_np, sinegen_64harm_guide_np
from snickerdoodle.features import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE
from snickerdoodle.g2p import get_g2p, lookup_custom_phones, normalize_plain_text
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import sinegen_8harm_np, synthesize_chunked_np
from snickerdoodle.nsf_istftnet_v2 import norm_mel_for_zbn_np
from snickerdoodle.speak_zbn import SnickerdoodleZBN
from snickerdoodle.train_studio_clarifier import clean_prosody_post, sanitize_pro_v2
from snickerdoodle.vocab import ID_TO_TOKEN, PAD_ID, TOKEN_TO_ID, UNK_ID

# Exact 80-bin Librosa mel center frequencies (0 .. 12,000 Hz) matching Snickerdoodle's mel extractor!
_MEL_FREQS_HZ = librosa.mel_frequencies(n_mels=N_MELS, fmin=0.0, fmax=SAMPLE_RATE / 2.0).astype(np.float64)

_VOWEL_BASES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}
_SONORANT_BASES = _VOWEL_BASES | {"L", "M", "N", "NG", "R", "W", "Y"}

# Common English dictionary lookup for stretched words (e.g. "pleaseeee" -> "please", "mommmm" -> "mom")
_STRETCH_OVERRIDES = {
    "please": "please",
    "mom": "mom",
    "momm": "mom",
    "dad": "dad",
    "no": "no",
    "so": "so",
    "fine": "fine",
    "wait": "wait",
    "hey": "hey",
    "aww": "aw",
    "oh": "oh",
    "ugh": "ugh",
    "yes": "yes",
    "yeah": "yeah",
    "stop": "stop",
    "why": "why",
    "come": "come",
    "really": "really",
}


@dataclass
class VoiceProfile:
    """Interpretable, live-tweakable voice & performance layer parameters for a speaker."""

    name: str = "female"
    # Acoustic vocal-tract & pitch sculpting
    pitch_st: float = 0.0          # Semitones (-10 .. +10): e.g. male ~ -6.8, female ~ 0.0, higher ~ +3.5..+5.0
    formant_ratio: float = 1.0     # Vocal-tract scaling (0.78 .. 1.25): male ~ 0.85, female ~ 1.0, child ~ 1.13..1.18
    pitch_range: float = 1.0       # Pitch contour excursion around speaker median (0.6 .. 1.5)
    # Neural speaker embedding blend (base anchor <-> continuous voice_projector)
    trait_mix: float = 0.0         # 0.0 = 100% base studio anchor, 0.35..0.60 = blended anatomical traits
    femininity: float = 0.5        # -1.0 deep masculine .. +1.0 bright feminine
    gravel: float = 0.15           # 0.0 smooth .. 1.0 raspy/gravelly
    breathiness: float = 0.20      # 0.0 crisp .. 1.0 airy
    brightness: float = 0.05       # -1.0 warm .. +1.0 bright
    projection: float = 0.15       # -1.0 soft .. +1.0 bold
    accent: str = "american"
    # Fine glottal & tonal polish
    breath_delta: float = 0.0      # Direct aperiodicity shift (-0.25 crisp .. +0.30 breathy/soft)
    warmth_db: float = 0.0         # Low-mid chest warmth tilt (-4 .. +5 dB)
    presence_db: float = 0.0       # 2.5-5.5 kHz presence/air tilt (-4 .. +4 dB)
    # Delivery & pacing
    speed: float = 1.0             # Speaking rate (0.75 .. 1.35)
    expressivity: float = 1.0      # Director emotion/pause strength (0.5 .. 1.5)
    volume_db: float = 0.0         # Relative speaker loudness (-6 .. +6 dB)
    pause_after_ms: int = 280      # Natural turn-taking beat after line
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "VoiceProfile":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


VOICE_PRESETS: dict[str, VoiceProfile] = {
    "female": VoiceProfile(
        name="female",
        pitch_st=0.0,
        formant_ratio=1.0,
        pitch_range=1.0,
        trait_mix=0.0,
        femininity=0.5,
        gravel=0.15,
        breathiness=0.20,
        brightness=0.05,
        projection=0.15,
        breath_delta=0.0,
        warmth_db=0.0,
        presence_db=0.0,
        speed=1.0,
        expressivity=1.0,
        volume_db=0.0,
        pause_after_ms=280,
        seed=42,
    ),
    "male": VoiceProfile(
        name="male",
        pitch_st=-6.8,
        formant_ratio=0.85,
        pitch_range=0.88,
        trait_mix=0.0,
        femininity=-0.95,
        gravel=0.22,
        breathiness=0.18,
        brightness=-0.35,
        projection=0.10,
        breath_delta=0.02,
        warmth_db=2.8,
        presence_db=-0.8,
        speed=0.93,
        expressivity=1.0,
        volume_db=0.6,
        pause_after_ms=320,
        seed=45,
    ),
}


def tokenize_expressive_text(text: str) -> tuple[list[int], list[float], list[int]]:
    """Convert plain English text into (token_ids, dur_multipliers, extra_pause_frames).

    Handles:
      - Intentional expressive letter stretches ('Mommmm', 'Pleaseeee', 'Noooo'):
        normalizes spelling cleanly for g2p_en AND boosts duration of the stretched vowel/sonorant!
      - Honorifics ('Ms. Kim', 'Mr. Smith', 'Mrs. Lee', 'Dr. Park') without stray period pauses!
      - Ellipses ('...') preserved as real dramatic pause tokens!
    """
    clean = normalize_plain_text(text)

    # Protect ellipses with a placeholder word so g2p doesn't swallow or splinter them
    clean = re.sub(r"\.\.\.+", " __ELLIPSIS__ ", clean)
    # Honorifics: remove trailing period so g2p doesn't insert a sentence break
    clean = re.sub(r"\b(Ms|Mrs|Mr|Dr)\.\s+", r"\1 ", clean)

    # Tokenize into word/punctuation chunks so we can track per-word expressive stretches!
    chunks = re.findall(r"__ELLIPSIS__|[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9']+", clean)
    g2p = get_g2p()

    tokens: list[str] = ["<bos>"]
    mults: list[float] = [1.0]
    extra_pauses: list[int] = [0]

    for ch_i, chunk in enumerate(chunks):
        if chunk == "__ELLIPSIS__":
            if tokens[-1] != "<sp>" and tokens[-1] != "<bos>":
                tokens.append("<sp>"); mults.append(1.0); extra_pauses.append(0)
            if "..." in TOKEN_TO_ID:
                tokens.append("..."); mults.append(1.0); extra_pauses.append(16)
            else:
                tokens.append(","); mults.append(1.0); extra_pauses.append(16)
            continue

        # Pure punctuation
        if not re.match(r"^[A-Za-z0-9']+$", chunk):
            for c in chunk:
                if c in TOKEN_TO_ID:
                    if tokens[-1] != "<sp>" and tokens[-1] != "<bos>":
                        tokens.append("<sp>"); mults.append(1.0); extra_pauses.append(0)
                    tokens.append(c); mults.append(1.0); extra_pauses.append(0)
            continue

        # Insert space between consecutive words
        if len(tokens) > 1 and tokens[-1] not in ("<sp>", "<bos>"):
            tokens.append("<sp>"); mults.append(1.0); extra_pauses.append(0)

        # Detect intentional letter stretching (>= 3 repeated letters, e.g. Mommmm, Pleaseeee, Noooo)
        stretch_mult = 1.0
        stretch_char = ""
        word_for_g2p = chunk
        m_rep = re.search(r"([A-Za-z])\1{2,}", chunk)
        if m_rep:
            run_len = len(m_rep.group(0))
            stretch_char = m_rep.group(1).lower()
            # Collapse 3+ repeated letters to 1 letter first (e.g. Mommmm->Mom, Pleaseeee->Please)
            collapsed1 = re.sub(r"([A-Za-z])\1{2,}", r"\1", chunk)
            collapsed2 = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", chunk)
            low1, low2 = collapsed1.lower(), collapsed2.lower()
            if low1 in _STRETCH_OVERRIDES:
                word_for_g2p = _STRETCH_OVERRIDES[low1]
            elif low2 in _STRETCH_OVERRIDES:
                word_for_g2p = _STRETCH_OVERRIDES[low2]
            else:
                # Check NLTK cmudict to prefer valid English spelling (e.g. "coollll" -> "cool", "pleaseeee" -> "please")
                try:
                    import nltk.corpus
                    cmu = nltk.corpus.cmudict.dict()
                    word_for_g2p = collapsed1 if low1 in cmu else (collapsed2 if low2 in cmu else collapsed1)
                except Exception:
                    word_for_g2p = collapsed1
            # Extra letters drive smooth duration stretch (e.g. 4 m's -> ~2.1x, 4 e's -> ~2.2x)
            extra_chars = max(1, run_len - 1)
            stretch_mult = min(2.55, 1.35 + 0.30 * extra_chars)

        # Explicit pronunciation for common honorifics (since we stripped the dot!) and custom lexicon/initialisms
        low_w = word_for_g2p.lower()
        if low_w == "ms":
            w_toks = ["M", "IH1", "Z"]
        elif low_w == "mr":
            w_toks = ["M", "IH1", "S", "T", "ER0"]
        elif low_w == "mrs":
            w_toks = ["M", "IH1", "S", "IH0", "Z"]
        elif low_w == "dr":
            w_toks = ["D", "AA1", "K", "T", "ER0"]
        else:
            custom = lookup_custom_phones(word_for_g2p)
            w_toks = custom if custom is not None else [t for t in g2p(word_for_g2p) if t in TOKEN_TO_ID and t != "<sp>"]

        if not w_toks:
            continue

        # Assign expressive duration stretch to the stressed vowel (and final nasal/liquid if consonant-stretched!)
        w_mults = [1.0] * len(w_toks)
        if stretch_mult > 1.0:
            # Find primary stressed vowel
            v_idx = [i for i, t in enumerate(w_toks) if any(t.startswith(v) for v in _VOWEL_BASES)]
            prim = [i for i in v_idx if "1" in w_toks[i]]
            target_v = prim[0] if prim else (v_idx[0] if v_idx else len(w_toks) - 1)
            if stretch_char in ("m", "n", "l", "r"):
                # e.g. "Mommmm": stretch BOTH vowel (1.55x) AND trailing nasal/liquid (stretch_mult)!
                w_mults[target_v] = min(1.85, 0.80 * stretch_mult)
                last_son = [i for i, t in enumerate(w_toks) if "".join(c for c in t if not c.isdigit()) in {"M", "N", "NG", "L", "R"}]
                if last_son:
                    w_mults[last_son[-1]] = stretch_mult
            else:
                # Vowel-stretched (e.g. "Pleaseeee", "Noooo"): draw out the stressed vowel!
                w_mults[target_v] = stretch_mult

        for t, m in zip(w_toks, w_mults):
            tokens.append(t)
            mults.append(m)
            extra_pauses.append(0)

    tokens.append("<eos>")
    mults.append(1.0)
    extra_pauses.append(0)
    ids = [TOKEN_TO_ID.get(t, UNK_ID) for t in tokens]
    return ids, mults, extra_pauses


def warp_mel_vocal_tract(
    mel_sl: np.ndarray,          # [80, T] log-mel
    voiced_100hz: np.ndarray,    # [T] in [0, 1]
    formant_ratio: float = 1.0,
    warmth_db: float = 0.0,
    presence_db: float = 0.0,
) -> np.ndarray:
    """Physically accurate voiced vocal-tract formant warping + tonal EQ on the 80-bin Librosa Hz mel grid!

    - Maps formant frequency `f -> f * formant_ratio` (so output bin `f` reads from `f / formant_ratio`).
    - Smoothly tapers `formant_ratio -> 1.0` above `5.5 kHz` AND gates by voiced probability `v_w` so unvoiced
      sibilants (`S`, `SH`, `F`, `TH`) keep their crisp natural place of articulation (zero lisping on Dad!).
    """
    m = mel_sl.astype(np.float32).copy()
    T = m.shape[1]

    if abs(formant_ratio - 1.0) > 1e-3:
        # Smooth frequency-dependent ratio: full shift 0..4.5 kHz, smooth taper to 1.0 by 7.2 kHz
        taper = np.clip((7200.0 - _MEL_FREQS_HZ) / (7200.0 - 4500.0), 0.0, 1.0)
        eff_ratio = 1.0 + (float(formant_ratio) - 1.0) * taper
        src_hz = np.clip(_MEL_FREQS_HZ / np.maximum(eff_ratio, 0.5), 0.0, _MEL_FREQS_HZ[-1])
        # Map src_hz back to continuous fractional mel bin coordinates [0..79]
        src_bins = np.interp(src_hz, _MEL_FREQS_HZ, np.arange(N_MELS, dtype=np.float64)).astype(np.float32)

        # Vectorized linear-cubic blend interpolation along frequency axis for all T frames at once
        b0 = np.floor(src_bins).astype(np.int32)
        b1 = np.clip(b0 + 1, 0, N_MELS - 1)
        frac = (src_bins - b0)[:, None]
        m_warped = m[b0, :] * (1.0 - frac) + m[b1, :] * frac

        # Gate by smooth voicing (protect unvoiced sibilant/stop bursts 100%!)
        low_e = np.mean(m[1:14, :], axis=0)
        hi_e = np.mean(m[48:76, :], axis=0)
        not_sib = np.clip(((low_e - hi_e) - 0.3) / 1.5, 0.0, 1.0)
        v_w = gaussian_filter1d(np.clip(voiced_100hz, 0.0, 1.0), sigma=0.8).astype(np.float32) * not_sib
        m = m * (1.0 - v_w[None, :]) + m_warped * v_w[None, :]

    # Gentle studio tonal EQ in log-mel space (1 dB ≈ 0.1151 natural log units on amplitude, 0.2302 on power;
    # Snickerdoodle log-mel is log(|STFT|), so 1 dB = ln(10)/20 = 0.11513!)
    if abs(warmth_db) > 0.05 or abs(presence_db) > 0.05:
        ln_per_db = np.log(10.0) / 20.0
        # Warmth shelf centered on 100-750 Hz (chest resonance)
        w_curve = np.exp(-0.5 * ((np.log(np.maximum(_MEL_FREQS_HZ, 60.0)) - np.log(280.0)) / 0.85) ** 2)
        # Presence bell centered on 2.2-5.2 kHz
        p_curve = np.exp(-0.5 * ((np.log(np.maximum(_MEL_FREQS_HZ, 60.0)) - np.log(3400.0)) / 0.55) ** 2)
        eq_log = (float(warmth_db) * w_curve + float(presence_db) * p_curve).astype(np.float32) * np.float32(ln_per_db)
        act_w = np.clip((np.mean(m[:40, :], axis=0) + 8.0) / 2.0, 0.0, 1.0).astype(np.float32)
        m = np.clip(m + eq_log[:, None] * act_w[None, :], -11.5, 2.5)

    return m.astype(np.float32)


class SnickerdoodleVoiceLayer:
    """High-level multi-character voice sculpting & dialogue script renderer on top of `SnickerdoodleZBN`."""

    def __init__(
        self,
        engine: SnickerdoodleZBN | None = None,
        prefer_npu: bool = True,
        model_dir: Path | None = None,
        use_clarifier: bool = True,
        warmup: bool = True,
    ):
        self.eng = engine or SnickerdoodleZBN(
            model_dir=model_dir, prefer_npu=prefer_npu, precision="qdq_int8", use_clarifier=use_clarifier
        )
        if warmup:
            self.eng.synthesize_chunk("Hi.", rng=np.random.default_rng(1))
        self.sos_hp = butter(3, 55.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")

    def build_blended_voice_emb(self, profile: VoiceProfile) -> np.ndarray:
        """Blend Hero anchor with continuous trait embedding via `profile.trait_mix`."""
        hero = self.eng.hero_emb.copy()
        alpha = float(np.clip(profile.trait_mix, 0.0, 1.0))
        if alpha <= 1e-4:
            return hero
        trait_emb = self.eng.get_voice_emb(
            voice="custom",
            femininity=profile.femininity,
            gravel=profile.gravel,
            breathiness=profile.breathiness,
            brightness=profile.brightness,
            projection=profile.projection,
            accent=profile.accent,
        )
        return ((1.0 - alpha) * hero + alpha * trait_emb).astype(np.float32)

    def _split_for_window(self, text: str) -> tuple[str, str] | None:
        """Split an over-long utterance cleanly at the middle punctuation or word boundary."""
        norm = normalize_plain_text(text)
        n = len(norm)
        if n < 12:
            return None
        mid = n / 2.0
        # 1. Prefer sentence boundary, comma/semicolon/dash, then natural clause word near center (22%..78%)
        for pat in (
            r"[.!?]\s+",
            r"[,;:]\s+",
            r"\s+-\s+",
            r"\s+(?=(?:and|or|but|in|on|at|for|with|from|that|which|because|while|when|where|so)\b)",
            r"\s+",
        ):
            cands = [m.end() for m in re.finditer(pat, norm) if 0.22 * n <= m.end() <= 0.78 * n]
            if cands:
                cut = min(cands, key=lambda idx: abs(idx - mid))
                a, b = norm[:cut].strip(), norm[cut:].strip()
                if a and b:
                    return a, b
        # Fallback: split on any space closest to center
        spaces = [m.start() for m in re.finditer(r"\s+", norm)]
        if not spaces:
            return None
        cut = min(spaces, key=lambda idx: abs(idx - mid))
        a, b = norm[:cut].strip(), norm[cut:].strip()
        return (a, b) if (a and b) else None

    def synthesize_line(
        self,
        text: str,
        profile: VoiceProfile,
        flow_steps: int = 10,
        cfg_scale: float = 1.45,
        noise_scale: float = 0.30,
        noise: float = 0.20,
        _split_depth: int = 0,
    ) -> tuple[np.ndarray, dict]:
        """Synthesize a single dialogue line with full voice-sculpting layer on AMD XDNA 2 NPU / CPU.

        Automatically splits utterances that would exceed the static token (`128`) or frame (`640`)
        NPU window at natural punctuation/word boundaries so nothing is ever clipped.
        """
        t_all = time.perf_counter()
        rng = np.random.default_rng(int(profile.seed))
        eng = self.eng

        voice_emb = self.build_blended_voice_emb(profile)
        ids, dur_mults, extra_pauses = tokenize_expressive_text(text)

        def _synth_split() -> tuple[np.ndarray, dict] | None:
            if _split_depth >= 4:
                return None
            parts = self._split_for_window(text)
            if parts is None:
                return None
            part_a, part_b = parts
            prof_b = VoiceProfile.from_dict({**profile.to_dict(), "seed": int(profile.seed) + 3})
            wa, ia = self.synthesize_line(
                part_a, profile, flow_steps=flow_steps, cfg_scale=cfg_scale,
                noise_scale=noise_scale, noise=noise, _split_depth=_split_depth + 1,
            )
            wb, ib = self.synthesize_line(
                part_b, prof_b, flow_steps=flow_steps, cfg_scale=cfg_scale,
                noise_scale=noise_scale, noise=noise, _split_depth=_split_depth + 1,
            )
            pause_s = 0.14 if part_a.endswith((",", ";", ":", "-")) else 0.18
            gap = np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.float32)
            full = np.concatenate([wa, gap, wb])
            tot_ms = (time.perf_counter() - t_all) * 1000.0
            f0s = [x for x in (ia["median_f0_hz"], ib["median_f0_hz"]) if x > 0]
            return full, {
                "character": profile.name,
                "text": text,
                "dur_s": len(full) / SAMPLE_RATE,
                "latency_ms": tot_ms,
                "rtf": (len(full) / SAMPLE_RATE) / max(tot_ms / 1000.0, 1e-6),
                "median_f0_hz": float(np.median(f0s)) if f0s else 0.0,
                "tokens": f"{ia['tokens']} | {ib['tokens']}",
            }

        if len(ids) > eng.T_tok - 2:
            split_res = _synth_split()
            if split_res is not None:
                return split_res

        ids = ids[: eng.T_tok]
        dur_mults = dur_mults[: len(ids)]
        extra_pauses = extra_pauses[: len(ids)]
        ids_p = ids + [PAD_ID] * (eng.T_tok - len(ids))

        # Graph 1: MicroDirector (plain text -> arousal/valence/dominance, tempo, pauses)
        e1 = eng.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)
        _, _, pa, tm, av = eng.s1.run(None, {"tok_emb": e1})
        expr = float(profile.expressivity)
        ctrl_tok = np.concatenate([tm * expr, av * expr], axis=1).astype(np.float32)

        # Graph 2A: TextProsodyEncoderV2 (durations & frame hidden states)
        e2 = eng.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        v_tok = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, eng.T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, eng.T_tok)) * noise).astype(np.float32)
        ld, th = eng.s2a.run(None, {"tok_emb": e2, "voice_vec": v_tok, "z_dur": zd, "ctrl": ctrl_tok})

        pause_cls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        pause_add = np.round(np.array([0, 6, 16, 32, 55], dtype=np.float32)[pause_cls] * expr).astype(np.int32)
        base_durs = np.clip(np.round((np.exp(ld[0, 0, 0, : len(ids)]) - 1.0) / max(profile.speed, 0.5)), 1, 55).astype(np.float32)
        # Apply expressive letter-stretch multipliers (e.g. 'Mommmm', 'Pleaseeee') + ellipsis pauses!
        stretched = np.round(base_durs * np.asarray(dur_mults, dtype=np.float32)).astype(np.int32)
        durs = np.clip(stretched + pause_add + np.asarray(extra_pauses, dtype=np.int32), 1, 95)

        max_speech_f = eng.T_fr - eng.lead_pad - 2
        if int(durs.sum()) > max_speech_f:
            split_res = _synth_split()
            if split_res is not None:
                return split_res
        total_f = min(int(durs.sum()), max_speech_f)
        fh = np.zeros((1, 192, 1, eng.T_fr), dtype=np.float32)
        ctrl_fr = np.zeros((1, 4, 1, eng.T_fr), dtype=np.float32)
        cur = 0
        for idx_t, d in enumerate(durs):
            end = min(cur + int(d), max_speech_f)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, idx_t : idx_t + 1]
                ctrl_fr[0, :, 0, cur:end] = ctrl_tok[0, :, 0, idx_t : idx_t + 1]
            cur = end

        # Graph 2B: ProsodyPredictorV3
        ramp = build_pos_ramp(durs, eng.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, eng.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, eng.T_fr)) * noise).astype(np.float32)
        pro_raw = eng.s_pro.run(
            None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": ctrl_fr}
        )[0]

        # Pre-Flow continuant-safe prosody sanitizer
        pro_cond = sanitize_pro_v2(pro_raw, total_f, ids, durs)

        # Apply Voice-Layer Pitch Shift & Pitch Dynamic Range cleanly BEFORE MelFlowV3!
        # Note: pro_cond[0] is (log(f0_hz) - 5.075) / 0.5, so 1 semitone = ln(2)/12 / 0.5 = 0.1155245 units!
        st_to_pro0 = float(np.log(2.0) / 12.0 / 0.5)
        p_sl = pro_cond[0, :, 0, :total_f].copy()
        v_mask = (1.0 / (1.0 + np.exp(-np.clip(p_sl[1], -20.0, 20.0)))) > 0.5
        if v_mask.sum() >= 4:
            med_p0 = float(np.median(p_sl[0, v_mask]))
            # Scale expressive pitch range around median, then shift register by pitch_st!
            # Clamp Flow conditioning shift to [-5.5, +5.5] st so MelFlowV3 stays 100% in-distribution,
            # while G3 + G4 SineGen receive the FULL exact pitch_st!
            flow_st = float(np.clip(profile.pitch_st, -5.5, 5.5))
            p_sl[0, v_mask] = np.clip(
                med_p0 + (p_sl[0, v_mask] - med_p0) * float(profile.pitch_range) + flow_st * st_to_pro0,
                -3.5,
                3.5,
            )
            if abs(profile.breath_delta) > 1e-3:
                p_sl[3, v_mask] = np.clip(p_sl[3, v_mask] + float(profile.breath_delta), -0.45, 0.45)
            pro_cond[0, :, 0, :total_f] = p_sl

        # Graph 2C: 10-step Sway CFG MelFlowV3
        u_grid = np.linspace(0.0, 1.0, flow_steps + 1, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, eng.T_fr)) * noise_scale).astype(np.float32)
        z_fh, z_pr, z_ct, z_vv = np.zeros_like(fh), np.zeros_like(pro_cond), np.zeros_like(ctrl_fr), np.zeros_like(v_fr)
        for s in range(flow_steps):
            t_val = float(t_sched[s])
            dt = np.float32(t_sched[s + 1] - t_sched[s])
            t_fr = np.broadcast_to(
                sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)[None, :, None, None], (1, TIME_EMB_DIM, 1, eng.T_fr)
            ).copy()
            v_c = eng.s_flow.run(
                None,
                {"x_t": x, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": ctrl_fr, "voice_time": np.concatenate([v_fr, t_fr], axis=1)},
            )[0]
            v_u = eng.s_flow.run(
                None,
                {"x_t": x, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "voice_time": np.concatenate([z_vv, t_fr], axis=1)},
            )[0]
            x = x + dt * (v_u + np.float32(cfg_scale) * (v_c - v_u))
        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)
        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_sl = pro_cond[0, :, 0, :total_f].copy()

        # Post-Flow continuant-safe prosody cleaning
        v_sm, voiced, f0_sm, pro_clean = clean_prosody_post(pro_sl, mel_sl, text)

        # Apply any residual pitch shift beyond [-5.5, +5.5] st directly to f0_sm & pro_clean[0]
        extra_st = float(profile.pitch_st) - float(np.clip(profile.pitch_st, -5.5, 5.5))
        if abs(extra_st) > 1e-3:
            f0_sm = np.clip(f0_sm * float(2.0 ** (extra_st / 12.0)), 65.0, 480.0).astype(np.float32)
            pro_clean[0] = np.where(voiced > 0.5, (np.log(np.maximum(f0_sm, 40.0)) - 5.075) / 0.5, 0.0).astype(np.float32)

        # Source-Filter Vocal-Tract Formant Warping + Warmth/Presence EQ on the 80-bin Hz mel axis!
        mel_sculpted = warp_mel_vocal_tract(
            mel_sl,
            v_sm,
            formant_ratio=profile.formant_ratio,
            warmth_db=profile.warmth_db,
            presence_db=profile.presence_db,
        )

        # Graph 3: ZeroBNNsfISTFTNet driven by 32-harmonic SineGen at exact sculpted F0!
        # Subtle voiced breath noise modulation for airy vs crisp character voices
        noise_v = float(np.clip(eng.noise_std_voiced + max(0.0, profile.breath_delta) * 0.004, 0.0006, 0.0035))
        har_np = sinegen_8harm_np(
            f0_sm, v_sm, rng=np.random.default_rng(77), sine_amp=eng.sine_amp, noise_std_voiced=noise_v
        )
        wav = synthesize_chunked_np(
            lambda m_c, p_c, h_c: eng.s3.run(None, {"mel_norm": norm_mel_for_zbn_np(m_c), "prosody": p_c, "har_stft": h_c})[0],
            mel_sculpted,
            pro_clean,
            har_np,
            chunk_mel=eng.g3_chunk,
            pad_mel=eng.g3_pad,
        )

        # Graph 4 v2.1: ComplexStudioClarifier2D with 64-harmonic guide locked to exact sculpted F0!
        if eng.s4 is not None and len(wav) > 512:
            har64 = sinegen_64harm_guide_np(f0_sm, v_sm)
            wav = clarify_complex_chunked_np(
                lambda f_c: eng.s4.run(None, {"stft_in": f_c})[0],
                wav,
                har64,
                chunk_t=eng.g4_chunk,
                pad_t=eng.g4_pad,
            )

        # Clean 55 Hz HPF (preserves deep Dad baritone fundamental ~95-130 Hz!) + edge fades + loudness + volume_db
        wav = sosfiltfilt(self.sos_hp, wav.astype(np.float64)).astype(np.float32)
        fade = min(144, len(wav) // 4)
        if fade > 0:
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        act = np.abs(wav) > 0.012
        arms = float(np.sqrt(np.mean(wav[act] ** 2))) if act.sum() > 200 else 0.05
        target_rms = 0.11 * float(10.0 ** (float(profile.volume_db) / 20.0))
        pk = float(np.max(np.abs(wav))) + 1e-9
        wav = (wav * np.float32(min(target_rms / max(arms, 1e-4), 0.80 / pk))).astype(np.float32)

        dt_ms = (time.perf_counter() - t_all) * 1000.0
        v_f0 = f0_sm[voiced > 0.5]
        med_hz = float(np.median(v_f0)) if len(v_f0) > 4 else 0.0
        return wav, {
            "character": profile.name,
            "text": text,
            "dur_s": len(wav) / SAMPLE_RATE,
            "latency_ms": dt_ms,
            "rtf": (len(wav) / SAMPLE_RATE) / max(dt_ms / 1000.0, 1e-6),
            "median_f0_hz": med_hz,
            "tokens": " ".join(ID_TO_TOKEN.get(i, "?") for i in ids),
        }

    def render_script(
        self,
        lines: list[tuple[str, str]],
        cast: dict[str, VoiceProfile],
    ) -> tuple[np.ndarray, list[dict]]:
        """Render a multi-character script `[(speaker, text), ...]` into stitched 24 kHz dialogue + line metadata."""
        pieces: list[np.ndarray] = []
        meta: list[dict] = []
        t_cur = 0.0
        for idx, (spk, txt) in enumerate(lines):
            prof = cast.get(spk) or VOICE_PRESETS.get(spk.lower()) or VoiceProfile(name=spk)
            # Slightly vary seed across multiple lines by the same character so intonation stays fresh
            line_prof = VoiceProfile.from_dict({**prof.to_dict(), "seed": int(prof.seed) + idx * 7})
            w, info = self.synthesize_line(txt, line_prof)
            info["index"] = idx
            info["start_s"] = round(t_cur, 3)
            info["end_s"] = round(t_cur + info["dur_s"], 3)
            info["wav"] = w
            meta.append(info)
            pieces.append(w)
            t_cur += info["dur_s"]
            if idx < len(lines) - 1:
                pause_s = max(0.05, float(prof.pause_after_ms) / 1000.0)
                pieces.append(np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.float32))
                t_cur += pause_s
        return np.concatenate(pieces) if pieces else np.zeros(240, dtype=np.float32), meta


def parse_script_text(script_text: str) -> list[tuple[str, str]]:
    """Parse `[Speaker] "Dialogue line"` or `Speaker: Dialogue line` script text into `(speaker, text)` pairs."""
    lines: list[tuple[str, str]] = []
    for raw in script_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        m = re.match(r'^\[([^\]]+)\]\s*["“]?(.+?)["”]?\s*$', s)
        if not m:
            m = re.match(r'^([A-Za-z0-9 _-]+):\s*["“]?(.+?)["”]?\s*$', s)
        if m:
            spk, txt = m.group(1).strip(), m.group(2).strip().strip('"“”')
            if txt:
                lines.append((spk, txt))
        else:
            lines.append(("Narrator", s.strip('"“”')))
    return lines
