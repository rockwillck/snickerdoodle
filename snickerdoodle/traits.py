"""Parametric Voice Designer: continuous vocal traits + blendable accent vector for Snickerdoodle v2.

Replaces fixed speaker IDs with 12 interpretable, continuous voice controls:
  [0] femininity   (-1.0 deep masculine  .. +1.0 bright feminine)
  [1] gravel       ( 0.0 smooth          .. +1.0 raspy / gravelly / vocal fry)
  [2] breathiness  ( 0.0 crisp / modal   .. +1.0 airy / breathy)
  [3] brightness   (-1.0 warm / dark     .. +1.0 bright / crisp spectral tilt)
  [4] projection   (-1.0 soft / intimate .. +1.0 bold / projected)
  [5..11] accent   (7-way blendable weights summing to 1.0):
                   american, british, scottish_irish, south_asian, australian, east_asian, french
"""

from __future__ import annotations

import numpy as np

ACCENTS: list[str] = [
    "american",
    "british",
    "scottish_irish",
    "south_asian",
    "australian",
    "east_asian",
    "french",
]
ACCENT_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(ACCENTS)}
TRAIT_DIM = 5 + len(ACCENTS)  # 12 continuous voice control dimensions

VCTK_ACCENT_MAP: dict[str, str] = {
    "american": "american",
    "canadian": "american",
    "english": "british",
    "british": "british",
    "welsh": "british",
    "scottish": "scottish_irish",
    "irish": "scottish_irish",
    "northernirish": "scottish_irish",
    "indian": "south_asian",
    "southasian": "south_asian",
    "australian": "australian",
    "newzealand": "australian",
    "southafrican": "british",
    "eastasian": "east_asian",
    "chinese": "east_asian",
    "japanese": "east_asian",
    "korean": "east_asian",
    "french": "french",
}


def accent_vector(accent: str | dict[str, float]) -> np.ndarray:
    """Build a normalized 7-dim accent blend vector from a name or dict of weights."""
    vec = np.zeros(len(ACCENTS), dtype=np.float32)
    if isinstance(accent, str):
        key = VCTK_ACCENT_MAP.get(accent.lower().replace(" ", "").replace("-", "").replace("_", ""), accent.lower())
        idx = ACCENT_TO_IDX.get(key, 0)
        vec[idx] = 1.0
    else:
        for k, w in accent.items():
            key = VCTK_ACCENT_MAP.get(k.lower().replace(" ", "").replace("-", "").replace("_", ""), k.lower())
            if key in ACCENT_TO_IDX:
                vec[ACCENT_TO_IDX[key]] += float(w)
        s = float(vec.sum())
        if s > 1e-6:
            vec /= s
        else:
            vec[0] = 1.0
    return vec


def extract_timbre_traits(mel: np.ndarray, prosody: np.ndarray, wav: np.ndarray) -> np.ndarray:
    """Measure 5 continuous vocal-anatomy traits directly from (mel [80, T], prosody [4, T], wav)."""
    # prosody = [log_f0_norm, voiced, norm_energy, norm_ap]
    log_f0 = prosody[0].astype(np.float32)
    voiced = prosody[1].astype(np.float32) > 0.5
    norm_en = prosody[2].astype(np.float32)
    norm_ap = prosody[3].astype(np.float32)

    mel = mel.astype(np.float32)
    active = voiced | (norm_en > -0.6)
    if active.sum() < 5:
        active = np.ones_like(voiced, dtype=bool)

    # 1. Femininity (-1 deep masculine .. +1 bright feminine): F0 register + formant brightness
    if voiced.sum() >= 5:
        hz = np.exp(log_f0[voiced] * 0.5 + 5.075)
        med_hz = float(np.median(hz))
    else:
        med_hz = 160.0
    # Map ~90 Hz -> -1.0, ~160 Hz -> 0.0, ~240 Hz -> +1.0
    f0_score = float(np.clip((np.log(max(med_hz, 50.0)) - np.log(155.0)) / 0.45, -1.0, 1.0))

    # Spectral centroid over mel bins (0..79) on voiced frames -> vocal tract length cue
    mel_lin = np.exp(np.clip(mel[:, active], -10.0, 4.0))
    bins = np.arange(mel.shape[0], dtype=np.float32)[:, None]
    centroid = float(np.sum(bins * mel_lin) / (np.sum(mel_lin) + 1e-6))
    formant_score = float(np.clip((centroid - 24.0) / 10.0, -1.0, 1.0))
    femininity = float(np.clip(0.75 * f0_score + 0.25 * formant_score, -1.0, 1.0))

    # 2. Gravel / rasp (0 smooth .. +1 gravelly): voiced F0 jitter + low-pitch roughness
    if voiced.sum() >= 8:
        vf0 = log_f0[voiced]
        jitter = float(np.mean(np.abs(np.diff(vf0))))
        low_rough = float(np.mean((norm_ap[voiced] + 1.0) * 0.5)) * (1.0 - 0.3 * max(0.0, femininity))
        gravel = float(np.clip((jitter - 0.03) * 6.0 + 0.4 * max(0.0, low_rough - 0.45), 0.0, 1.0))
    else:
        gravel = 0.2

    # 3. Breathiness (0 crisp .. +1 airy): D4C aperiodicity on active frames
    ap01 = float(np.mean((norm_ap[active] + 1.0) * 0.5))
    breathiness = float(np.clip((ap01 - 0.30) / 0.55, 0.0, 1.0))

    # 4. Brightness (-1 warm/dark .. +1 bright/crisp): high-mel vs low-mel spectral tilt
    low_e = float(np.mean(mel[4:24, active]))
    high_e = float(np.mean(mel[45:76, active]))
    tilt = high_e - low_e  # typically around -3.5 (warm) to -1.2 (bright)
    brightness = float(np.clip((tilt + 2.4) / 1.2, -1.0, 1.0))

    # 5. Projection (-1 soft/intimate .. +1 bold): active RMS energy
    rms = float(np.sqrt(np.mean(wav.astype(np.float32) ** 2) + 1e-9))
    db = 20.0 * np.log10(max(rms, 1e-5))  # typically -28 dB (soft) to -12 dB (bold)
    projection = float(np.clip((db + 19.0) / 7.0, -1.0, 1.0))

    return np.array([femininity, gravel, breathiness, brightness, projection], dtype=np.float32)


def make_voice_vector(
    femininity: float = 0.0,
    gravel: float = 0.2,
    breathiness: float = 0.3,
    brightness: float = 0.0,
    projection: float = 0.1,
    accent: str | dict[str, float] = "american",
) -> np.ndarray:
    """Construct a 12-dim Snickerdoodle v2 voice control vector from user-friendly sliders."""
    timbre = np.array(
        [
            np.clip(femininity, -1.0, 1.0),
            np.clip(gravel, 0.0, 1.0),
            np.clip(breathiness, 0.0, 1.0),
            np.clip(brightness, -1.0, 1.0),
            np.clip(projection, -1.0, 1.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate([timbre, accent_vector(accent)], axis=0).astype(np.float32)
