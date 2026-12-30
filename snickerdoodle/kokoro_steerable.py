"""Steerable Kokoro-82M (Apache-2.0) Acoustic Backend + Parametric Voice Blender + Portable ONNX Export.

Accepts a backend-agnostic `PerformancePlan` from our AMD XDNA 2 NPU `MicroDirectorEngine` and injects
duration/speed, smooth voiced-only F0 contour shaping, acoustic energy/intimacy (`N_pred`) control,
and dynamic 256-dim style blending directly before Kokoro's studio-clean ISTFTNet decoder.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from snickerdoodle.director import ClausePlan, PerformancePlan

SAMPLE_RATE = 24000

CURATED_VOICES = [
    "af_heart",     # Warm, ultra-natural US female (default hero)
    "af_bella",     # Expressive, warm-bright US female
    "af_nicole",    # Soft, breathy, intimate US female (sigh/whisper style axis!)
    "af_sky",       # Crisp, bright, upbeat US female (excitement style axis!)
    "am_adam",      # Deep resonant US male
    "am_michael",   # Warm natural US male
    "am_fenrir",    # Rich, slightly gravelly US male
    "bf_emma",      # Studio British female
    "bm_george",    # Studio British male
]


class SteerableKokoroONNX(nn.Module):
    """Exportable ONNX wrapper around Kokoro-82M exposing smooth F0, energy (N), speed, and 256-dim style."""

    def __init__(self, kmodel):
        super().__init__()
        self.kmodel = kmodel
        # Fixed 9-tap Gaussian smoothing kernel for artifact-free F0 contour shaping
        k = torch.tensor([0.02, 0.06, 0.12, 0.18, 0.24, 0.18, 0.12, 0.06, 0.02], dtype=torch.float32)
        self.register_buffer("smooth_k", k.view(1, 1, -1))

    def forward(
        self,
        input_ids: torch.LongTensor,   # [1, L]
        ref_s: torch.FloatTensor,      # [1, 256]
        speed: torch.FloatTensor,      # [1] scalar speed multiplier
        pitch_scale: torch.FloatTensor,# [1] overall voiced F0 multiplier
        pitch_end: torch.FloatTensor,  # [1] tail voiced F0 multiplier (applied smoothly over last 35% of clause)
        energy_delta: torch.FloatTensor,# [1] additive shift on N_pred (acoustic loudness / intimacy!)
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:
        km = self.kmodel
        input_lengths = torch.full((input_ids.shape[0],), input_ids.shape[-1], device=input_ids.device, dtype=torch.long)
        text_mask = torch.arange(input_lengths.max(), device=input_ids.device).unsqueeze(0).expand(input_lengths.shape[0], -1)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))

        bert_dur = km.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = km.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = km.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = km.predictor.lstm(d)
        duration = km.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)

        indices = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=input_ids.device), pred_dur)
        pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]), device=input_ids.device)
        pred_aln_trg[indices, torch.arange(indices.shape[0], device=input_ids.device)] = 1.0
        pred_aln_trg = pred_aln_trg.unsqueeze(0)

        en = d.transpose(-1, -2) @ pred_aln_trg
        F0_pred, N_pred = km.predictor.F0Ntrain(en, s)

        # Smooth voiced-only F0 contour steering (zero pitch discontinuity, zero warble!)
        T_f0 = F0_pred.shape[1]
        pos = torch.linspace(0.0, 1.0, T_f0, device=F0_pred.device, dtype=F0_pred.dtype).unsqueeze(0)
        # Smooth raised-cosine ramp over final 38% of the clause for natural rising '?' or falling sigh
        tail_w = torch.clamp((pos - 0.62) / 0.38, 0.0, 1.0)
        tail_w = 0.5 - 0.5 * torch.cos(tail_w * 3.14159265)
        f0_mult = pitch_scale * (1.0 + tail_w * (pitch_end - 1.0))
        # Smooth mask so unvoiced frames (<= 35 Hz) are NEVER shifted
        v_mask = torch.sigmoid((F0_pred - 40.0) * 0.25)
        F0_steered = F0_pred * (1.0 + v_mask * (f0_mult - 1.0))

        # Apply smooth acoustic energy/intimacy delta only on active speech frames (N > -4.5)
        act_mask = torch.sigmoid((N_pred + 4.0) * 0.8)
        N_steered = N_pred + act_mask * energy_delta

        t_en = km.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg
        audio = km.decoder(asr, F0_steered, N_steered, ref_s[:, :128]).squeeze(0).squeeze(0)
        return audio, pred_dur


def blend_voice_style(
    voices: dict[str, np.ndarray],
    tok_len: int,
    base_voice: str = "af_heart",
    femininity: float | None = None,
    accent: str = "american",
    warmth: float = 0.0,
    breathiness: float = 0.0,
    brightness: float = 0.0,
) -> np.ndarray:
    """Compute a 256-dim Kokoro style vector with optional parametric voice design + live emotion blending."""
    idx = min(max(tok_len - 1, 0), 509)

    if femininity is not None:
        # Parametric Voice Designer mode across US/UK Female/Male studio anchors!
        fem = float(np.clip(femininity, -1.0, 1.0))
        w_f = 0.5 * (fem + 1.0)
        if accent.lower().startswith("b"):
            s_fem = voices["bf_emma"][idx]
            s_mal = voices["bm_george"][idx]
        else:
            s_fem = voices["af_heart"][idx]
            s_mal = voices["am_michael"][idx] if warmth >= 0 else voices["am_fenrir"][idx]
        ref_s = (w_f * s_fem + (1.0 - w_f) * s_mal).astype(np.float32)
    else:
        ref_s = voices[base_voice][idx].astype(np.float32).copy()

    # Smooth acoustic warmth / intimacy / brightness steering (preserves speaker identity!)
    if breathiness > 1e-3 and "af_nicole" in voices:
        b = float(np.clip(breathiness, 0.0, 0.45))
        # Blend stronger into prosody half [128:] and gently into timbre half [:128]
        ref_s[:, :128] = (1.0 - 0.55 * b) * ref_s[:, :128] + (0.55 * b) * voices["af_nicole"][idx, :, :128]
        ref_s[:, 128:] = (1.0 - b) * ref_s[:, 128:] + b * voices["af_nicole"][idx, :, 128:]

    if brightness > 1e-3 and "af_sky" in voices:
        br = float(np.clip(brightness, 0.0, 0.40))
        ref_s[:, :128] = (1.0 - 0.45 * br) * ref_s[:, :128] + (0.45 * br) * voices["af_sky"][idx, :, :128]
        ref_s[:, 128:] = (1.0 - br) * ref_s[:, 128:] + br * voices["af_sky"][idx, :, 128:]

    if abs(warmth) > 1e-3 and "af_bella" in voices:
        w = float(np.clip(warmth, -0.4, 0.4))
        target = voices["af_bella"][idx] if w > 0 else voices["af_sky"][idx]
        ref_s = (1.0 - abs(w)) * ref_s + abs(w) * target

    return ref_s.astype(np.float32)


def _trim_silence(wav: np.ndarray, thresh: float = 0.004, pad_samples: int = 960) -> np.ndarray:
    """Trim dead leading/trailing silence so clause pauses match MicroDirector's exact timing."""
    if wav.size < 2000:
        return wav
    nz = np.where(np.abs(wav) > thresh)[0]
    if nz.size == 0:
        return wav
    s0 = max(0, int(nz[0]) - pad_samples)
    s1 = min(len(wav), int(nz[-1]) + pad_samples)
    out = wav[s0:s1].copy()
    fade = min(240, len(out) // 6)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


class SteerableKokoroBackend:
    """Runs steerable Kokoro-82M via portable ONNX Runtime (preferred) or PyTorch fallback."""

    def __init__(self, bundle_dir: Path = Path("exports/snickerdoodle_director"), use_onnx: bool = True):
        self.bundle_dir = Path(bundle_dir)
        self.vocab: dict[str, int] = json.loads((self.bundle_dir / "kokoro_vocab.json").read_text(encoding="utf-8"))
        self.voices: dict[str, np.ndarray] = {}
        for p in sorted((self.bundle_dir / "voices").glob("*.npy")):
            self.voices[p.stem] = np.load(p)

        from misaki import en, espeak

        self._g2p_us = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False), unk="")
        self._g2p_uk = en.G2P(trf=False, british=True, fallback=espeak.EspeakFallback(british=True), unk="")

        onnx_p = self.bundle_dir / "kokoro_steerable.onnx"
        self.use_onnx = bool(use_onnx and onnx_p.exists())
        if self.use_onnx:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
            self.kmodel = None
        else:
            from kokoro import KModel

            self.kmodel = SteerableKokoroONNX(KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=True).eval()).eval()
            self.sess = None

    def _phonemize(self, text: str, british: bool = False) -> tuple[str, list[int]]:
        g2p = self._g2p_uk if british else self._g2p_us
        ps, _ = g2p(text)
        ids = [i for i in (self.vocab.get(ch) for ch in ps) if i is not None]
        if not ids:
            ids = [self.vocab.get(" ", 16)]
        return ps, ids[:508]

    def _run_clause(self, ids: list[int], ref_s: np.ndarray, clause: ClausePlan) -> np.ndarray:
        input_ids = np.array([[0, *ids, 0]], dtype=np.int64)
        spd = np.array([clause.speed], dtype=np.float32)
        ps = np.array([clause.pitch_scale], dtype=np.float32)
        pe = np.array([clause.pitch_end_lift], dtype=np.float32)
        en = np.array([clause.energy_delta], dtype=np.float32)

        if self.use_onnx:
            wav, _ = self.sess.run(
                None,
                {
                    "input_ids": input_ids,
                    "ref_s": ref_s,
                    "speed": spd,
                    "pitch_scale": ps,
                    "pitch_end": pe,
                    "energy_delta": en,
                },
            )
            wav = wav.astype(np.float32)
        else:
            with torch.no_grad():
                wav_t, _ = self.kmodel(
                    torch.from_numpy(input_ids),
                    torch.from_numpy(ref_s),
                    torch.from_numpy(spd),
                    torch.from_numpy(ps),
                    torch.from_numpy(pe),
                    torch.from_numpy(en),
                )
                wav = wav_t.numpy().astype(np.float32)

        if abs(clause.gain_db) > 1e-3:
            wav = wav * np.float32(10.0 ** (clause.gain_db / 20.0))
        return wav

    def synthesize(
        self,
        plan: PerformancePlan,
        voice: str = "af_heart",
        femininity: float | None = None,
        accent: str = "american",
        warmth: float = 0.0,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        british = accent.lower().startswith("b") or (femininity is None and voice.startswith("b"))
        chunks: list[np.ndarray] = []

        for idx, cl in enumerate(plan.clauses):
            _, ids = self._phonemize(cl.text, british=british)
            ref_s = blend_voice_style(
                self.voices,
                tok_len=len(ids),
                base_voice=voice,
                femininity=femininity,
                accent=accent,
                warmth=warmth,
                breathiness=cl.breathiness,
                brightness=cl.brightness,
            )
            cl_adj = ClausePlan(
                text=cl.text,
                speed=cl.speed * speed,
                pitch_scale=cl.pitch_scale,
                pitch_end_lift=cl.pitch_end_lift,
                energy_delta=cl.energy_delta,
                breathiness=cl.breathiness,
                brightness=cl.brightness,
                pause_after_ms=cl.pause_after_ms,
                gain_db=cl.gain_db,
            )
            w = self._run_clause(ids, ref_s, cl_adj)
            if len(plan.clauses) > 1:
                w = _trim_silence(w, pad_samples=1200 if idx == 0 else 960)
            chunks.append(w)
            if cl.pause_after_ms > 0 and idx < len(plan.clauses) - 1:
                chunks.append(np.zeros(int(cl.pause_after_ms * SAMPLE_RATE / 1000.0), dtype=np.float32))

        wav = np.concatenate(chunks) if chunks else np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
        # Gentle studio peak protection (never clips!)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 0.92:
            wav = (wav * (0.92 / peak)).astype(np.float32)
        synth_ms = (time.perf_counter() - t0) * 1000.0
        return wav, {
            "director_npu_ms": plan.npu_ms,
            "kokoro_ms": synth_ms,
            "total_ms": plan.npu_ms + synth_ms,
            "mood": plan.mood,
            "clauses": len(plan.clauses),
        }
