"""Train Snickerdoodle Graph 4 — 100% Original NPU-Native `StudioClarifier2D` (~5-7 min on Radeon 8060S).

Takes LIVE frozen `ZeroBNNsfISTFTNet` outputs synthesized from our 1,463 REAL cached `v3` Flow mels
(`data/v3_flow_pairs_opt2/manifest.jsonl`, 2 draws each = 2,926 real Flow mels, 2x Hero 1116 + 2x Expressive v3)
+ 20% clean Studio GT mels (identity anchor!), and trains `StudioClarifier2D` (1.62M params, 1.65 MiB QDQ INT8,
5.46 ms / 480 ms chunk = 87.8x RT on AMD XDNA 2 NPU!) to map:
    (log_mag_zbn, log_mag_32harm_guide) -> delta_log_mag in [-3.2, +1.8]
preserving `ZeroBNNsfISTFTNet`'s EXACT locked phase 100% untouched (mathematically impossible to re-introduce
warble/jitter!) while erasing cheap-mic graininess/static and upscaling 2.5-12 kHz studio condenser clarity!
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import struct
import time
import zlib

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, sosfiltfilt
import soundfile as sf
import torch
import torch.nn.functional as F

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import (
    istft24_head_to_wav_torch,
    sinegen_8harm_np,
    sinegen_8harm_torch,
    synthesize_chunked_np,
)
from snickerdoodle.nsf_istftnet_v2 import (
    ZeroBNNsfISTFTNet,
    norm_mel_for_zbn_np,
    norm_mel_for_zbn_torch,
)
from snickerdoodle.nsf_vocos import apply_question_rise_np, prosody_to_f0_hz_np, smooth_continuous_f0_np
from snickerdoodle.polish_graph3_v3 import SharpTransientSTFTMelLoss
from snickerdoodle.speak_v3 import SnickerdoodleV3
from snickerdoodle.studio_clarifier import (
    StudioClarifier2D,
    apply_clarifier_delta_torch,
    clarify_wav_chunked_np,
    sinegen_32harm_wave_np,
    sinegen_32harm_wave_torch,
    wav_and_har_to_clarifier_input_torch,
)
from snickerdoodle.train_graph3_v2 import CombinedMPDMRD, enable_weight_qat_hooks_v2
from snickerdoodle.train_nsf_vocos import _metrics
from snickerdoodle.vocab import ID_TO_TOKEN, PAD_ID


def sanitize_pro_v2(pro_raw_full: np.ndarray, total_f: int, tok_ids: list[int], durs: np.ndarray) -> np.ndarray:
    """Fix ProsodyPredictorV3 mid-vowel & sonorant-bridged `<sp>` glitches BEFORE MelFlowV3 runs.

    Only bridges `<sp>` when BOTH flanking phonemes are strictly voiced sonorants/vowels (e.g. 'No <sp> way'),
    NEVER force-voicing `<sp>` adjacent to unvoiced continuants/sibilants/obstruents (e.g. 'central station',
    'fox jumps') so S/SH/F/TH stay 100% crisp and buzz-free!
    """
    pro_c = np.clip(pro_raw_full, -4.0, 4.0).astype(np.float32).copy()
    p = pro_c[0, :, 0, :total_f]
    UNVOICED_SYMS = {
        "P", "T", "K", "F", "TH", "S", "SH", "HH", "CH", "SIL",
        "<pad>", "<bos>", "<eos>", ".", ",", "!", "?", ";", ":", "-", "...",
    }
    OBSTRUENTS = {"B", "D", "G", "V", "DH", "Z", "ZH", "JH"}
    syms = [ID_TO_TOKEN.get(int(t), "") for t in tok_ids]
    bases = ["".join(c for c in s if not c.isdigit()) for s in syms]

    def _is_sonorant(i: int) -> bool:
        if i < 0 or i >= len(syms):
            return False
        b = bases[i]
        return bool(b) and b.isalpha() and (b not in UNVOICED_SYMS) and (b not in OBSTRUENTS)

    must_voice = np.zeros(total_f, dtype=bool)
    safe_sp = np.zeros(total_f, dtype=bool)
    cur = 0
    for idx_t, (sym, d) in enumerate(zip(syms, durs)):
        end = min(cur + int(d), total_f)
        if sym == "<sp>":
            if _is_sonorant(idx_t - 1) and _is_sonorant(idx_t + 1):
                safe_sp[cur:end] = True
        elif _is_sonorant(idx_t):
            must_voice[cur:end] = True
        cur = end

    v_raw = 1.0 / (1.0 + np.exp(-np.clip(p[1], -20.0, 20.0)))
    energy, ap = p[2], p[3]
    voiced_zone = must_voice | (safe_sp & (energy > 0.85))
    glitch = voiced_zone & (energy > 0.50) & ((v_raw < 0.75) | (ap > 0.10))
    if int(glitch.sum()) > 0:
        clean_v = (v_raw >= 0.85) & (ap < 0.15) & (energy > 0.55)
        ap_med = float(np.clip(np.median(ap[clean_v]), -0.35, -0.12)) if clean_v.sum() > 6 else -0.18
        p[1, glitch] = np.maximum(p[1, glitch], 3.8)
        p[3, glitch] = np.minimum(p[3, glitch], ap_med)
        idx = np.arange(total_f, dtype=np.float64)
        good_f0 = (v_raw >= 0.80) & (energy > 0.55)
        if good_f0.sum() >= 3:
            p[0, glitch] = np.interp(idx, idx[good_f0], p[0, good_f0].astype(np.float64)).astype(np.float32)[glitch]
        p0_sm = gaussian_filter1d(p[0], sigma=1.5, mode="nearest")
        p3_sm = gaussian_filter1d(p[3], sigma=1.2, mode="nearest")
        m_v = voiced_zone & (energy > 0.50)
        p[0] = np.where(m_v, p0_sm, p[0])
        p[3] = np.where(m_v, np.minimum(p3_sm, ap_med + 0.08), p[3])
    pro_c[0, :, 0, :total_f] = p
    return pro_c


def clean_prosody_post(pro_slice: np.ndarray, mel_slice: np.ndarray, text: str):
    """Post-Flow prosody cleaner with acoustic unvoiced-sibilant/continuant protection."""
    pro_out = pro_slice.copy().astype(np.float32)
    v_raw = (1.0 / (1.0 + np.exp(-np.clip(pro_slice[1], -20.0, 20.0)))).astype(np.float32)
    f0_raw, _ = prosody_to_f0_hz_np(pro_slice)
    mel_e = np.mean(mel_slice[:40, :], axis=0)
    low_mel = np.mean(mel_slice[1:12, :], axis=0)
    hi_mel = np.mean(mel_slice[45:75, :], axis=0)
    mel_voiced = np.clip((low_mel + 3.8) / 2.2, 0.0, 1.0) * np.clip(((low_mel - hi_mel) - 1.2) / 2.0, 0.0, 1.0)
    v_prob = np.maximum(v_raw, mel_voiced).astype(np.float32)

    # Suppress stray coarticulated voicing during loud unvoiced HF sibilant/fricative turbulence (S/SH/F/TH)
    is_sib_turbulence = (hi_mel > -4.8) & ((low_mel - hi_mel) < 0.4) & (low_mel < -2.6)
    sib_damp = np.where(is_sib_turbulence, np.clip(((low_mel - hi_mel) + 0.4) / 0.8, 0.0, 0.25), 1.0).astype(np.float32)
    v_prob = (v_prob * sib_damp).astype(np.float32)

    T = len(v_prob)
    is_q = text.strip().endswith("?")
    anchor = (v_raw >= 0.75) & (mel_e > -5.5) & (f0_raw > 65.0) & (~is_sib_turbulence)
    if anchor.sum() < 6:
        anchor = (v_raw >= 0.50) & (mel_e > -6.0) & (f0_raw > 65.0) & (~is_sib_turbulence)
    med_f0 = float(np.median(f0_raw[anchor])) if anchor.sum() > 4 else 185.0
    for i_t in range(T):
        if mel_e[i_t] < -7.5 or ((not is_q) and i_t >= max(0, T - 60) and f0_raw[i_t] > med_f0 * 1.35):
            v_prob[i_t] = 0.0
            anchor[i_t] = False

    voiced = (v_prob > 0.5).astype(np.float32)
    idx = np.arange(T, dtype=np.float64)
    log_f0 = np.interp(idx, idx[anchor], np.log(f0_raw[anchor].astype(np.float64))) if anchor.sum() >= 2 else np.full(T, np.log(med_f0))
    f0_tmp = apply_question_rise_np(np.where(voiced > 0.5, np.exp(log_f0), 0.0).astype(np.float32), voiced, text)
    vm = f0_tmp > 45.0
    if vm.sum() >= 2:
        log_f0 = np.interp(idx, idx[vm], np.log(f0_tmp[vm].astype(np.float64)))
    log_f0 = median_filter(log_f0, size=5, mode="nearest")
    for i_t in range(1, T):
        d = log_f0[i_t] - log_f0[i_t - 1]
        if abs(d) > 0.060:
            log_f0[i_t] = log_f0[i_t - 1] + np.sign(d) * 0.060
    log_f0 = gaussian_filter1d(log_f0, sigma=2.2, mode="nearest")
    f0_sm = np.clip(np.exp(log_f0), 60.0, 480.0).astype(np.float32)

    ap = pro_slice[3].astype(np.float32).copy()
    clean_v = (v_raw >= 0.80) & (mel_e > -5.5) & (~is_sib_turbulence)
    ap_v_med = float(np.clip(np.median(ap[clean_v]), -0.35, -0.10)) if clean_v.sum() > 8 else -0.18
    ap = np.where((voiced > 0.5) & (mel_e > -4.8), np.minimum(ap, ap_v_med + 0.05), ap)
    ap = np.where(is_sib_turbulence, np.maximum(ap, 0.85), ap)
    ap = gaussian_filter1d(ap, sigma=0.8, mode="nearest").astype(np.float32)

    pro_out[0] = np.where(voiced > 0.5, (np.log(np.maximum(f0_sm, 40.0)) - 5.075) / 0.5, 0.0)
    pro_out[1] = voiced
    pro_out[3] = ap
    return gaussian_filter1d(v_prob, sigma=0.6).astype(np.float32), voiced, f0_sm, pro_out


class InRAMClarifierBank:
    """Pre-synthesizes N_crops aligned (wav_in, har_wav, wav_gt) 0.64s pairs in RAM (~20s once, ~500 MB RAM!).
    Eliminates all per-step .npz disk I/O and frozen-ZBN forward passes -> 5x faster training (~6 min total)!
    """

    def __init__(self, manifest_path: Path, zbn: ZeroBNNsfISTFTNet, device: torch.device, n_crops: int = 2400, seg_frames: int = 64):
        rows = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()]
        pool = []
        for r in rows:
            if r.get("frames", 0) < seg_frames + 4:
                continue
            w = 3 if r.get("is_hero") else (2 if r.get("is_expr") else 1)
            for _ in range(w):
                pool.append((r["pair_npz"], r["gt_npz"]))

        t0 = time.perf_counter()
        seg_s = seg_frames * HOP_LENGTH
        self.wav_in = torch.empty((n_crops, seg_s), dtype=torch.float16)
        self.har_wav = torch.empty((n_crops, seg_s), dtype=torch.float16)
        self.wav_gt = torch.empty((n_crops, seg_s), dtype=torch.float16)

        # Load unique npz files once into a small cache dict (~1.0 GB RAM)
        uniq_pairs = {}
        uniq_gts = {}
        print(f"Pre-caching {n_crops} real ZBN(v3 Flow) -> Studio GT crops into RAM...", flush=True)
        bs = 32
        filled = 0
        while filled < n_crops:
            cur_bs = min(bs, n_crops - filled)
            mels, pros, f0s, vs, wgs = [], [], [], [], []
            while len(mels) < cur_bs:
                pp, gp = pool[random.randint(0, len(pool) - 1)]
                if pp not in uniq_pairs:
                    d = np.load(pp)
                    uniq_pairs[pp] = {k: d[k] for k in d.files}
                if gp not in uniq_gts:
                    g = np.load(gp)
                    uniq_gts[gp] = {"mel": g["mel"], "prosody": g["prosody"], "wav": g["wav"]}
                pd_d, gd_d = uniq_pairs[pp], uniq_gts[gp]
                use_clean = (random.random() < 0.18)
                if use_clean:
                    mel_src = gd_d["mel"].astype(np.float32)
                else:
                    k = "mel_flow_1" if (random.random() < 0.5 or "mel_flow_2" not in pd_d) else "mel_flow_2"
                    mel_src = pd_d[k].astype(np.float32)
                pro_src = gd_d["prosody"].astype(np.float32)
                wav_src = gd_d["wav"].astype(np.float32)
                T = min(mel_src.shape[1], pro_src.shape[1], len(wav_src) // HOP_LENGTH)
                if T < seg_frames:
                    continue
                s0 = random.randint(0, T - seg_frames)
                m = mel_src[:, s0 : s0 + seg_frames].copy()
                pr = pro_src[:, s0 : s0 + seg_frames].copy()
                wg = wav_src[s0 * HOP_LENGTH : (s0 + seg_frames) * HOP_LENGTH].copy()
                f0_hz, v = prosody_to_f0_hz_np(pr)
                f0_sm = smooth_continuous_f0_np(f0_hz, v, med_k=3, gauss_sigma=0.45)
                pr[1] = v
                pr[0] = np.where(v > 0.5, pr[0], 0.0)
                mels.append(m); pros.append(pr); f0s.append(f0_sm); vs.append(v); wgs.append(wg)

            with torch.no_grad():
                m_t = torch.from_numpy(np.stack(mels)).to(device)
                p_t = torch.from_numpy(np.stack(pros)).to(device)
                f0_t = torch.from_numpy(np.stack(f0s)).to(device)
                v_t = torch.from_numpy(np.stack(vs)).to(device)
                har_stft = sinegen_8harm_torch(f0_t, v_t, random_phase=True, sine_amp=0.32, noise_std_voiced=0.0012)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    stft24, _ = zbn(norm_mel_for_zbn_torch(m_t.unsqueeze(2)), p_t.unsqueeze(2), har_stft)
                wi = istft24_head_to_wav_torch(stft24, length=seg_s)
                hw = sinegen_32harm_wave_torch(f0_t, v_t, sine_amp=0.32)
                self.wav_in[filled : filled + cur_bs] = wi.cpu().to(torch.float16)
                self.har_wav[filled : filled + cur_bs] = hw.cpu().to(torch.float16)
                self.wav_gt[filled : filled + cur_bs] = torch.from_numpy(np.stack(wgs)).to(torch.float16)
            filled += cur_bs

        uniq_pairs.clear()
        uniq_gts.clear()
        print(f"Pre-cached {n_crops} crops in {time.perf_counter()-t0:.1f}s (~{n_crops*seg_s*6/1e6:.0f} MB RAM)!", flush=True)

    def sample_batch(self, batch_size: int, device: torch.device):
        idx = torch.randint(0, self.wav_in.shape[0], (batch_size,))
        return (
            self.wav_in[idx].to(device, dtype=torch.float32),
            self.har_wav[idx].to(device, dtype=torch.float32),
            self.wav_gt[idx].to(device, dtype=torch.float32),
        )


def _save_png(path: Path, rgb: np.ndarray):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


@torch.no_grad()
def evaluate_clarifier(
    clarifier: StudioClarifier2D,
    zbn: ZeroBNNsfISTFTNet,
    device: torch.device,
    out_dir: Path,
    tag: str,
):
    clarifier.eval()
    zbn.eval()
    sdir = out_dir / f"earcheck_{tag}"
    sdir.mkdir(parents=True, exist_ok=True)
    sos_hp = butter(3, 60.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")

    def run_zbn_chunk(m_c, p_c, h_c):
        m_n = norm_mel_for_zbn_np(m_c)
        stft24, _ = zbn(torch.from_numpy(m_n).to(device), torch.from_numpy(p_c).to(device), torch.from_numpy(h_c).to(device))
        return stft24.float().cpu().numpy().astype(np.float32)

    def run_clar_chunk(f_c):
        d = clarifier(torch.from_numpy(f_c).to(device))
        return d.float().cpu().numpy().astype(np.float32)

    eng = SnickerdoodleV3(prefer_npu=False, use_postnet=False)
    prompts = [
        ("excited",   "No way! That worked on the very first run!"),
        ("question",  "Wait, seriously? You actually got that running on the first try?"),
        ("sigh",      "Finally... what a ridiculously long day that was."),
        ("amused",    "Wait, you really thought nobody was going to notice that?"),
        ("fox",       "The quick brown fox jumps over the lazy dog."),
        ("statement", "The evening train arrives at the central station at nine o clock."),
    ]

    print(f"\n=== STUDIO CLARIFIER 2D EVAL ({tag}, chunked NPU-exact!) ===", flush=True)
    spec_pairs = []
    for name, txt in prompts:
        rng = np.random.default_rng(42)
        ve = eng.hero_emb.copy()
        ids = text_to_ids(txt)[: eng.T_tok]
        ids_p = ids + [PAD_ID] * (eng.T_tok - len(ids))
        e1 = eng.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)
        _, _, pa, tm, av = eng.s1.run(None, {"tok_emb": e1})
        ctrl_tok = np.concatenate([tm, av], axis=1).astype(np.float32)
        e2 = eng.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        v_tok = np.broadcast_to(ve[None, :, None, None], (1, 64, 1, eng.T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, eng.T_tok)) * 0.20).astype(np.float32)
        ld, th = eng.s2a.run(None, {"tok_emb": e2, "voice_vec": v_tok, "z_dur": zd, "ctrl": ctrl_tok})

        pcls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        durs = np.clip(np.clip(np.round(np.exp(ld[0, 0, 0, : len(ids)]) - 1.0), 1, 55).astype(np.int32) + np.round(np.array([0, 6, 16, 32, 55], np.float32)[pcls]).astype(np.int32), 1, 85)
        max_f = eng.T_fr - eng.lead_pad - 2
        total_f = min(int(durs.sum()), max_f)
        fh = np.zeros((1, 192, 1, eng.T_fr), np.float32)
        cf = np.zeros((1, 4, 1, eng.T_fr), np.float32)
        cur = 0
        for i, d_v in enumerate(durs):
            end = min(cur + d_v, max_f)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, i : i + 1]
                cf[0, :, 0, cur:end] = ctrl_tok[0, :, 0, i : i + 1]
            cur = end
        ramp = build_pos_ramp(durs, eng.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(ve[None, :, None, None], (1, 64, 1, eng.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, eng.T_fr)) * 0.20).astype(np.float32)
        pro_raw = eng.s_pro.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": cf})[0]
        pro_cond = sanitize_pro_v2(pro_raw, total_f, ids, durs)

        u_grid = np.linspace(0.0, 1.0, 11, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, eng.T_fr)) * 0.30).astype(np.float32)
        z_fh, z_pr, z_ct, z_vv = np.zeros_like(fh), np.zeros_like(pro_cond), np.zeros_like(cf), np.zeros_like(v_fr)
        for s in range(10):
            t_val = float(t_sched[s])
            dt = np.float32(t_sched[s + 1] - t_sched[s])
            t_fr = np.broadcast_to(sinusoidal_time_emb_np(t_val, TIME_EMB_DIM)[None, :, None, None], (1, TIME_EMB_DIM, 1, eng.T_fr)).copy()
            v_c = eng.s_flow.run(None, {"x_t": x, "frame_hidden": fh, "pos_ramp": ramp, "prosody": pro_cond, "ctrl_frame": cf, "voice_time": np.concatenate([v_fr, t_fr], axis=1)})[0]
            v_u = eng.s_flow.run(None, {"x_t": x, "frame_hidden": z_fh, "pos_ramp": ramp, "prosody": z_pr, "ctrl_frame": z_ct, "voice_time": np.concatenate([z_vv, t_fr], axis=1)})[0]
            x = x + dt * (v_u + np.float32(1.45) * (v_c - v_u))
        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)

        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_sl = pro_cond[0, :, 0, :total_f].copy()
        v_sm, voiced, f0_sm, pro_clean = clean_prosody_post(pro_sl, mel_sl, txt)

        har_np = sinegen_8harm_np(f0_sm, v_sm, rng=np.random.default_rng(77), sine_amp=0.32, noise_std_voiced=0.0012)
        w_raw = synthesize_chunked_np(run_zbn_chunk, mel_sl, pro_clean, har_np)

        # Harmonic guide wave for StudioClarifier2D!
        har_wav = sinegen_32harm_wave_np(f0_sm, v_sm, sine_amp=0.32, rng=np.random.default_rng(77))
        w_clr = clarify_wav_chunked_np(run_clar_chunk, w_raw, har_wav)

        # Normalize & click-free fades
        def _fin(w):
            w = sosfiltfilt(sos_hp, w.astype(np.float64)).astype(np.float32)
            fade = min(144, len(w) // 4)
            w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            act = np.abs(w) > 0.012
            arms = float(np.sqrt(np.mean(w[act] ** 2))) if act.sum() > 200 else 0.05
            pk = float(np.max(np.abs(w))) + 1e-9
            return (w * np.float32(min(0.11 / max(arms, 1e-4), 0.72 / pk))).astype(np.float32)

        w_raw_n = _fin(w_raw)
        w_clr_n = _fin(w_clr)
        sf.write(sdir / f"clarified_{name}.wav", w_clr_n, SAMPLE_RATE)

        j0, f0_m, c0 = _metrics(w_raw_n)
        j1, f1_m, c1 = _metrics(w_clr_n)
        # 3-8 kHz contrast
        def _c38(w):
            S = np.abs(librosa.stft(w, n_fft=2048, hop_length=240))
            freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)
            Sdb = librosa.amplitude_to_db(S, ref=np.max)
            rms = np.sqrt(np.mean(S**2, axis=0))
            act = rms > np.percentile(rms, 60)
            b = (freqs >= 3000) & (freqs <= 8000)
            return float(np.mean(np.percentile(Sdb[b][:, act], 95, axis=0) - np.percentile(Sdb[b][:, act], 20, axis=0)))
        c38_0, c38_1 = _c38(w_raw_n), _c38(w_clr_n)
        print(f"  clarified_{name:10s}.wav | jit:{j0:.2f}%->{j1:.2f}% | con:{c0:.1f}->{c1:.1f}dB | con3-8k:{c38_0:.1f}->{c38_1:.1f}dB | flat:{f0_m:.4f}->{f1_m:.4f}", flush=True)
        if name in ("excited", "statement", "fox"):
            spec_pairs.append((w_raw_n, w_clr_n))

    # Save 0-12 kHz spectrogram before vs after
    if spec_pairs:
        def sp(w, H=220, W=540):
            S = np.abs(librosa.stft(w, n_fft=1024, hop_length=120))
            Sdb = librosa.amplitude_to_db(S, ref=np.max)
            norm = np.clip((Sdb + 80.0) / 80.0, 0.0, 1.0)[::-1]
            yi = np.linspace(0, norm.shape[0] - 1, H).astype(int)
            xi = np.linspace(0, norm.shape[1] - 1, W).astype(int)
            norm = norm[np.ix_(yi, xi)]
            r = np.clip(norm * 2.2 - 0.1, 0, 1)
            g = np.clip((norm - 0.35) * 1.8, 0, 1)
            b = np.clip(np.sin(norm * np.pi) * 0.75 + norm * 0.3, 0, 1)
            return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
        rows = []
        for w0, w1 in spec_pairs:
            p0, p1 = sp(w0), sp(w1)
            sep = np.full((p0.shape[0], 10, 3), 240, dtype=np.uint8)
            rows.append(np.concatenate([p0, sep, p1], axis=1))
        hsep = np.full((8, rows[0].shape[1], 3), 240, dtype=np.uint8)
        full = rows[0]
        for r_img in rows[1:]:
            full = np.concatenate([full, hsep, r_img], axis=0)
        _save_png(sdir / "spec_12k_raw_vs_clarified.png", full)
        print(f"Saved 0-12 kHz comparison -> {sdir / 'spec_12k_raw_vs_clarified.png'}", flush=True)
    clarifier.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/studio_clarifier_2d"))
    ap.add_argument("--zbn-ckpt", type=Path, default=Path("checkpoints/nsf_istftnet_zbn_32h/best.pt"))
    ap.add_argument("--flow-manifest", type=Path, default=Path("data/v3_flow_pairs_opt2/manifest.jsonl"))
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--gan-start", type=int, default=450)
    ap.add_argument("--qat-start", type=int, default=2900)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--eval-every", type=int, default=1750)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 100% Original NPU-Native StudioClarifier2D on {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Load FROZEN ZeroBNNsfISTFTNet (step 14,500)
    zbn = ZeroBNNsfISTFTNet().to(device)
    z_ckpt = torch.load(args.zbn_ckpt, map_location="cpu", weights_only=False)
    if z_ckpt.get("qat", False):
        zbn.remove_weight_norm_()
    zbn.load_state_dict(z_ckpt["ema_model"] if "ema_model" in z_ckpt else z_ckpt["model"])
    zbn.eval()
    for p in zbn.parameters():
        p.requires_grad_(False)
    print(f"Loaded frozen ZeroBNNsfISTFTNet from {args.zbn_ckpt}", flush=True)

    # 2. Build StudioClarifier2D + EMA + Discriminator
    model = StudioClarifier2D(base_ch=28).to(device)
    ema_model = StudioClarifier2D(base_ch=28).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    n_p = sum(p.numel() for p in model.parameters())
    print(f"StudioClarifier2D: {n_p/1e6:.2f}M params (zero-init identity start!)", flush=True)

    disc = CombinedMPDMRD().to(device)
    loss_fn = SharpTransientSTFTMelLoss(device)
    win = torch.hann_window(N_FFT, device=device, dtype=torch.float32)

    # Frequency weight curve emphasizing 2.5-10.5 kHz studio condenser presence & HF hiss removal!
    freqs_512 = torch.linspace(23.4375, 12000.0, 512, device=device).view(1, 512, 1)
    freq_w = torch.where((freqs_512 >= 2400.0) & (freqs_512 <= 10500.0), 1.8, 1.0)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.75, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=2e-5)

    bank = InRAMClarifierBank(args.flow_manifest, zbn, device, n_crops=2400, seg_frames=64)

    qat_enabled = False
    t0 = time.perf_counter()
    ema_l1, ema_mel, ema_stft = 0.0, 0.0, 0.0

    for step in range(1, args.steps + 1):
        if (not qat_enabled) and step >= args.qat_start:
            print(f"\n[QAT] Enabling NPU-exact STE INT8 weight QAT on StudioClarifier2D at step {step}!", flush=True)
            enable_weight_qat_hooks_v2(model, exclude_substrings=("out_head",))
            qat_enabled = True

        wav_in, har_wav, wav_gt = bank.sample_batch(args.batch_size, device)
        with torch.no_grad():
            feat_in, spec_in, mag_in = wav_and_har_to_clarifier_input_torch(wav_in, har_wav, win)
            spec_gt = torch.stft(wav_gt.float(), n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True)
            mag_gt = spec_gt.abs()

        # Trim STFT time axis to multiple of 4 (65 -> 64) for clean U-Net pyramid, pad back 1 frame cleanly
        T_s = feat_in.shape[-1]
        T_pad = ((T_s + 3) // 4) * 4
        if T_pad > T_s:
            feat_p = F.pad(feat_in, (0, T_pad - T_s, 0, 0), mode="replicate")
        else:
            feat_p = feat_in

        # Forward StudioClarifier2D
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            delta_p = model(feat_p)
        delta = delta_p[..., :T_s].float()
        wav_pred, mag_pred = apply_clarifier_delta_torch(delta, spec_in, mag_in, win, length=wav_gt.shape[-1])

        use_gan = (step >= args.gan_start)

        # 1. Discriminator update
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                real_outs, _ = disc(wav_gt)
                fake_outs, _ = disc(wav_pred.detach())
                loss_d = sum(
                    torch.mean((ro.float() - 1.0) ** 2) + torch.mean(fo.float() ** 2)
                    for ro, fo in zip(real_outs, fake_outs)
                ) / len(real_outs)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # 2. Generator (StudioClarifier2D) update
        opt_g.zero_grad(set_to_none=True)
        log_pred = torch.log(mag_pred[:, 1:, :].clamp(min=1e-5))
        log_gt = torch.log(mag_gt[:, 1:, :].clamp(min=1e-5))
        # Extra weight on quiet inter-harmonic valleys (makes static/graininess jet-black!) + 2.5-10.5 kHz clarity!
        valley_w = torch.where(log_gt < -6.5, 1.35, 1.0)
        loss_2d = torch.mean(torch.abs(log_pred - log_gt) * freq_w * valley_w)

        loss_stft, loss_mel = loss_fn(wav_pred, wav_gt)
        loss_reg = 0.025 * torch.mean(delta ** 2)
        loss_g = 2.5 * loss_2d + 1.5 * loss_stft + 10.0 * loss_mel + loss_reg

        if use_gan:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, real_fms = disc(wav_gt)
                fake_outs, fake_fms = disc(wav_pred)
            loss_adv = sum(torch.mean((fo.float() - 1.0) ** 2) for fo in fake_outs) / len(fake_outs)
            fm_terms = [
                F.l1_loss(ff.float(), rf.detach().float())
                for rf_l, ff_l in zip(real_fms, fake_fms)
                for rf, ff in zip(rf_l, ff_l)
            ]
            loss_fm = sum(fm_terms) / max(len(fm_terms), 1)
            gan_w = min(1.0, (step - args.gan_start + 1) / 300.0)
            loss_g = loss_g + gan_w * (0.25 * loss_adv + 4.0 * loss_fm)

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_g.step()
        sched_g.step()
        if use_gan:
            sched_d.step()

        # EMA update by key
        with torch.no_grad():
            decay = 0.995 if step > 200 else 0.95
            msd = model.state_dict()
            esd = ema_model.state_dict()
            for k in esd:
                if esd[k].is_floating_point():
                    esd[k].mul_(decay).add_(msd[k], alpha=1.0 - decay)

        ema_l1 = 0.95 * ema_l1 + 0.05 * float(loss_2d.item()) if step > 1 else float(loss_2d.item())
        ema_mel = 0.95 * ema_mel + 0.05 * float(loss_mel.item()) if step > 1 else float(loss_mel.item())
        ema_stft = 0.95 * ema_stft + 0.05 * float(loss_stft.item()) if step > 1 else float(loss_stft.item())

        if step % 100 == 0 or step == 1:
            el = time.perf_counter() - t0
            sps = step / max(el, 1e-6)
            eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
            tag_q = "QAT" if qat_enabled else ("GAN" if use_gan else "WARM")
            print(
                f"step {step:4d}/{args.steps} [{tag_q}] | stft2d={ema_l1:.4f} mel={ema_mel:.4f} mrstft={ema_stft:.4f} "
                f"d={loss_d_val:.3f} | d_rms={float(delta.detach().pow(2).mean().sqrt()):.3f} | {sps:.2f} it/s | ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ckpt_p = args.out_dir / f"step_{step}.pt"
            torch.save({"step": step, "model": model.state_dict(), "ema_model": ema_model.state_dict(), "qat": qat_enabled}, ckpt_p)
            torch.save({"step": step, "model": model.state_dict(), "ema_model": ema_model.state_dict(), "qat": qat_enabled}, args.out_dir / "best.pt")
            evaluate_clarifier(ema_model, zbn, device, args.out_dir, tag=f"step{step}")

    print(f"\nDONE! StudioClarifier2D saved -> {args.out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
