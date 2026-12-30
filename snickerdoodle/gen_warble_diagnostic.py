"""Generate a rich ~28-second multi-style Snickerdoodle NPU diagnostic segment AND dump EVERY internal
tensor per sentence so user-marked warble timestamps can be forensically correlated down to the millisecond!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import zlib

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.features import HOP_LENGTH, SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models_v3 import MEL_MEAN, MEL_STD, TIME_EMB_DIM, sinusoidal_time_emb_np
from snickerdoodle.nsf_istftnet import sinegen_8harm_np, synthesize_chunked_np
from snickerdoodle.nsf_istftnet_v2 import norm_mel_for_zbn_np
from snickerdoodle.speak_zbn import SnickerdoodleZBN
from snickerdoodle.studio_clarifier import clarify_wav_chunked_np, sinegen_32harm_wave_np
from snickerdoodle.train_studio_clarifier import clean_prosody_post, sanitize_pro_v2
from snickerdoodle.vocab import ID_TO_TOKEN, PAD_ID


SENTENCES = [
    ("statement_1", "The evening train pulled quietly into the central station just after nine o clock."),
    ("sigh",        "Finally... what a ridiculously long day that was."),
    ("question",    "Wait, seriously? You actually got that running on the very first try?"),
    ("excited",     "No way! That worked on the very first run!"),
    ("amused",      "Well, I suppose you really thought nobody was going to notice that?"),
    ("narrative",   "She paused by the window, watching the rain trace slow silver lines across the glass."),
    ("pangram",     "The quick brown fox jumps over the lazy dog while five wizards box quickly."),
]


def save_png(path: Path, rgb: np.ndarray):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    out_dir = Path("exports/snickerdoodle_v3_zbn/warble_diagnostic")
    out_dir.mkdir(parents=True, exist_ok=True)

    eng = SnickerdoodleZBN(Path("exports/snickerdoodle_v3_zbn"), prefer_npu=True, precision="qdq_int8", use_clarifier=True)
    eng.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    sos_hp = butter(3, 60.0 / (0.5 * SAMPLE_RATE), btype="highpass", output="sos")

    gap_frames = 24  # 0.24s pause between sentences
    gap_wav = np.zeros(gap_frames * HOP_LENGTH, dtype=np.float32)

    all_wav_clr = []
    all_wav_raw = []
    all_f0_sm = []
    all_v_raw = []
    all_v_sm = []
    all_ap_raw = []
    all_ap_clean = []
    all_energy = []
    all_mel_e = []
    all_chunk_seams = []  # seconds where G3 200ms chunk seams fall!
    all_g4_seams = []     # seconds where G4 480ms chunk seams fall!
    sent_meta = []
    phoneme_spans = []    # [{start_s, end_s, sym, sent}]

    cur_frame = 0
    for idx_s, (tag, text) in enumerate(SENTENCES):
        rng = np.random.default_rng(42 + idx_s)
        voice_emb = eng.hero_emb.copy()
        ids = text_to_ids(text)[: eng.T_tok]
        ids_p = ids + [PAD_ID] * (eng.T_tok - len(ids))
        e1 = eng.g1_emb[ids_p].T[None, :, None, :].astype(np.float32)
        _, _, pa, tm, av = eng.s1.run(None, {"tok_emb": e1})
        ctrl_tok = np.concatenate([tm, av], axis=1).astype(np.float32)
        e2 = eng.g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
        v_tok = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, eng.T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, eng.T_tok)) * 0.20).astype(np.float32)
        ld, th = eng.s2a.run(None, {"tok_emb": e2, "voice_vec": v_tok, "z_dur": zd, "ctrl": ctrl_tok})

        pause_cls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        pause_add = np.round(np.array([0, 6, 16, 32, 55], dtype=np.float32)[pause_cls]).astype(np.int32)
        base_durs = np.clip(np.round(np.exp(ld[0, 0, 0, : len(ids)]) - 1.0), 1, 55).astype(np.int32)
        durs = np.clip(base_durs + pause_add, 1, 85)

        max_speech_f = eng.T_fr - eng.lead_pad - 2
        total_f = min(int(durs.sum()), max_speech_f)
        fh = np.zeros((1, 192, 1, eng.T_fr), dtype=np.float32)
        ctrl_fr = np.zeros((1, 4, 1, eng.T_fr), dtype=np.float32)
        c_pos = 0
        for tid, d in zip(ids, durs):
            end = min(c_pos + int(d), max_speech_f)
            if c_pos < end:
                fh[0, :, 0, c_pos:end] = th[0, :, 0, len(phoneme_spans) * 0 : 1]  # overwritten below cleanly
            c_pos = end
        # Clean frame expansion + phoneme span recording
        fh.fill(0.0)
        ctrl_fr.fill(0.0)
        c_pos = 0
        for idx_t, (tid, d) in enumerate(zip(ids, durs)):
            end = min(c_pos + int(d), max_speech_f)
            if c_pos < end:
                fh[0, :, 0, c_pos:end] = th[0, :, 0, idx_t : idx_t + 1]
                ctrl_fr[0, :, 0, c_pos:end] = ctrl_tok[0, :, 0, idx_t : idx_t + 1]
                phoneme_spans.append({
                    "start_s": round((cur_frame + c_pos) * 0.01, 3),
                    "end_s": round((cur_frame + end) * 0.01, 3),
                    "sym": ID_TO_TOKEN.get(int(tid), "?"),
                    "sent": tag,
                })
            c_pos = end

        ramp = build_pos_ramp(durs, eng.T_fr)[None, :, None, :]
        v_fr = np.broadcast_to(voice_emb[None, :, None, None], (1, 64, 1, eng.T_fr)).copy()
        zp = (rng.standard_normal((1, 8, 1, eng.T_fr)) * 0.20).astype(np.float32)
        pro_raw = eng.s_pro.run(
            None, {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_pro": zp, "ctrl_frame": ctrl_fr}
        )[0]
        pro_cond = sanitize_pro_v2(pro_raw, total_f, ids, durs)

        u_grid = np.linspace(0.0, 1.0, 11, dtype=np.float32)
        t_sched = 1.0 - (1.0 - u_grid) ** 1.6
        x = (rng.standard_normal((1, 80, 1, eng.T_fr)) * 0.30).astype(np.float32)
        z_fh, z_pr, z_ct, z_vv = np.zeros_like(fh), np.zeros_like(pro_cond), np.zeros_like(ctrl_fr), np.zeros_like(v_fr)
        for s in range(10):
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
            x = x + dt * (v_u + np.float32(1.45) * (v_c - v_u))
        mel_pred = x * np.float32(MEL_STD) + np.float32(MEL_MEAN)

        mel_sl = mel_pred[0, :, 0, :total_f].copy()
        pro_raw_sl = pro_raw[0, :, 0, :total_f].copy()
        pro_cond_sl = pro_cond[0, :, 0, :total_f].copy()
        v_sm, voiced, f0_sm, pro_clean = clean_prosody_post(pro_cond_sl, mel_sl, text)

        har_np = sinegen_8harm_np(
            f0_sm, v_sm, rng=np.random.default_rng(77), sine_amp=eng.sine_amp, noise_std_voiced=eng.noise_std_voiced
        )
        def _run_g3(m_c, p_c, h_c):
            return eng.s3.run(None, {"mel_norm": norm_mel_for_zbn_np(m_c), "prosody": p_c, "har_stft": h_c})[0]
        w_raw = synthesize_chunked_np(_run_g3, mel_sl, pro_clean, har_np, chunk_mel=eng.g3_chunk, pad_mel=eng.g3_pad)

        har_wav = sinegen_32harm_wave_np(f0_sm, v_sm, sine_amp=eng.sine_amp, rng=np.random.default_rng(77))
        def _run_g4(f_c):
            return eng.s4.run(None, {"stft_in": f_c})[0]
        w_clr = clarify_wav_chunked_np(_run_g4, w_raw, har_wav, chunk_t=eng.g4_chunk, pad_t=eng.g4_pad)

        def _norm(w):
            w = sosfiltfilt(sos_hp, w.astype(np.float64)).astype(np.float32)
            fade = min(144, len(w) // 4)
            w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            act = np.abs(w) > 0.012
            arms = float(np.sqrt(np.mean(w[act] ** 2))) if act.sum() > 200 else 0.05
            pk = float(np.max(np.abs(w))) + 1e-9
            return (w * np.float32(min(0.11 / max(arms, 1e-4), 0.72 / pk))).astype(np.float32)

        w_raw_n = _norm(w_raw)
        w_clr_n = _norm(w_clr)

        # Record G3 200ms seams & G4 480ms seams in global seconds
        for sf_i in range(20, total_f, 20):
            all_chunk_seams.append(round((cur_frame + sf_i) * 0.01, 3))
        for sf_i in range(48, total_f, 48):
            all_g4_seams.append(round((cur_frame + sf_i) * 0.01, 3))

        sent_meta.append({
            "tag": tag,
            "text": text,
            "start_s": round(cur_frame * 0.01, 3),
            "end_s": round((cur_frame + total_f) * 0.01, 3),
        })

        all_wav_clr.append(w_clr_n)
        all_wav_raw.append(w_raw_n)
        all_f0_sm.append(f0_sm)
        all_v_raw.append(1.0 / (1.0 + np.exp(-np.clip(pro_raw_sl[1], -20, 20))))
        all_v_sm.append(v_sm)
        all_ap_raw.append(pro_raw_sl[3])
        all_ap_clean.append(pro_clean[3])
        all_energy.append(pro_raw_sl[2])
        all_mel_e.append(np.mean(mel_sl[:40, :], axis=0))
        cur_frame += total_f

        if idx_s < len(SENTENCES) - 1:
            all_wav_clr.append(gap_wav)
            all_wav_raw.append(gap_wav)
            z = np.zeros(gap_frames, dtype=np.float32)
            all_f0_sm.append(z)
            all_v_raw.append(z)
            all_v_sm.append(z)
            all_ap_raw.append(np.ones(gap_frames, dtype=np.float32))
            all_ap_clean.append(np.ones(gap_frames, dtype=np.float32))
            all_energy.append(np.full(gap_frames, -2.0, dtype=np.float32))
            all_mel_e.append(np.full(gap_frames, -11.5, dtype=np.float32))
            cur_frame += gap_frames

        print(f"  [{tag:<12}] {sent_meta[-1]['start_s']:5.2f}s - {sent_meta[-1]['end_s']:5.2f}s | {text}", flush=True)

    wav_clr = np.concatenate(all_wav_clr)
    wav_raw = np.concatenate(all_wav_raw)
    dur_s = len(wav_clr) / SAMPLE_RATE

    sf.write(out_dir / "long_diagnostic_npu.wav", wav_clr, SAMPLE_RATE)
    sf.write(out_dir / "long_diagnostic_npu_noclar.wav", wav_raw, SAMPLE_RATE)

    # Render crisp 0-6 kHz spectrogram PNG for the interactive web UI!
    S = np.abs(librosa.stft(wav_clr, n_fft=1024, hop_length=120))
    Sdb = librosa.amplitude_to_db(S, ref=np.max)
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=1024)
    Sdb = Sdb[freqs <= 6000]
    norm = np.clip((Sdb + 75.0) / 75.0, 0.0, 1.0)[::-1]
    H_img, W_img = 220, 2400
    yi = np.linspace(0, norm.shape[0] - 1, H_img).astype(int)
    xi = np.linspace(0, norm.shape[1] - 1, W_img).astype(int)
    norm = norm[np.ix_(yi, xi)]
    r = np.clip(norm * 2.2 - 0.1, 0, 1)
    g = np.clip((norm - 0.35) * 1.8, 0, 1)
    b = np.clip(np.sin(norm * np.pi) * 0.75 + norm * 0.3, 0, 1)
    save_png(out_dir / "spectrogram_0_6khz.png", (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8))

    # Downsampled waveform peaks (1200 bins) for instant canvas draw
    n_bins = 1200
    chunk_sz = max(1, len(wav_clr) // n_bins)
    peaks = [float(np.max(np.abs(wav_clr[i * chunk_sz : (i + 1) * chunk_sz]))) for i in range(n_bins)]

    np.savez_compressed(
        out_dir / "telemetry.npz",
        f0_sm=np.concatenate(all_f0_sm),
        v_raw=np.concatenate(all_v_raw),
        v_sm=np.concatenate(all_v_sm),
        ap_raw=np.concatenate(all_ap_raw),
        ap_clean=np.concatenate(all_ap_clean),
        energy=np.concatenate(all_energy),
        mel_e=np.concatenate(all_mel_e),
        g3_seams=np.array(all_chunk_seams, dtype=np.float32),
        g4_seams=np.array(all_g4_seams, dtype=np.float32),
    )
    meta = {
        "duration_s": round(dur_s, 3),
        "sample_rate": SAMPLE_RATE,
        "sentences": sent_meta,
        "phonemes": phoneme_spans,
        "g3_seams": all_chunk_seams,
        "g4_seams": all_g4_seams,
        "peaks": peaks,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nGenerated {dur_s:.2f}s diagnostic audio + telemetry -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
