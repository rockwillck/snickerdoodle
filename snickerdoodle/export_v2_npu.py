"""Export complete Snickerdoodle v2 (VoiceTraitProjector + Graph 1 + 2A v2 + 2B v2 + 3 v2)
to 100% XDNA 2 NPU-fused QDQ INT8 ONNX and run comprehensive Voice Designer + Expressive QA!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.export_graph3_npu import fold_input_bn_into_conv
from snickerdoodle.export_v1_npu import G1EmbeddedWrapper, export_qdq, fold_global_attn_bn
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, extract_features_np, get_mel_fbank
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, MicroDirector
from snickerdoodle.models_v2 import (
    PitchConditionedAcousticDecoderV2,
    TextProsodyEncoderV2,
    VoiceTraitProjector,
)
from snickerdoodle.runtime import create_session, pad_to_bucket, vocos_istft
from snickerdoodle.traits import ACCENTS, TRAIT_DIM, make_voice_vector
from snickerdoodle.vocab import PAD_ID, VOCAB


class G2AV2EmbeddedWrapper(nn.Module):
    def __init__(self, g2a: TextProsodyEncoderV2):
        super().__init__()
        self.g2a = g2a

    def forward(self, tok_emb: torch.Tensor, voice_vec: torch.Tensor, z_dur: torch.Tensor, ctrl: torch.Tensor):
        return self.g2a.forward_embedded(tok_emb, voice_vec, z_dur, ctrl)


class G2BV2Wrapper(nn.Module):
    def __init__(self, g2b: PitchConditionedAcousticDecoderV2):
        super().__init__()
        self.g2b = g2b

    def forward(
        self,
        frame_hidden: torch.Tensor,
        pos_ramp: torch.Tensor,
        voice_vec: torch.Tensor,
        z_ac: torch.Tensor,
        ctrl_frame: torch.Tensor,
    ):
        return self.g2b(frame_hidden, pos_ramp, voice_vec, z_ac, ctrl_frame, prosody_override=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1-ckpt", type=Path, default=Path("checkpoints/graph1_v2/latest.pt"))
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v2/latest_qat.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v2/best.pt"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/snickerdoodle_v2"))
    ap.add_argument("--tok-bucket", type=int, default=128)
    ap.add_argument("--frame-bucket", type=int, default=384)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    T_tok, T_fr = args.tok_bucket, args.frame_bucket

    g1_ck = torch.load(args.g1_ckpt, map_location="cpu", weights_only=False)
    g2_ck = torch.load(args.g2_ckpt, map_location="cpu", weights_only=False)
    g3_ck = torch.load(args.g3_ckpt, map_location="cpu", weights_only=False)

    g1 = MicroDirector(len(VOCAB)).eval()
    g1.load_state_dict(g1_ck["director"])
    g1 = fold_global_attn_bn(g1).eval()

    voice_proj = VoiceTraitProjector().eval()
    voice_proj.load_state_dict(g2_ck["voice_proj"])

    g2a = TextProsodyEncoderV2(len(VOCAB)).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    g2a = fold_global_attn_bn(g2a).eval()

    g2b = PitchConditionedAcousticDecoderV2().eval()
    g2b.load_state_dict(g2_ck["g2b"])

    g3 = AcousticVocosNet().eval()
    g3.load_state_dict(g3_ck["model"])
    g3 = fold_input_bn_into_conv(g3).eval()

    # Save CPU embedding tables + pure-NumPy VoiceTraitProjector weights (<0.02 ms on CPU!)
    g1_emb = g1.emb.weight.detach().numpy().astype(np.float32)
    g2_emb = g2a.emb.weight.detach().numpy().astype(np.float32)
    np.save(args.out_dir / "g1_emb_table.npy", g1_emb)
    np.save(args.out_dir / "g2_emb_table.npy", g2_emb)
    np.savez(
        args.out_dir / "voice_projector.npz",
        w1=voice_proj.net[0].weight.detach().numpy().astype(np.float32),
        b1=voice_proj.net[0].bias.detach().numpy().astype(np.float32),
        w2=voice_proj.net[2].weight.detach().numpy().astype(np.float32),
        b2=voice_proj.net[2].bias.detach().numpy().astype(np.float32),
    )
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": 2,
                "tok_bucket": T_tok,
                "frame_bucket": T_fr,
                "sample_rate": SAMPLE_RATE,
                "trait_dim": TRAIT_DIM,
                "accents": ACCENTS,
            },
            f,
            indent=2,
        )

    # Calibrate across DIVERSE voice designer sliders + pure plain-text expressive sentences!
    calib_voices = [
        make_voice_vector(femininity=0.75, gravel=0.10, breathiness=0.25, brightness=0.20, projection=0.20, accent="american"),
        make_voice_vector(femininity=-0.85, gravel=0.75, breathiness=0.20, brightness=-0.10, projection=0.40, accent="british"),
        make_voice_vector(femininity=0.60, gravel=0.15, breathiness=0.35, brightness=0.10, projection=0.10, accent="french"),
        make_voice_vector(femininity=-0.50, gravel=0.25, breathiness=0.45, brightness=-0.10, projection=-0.15, accent="east_asian"),
        make_voice_vector(femininity=0.25, gravel=0.20, breathiness=0.25, brightness=0.15, projection=0.25, accent="south_asian"),
        make_voice_vector(femininity=-0.65, gravel=0.40, breathiness=0.20, brightness=0.0, projection=0.20, accent="scottish_irish"),
        make_voice_vector(femininity=0.50, gravel=0.15, breathiness=0.25, brightness=0.25, projection=0.30, accent="australian"),
        make_voice_vector(femininity=0.0, gravel=0.30, breathiness=0.30, brightness=0.0, projection=0.10, accent={"british": 0.6, "french": 0.4}),
    ]
    calib_texts = [
        "Wait, seriously? You actually got that running on the first try?",
        "No way! That worked on the very first run!",
        "Wait—you really thought nobody was going to notice that?",
        "Finally... what a ridiculously long day that was.",
        "Hmm... take your time, let's think carefully about this.",
        "Keep your voice down for a second, I think everyone else is still asleep.",
        "Grab your jacket, the train leaves in three minutes!",
        "The evening train arrives at the central station at nine o'clock.",
    ]

    g1_cal, g2a_cal, g2b_cal, g3_cal = [], [], [], []
    rng_cal = np.random.default_rng(123)
    with torch.no_grad():
        for txt, tr_vec in zip(calib_texts, calib_voices):
            ids = text_to_ids(txt)[:T_tok]
            ids_p = ids + [PAD_ID] * (T_tok - len(ids))
            e1 = g1_emb[ids_p].T[None, :, None, :]
            g1_cal.append({"tok_emb": e1})
            _, _, _, tm, av = g1.forward_embedded(torch.from_numpy(e1))
            ctrl_tok = torch.cat([tm, av], dim=1).numpy().astype(np.float32)

            v_emb = voice_proj(torch.from_numpy(tr_vec).unsqueeze(0), None).numpy()[0]  # [64]
            e2 = g2_emb[ids_p].T[None, :, None, :]
            v_tok = np.broadcast_to(v_emb[None, :, None, None], (1, 64, 1, T_tok)).copy()
            zd = (rng_cal.standard_normal((1, 8, 1, T_tok)) * 0.20).astype(np.float32)
            g2a_cal.append({"tok_emb": e2, "voice_vec": v_tok, "z_dur": zd, "ctrl": ctrl_tok})

            ld, th = g2a.forward_embedded(
                torch.from_numpy(e2), torch.from_numpy(v_tok), torch.from_numpy(zd), torch.from_numpy(ctrl_tok)
            )
            durs = np.clip(np.round(np.exp(ld.numpy()[0, 0, 0, : len(ids)]) - 1.0), 1, 50).astype(np.int32)
            th_np = th.numpy()[0, :, 0, :]
            fh = np.zeros((1, 192, 1, T_fr), dtype=np.float32)
            ctrl_fr = np.zeros((1, 4, 1, T_fr), dtype=np.float32)
            cur = 0
            for idx_t, d in enumerate(durs):
                end = min(cur + d, T_fr)
                if cur < end:
                    fh[0, :, 0, cur:end] = th_np[:, idx_t : idx_t + 1]
                    ctrl_fr[0, :, 0, cur:end] = ctrl_tok[0, :, 0, idx_t : idx_t + 1]
                cur = end
            ramp = build_pos_ramp(durs, T_fr)[None, :, None, :]
            v_fr = np.broadcast_to(v_emb[None, :, None, None], (1, 64, 1, T_fr)).copy()
            za = (rng_cal.standard_normal((1, 8, 1, T_fr)) * 0.20).astype(np.float32)
            g2b_cal.append(
                {"frame_hidden": fh, "pos_ramp": ramp, "voice_vec": v_fr, "z_ac": za, "ctrl_frame": ctrl_fr}
            )

    # Calibrate G3 strictly on clean real 24 kHz validation audio padded with -11.5!
    if args.val_manifest.exists():
        for line in list(open(args.val_manifest, encoding="utf-8"))[:24]:
            d = np.load(json.loads(line)["npz"])
            m_pad, _ = pad_to_bucket(d["mel"].astype(np.float32)[None, :, None, :], 3, (T_fr,), pad_val=-11.5)
            p_pad, _ = pad_to_bucket(d["prosody"].astype(np.float32)[None, :, None, :], 3, (T_fr,), pad_val=0.0)
            g3_cal.append({"mel": m_pad, "prosody": p_pad})

    _, g1_qdq = export_qdq(
        G1EmbeddedWrapper(g1).eval(),
        (torch.randn(1, 256, 1, T_tok),),
        ["tok_emb"],
        ["event", "stutter", "pause", "tempo", "avd"],
        g1_cal,
        args.out_dir / f"g1_director_t{T_tok}",
        exclude_substrings=("attns", "avd_head", "tempo_head"),
    )
    _, g2a_qdq = export_qdq(
        G2AV2EmbeddedWrapper(g2a).eval(),
        (torch.randn(1, 256, 1, T_tok), torch.randn(1, 64, 1, T_tok), torch.randn(1, 8, 1, T_tok), torch.zeros(1, 4, 1, T_tok)),
        ["tok_emb", "voice_vec", "z_dur", "ctrl"],
        ["log_dur", "tok_hidden"],
        g2a_cal,
        args.out_dir / f"g2a_prosody_t{T_tok}",
        exclude_substrings=("attns", "dur_head", "hidden_head"),
    )
    _, g2b_qdq = export_qdq(
        G2BV2Wrapper(g2b).eval(),
        (
            torch.randn(1, 192, 1, T_fr),
            torch.randn(1, 2, 1, T_fr),
            torch.randn(1, 64, 1, T_fr),
            torch.randn(1, 8, 1, T_fr),
            torch.zeros(1, 4, 1, T_fr),
        ),
        ["frame_hidden", "pos_ramp", "voice_vec", "z_ac", "ctrl_frame"],
        ["mel", "prosody"],
        g2b_cal,
        args.out_dir / f"g2b_decoder_f{T_fr}",
        exclude_substrings=("prosody_head", "mel_head"),
    )
    g3_fp32, g3_qdq = export_qdq(
        g3,
        (torch.randn(1, 80, 1, T_fr), torch.randn(1, 4, 1, T_fr)),
        ["mel", "prosody"],
        ["stft_params"],
        g3_cal,
        args.out_dir / f"g3_vocos_f{T_fr}",
        exclude_substrings=("out_proj",),
    )

    total_mb = sum(p.stat().st_size for p in (g1_qdq, g2a_qdq, g2b_qdq, g3_qdq)) / 1e6
    print(f"\nTOTAL SNICKERDOODLE V2 QDQ INT8 SIZE (ALL 4 GRAPHS): {total_mb:.1f} MB", flush=True)

    # Verify Vocoder FP32 vs XDNA 2 NPU INT8 fidelity!
    s3_npu = create_session(g3_qdq, prefer_npu=True, cache_key=f"v2c_g3_f{T_fr}")
    s3_cpu_fp = create_session(g3_fp32, prefer_npu=False)
    fb = get_mel_fbank()
    if args.val_manifest.exists():
        drifts, npu_l1s, fp_l1s = [], [], []
        for idx_v, line in enumerate(list(open(args.val_manifest, encoding="utf-8"))[:6]):
            d = np.load(json.loads(line)["npz"])
            m_pad, orig_t = pad_to_bucket(d["mel"].astype(np.float32)[None, :, None, :], 3, (T_fr,), pad_val=-11.5)
            p_pad, _ = pad_to_bucket(d["prosody"].astype(np.float32)[None, :, None, :], 3, (T_fr,), pad_val=0.0)
            w_npu = vocos_istft(s3_npu.run(None, {"mel": m_pad, "prosody": p_pad})[0][..., :orig_t])
            w_fp = vocos_istft(s3_cpu_fp.run(None, {"mel": m_pad, "prosody": p_pad})[0][..., :orig_t])
            w_gt = d["wav"].astype(np.float32)

            def _lm(w):
                mag = np.abs(librosa.stft(w, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window="hann", center=True))
                return np.log(np.clip(fb @ mag, 1e-5, None))

            mg, mf, mn = _lm(w_gt), _lm(w_fp), _lm(w_npu)
            Tm = min(mg.shape[1], mf.shape[1], mn.shape[1])
            fp_l1s.append(float(np.mean(np.abs(mg[:, :Tm] - mf[:, :Tm]))))
            npu_l1s.append(float(np.mean(np.abs(mg[:, :Tm] - mn[:, :Tm]))))
            drifts.append(float(np.mean(np.abs(mf[:, :Tm] - mn[:, :Tm]))))
            if idx_v == 0:
                sf.write(args.out_dir / "qa_vocoder_gt.wav", w_gt, SAMPLE_RATE)
                sf.write(args.out_dir / "qa_vocoder_npu_int8.wav", w_npu, SAMPLE_RATE)
        print(
            f"\n[VOCODER V2 MPD+QAT QA] FP32 mel_L1={np.mean(fp_l1s):.4f} | XDNA2 NPU INT8 mel_L1={np.mean(npu_l1s):.4f} "
            f"| INT8 quant drift={np.mean(drifts):.4f}",
            flush=True,
        )

    # End-to-end XDNA 2 NPU QA across BOTH Expressive Modes AND Parametric Voice Designer presets!
    from snickerdoodle.speak_v2 import SnickerdoodleV2

    engine = SnickerdoodleV2(args.out_dir, prefer_npu=True, precision="qdq_int8")
    # Warmup
    engine.synthesize_chunk("Hello.", rng=np.random.default_rng(1))

    qa_dir = args.out_dir / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)
    qa_cases = [
        (
            "expr_question_us_fem",
            "Wait, seriously? You actually got that running on the first try?",
            dict(femininity=0.75, gravel=0.10, breathiness=0.25, brightness=0.20, projection=0.20, accent="american"),
        ),
        (
            "expr_excited_us_fem",
            "No way! That worked on the very first run!",
            dict(femininity=0.75, gravel=0.10, breathiness=0.25, brightness=0.20, projection=0.20, accent="american"),
        ),
        (
            "expr_amused_clean",
            "Wait—you really thought nobody was going to notice that?",
            dict(femininity=0.65, gravel=0.10, breathiness=0.30, brightness=0.15, projection=0.15, accent="american"),
        ),
        (
            "expr_sigh_audible",
            "Finally... what a ridiculously long day that was.",
            dict(femininity=0.65, gravel=0.15, breathiness=0.40, brightness=0.05, projection=0.05, accent="american"),
        ),
        (
            "voice_gravelly_uk_male",
            "Honestly, it sounds remarkably clean straight off the neural processor.",
            dict(femininity=-0.85, gravel=0.75, breathiness=0.20, brightness=-0.10, projection=0.40, accent="british"),
        ),
        (
            "voice_french_fem",
            "Wait, is it really possible to blend accents like painting with colors?",
            dict(femininity=0.65, gravel=0.10, breathiness=0.35, brightness=0.10, projection=0.15, accent="french"),
        ),
        (
            "voice_east_asian_male",
            "Take your time, let's think carefully through every detail before deciding.",
            dict(femininity=-0.50, gravel=0.20, breathiness=0.30, brightness=-0.05, projection=0.10, accent="east_asian"),
        ),
        (
            "voice_blend_uk_fr",
            "Good afternoon! Today we are testing a custom sixty-forty accent blend.",
            dict(femininity=-0.20, gravel=0.30, breathiness=0.25, brightness=0.10, projection=0.20, accent={"british": 0.6, "french": 0.4}),
        ),
    ]

    print("\n=== SNICKERDOODLE V2 END-TO-END XDNA 2 NPU QA ===", flush=True)
    for tag, text, vkwargs in qa_cases:
        wav, stats = engine.speak(text, rng=np.random.default_rng(7), **vkwargs)
        out_wav = qa_dir / f"v2_npu_{tag}.wav"
        sf.write(out_wav, wav, SAMPLE_RATE)
        dur = len(wav) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-9))
        peak = float(np.max(np.abs(wav)))
        feats = extract_features_np(wav, use_pyworld=True)
        pro = feats["prosody"]
        voiced = pro[1] > 0.5
        med_hz = float(np.median(np.exp(pro[0][voiced] * 0.5 + 5.075))) if voiced.sum() > 4 else 0.0
        print(
            f"  [{tag:23s}] {dur:.2f}s | {stats['total_ms']:5.1f}ms ({dur/(stats['total_ms']/1000):5.1f}x RT) "
            f"| F0_med={med_hz:5.1f}Hz | RMS={rms:.3f} peak={peak:.2f} -> {out_wav.name}",
            flush=True,
        )


if __name__ == "__main__":
    main()
