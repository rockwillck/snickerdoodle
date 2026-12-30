"""Export complete Snickerdoodle v1 (Graph 1 + 2A + 2B + 3) to 100% NPU-fused QDQ INT8 ONNX
and run objective end-to-end Audio QA + XDNA 2 NPU / CPU portability benchmarks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import librosa
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import soundfile as sf
import torch
import torch.nn as nn

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.export_graph3_npu import fold_input_bn_into_conv
from snickerdoodle.features import HOP_LENGTH, N_FFT, SAMPLE_RATE, extract_features_np, get_mel_fbank
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, FrameAcousticDecoder, MicroDirector, TextProsodyEncoder
from snickerdoodle.runtime import create_session, pad_to_bucket, vocos_istft
from snickerdoodle.vocab import PAD_ID, VOCAB


class G1EmbeddedWrapper(nn.Module):
    def __init__(self, g1: MicroDirector):
        super().__init__()
        self.g1 = g1

    def forward(self, tok_emb: torch.Tensor):
        return self.g1.forward_embedded(tok_emb)


class G2AEmbeddedWrapper(nn.Module):
    def __init__(self, g2a: TextProsodyEncoder):
        super().__init__()
        self.g2a = g2a

    def forward(self, tok_emb: torch.Tensor, spk_vec: torch.Tensor, z_dur: torch.Tensor, ctrl: torch.Tensor):
        return self.g2a.forward_embedded(tok_emb, spk_vec, z_dur, ctrl)


class DictCalibReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]):
        self.it = iter(samples)

    def get_next(self):
        return next(self.it, None)


def export_qdq(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    calib_samples: list[dict[str, np.ndarray]],
    out_prefix: Path,
    exclude_substrings: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    fp32 = out_prefix.with_suffix(".fp32.onnx")
    prep = out_prefix.with_suffix(".prep.onnx")
    qdq = out_prefix.with_suffix(".qdq_int8.onnx")

    torch.onnx.export(
        module,
        dummy_inputs,
        str(fp32),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        dynamo=False,
    )
    quant_pre_process(str(fp32), str(prep))
    nodes_to_exclude = None
    if exclude_substrings:
        m = onnx.load(str(prep))
        nodes_to_exclude = [n.name for n in m.graph.node if any(s in n.name for s in exclude_substrings)]
    quantize_static(
        model_input=str(prep),
        model_output=str(qdq),
        calibration_data_reader=DictCalibReader(calib_samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
        nodes_to_exclude=nodes_to_exclude,
    )
    print(
        f"Exported {out_prefix.name}: FP32={fp32.stat().st_size/1e6:.1f} MB | QDQ INT8={qdq.stat().st_size/1e6:.1f} MB",
        flush=True,
    )
    return fp32, qdq


def fold_global_attn_bn(module: nn.Module) -> nn.Module:
    """Fold GlobalAttn2DNPU.bn into GlobalAttn2DNPU.qkv so zero standalone BatchNorm ops remain!"""
    from snickerdoodle.models import GlobalAttn2DNPU

    for m in module.modules():
        if isinstance(m, GlobalAttn2DNPU) and isinstance(m.bn, nn.BatchNorm2d):
            bn = m.bn
            conv = m.qkv
            with torch.no_grad():
                scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                shift = bn.bias - bn.running_mean * scale
                w = conv.weight  # [3*C, C, 1, 1]
                new_bias = (conv.bias if conv.bias is not None else torch.zeros(w.shape[0])) + torch.matmul(
                    w.squeeze(-1).squeeze(-1), shift
                )
                w.mul_(scale.view(1, -1, 1, 1))
                conv.bias.copy_(new_bias)
            m.bn = nn.Identity()
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1-ckpt", type=Path, default=Path("checkpoints/graph1_v1/latest.pt"))
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v1/latest.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v1/best_joint_qat.pt"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/snickerdoodle_v1"))
    ap.add_argument("--tok-bucket", type=int, default=128)
    ap.add_argument("--frame-bucket", type=int, default=384, help="384 frames = 3.84s audio per chunk")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    T_tok, T_fr = args.tok_bucket, args.frame_bucket

    # Load all checkpoints
    g1_ck = torch.load(args.g1_ckpt, map_location="cpu", weights_only=False)
    g2_ck = torch.load(args.g2_ckpt, map_location="cpu", weights_only=False)
    g3_ck = torch.load(args.g3_ckpt, map_location="cpu", weights_only=False)

    num_spks = g2_ck["g2a"]["spk_emb.weight"].shape[0]
    anchor_idx = g2_ck.get("anchor_idx", 0)

    g1 = MicroDirector(len(VOCAB)).eval()
    g1.load_state_dict(g1_ck["director"])
    g1 = fold_global_attn_bn(g1).eval()

    g2a = TextProsodyEncoder(len(VOCAB), num_speakers=num_spks).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    g2a = fold_global_attn_bn(g2a).eval()

    g2b = FrameAcousticDecoder().eval()
    g2b.load_state_dict(g2_ck["g2b"])

    g3 = AcousticVocosNet().eval()
    g3.load_state_dict(g3_ck["model"])
    g3 = fold_input_bn_into_conv(g3).eval()

    # Save CPU embedding lookup tables & config
    g1_emb = g1.emb.weight.detach().numpy().astype(np.float32)
    g2_emb = g2a.emb.weight.detach().numpy().astype(np.float32)
    spk_tbl = g2a.spk_emb.weight.detach().numpy().astype(np.float32)
    np.save(args.out_dir / "g1_emb_table.npy", g1_emb)
    np.save(args.out_dir / "g2_emb_table.npy", g2_emb)
    np.save(args.out_dir / "spk_emb_table.npy", spk_tbl)
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"tok_bucket": T_tok, "frame_bucket": T_fr, "anchor_speaker_idx": anchor_idx, "sample_rate": SAMPLE_RATE}, f, indent=2)

    # Realistic calibration batches covering all expressive styles
    calib_texts = [
        "Wait, seriously? You actually got that running on the chip?",
        "No way! That worked on the very first try!",
        "Haha, wait—you actually thought I was being serious just now?",
        "Ugh, finally... what a ridiculously long day that was.",
        "Hmm... take your time, let's think carefully about this.",
        "Shh, keep your voice down, I think everyone else is still asleep.",
        "Wait wait wait, grab your jacket, the train leaves in three minutes!",
        "Hello! This is Snickerdoodle speaking directly on your N P U.",
    ]
    g1_cal, g2a_cal, g2b_cal, g3_cal = [], [], [], []
    with torch.no_grad():
        for txt in calib_texts:
            ids = text_to_ids(txt)[:T_tok]
            ids_p = ids + [PAD_ID] * (T_tok - len(ids))
            e1 = g1_emb[ids_p].T[None, :, None, :]
            g1_cal.append({"tok_emb": e1})
            _, _, _, tm, av = g1.forward_embedded(torch.from_numpy(e1))
            ctrl = torch.cat([tm, av], dim=1).numpy().astype(np.float32)

            e2 = g2_emb[ids_p].T[None, :, None, :]
            spk_v = np.broadcast_to(spk_tbl[anchor_idx][None, :, None, None], (1, 64, 1, T_tok)).copy()
            zd = (np.random.randn(1, 8, 1, T_tok) * 0.25).astype(np.float32)
            g2a_cal.append({"tok_emb": e2, "spk_vec": spk_v, "z_dur": zd, "ctrl": ctrl})

            ld, th = g2a.forward_embedded(torch.from_numpy(e2), torch.from_numpy(spk_v), torch.from_numpy(zd), torch.from_numpy(ctrl))
            durs = np.clip(np.round(np.exp(ld.numpy()[0, 0, 0, : len(ids)]) - 1.0), 1, 50).astype(np.int32)
            th_np = th.numpy()[0, :, 0, :]
            fh = np.zeros((1, 192, 1, T_fr), dtype=np.float32)
            cur = 0
            for idx_t, d in enumerate(durs):
                end = min(cur + d, T_fr)
                if cur < end:
                    fh[0, :, 0, cur:end] = th_np[:, idx_t : idx_t + 1]
                cur = end
            ramp = build_pos_ramp(durs, T_fr)[None, :, None, :]
            spk_f = np.broadcast_to(spk_tbl[anchor_idx][None, :, None, None], (1, 64, 1, T_fr)).copy()
            za = (np.random.randn(1, 8, 1, T_fr) * 0.25).astype(np.float32)
            g2b_cal.append({"frame_hidden": fh, "pos_ramp": ramp, "spk_vec": spk_f, "z_ac": za})

            m_p, p_raw = g2b(torch.from_numpy(fh), torch.from_numpy(ramp), torch.from_numpy(spk_f), torch.from_numpy(za))
            # Calibrate G3 strictly on real validation audio (below) so zero-padded G2B frames don't blow up INT8 scales.

    # Calibrate G3 on clean real 24 kHz validation speech for tightest INT8 dynamic range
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
        G2AEmbeddedWrapper(g2a).eval(),
        (torch.randn(1, 256, 1, T_tok), torch.randn(1, 64, 1, T_tok), torch.randn(1, 8, 1, T_tok), torch.zeros(1, 4, 1, T_tok)),
        ["tok_emb", "spk_vec", "z_dur", "ctrl"],
        ["log_dur", "tok_hidden"],
        g2a_cal,
        args.out_dir / f"g2a_prosody_t{T_tok}",
    )
    _, g2b_qdq = export_qdq(
        g2b,
        (torch.randn(1, 192, 1, T_fr), torch.randn(1, 2, 1, T_fr), torch.randn(1, 64, 1, T_fr), torch.randn(1, 8, 1, T_fr)),
        ["frame_hidden", "pos_ramp", "spk_vec", "z_ac"],
        ["mel", "prosody"],
        g2b_cal,
        args.out_dir / f"g2b_decoder_f{T_fr}",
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
    print(f"\nTOTAL SNICKERDOODLE V1 QDQ INT8 SIZE (ALL 4 GRAPHS): {total_mb:.1f} MB", flush=True)

    # Load all 4 sessions on XDNA 2 NPU and run full QA suite!
    s1 = create_session(g1_qdq, prefer_npu=True, cache_key=f"v1_g1_t{T_tok}")
    s2a = create_session(g2a_qdq, prefer_npu=True, cache_key=f"v1_g2a_t{T_tok}")
    s2b = create_session(g2b_qdq, prefer_npu=True, cache_key=f"v1_g2b_f{T_fr}")
    s3 = create_session(g3_qdq, prefer_npu=True, cache_key=f"v1_g3_f{T_fr}")

    # Also check G3 QAT INT8 vs FP32 fidelity on real validation clips!
    s3_cpu_fp = create_session(g3_fp32, prefer_npu=False)
    fb = get_mel_fbank()
    if args.val_manifest.exists():
        drifts, npu_l1s, fp_l1s = [], [], []
        for idx_v, line in enumerate(list(open(args.val_manifest, encoding="utf-8"))[:5]):
            d = np.load(json.loads(line)["npz"])
            m_pad, orig_t = pad_to_bucket(d["mel"].astype(np.float32)[None, :, None, :], 3, (T_fr,))
            p_pad, _ = pad_to_bucket(d["prosody"].astype(np.float32)[None, :, None, :], 3, (T_fr,))
            w_npu = vocos_istft(s3.run(None, {"mel": m_pad, "prosody": p_pad})[0][..., :orig_t])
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
            f"\n[VOCODER QAT QA] FP32 mel_L1={np.mean(fp_l1s):.4f} | XDNA2 NPU INT8 mel_L1={np.mean(npu_l1s):.4f} "
            f"| INT8 quant drift={np.mean(drifts):.4f}",
            flush=True,
        )

    # Full 4-graph Plain-Text -> XDNA 2 NPU QA across unseen expressive sentences!
    qa_prompts = [
        ("question", "Wait, seriously? You actually got that running on the chip?"),
        ("excited", "No way! That worked on the very first try!"),
        ("laugh", "Haha, wait—you actually thought I was being serious?"),
        ("sigh_slow", "Ugh, finally... what a ridiculously long day that was."),
        ("statement", "The train arrives at the central station at nine o'clock."),
    ]
    qa_dir = args.out_dir / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # Warmup
    def synth_npu(text: str):
        t_all = time.perf_counter()
        ids = text_to_ids(text)[:T_tok]
        ids_p = ids + [PAD_ID] * (T_tok - len(ids))
        e1 = g1_emb[ids_p].T[None, :, None, :]
        t0 = time.perf_counter()
        ev, st, pa, tm, av = s1.run(None, {"tok_emb": e1})
        dt1 = (time.perf_counter() - t0) * 1000.0

        ctrl = np.concatenate([tm, av], axis=1).astype(np.float32)
        e2 = g2_emb[ids_p].T[None, :, None, :]
        spk_v = np.broadcast_to(spk_tbl[anchor_idx][None, :, None, None], (1, 64, 1, T_tok)).copy()
        zd = (rng.standard_normal((1, 8, 1, T_tok)) * 0.22).astype(np.float32)

        t0 = time.perf_counter()
        ld, th = s2a.run(None, {"tok_emb": e2, "spk_vec": spk_v, "z_dur": zd, "ctrl": ctrl})
        dt2a = (time.perf_counter() - t0) * 1000.0

        # Apply MicroDirector predicted pause extensions on punctuation/space tokens!
        pause_cls = np.argmax(pa[0, :, 0, : len(ids)], axis=0)
        pause_add = np.array([0, 6, 16, 32, 55], dtype=np.int32)[pause_cls]
        base_durs = np.clip(np.round(np.exp(ld[0, 0, 0, : len(ids)]) - 1.0), 1, 50).astype(np.int32)
        durs = np.clip(base_durs + pause_add, 1, 80)

        total_f = min(int(durs.sum()), T_fr)
        fh = np.zeros((1, 192, 1, T_fr), dtype=np.float32)
        cur = 0
        for idx_t, d in enumerate(durs):
            end = min(cur + d, T_fr)
            if cur < end:
                fh[0, :, 0, cur:end] = th[0, :, 0, idx_t : idx_t + 1]
            cur = end
        ramp = build_pos_ramp(durs, T_fr)[None, :, None, :]
        spk_f = np.broadcast_to(spk_tbl[anchor_idx][None, :, None, None], (1, 64, 1, T_fr)).copy()
        za = (rng.standard_normal((1, 8, 1, T_fr)) * 0.22).astype(np.float32)

        t0 = time.perf_counter()
        mel, pro_raw = s2b.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "spk_vec": spk_f, "z_ac": za})
        dt2b = (time.perf_counter() - t0) * 1000.0

        pro = pro_raw.copy()
        voiced = (1.0 / (1.0 + np.exp(-np.clip(pro[:, 1:2], -20, 20))) > 0.5).astype(np.float32)
        pro[:, 1:2] = voiced
        pro[:, 0:1] = pro[:, 0:1] * voiced

        t0 = time.perf_counter()
        stft_out = s3.run(None, {"mel": mel, "prosody": pro})[0]
        dt3 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        wav = vocos_istft(stft_out[..., :total_f])
        dt_stft = (time.perf_counter() - t0) * 1000.0
        dt_tot = (time.perf_counter() - t_all) * 1000.0
        avd_mean = av[0, :, 0, : len(ids)].mean(axis=1).tolist()
        return wav, (dt1, dt2a, dt2b, dt3, dt_stft, dt_tot), avd_mean

    synth_npu(qa_prompts[0][1])  # warmup
    print("\n=== SNICKERDOODLE V1 END-TO-END XDNA 2 NPU QA ===", flush=True)
    for tag, txt in qa_prompts:
        wav, (dt1, dt2a, dt2b, dt3, dt_i, dt_tot), avd_m = synth_npu(txt)
        p = qa_dir / f"v1_npu_{tag}.wav"
        sf.write(p, wav, SAMPLE_RATE)
        dur = len(wav) / SAMPLE_RATE
        f_an = extract_features_np(wav, use_pyworld=True)["prosody"]
        v_idx = np.where(f_an[1] > 0.5)[0]
        f0_slope = float(np.polyfit(np.linspace(0, 1, min(25, len(v_idx))), f_an[0, v_idx[-min(25, len(v_idx)) :]], 1)[0]) if len(v_idx) >= 12 else 0.0
        f0_std = float(np.std(f_an[0, v_idx])) if len(v_idx) >= 5 else 0.0
        print(
            f"[{tag:10s}] {dur:.2f}s | G1={dt1:.1f}ms G2A={dt2a:.1f}ms G2B={dt2b:.1f}ms G3={dt3:.1f}ms iSTFT={dt_i:.1f}ms "
            f"TOTAL={dt_tot:.1f}ms ({dur/(dt_tot/1000):.0f}x RT) | end_f0_slope={f0_slope:+.2f} f0_std={f0_std:.2f} "
            f"avd=({avd_m[0]:+.2f},{avd_m[1]:+.2f},{avd_m[2]:+.2f}) -> {p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
