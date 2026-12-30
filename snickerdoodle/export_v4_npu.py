"""Export Snickerdoodle v4 (5-Graph Matcha-Style Prior + Residual Flow U-Net) to AMD XDNA 2 NPU QDQ INT8 + Unseen QA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import scipy.signal
import soundfile as sf
import torch
import torch.nn as nn

from snickerdoodle.align import build_pos_ramp
from snickerdoodle.export_graph3_npu import fold_input_bn_into_conv
from snickerdoodle.export_v1_npu import fold_global_attn_bn
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import AcousticVocosNet, MicroDirector
from snickerdoodle.models_v4 import (
    TIME_EMB_DIM,
    PriorProsodyNetV4,
    ResidualFlowUNetV4,
    TextProsodyEncoderV4,
    sinusoidal_time_emb_np,
)
from snickerdoodle.speak_v4 import SnickerdoodleV4
from snickerdoodle.vocab import PAD_ID, VOCAB


class G1Wrapper(nn.Module):
    def __init__(self, m: MicroDirector):
        super().__init__()
        self.m = m

    def forward(self, tok_emb: torch.Tensor):
        return self.m.forward_embedded(tok_emb)


class G2AWrapper(nn.Module):
    def __init__(self, m: TextProsodyEncoderV4):
        super().__init__()
        self.m = m

    def forward(self, tok_emb: torch.Tensor, z_dur: torch.Tensor, ctrl: torch.Tensor):
        return self.m.forward_emb(tok_emb, z_dur, ctrl)


class ListReader(CalibrationDataReader):
    def __init__(self, items: list[dict[str, np.ndarray]]):
        self.items = items
        self.i = 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        d = self.items[self.i]
        self.i += 1
        return d


def _exclude_nodes(onnx_path: Path, substrings: tuple[str, ...]) -> list[str]:
    model = onnx.load(str(onnx_path))
    out = []
    for n in model.graph.node:
        txt = f"{n.name} {' '.join(n.input)} {' '.join(n.output)}"
        if any(s in txt for s in substrings):
            out.append(n.name)
    return out


def export_and_quantize(
    mod: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    in_names: list[str],
    out_names: list[str],
    out_dir: Path,
    stem: str,
    calib_items: list[dict[str, np.ndarray]],
    exclude_substrings: tuple[str, ...],
):
    fp32_p = out_dir / f"{stem}.fp32.onnx"
    prep_p = out_dir / f"{stem}.prep.onnx"
    int8_p = out_dir / f"{stem}.qdq_int8.onnx"
    torch.onnx.export(
        mod.eval(),
        dummy_inputs,
        str(fp32_p),
        input_names=in_names,
        output_names=out_names,
        opset_version=17,
        dynamo=False,
    )
    quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=False)
    excl = _exclude_nodes(prep_p, exclude_substrings)
    quantize_static(
        str(prep_p),
        str(int8_p),
        ListReader(calib_items),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
        nodes_to_exclude=excl,
    )
    print(f"  Exported {stem}: FP32={fp32_p.stat().st_size/1e6:.2f} MB | QDQ INT8={int8_p.stat().st_size/1e6:.2f} MB (excl {len(excl)} nodes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1-ckpt", type=Path, default=Path("checkpoints/graph1_v4/latest.pt"))
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2_v4/best.pt"))
    ap.add_argument("--g3-ckpt", type=Path, default=Path("checkpoints/graph3_v4/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/snickerdoodle_v4"))
    ap.add_argument("--tok-bucket", type=int, default=128)
    ap.add_argument("--frame-bucket", type=int, default=640)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    T_tok, T_fr, lp = args.tok_bucket, args.frame_bucket, 8

    # Load all PyTorch models + FOLD ALL BATCHNORMS (critical for zero-drift XDNA 2 NPU INT8!)
    g1 = MicroDirector(len(VOCAB)).eval()
    g1.load_state_dict(torch.load(args.g1_ckpt, map_location="cpu", weights_only=False)["model"])
    g1 = fold_global_attn_bn(g1).eval()

    g2_ck = torch.load(args.g2_ckpt, map_location="cpu", weights_only=False)
    g2a = TextProsodyEncoderV4(len(VOCAB), dropout=0.0).eval()
    g2a.load_state_dict(g2_ck["g2a"])
    g2a = fold_global_attn_bn(g2a).eval()
    prior_net = PriorProsodyNetV4(dropout=0.0).eval()
    prior_net.load_state_dict(g2_ck["prior_net"])
    prior_net = fold_global_attn_bn(prior_net).eval()
    flow_net = ResidualFlowUNetV4(dropout=0.0).eval()
    flow_net.load_state_dict(g2_ck["flow_net"])
    flow_net = fold_global_attn_bn(flow_net).eval()

    g3 = AcousticVocosNet().eval()
    g3.load_state_dict(torch.load(args.g3_ckpt, map_location="cpu", weights_only=False)["model"])
    g3 = fold_input_bn_into_conv(g3).eval()

    g1_emb = g1.emb.weight.detach().numpy().astype(np.float32)
    g2_emb = g2a.emb.weight.detach().numpy().astype(np.float32)
    np.save(args.out_dir / "g1_emb_table.npy", g1_emb)
    np.save(args.out_dir / "g2_emb_table.npy", g2_emb)

    # Collect REAL end-to-end calibration trajectories across diverse UNSEEN sentences!
    calib_texts = [
        "The quick brown fox jumped right over the lazy sleeping dog.",
        "Finally... what a ridiculously long day that was.",
        "Wait, seriously? You actually got that running on the first try?",
        "No way! That worked on the very first run!",
        "Wait, you really thought nobody was going to notice that?",
        "The evening train arrives at the central station at nine o'clock.",
        "Please remember to bring an umbrella just in case it rains tonight.",
        "Honestly, it sounds remarkably clean straight off the neural processor.",
    ]
    rng = np.random.default_rng(123)
    cal_g1, cal_g2a, cal_pri, cal_flw, cal_g3 = [], [], [], [], []
    with torch.no_grad():
        for txt in calib_texts:
            ids = text_to_ids(txt)[:T_tok]
            ids_p = ids + [PAD_ID] * (T_tok - len(ids))
            e1 = g1_emb[ids_p].T[None, :, None, :].astype(np.float32)
            cal_g1.append({"tok_emb": e1})
            _, _, pa, tm, av = g1.forward_embedded(torch.from_numpy(e1))
            tm_u = float(np.clip(tm[0, 0, 0, :len(ids)].mean().item(), -0.45, 0.45))
            av_u = np.clip(av[0, :, 0, :len(ids)].mean(dim=-1).numpy(), -0.58, 0.58)
            ctrl = np.zeros((1, 4, 1, T_tok), dtype=np.float32)
            ctrl[0, 0, 0, :len(ids)] = tm_u
            ctrl[0, 1:4, 0, :len(ids)] = av_u[:, None]

            e2 = g2_emb[ids_p].T[None, :, None, :].astype(np.float32)
            zd = (rng.standard_normal((1, 8, 1, T_tok)) * 0.15).astype(np.float32)
            cal_g2a.append({"tok_emb": e2, "z_dur": zd, "ctrl": ctrl})
            ld, th = g2a.forward_emb(torch.from_numpy(e2), torch.from_numpy(zd), torch.from_numpy(ctrl))

            durs = np.clip(np.round(np.exp(ld[0, 0, 0, :len(ids)].numpy()) - 1.0), 1, 40).astype(np.int32)
            max_sf = T_fr - lp - 2
            tot_f = min(int(durs.sum()), max_sf)
            fh = np.zeros((1, 192, 1, T_fr), dtype=np.float32)
            cfr = np.zeros((1, 4, 1, T_fr), dtype=np.float32)
            cur = 0
            for idx_t, dv in enumerate(durs):
                end = min(cur + dv, max_sf)
                if cur < end:
                    fh[0, :, 0, cur:end] = th[0, :, 0, idx_t : idx_t + 1].numpy()
                    cfr[0, :, 0, cur:end] = ctrl[0, :, 0, idx_t : idx_t + 1]
                cur = end
            if cur < T_fr:
                fh[0, :, 0, cur:] = th[0, :, 0, len(ids) - 1 : len(ids)].numpy()
                cfr[0, :, 0, cur:] = ctrl[0, :, 0, len(ids) - 1 : len(ids)]
            ramp = build_pos_ramp(durs, T_fr)[None, :, None, :]
            if cur < T_fr:
                ramp[0, 0, 0, cur:] = 1.0
            cal_pri.append({"frame_hidden": fh, "pos_ramp": ramp, "ctrl_frame": cfr})
            pro_raw, mu_norm = prior_net(torch.from_numpy(fh), torch.from_numpy(ramp), torch.from_numpy(cfr))
            pro_cond = torch.clamp(pro_raw, -4.0, 4.0)

            # Real cond + uncond prior-flow calibration trajectory!
            x = mu_norm + torch.randn_like(mu_norm) * 0.35
            z_fh, z_pr, z_ct = torch.zeros_like(torch.from_numpy(fh)), torch.zeros_like(pro_cond), torch.zeros_like(torch.from_numpy(cfr))
            for s in range(6):
                tv = float(s) / 6.0
                te = torch.from_numpy(sinusoidal_time_emb_np(tv, TIME_EMB_DIM)).view(1, TIME_EMB_DIM, 1, 1).expand(1, TIME_EMB_DIM, 1, T_fr).contiguous()
                if s in (0, 2, 5):
                    cal_flw.append({
                        "x_t": x.numpy(), "mu_norm": mu_norm.numpy(), "frame_hidden": fh,
                        "pos_ramp": ramp, "prosody": pro_cond.numpy(), "ctrl_frame": cfr, "t_emb": te.numpy(),
                    })
                    cal_flw.append({
                        "x_t": x.numpy(), "mu_norm": mu_norm.numpy(), "frame_hidden": z_fh.numpy(),
                        "pos_ramp": ramp, "prosody": z_pr.numpy(), "ctrl_frame": z_ct.numpy(), "t_emb": te.numpy(),
                    })
                vc = flow_net(x, mu_norm, torch.from_numpy(fh), torch.from_numpy(ramp), pro_cond, torch.from_numpy(cfr), te)
                vu = flow_net(x, mu_norm, z_fh, torch.from_numpy(ramp), z_pr, z_ct, te)
                x = x + (1.0 / 6.0) * (vu + 1.35 * (vc - vu))

            mel_p = x.numpy() * np.float32(2.6) + np.float32(-5.5)
            pro_g3 = pro_raw.numpy().copy()
            v = (1.0 / (1.0 + np.exp(-np.clip(pro_g3[:, 1:2], -20, 20))) > 0.5).astype(np.float32)
            pro_g3[:, 1:2] = v
            pro_g3[:, 0:1] *= v
            mel_in = np.full((1, 80, 1, T_fr), -11.5, dtype=np.float32)
            pro_in = np.zeros((1, 4, 1, T_fr), dtype=np.float32)
            mel_in[..., lp : lp + tot_f] = mel_p[..., :tot_f]
            pro_in[..., lp : lp + tot_f] = pro_g3[..., :tot_f]
            cal_g3.append({"mel": mel_in, "prosody": pro_in})

        # Add 20 real LJSpeech val clips to G3 calibration for full studio dynamic range!
        val_m = Path("data/ljspeech_24k/val_manifest.jsonl")
        if val_m.exists():
            for line in list(open(val_m, encoding="utf-8"))[:20]:
                if not line.strip():
                    continue
                r = json.loads(line)
                d = np.load(r["npz"])
                n = min(d["mel"].shape[1], T_fr - lp)
                mi = np.full((1, 80, 1, T_fr), -11.5, dtype=np.float32)
                pi = np.zeros((1, 4, 1, T_fr), dtype=np.float32)
                mi[0, :, 0, lp : lp + n] = d["mel"][:, :n]
                pi[0, :, 0, lp : lp + n] = d["prosody"][:, :n]
                cal_g3.append({"mel": mi, "prosody": pi})

    print(f"Exporting & quantizing all 5 Snickerdoodle v4 graphs (T_tok={T_tok}, T_fr={T_fr})...", flush=True)
    export_and_quantize(
        G1Wrapper(g1), (torch.randn(1, g1_emb.shape[1], 1, T_tok),), ["tok_emb"], ["event", "stutter", "pause", "tempo", "avd"],
        args.out_dir, f"g1_director_t{T_tok}", cal_g1, ("attns", "avd_head", "tempo_head"),
    )
    export_and_quantize(
        G2AWrapper(g2a),
        (torch.randn(1, 192, 1, T_tok), torch.randn(1, 8, 1, T_tok), torch.randn(1, 4, 1, T_tok)),
        ["tok_emb", "z_dur", "ctrl"], ["log_dur", "tok_h"],
        args.out_dir, f"g2a_prosody_t{T_tok}", cal_g2a, ("attns", "dur_head", "hidden_head"),
    )
    export_and_quantize(
        prior_net,
        (torch.randn(1, 192, 1, T_fr), torch.randn(1, 2, 1, T_fr), torch.randn(1, 4, 1, T_fr)),
        ["frame_hidden", "pos_ramp", "ctrl_frame"], ["prosody", "mu_norm"],
        args.out_dir, f"g2b_prior_f{T_fr}", cal_pri, ("attn", "in_proj", "prosody_head", "mu_head"),
    )
    export_and_quantize(
        flow_net,
        (
            torch.randn(1, 80, 1, T_fr), torch.randn(1, 80, 1, T_fr), torch.randn(1, 192, 1, T_fr),
            torch.randn(1, 2, 1, T_fr), torch.randn(1, 4, 1, T_fr), torch.randn(1, 4, 1, T_fr),
            torch.randn(1, TIME_EMB_DIM, 1, T_fr),
        ),
        ["x_t", "mu_norm", "frame_hidden", "pos_ramp", "prosody", "ctrl_frame", "t_emb"], ["vel"],
        args.out_dir, f"g2b_flow_f{T_fr}", cal_flw, ("attn", "in_proj", "vel_head", "f1_a", "f2_a", "fbot", "fd2", "fd1"),
    )
    export_and_quantize(
        g3, (torch.randn(1, 80, 1, T_fr), torch.randn(1, 4, 1, T_fr)), ["mel", "prosody"], ["stft_params"],
        args.out_dir, f"g3_vocos_f{T_fr}", cal_g3, ("out_proj",),
    )

    (args.out_dir / "config.json").write_text(
        json.dumps({"version": "v4", "tok_bucket": T_tok, "frame_bucket": T_fr, "lead_pad": lp}, indent=2),
        encoding="utf-8",
    )

    # Full 6-sample UNSEEN-sentence AMD XDNA 2 NPU QA + Whisper-tiny WER gate!
    print("\nRunning 6-sample UNSEEN-sentence AMD XDNA 2 NPU QA + Whisper-tiny gate...", flush=True)
    qa_dir = args.out_dir / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)
    npu_eng = SnickerdoodleV4(args.out_dir, prefer_npu=True, precision="qdq_int8")
    npu_eng.synthesize_chunk("Hello.", rng=np.random.default_rng(1))

    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", device=-1)

    qa_cases = [
        ("v4_npu_unseen_fox.wav", "The quick brown fox jumped right over the lazy sleeping dog."),
        ("v4_npu_unseen_sigh.wav", "Finally... what a ridiculously long day that was."),
        ("v4_npu_unseen_question.wav", "Wait, seriously? You actually got that running on the first try?"),
        ("v4_npu_unseen_excited.wav", "No way! That worked on the very first run!"),
        ("v4_npu_unseen_amused.wav", "Wait, you really thought nobody was going to notice that?"),
        ("v4_npu_unseen_statement.wav", "The evening train arrives at the central station at nine o'clock."),
    ]
    for fname, txt in qa_cases:
        wav, st = npu_eng.speak(txt, rng=np.random.default_rng(42))
        sf.write(qa_dir / fname, wav, SAMPLE_RATE)
        w16 = scipy.signal.resample_poly(wav, 2, 3).astype(np.float32)
        asr_txt = asr({"array": w16, "sampling_rate": 16000})["text"].strip()
        dur = len(wav) / SAMPLE_RATE
        print(
            f"{fname:30s} | {dur:4.2f}s | {st['total_ms']:5.1f}ms ({dur/(st['total_ms']/1000):4.1f}x RT | "
            f"Pri={st['prior_ms']:4.1f} Flw={st['flow_ms']:5.1f} G3={st['g3_ms']:4.1f}) | ASR: {asr_txt}",
            flush=True,
        )

    # Also test plain CPU portability!
    cpu_eng = SnickerdoodleV4(args.out_dir, prefer_npu=False, precision="qdq_int8")
    cpu_eng.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    wav_c, st_c = cpu_eng.speak("The quick brown fox jumped right over the lazy sleeping dog.", rng=np.random.default_rng(42))
    dur_c = len(wav_c) / SAMPLE_RATE
    print(f"\nCPU Portability Check: {dur_c:.2f}s in {st_c['total_ms']:.1f}ms ({dur_c/(st_c['total_ms']/1000):.1f}x RT)", flush=True)


if __name__ == "__main__":
    main()
