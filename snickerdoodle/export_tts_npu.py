"""Export full Snickerdoodle Plain-Text -> Speech pipeline (Graph 2A + 2B + 3) to AMD XDNA 2 NPU.

All 3 graphs run strictly on the XDNA 2 NPU in static QDQ INT8 ONNX (with <0.5 ms CPU glue
for G2P, duration expansion, and exact FP32 iSTFT).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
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
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.g2p import text_to_ids
from snickerdoodle.models import FrameAcousticDecoder, TextProsodyEncoder
from snickerdoodle.runtime import create_session, pad_to_bucket, vocos_istft
from snickerdoodle.vocab import PAD_ID, VOCAB


class G2AEmbeddedWrapper(nn.Module):
    """Wraps Graph 2A without nn.Embedding so the ONNX graph is 100% Conv2d/ReLU/Add on NPU."""

    def __init__(self, g2a: TextProsodyEncoder):
        super().__init__()
        self.g2a = g2a

    def forward(
        self,
        tok_emb: torch.Tensor,
        spk_vec: torch.Tensor,
        z_dur: torch.Tensor,
        tempo: torch.Tensor,
    ):
        return self.g2a.forward_embedded(tok_emb, spk_vec, z_dur, tempo)


class DictCalibReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]):
        self.it = iter(samples)

    def get_next(self):
        return next(self.it, None)


def export_and_quantize(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    calib_samples: list[dict[str, np.ndarray]],
    out_prefix: Path,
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
    quantize_static(
        model_input=str(prep),
        model_output=str(qdq),
        calibration_data_reader=DictCalibReader(calib_samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    print(f"Exported {out_prefix.name}: FP32={fp32.stat().st_size/1e6:.1f} MB | QDQ INT8={qdq.stat().st_size/1e6:.1f} MB", flush=True)
    return fp32, qdq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-ckpt", type=Path, default=Path("checkpoints/graph2/latest.pt"))
    ap.add_argument("--g3-onnx", type=Path, default=Path("exports/graph3/snickerdoodle_g3_f256_qdq_int8.onnx"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/snickerdoodle_v0"))
    ap.add_argument("--tok-bucket", type=int, default=128)
    ap.add_argument("--frame-bucket", type=int, default=256)
    ap.add_argument("--text", type=str, default="Hello! This is Snickerdoodle speaking directly on your N P U.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.g2_ckpt, map_location="cpu", weights_only=False)
    num_spks = ckpt["g2a"]["spk_emb.weight"].shape[0]
    top_spk_idx = ckpt.get("top_spk_idx", 0)

    g2a = TextProsodyEncoder(len(VOCAB), num_speakers=num_spks).eval()
    g2a.load_state_dict(ckpt["g2a"])
    g2b = FrameAcousticDecoder().eval()
    g2b.load_state_dict(ckpt["g2b"])

    # Save tiny CPU lookup tables (~100 KB total)
    emb_table = g2a.emb.weight.detach().numpy().astype(np.float32)
    spk_table = g2a.spk_emb.weight.detach().numpy().astype(np.float32)
    np.save(args.out_dir / "tok_emb_table.npy", emb_table)
    np.save(args.out_dir / "spk_emb_table.npy", spk_table)

    T_tok = args.tok_bucket
    T_fr = args.frame_bucket

    # Build realistic calibration batches from sample sentences
    calib_texts = [
        "Hello! This is Snickerdoodle speaking directly from plain text.",
        "Wait, seriously? I didn't think we would get this running so fast!",
        "The quick brown fox jumps over the lazy dog and takes a breath.",
        "Once upon a time, in a quiet little workshop, a tiny model came to life.",
    ]
    g2a_calib, g2b_calib = [], []
    with torch.no_grad():
        for txt in calib_texts:
            ids = text_to_ids(txt)[:T_tok]
            ids_pad = ids + [PAD_ID] * (T_tok - len(ids))
            tok_e = emb_table[ids_pad].T[None, :, None, :]  # [1, 256, 1, T_tok]
            spk_v = np.broadcast_to(spk_table[top_spk_idx][None, :, None, None], (1, 64, 1, T_tok)).copy()
            z_d = (np.random.randn(1, 8, 1, T_tok) * 0.3).astype(np.float32)
            tmp = np.zeros((1, 1, 1, T_tok), dtype=np.float32)
            g2a_calib.append({"tok_emb": tok_e, "spk_vec": spk_v, "z_dur": z_d, "tempo": tmp})

            ld, th = g2a.forward_embedded(
                torch.from_numpy(tok_e), torch.from_numpy(spk_v), torch.from_numpy(z_d), torch.from_numpy(tmp)
            )
            durs = np.clip(np.round(np.exp(ld.numpy()[0, 0, 0, : len(ids)]) - 1.0), 1, 50).astype(np.int32)
            # Expand to T_fr
            th_np = th.numpy()[0, :, 0, :]
            fh = np.zeros((1, 192, 1, T_fr), dtype=np.float32)
            cur = 0
            for idx_t, d in enumerate(durs):
                end = min(cur + d, T_fr)
                if cur < end:
                    fh[0, :, 0, cur:end] = th_np[:, idx_t : idx_t + 1]
                cur = end
            ramp = build_pos_ramp(durs, T_fr)[None, :, None, :]
            spk_f = np.broadcast_to(spk_table[top_spk_idx][None, :, None, None], (1, 64, 1, T_fr)).copy()
            z_a = (np.random.randn(1, 8, 1, T_fr) * 0.3).astype(np.float32)
            g2b_calib.append({"frame_hidden": fh, "pos_ramp": ramp, "spk_vec": spk_f, "z_ac": z_a})

    _, g2a_qdq = export_and_quantize(
        G2AEmbeddedWrapper(g2a).eval(),
        (
            torch.randn(1, 256, 1, T_tok),
            torch.randn(1, 64, 1, T_tok),
            torch.randn(1, 8, 1, T_tok),
            torch.zeros(1, 1, 1, T_tok),
        ),
        ["tok_emb", "spk_vec", "z_dur", "tempo"],
        ["log_dur", "tok_hidden"],
        g2a_calib,
        args.out_dir / f"snickerdoodle_g2a_t{T_tok}",
    )

    _, g2b_qdq = export_and_quantize(
        g2b,
        (
            torch.randn(1, 192, 1, T_fr),
            torch.randn(1, 2, 1, T_fr),
            torch.randn(1, 64, 1, T_fr),
            torch.randn(1, 8, 1, T_fr),
        ),
        ["frame_hidden", "pos_ramp", "spk_vec", "z_ac"],
        ["mel", "prosody"],
        g2b_calib,
        args.out_dir / f"snickerdoodle_g2b_f{T_fr}",
    )

    # Load all 3 NPU sessions and run end-to-end Plain-Text -> 24 kHz audio on XDNA 2 NPU!
    sess_2a = create_session(g2a_qdq, prefer_npu=True, cache_key=f"snick_g2a_t{T_tok}")
    sess_2b = create_session(g2b_qdq, prefer_npu=True, cache_key=f"snick_g2b_f{T_fr}")
    sess_3 = create_session(args.g3_onnx, prefer_npu=True, cache_key=f"snickerdoodle_g3_f{T_fr}")

    # End-to-end NPU TTS synthesis!
    t_total0 = time.perf_counter()
    ids = text_to_ids(args.text)[:T_tok]
    ids_pad = ids + [PAD_ID] * (T_tok - len(ids))
    tok_e = emb_table[ids_pad].T[None, :, None, :]
    spk_v = np.broadcast_to(spk_table[top_spk_idx][None, :, None, None], (1, 64, 1, T_tok)).copy()
    z_d = (np.random.randn(1, 8, 1, T_tok) * 0.25).astype(np.float32)
    tmp = np.zeros((1, 1, 1, T_tok), dtype=np.float32)

    t0 = time.perf_counter()
    log_dur, tok_h = sess_2a.run(None, {"tok_emb": tok_e, "spk_vec": spk_v, "z_dur": z_d, "tempo": tmp})
    dt_2a = (time.perf_counter() - t0) * 1000.0

    durs = np.clip(np.round(np.exp(log_dur[0, 0, 0, : len(ids)]) - 1.0), 1, 50).astype(np.int32)
    total_f = min(int(durs.sum()), T_fr)
    fh = np.zeros((1, 192, 1, T_fr), dtype=np.float32)
    cur = 0
    for idx_t, d in enumerate(durs):
        end = min(cur + d, T_fr)
        if cur < end:
            fh[0, :, 0, cur:end] = tok_h[0, :, 0, idx_t : idx_t + 1]
        cur = end
    ramp = build_pos_ramp(durs, T_fr)[None, :, None, :]
    spk_f = np.broadcast_to(spk_table[top_spk_idx][None, :, None, None], (1, 64, 1, T_fr)).copy()
    z_a = (np.random.randn(1, 8, 1, T_fr) * 0.25).astype(np.float32)

    t0 = time.perf_counter()
    mel, pro_raw = sess_2b.run(None, {"frame_hidden": fh, "pos_ramp": ramp, "spk_vec": spk_f, "z_ac": z_a})
    dt_2b = (time.perf_counter() - t0) * 1000.0

    # Convert voiced logit -> binary flag
    pro = pro_raw.copy()
    voiced = (1.0 / (1.0 + np.exp(-np.clip(pro[:, 1:2], -20, 20))) > 0.5).astype(np.float32)
    pro[:, 1:2] = voiced
    pro[:, 0:1] = pro[:, 0:1] * voiced

    t0 = time.perf_counter()
    stft_out = sess_3.run(None, {"mel": mel, "prosody": pro})[0]
    dt_3 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    wav = vocos_istft(stft_out[..., :total_f])
    dt_istft = (time.perf_counter() - t0) * 1000.0
    dt_total = (time.perf_counter() - t_total0) * 1000.0

    out_wav = args.out_dir / "snickerdoodle_npu_e2e.wav"
    sf.write(out_wav, wav, SAMPLE_RATE)
    dur_s = len(wav) / SAMPLE_RATE
    print(f"\n=== END-TO-END SNICKERDOODLE XDNA 2 NPU TTS ===", flush=True)
    print(f"Text: \"{args.text}\"", flush=True)
    print(f"Audio: {dur_s:.2f}s @ 24 kHz -> {out_wav}", flush=True)
    print(f"Timings: G2A={dt_2a:.2f}ms | G2B={dt_2b:.2f}ms | G3={dt_3:.2f}ms | iSTFT={dt_istft:.2f}ms | TOTAL={dt_total:.2f}ms ({dur_s/(dt_total/1000):.1f}x real-time!)", flush=True)


if __name__ == "__main__":
    main()
