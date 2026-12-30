"""Export trained Snickerdoodle Graph 3 to static QDQ INT8 ONNX & synthesize real audio on XDNA 2 NPU."""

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

from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.models import AcousticVocosNet
from snickerdoodle.runtime import create_session, pad_to_bucket, vocos_istft


def fold_input_bn_into_conv(model: AcousticVocosNet) -> AcousticVocosNet:
    """Fold input BatchNorm2d (in_bn) into the following 1x1 Conv2d (in_proj) so zero BN ops remain."""
    if not isinstance(model.in_bn, nn.BatchNorm2d):
        return model
    bn = model.in_bn
    conv = model.in_proj
    with torch.no_grad():
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)  # [C_in]
        shift = bn.bias - bn.running_mean * scale                # [C_in]
        # conv.weight: [C_out, C_in, 1, 1]
        w = conv.weight
        new_bias = (conv.bias if conv.bias is not None else torch.zeros(w.shape[0])) + torch.matmul(
            w.squeeze(-1).squeeze(-1), shift
        )
        w.mul_(scale.view(1, -1, 1, 1))
        if conv.bias is None:
            conv.bias = nn.Parameter(new_bias)
        else:
            conv.bias.copy_(new_bias)
    model.in_bn = nn.Identity()
    return model


def undilate_depthwise_convs(module: nn.Module) -> nn.Module:
    """Convert any dilation>1 Conv2d into an exact mathematically equivalent dilation=1 Conv2d.

    Vitis AI XIR's qlinear-depthwise-conv2d pass has a shape bug on dilation>1; expanding the
    kernel with zeros is bit-identical and portable across all NPUs.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and (child.dilation[0] > 1 or child.dilation[1] > 1):
            kh, kw = child.kernel_size
            dh, dw = child.dilation
            new_kh = (kh - 1) * dh + 1
            new_kw = (kw - 1) * dw + 1
            new_conv = nn.Conv2d(
                child.in_channels,
                child.out_channels,
                kernel_size=(new_kh, new_kw),
                stride=child.stride,
                padding=child.padding,
                dilation=(1, 1),
                groups=child.groups,
                bias=child.bias is not None,
            )
            with torch.no_grad():
                new_conv.weight.zero_()
                new_conv.weight[:, :, ::dh, ::dw].copy_(child.weight)
                if child.bias is not None:
                    new_conv.bias.copy_(child.bias)
            setattr(module, name, new_conv)
        else:
            undilate_depthwise_convs(child)
    return module


class RealValCalibReader(CalibrationDataReader):
    def __init__(self, manifest_path: Path, frames: int = 256, n: int = 24):
        items = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()][:n]
        self.samples = []
        for rec in items:
            d = np.load(rec["npz"])
            mel, _ = pad_to_bucket(d["mel"].astype(np.float32)[None, :, None, :], axis=3, buckets=(frames,))
            pro, _ = pad_to_bucket(d["prosody"].astype(np.float32)[None, :, None, :], axis=3, buckets=(frames,))
            self.samples.append({"mel": mel, "prosody": pro})
        self.it = iter(self.samples)

    def get_next(self):
        return next(self.it, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/graph3/best.pt"))
    ap.add_argument("--val-manifest", type=Path, default=Path("data/libritts_r_24k/val_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/graph3"))
    ap.add_argument("--frames", type=int, default=256)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = AcousticVocosNet().eval()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model = fold_input_bn_into_conv(undilate_depthwise_convs(model)).eval()
    print(f"Loaded checkpoint {args.ckpt} (step={ckpt.get('step')}, val_mel={ckpt.get('best_val'):.4f})", flush=True)

    fp32_path = args.out_dir / f"snickerdoodle_g3_f{args.frames}_fp32.onnx"
    prep_path = args.out_dir / f"snickerdoodle_g3_f{args.frames}_prep.onnx"
    qdq_path = args.out_dir / f"snickerdoodle_g3_f{args.frames}_qdq_int8.onnx"

    dummy_mel = torch.randn(1, 80, 1, args.frames)
    dummy_pro = torch.randn(1, 4, 1, args.frames)
    torch.onnx.export(
        model,
        (dummy_mel, dummy_pro),
        str(fp32_path),
        input_names=["mel", "prosody"],
        output_names=["stft_params"],
        opset_version=17,
        dynamo=False,
    )
    quant_pre_process(str(fp32_path), str(prep_path))
    quantize_static(
        model_input=str(prep_path),
        model_output=str(qdq_path),
        calibration_data_reader=RealValCalibReader(args.val_manifest, frames=args.frames, n=24),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    print(f"Exported FP32 ({fp32_path.stat().st_size/1e6:.1f} MB) & QDQ INT8 ({qdq_path.stat().st_size/1e6:.1f} MB)", flush=True)

    # Synthesize first 3 validation clips on XDNA 2 NPU and CPU FP32 for side-by-side listening!
    npu_sess = create_session(qdq_path, prefer_npu=True, cache_key=f"snickerdoodle_g3_f{args.frames}")
    cpu_sess = create_session(fp32_path, prefer_npu=False)
    print("NPU session providers:", npu_sess.get_providers(), flush=True)

    val_items = [json.loads(l) for l in open(args.val_manifest, encoding="utf-8") if l.strip()][:3]
    for i, rec in enumerate(val_items):
        d = np.load(rec["npz"])
        mel_raw = d["mel"].astype(np.float32)[None, :, None, :]
        pro_raw = d["prosody"].astype(np.float32)[None, :, None, :]
        mel_pad, orig_t = pad_to_bucket(mel_raw, axis=3, buckets=(args.frames,))
        pro_pad, _ = pad_to_bucket(pro_raw, axis=3, buckets=(args.frames,))

        t0 = time.perf_counter()
        out_npu = npu_sess.run(None, {"mel": mel_pad, "prosody": pro_pad})[0]
        dt_npu = (time.perf_counter() - t0) * 1000.0
        wav_npu = vocos_istft(out_npu[..., :orig_t])

        out_cpu = cpu_sess.run(None, {"mel": mel_pad, "prosody": pro_pad})[0]
        wav_cpu = vocos_istft(out_cpu[..., :orig_t])

        sf.write(args.out_dir / f"sample_{i}_gt.wav", d["wav"].astype(np.float32), SAMPLE_RATE)
        sf.write(args.out_dir / f"sample_{i}_cpu_fp32.wav", wav_cpu, SAMPLE_RATE)
        sf.write(args.out_dir / f"sample_{i}_npu_int8.wav", wav_npu, SAMPLE_RATE)
        print(f"Sample {i} ({orig_t/100:.2f}s): NPU INT8 = {dt_npu:.2f} ms -> {args.out_dir / f'sample_{i}_npu_int8.wav'}", flush=True)


if __name__ == "__main__":
    main()
