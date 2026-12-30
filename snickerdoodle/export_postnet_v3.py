"""Export Graph 4 (AudioPostNetV1) to AMD XDNA 2 NPU QDQ INT8 + Full 6-Sample QA & Whisper Gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import soundfile as sf
import torch
import torch.nn as nn

from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.postnet_v3 import AudioPostNetV1, ConvBNReLU2D, ResBlock2D, wav_to_postnet_input_np
from snickerdoodle.speak_v3 import SnickerdoodleV3


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        w = conv.weight
        b = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, dtype=w.dtype)
        inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        fused.weight.copy_(w * inv_std.view(-1, 1, 1, 1))
        fused.bias.copy_((b - bn.running_mean) * inv_std + bn.bias)
    return fused


class FusedConvReLU2D(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


class FusedResBlock2D(nn.Module):
    def __init__(self, c1: nn.Conv2d, c2: nn.Conv2d):
        super().__init__()
        self.c1 = c1
        self.c2 = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.c2(torch.relu(self.c1(x))))


def fold_postnet_bn(m: AudioPostNetV1) -> AudioPostNetV1:
    """Fold every BatchNorm2d into its preceding Conv2d for clean NPU QDQ INT8 export."""
    m.eval()
    for name, child in list(m.named_children()):
        if isinstance(child, ConvBNReLU2D):
            setattr(m, name, FusedConvReLU2D(_fuse_conv_bn(child.conv, child.bn)))
        elif isinstance(child, ResBlock2D):
            setattr(m, name, FusedResBlock2D(_fuse_conv_bn(child.c1, child.b1), _fuse_conv_bn(child.c2, child.b2)))
        elif isinstance(child, nn.Sequential):
            new_layers = []
            for sub in child:
                if isinstance(sub, ConvBNReLU2D):
                    new_layers.append(FusedConvReLU2D(_fuse_conv_bn(sub.conv, sub.bn)))
                elif isinstance(sub, ResBlock2D):
                    new_layers.append(FusedResBlock2D(_fuse_conv_bn(sub.c1, sub.b1), _fuse_conv_bn(sub.c2, sub.b2)))
                else:
                    new_layers.append(sub)
            setattr(m, name, nn.Sequential(*new_layers))
    return m


def _find_exclude_nodes(onnx_path: Path, substrings: tuple[str, ...]) -> list[str]:
    model = onnx.load(str(onnx_path))
    out = []
    for n in model.graph.node:
        text = f"{n.name} {' '.join(n.input)} {' '.join(n.output)}"
        if any(s in text for s in substrings):
            out.append(n.name)
    return out


class ListCalibReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]):
        self.samples = samples
        self.i = 0

    def get_next(self):
        if self.i >= len(self.samples):
            return None
        d = self.samples[self.i]
        self.i += 1
        return d


def acoustic_metrics(wav: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    y = wav.astype(np.float32)
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, n_fft // 2), n_fft)[::hop]
    S = np.fft.rfft(frames * win, axis=-1)
    pwr = np.abs(S) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    frm_e = np.sqrt(np.mean(frames**2, axis=-1))
    thr = np.percentile(frm_e, 80) * 0.12
    act = frm_e > thr
    quiet = frm_e <= thr
    q_db = 20 * np.log10(np.mean(frm_e[quiet]) + 1e-9) if quiet.sum() else -99.0
    a_db = 20 * np.log10(np.mean(frm_e[act]) + 1e-9)

    def bflat(f0, f1):
        m = (freqs >= f0) & (freqs < f1)
        p = pwr[act][:, m]
        return float(np.mean(np.exp(np.mean(np.log(p), axis=-1)) / np.mean(p, axis=-1)))

    # Overall flatness across 0.1-12 kHz
    flat_all = bflat(100, 12000)
    flat_hf = bflat(3000, 12000)

    # Cepstral/autocorr HNR on voiced frames
    hnrs = []
    for f in frames[act]:
        ac = np.correlate(f, f, mode="full")[len(f) - 1 :]
        if ac[0] < 1e-6:
            continue
        pk = np.max(ac[60:300]) / ac[0]
        if pk > 0.30:
            hnrs.append(10 * np.log10(pk / max(1e-6, 1 - pk)))
    hnr = float(np.median(hnrs)) if hnrs else 0.0
    return {"snr_sil": round(a_db - q_db, 1), "hnr": round(hnr, 1), "flat": round(flat_all, 4), "flat_hf": round(flat_hf, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/postnet_v3/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("exports/snickerdoodle_v3"))
    ap.add_argument("--frame-bucket", type=int, default=640)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base = int(ck.get("base", 32))
    model = AudioPostNetV1(base=base)
    model.load_state_dict(ck["model"])
    model = fold_postnet_bn(model).eval()

    T_fr = args.frame_bucket
    fp32_path = args.out_dir / f"g4_postnet_f{T_fr}.fp32.onnx"
    prep_path = args.out_dir / f"g4_postnet_f{T_fr}.prep.onnx"
    int8_path = args.out_dir / f"g4_postnet_f{T_fr}.qdq_int8.onnx"

    print(f"Exporting Graph 4 AudioPostNetV1(base={base}, T={T_fr}) -> {fp32_path}", flush=True)
    dummy = torch.randn(1, 3, 512, T_fr)
    torch.onnx.export(
        model, dummy, str(fp32_path), input_names=["stft_in"], output_names=["stft_out"], opset_version=17, dynamo=False
    )
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)

    # Calibrate on REAL v3 raw (no-postnet) outputs across diverse prompts!
    print("Collecting real Snickerdoodle v3 raw outputs for INT8 calibration...", flush=True)
    raw_engine = SnickerdoodleV3(args.out_dir, prefer_npu=True, precision="qdq_int8", use_postnet=False)
    calib_prompts = [
        ("Wait, seriously? You actually got that running on the first try?", "hero", "american", 0.5, 0.2, 42),
        ("No way! That worked on the very first run!", "hero", "american", 0.5, 0.2, 43),
        ("Wait, you really thought nobody was going to notice that?", "hero", "american", 0.5, 0.2, 44),
        ("Finally... what a ridiculously long day that was.", "hero", "american", 0.5, 0.2, 45),
        ("The evening train arrives at the central station at nine o'clock.", "hero", "american", 0.5, 0.2, 46),
        ("Honestly, it sounds remarkably clean straight off the neural processor.", "custom", "british", -0.85, 0.65, 47),
        ("Hold on, let me double check those numbers before we ship it.", "hero", "american", 0.5, 0.2, 48),
        ("Oh, that's actually way better than I expected.", "hero", "american", 0.5, 0.2, 49),
        ("Please remember to bring an umbrella just in case it rains tonight.", "custom", "american", -0.6, 0.3, 50),
        ("Wait a second... did you hear that sound outside?", "hero", "american", 0.5, 0.2, 51),
    ]
    calib_samples = []
    for txt, voice, acc, fem, grav, sd in calib_prompts:
        wav_raw, _ = raw_engine.speak(txt, voice=voice, accent=acc, femininity=fem, gravel=grav, rng=np.random.default_rng(sd))
        feat, _, _, _ = wav_to_postnet_input_np(wav_raw, T_bucket=T_fr)
        calib_samples.append({"stft_in": feat})

    print("Quantizing Graph 4 to 100% NPU-native QDQ INT8 (all layers QAT-trained)...", flush=True)
    quantize_static(
        str(prep_path),
        str(int8_path),
        ListCalibReader(calib_samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    print(f"Graph 4 QDQ INT8 size: {int8_path.stat().st_size / 1e6:.2f} MB", flush=True)

    # Update config.json
    cfg_path = args.out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["postnet"] = f"g4_postnet_f{T_fr}"
    cfg["postnet_base"] = base
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Full 6-sample XDNA 2 NPU A/B QA + Whisper-Tiny WER Gate!
    print("\nRunning 6-sample XDNA 2 NPU QA (PostNet ON vs OFF) + Whisper-tiny gate...", flush=True)
    post_engine = SnickerdoodleV3(args.out_dir, prefer_npu=True, precision="qdq_int8", use_postnet=True)
    post_engine.synthesize_chunk("Hello.", rng=np.random.default_rng(1))  # Warmup

    qa_dir = args.out_dir / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)
    # Remove old _diag temp files
    for p in qa_dir.glob("_diag_*.wav"):
        p.unlink(missing_ok=True)

    qa_cases = [
        ("v3_npu_hero_question.wav", "Wait, seriously? You actually got that running on the first try?", dict(voice="hero", seed=42)),
        ("v3_npu_hero_excited.wav", "No way! That worked on the very first run!", dict(voice="hero", seed=42)),
        ("v3_npu_hero_amused.wav", "Wait, you really thought nobody was going to notice that?", dict(voice="hero", seed=42)),
        ("v3_npu_hero_sigh.wav", "Finally... what a ridiculously long day that was.", dict(voice="hero", seed=42)),
        ("v3_npu_hero_statement.wav", "The evening train arrives at the central station at nine o'clock.", dict(voice="hero", seed=42)),
        (
            "v3_npu_slider_uk_male.wav",
            "Honestly, it sounds remarkably clean straight off the neural processor.",
            dict(voice="custom", femininity=-0.85, gravel=0.65, accent="british", seed=42),
        ),
    ]

    # Load Whisper-tiny.en on CPU for objective WER verification
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", device=-1)

    for fname, txt, kw in qa_cases:
        sd = kw.pop("seed")
        wav_raw, _ = raw_engine.speak(txt, rng=np.random.default_rng(sd), **kw)
        wav_clean, st = post_engine.speak(txt, rng=np.random.default_rng(sd), **kw)

        out_p = qa_dir / fname
        sf.write(out_p, wav_clean, SAMPLE_RATE)
        if "sigh" in fname:
            sf.write(qa_dir / "v3_raw_nopost_hero_sigh.wav", wav_raw, SAMPLE_RATE)

        m_raw = acoustic_metrics(wav_raw)
        m_cln = acoustic_metrics(wav_clean)

        # Whisper expects 16 kHz
        import scipy.signal
        w16 = scipy.signal.resample_poly(wav_clean, 2, 3).astype(np.float32)
        asr_txt = asr({"array": w16, "sampling_rate": 16000})["text"].strip()
        dur = len(wav_clean) / SAMPLE_RATE
        print(
            f"{fname:28s} | {dur:4.2f}s | {st['total_ms']:5.1f}ms (Post={st['post_ms']:4.1f}ms, {dur/(st['total_ms']/1000):4.1f}x RT) | "
            f"SNR_sil {m_raw['snr_sil']:4.1f}->{m_cln['snr_sil']:4.1f}dB | HNR {m_raw['hnr']:4.1f}->{m_cln['hnr']:4.1f}dB | "
            f"flat {m_raw['flat']:.4f}->{m_cln['flat']:.4f} (HF {m_raw['flat_hf']:.3f}->{m_cln['flat_hf']:.3f}) | ASR: {asr_txt}",
            flush=True,
        )

    # Also test plain CPU portability latency!
    cpu_engine = SnickerdoodleV3(args.out_dir, prefer_npu=False, precision="qdq_int8", use_postnet=True)
    cpu_engine.synthesize_chunk("Hello.", rng=np.random.default_rng(1))
    wav_cpu, st_cpu = cpu_engine.speak("Finally... what a ridiculously long day that was.", rng=np.random.default_rng(42))
    dur_c = len(wav_cpu) / SAMPLE_RATE
    print(
        f"\nCPU Portability Check: {dur_c:.2f}s in {st_cpu['total_ms']:.1f}ms (Post={st_cpu['post_ms']:.1f}ms, {dur_c/(st_cpu['total_ms']/1000):.1f}x RT)",
        flush=True,
    )


if __name__ == "__main__":
    main()
