"""Export the unified portable Snickerdoodle Final bundle (`exports/snickerdoodle_final/`).

Combines:
1. Stage 1 (AMD XDNA 2 NPU-native): Snickerdoodle v3 expressive performance generator (`exports/snickerdoodle_v3/`)
   -> pure plain English -> natural sighs, pauses, slowdowns, volume drops, and 18-semitone expressive pitch arcs!
2. Stage 2 (Portable ONNX Studio Re-Synthesizer): Split `Kokoro-82M` (`Apache-2.0`) ONNX graphs:
   - `kokoro_prep.onnx`: `(input_ids, ref_s) -> (asr_base, F0_base, N_base, w_base)`
   - `kokoro_decoder.onnx`: `(asr_warped, F0_steered, N_steered, ref_s_timbre) -> studio 24 kHz wav` (SineGen + ISTFTNet!)
   Zero PyTorch dependency at inference time, zero warble, 100% commercially clean!
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from kokoro import KModel
import numpy as np
import torch
import torch.nn as nn


class KokoroPrepONNX(nn.Module):
    """Exports baseline phoneme features (asr_base), F0_base, N_base, and w_base for exact timing DTW."""

    def __init__(self, km: KModel):
        super().__init__()
        self.km = km

    def forward(
        self,
        input_ids: torch.LongTensor,  # [1, L]
        ref_s: torch.FloatTensor,     # [1, 256]
    ) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        km = self.km
        il = torch.full((input_ids.shape[0],), input_ids.shape[-1], device=input_ids.device, dtype=torch.long)
        tm = torch.arange(il.max(), device=input_ids.device).unsqueeze(0).expand(il.shape[0], -1)
        tm = torch.gt(tm + 1, il.unsqueeze(1))

        bd = km.bert(input_ids, attention_mask=(~tm).int())
        d_en = km.bert_encoder(bd).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = km.predictor.text_encoder(d_en, s, il, tm)
        x, _ = km.predictor.lstm(d)
        dur = torch.sigmoid(km.predictor.duration_proj(x)).sum(axis=-1)
        pdur = torch.round(dur).clamp(min=1).long().squeeze(0)

        idx = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=input_ids.device), pdur)
        aln = torch.zeros((input_ids.shape[1], idx.shape[0]), device=input_ids.device)
        aln[idx, torch.arange(idx.shape[0], device=input_ids.device)] = 1.0
        aln = aln.unsqueeze(0)

        en = d.transpose(-1, -2) @ aln
        F0_base, N_base = km.predictor.F0Ntrain(en, s)
        t_en = km.text_encoder(input_ids, il, tm)
        asr_base = t_en @ aln
        w_base = km.decoder(asr_base, F0_base, N_base, ref_s[:, :128]).squeeze(0).squeeze(0)
        return asr_base, F0_base, N_base, w_base


class KokoroDecoderONNX(nn.Module):
    """Exports pure SineGen + ISTFTNet studio waveform decoder taking expressive warped (asr, F0, N, timbre)."""

    def __init__(self, km: KModel):
        super().__init__()
        self.decoder = km.decoder

    def forward(
        self,
        asr: torch.FloatTensor,       # [1, 512, T]
        F0: torch.FloatTensor,        # [1, 2*T]
        N: torch.FloatTensor,         # [1, 2*T]
        timbre: torch.FloatTensor,    # [1, 128]
    ) -> torch.FloatTensor:
        return self.decoder(asr, F0, N, timbre).squeeze(0).squeeze(0)


def main():
    out = Path("exports/snickerdoodle_final")
    (out / "voices").mkdir(parents=True, exist_ok=True)
    (out / "qa_samples").mkdir(parents=True, exist_ok=True)

    # Copy Kokoro vocab & curated Apache-2.0 voice packs from director bundle
    src_dir = Path("exports/snickerdoodle_director")
    shutil.copy2(src_dir / "kokoro_vocab.json", out / "kokoro_vocab.json")
    for p in (src_dir / "voices").glob("*.npy"):
        shutil.copy2(p, out / "voices" / p.name)

    km = KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=True).eval()
    prep_mod = KokoroPrepONNX(km).eval()
    dec_mod = KokoroDecoderONNX(km).eval()

    dummy_ids = torch.LongTensor([[0, 50, 83, 54, 156, 57, 135, 3, 16, 65, 156, 87, 158, 54, 46, 0]])
    dummy_s = torch.from_numpy(np.load(out / "voices/af_heart.npy")[14])

    with torch.no_grad():
        asr_d, f0_d, n_d, w_d = prep_mod(dummy_ids, dummy_s)

    prep_p = out / "kokoro_prep.onnx"
    dec_p = out / "kokoro_decoder.onnx"
    print("Exporting kokoro_prep.onnx ...", flush=True)
    torch.onnx.export(
        prep_mod,
        (dummy_ids, dummy_s),
        str(prep_p),
        input_names=["input_ids", "ref_s"],
        output_names=["asr_base", "F0_base", "N_base", "w_base"],
        dynamic_axes={
            "input_ids": {1: "seq_len"},
            "asr_base": {2: "frames"},
            "F0_base": {1: "f0_frames"},
            "N_base": {1: "f0_frames"},
            "w_base": {0: "samples"},
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"  Exported {prep_p} ({prep_p.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

    print("Exporting kokoro_decoder.onnx ...", flush=True)
    torch.onnx.export(
        dec_mod,
        (asr_d, f0_d, n_d, dummy_s[:, :128]),
        str(dec_p),
        input_names=["asr", "F0", "N", "timbre"],
        output_names=["waveform"],
        dynamic_axes={
            "asr": {2: "frames"},
            "F0": {1: "f0_frames"},
            "N": {1: "f0_frames"},
            "waveform": {0: "samples"},
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"  Exported {dec_p} ({dec_p.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

    # Verify ONNX vs PyTorch parity on decoder
    import onnxruntime as ort
    s_dec = ort.InferenceSession(str(dec_p), providers=["CPUExecutionProvider"])
    ow = s_dec.run(None, {"asr": asr_d.numpy(), "F0": f0_d.numpy(), "N": n_d.numpy(), "timbre": dummy_s[:, :128].numpy()})[0]
    n = min(len(ow), len(w_d))
    print(f"  kokoro_decoder.onnx parity: wav_l1 = {float(np.mean(np.abs(ow[:n] - w_d.numpy()[:n]))):.6f}", flush=True)


if __name__ == "__main__":
    main()
