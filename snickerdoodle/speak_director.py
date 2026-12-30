"""Snickerdoodle Director CLI: AMD XDNA 2 NPU MicroDirector + Steerable Kokoro-82M (Apache-2.0).

Pure plain English input (zero user markup, zero literal 'haha'/'sigh').
- `MicroDirector` (4.37 MiB QDQ INT8) runs natively on AMD XDNA 2 NPU (~5 ms) with `--cpu` fallback.
- Steerable `Kokoro-82M` ONNX renders studio-clean, zero-warble 24 kHz audio across US/UK female/male voices.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from snickerdoodle.director import ClausePlan, MicroDirectorEngine, PerformancePlan
from snickerdoodle.kokoro_steerable import CURATED_VOICES, SAMPLE_RATE, SteerableKokoroBackend


def main():
    ap = argparse.ArgumentParser(description="Snickerdoodle Director: NPU MicroDirector + Steerable Kokoro-82M")
    ap.add_argument("text", type=str, nargs="?", default="Finally... what a ridiculously long day that was.")
    ap.add_argument("--bundle-dir", type=Path, default=Path("exports/snickerdoodle_director"))
    ap.add_argument("--out", type=Path, default=Path("exports/snickerdoodle_director/output.wav"))
    ap.add_argument("--voice", type=str, default="af_heart", choices=CURATED_VOICES)
    ap.add_argument("--femininity", type=float, default=None, help="Optional parametric slider -1.0 (male) to +1.0 (female)")
    ap.add_argument("--accent", type=str, default="american", choices=["american", "british"])
    ap.add_argument("--warmth", type=float, default=0.0, help="Voice warmth -0.4 (crisp) to +0.4 (warm)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--expressivity", type=float, default=1.0, help="0.0..1.5 expressive strength")
    ap.add_argument("--no-director", action="store_true", help="Disable NPU MicroDirector for flat A/B comparison")
    ap.add_argument("--cpu", action="store_true", help="Run MicroDirector on CPU instead of AMD XDNA 2 NPU")
    args = ap.parse_args()

    director = MicroDirectorEngine(args.bundle_dir, prefer_npu=not args.cpu)
    backend = SteerableKokoroBackend(args.bundle_dir, use_onnx=True)
    # Warmup
    backend.synthesize(director.direct("Hello."))

    if args.no_director:
        plan = PerformancePlan(
            text=args.text,
            mood="flat",
            tempo_raw=0.0,
            avd=(0.0, 0.0, 0.0),
            has_sigh=False,
            clauses=[ClausePlan(text=args.text)],
            npu_ms=0.0,
        )
    else:
        plan = director.direct(args.text, expressivity=args.expressivity)

    wav, st = backend.synthesize(
        plan,
        voice=args.voice,
        femininity=args.femininity,
        accent=args.accent,
        warmth=args.warmth,
        speed=args.speed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, SAMPLE_RATE)
    dur = len(wav) / SAMPLE_RATE
    dir_hw = "OFF" if args.no_director else ("CPU" if args.cpu else "XDNA 2 NPU")
    print(f"\n=== SNICKERDOODLE DIRECTOR (Director: {dir_hw} | Mood: {plan.mood} | Voice: {args.voice}) ===", flush=True)
    print(f'Text:    "{args.text}"', flush=True)
    print(f"Audio:   {dur:.2f}s @ 24 kHz -> {args.out}", flush=True)
    print(
        f"Latency: MicroDirector={st['director_npu_ms']:.1f}ms | Kokoro ONNX={st['kokoro_ms']:.1f}ms | "
        f"TOTAL={st['total_ms']:.1f}ms ({dur/(st['total_ms']/1000):.1f}x RT!)",
        flush=True,
    )
    for i, c in enumerate(plan.clauses):
        print(
            f"  Clause {i+1}: \"{c.text}\" | spd={c.speed:.2f} pitch={c.pitch_scale:.2f}->{c.pitch_end_lift:.2f} "
            f"en={c.energy_delta:+.2f} breath={c.breathiness:.2f} bright={c.brightness:.2f} pause={c.pause_after_ms}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
