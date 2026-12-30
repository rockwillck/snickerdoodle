"""Snickerdoodle Unified CLI — 100% Original AMD XDNA 2 NPU-Native & Portable CPU Expressive TTS.

Examples:
    # Single-line or multi-sentence expressive speech (shorthand for `snickerdoodle speak`)
    snickerdoodle "Finally... what a ridiculously long day that was." -o out.wav --play
    snickerdoodle "Honey, I think it would be okay..." --preset male -o male.wav
    snickerdoodle "Mommmm, can I sleep over?" --preset female --pitch 3.8 --formant 1.13 -o custom.wav
    snickerdoodle "Wait, seriously? That runs without an NPU too?" --cpu -o cpu.wav

    # Multi-character dialogue script ([Speaker] "Line" or Speaker: Line)
    snickerdoodle script examples/dialogue.txt --cast examples/cast.json -o scene.wav --split-lines --play

    # Interactive Voice Layer Studio web UI (also acts as a warm NPU daemon for <1s CLI calls!)
    snickerdoodle studio --port 8766 --open
    snickerdoodle studio --script examples/dialogue.txt --cast examples/cast.json

    # Inspect built-in presets (female / male) or NPU bundle info
    snickerdoodle presets
    snickerdoodle presets --export my_cast.json
    snickerdoodle info
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request
import webbrowser

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

SUBCOMMANDS = {"speak", "script", "studio", "presets", "info"}
ACCENTS = ["american", "british", "scottish_irish", "south_asian", "australian", "east_asian", "french"]

# Lightweight stdlib preset definitions (zero numpy/librosa import overhead for instant CLI startup!)
_BASE_DEFAULTS = {
    "pitch_st": 0.0,
    "formant_ratio": 1.0,
    "pitch_range": 1.0,
    "trait_mix": 0.0,
    "femininity": 0.5,
    "gravel": 0.15,
    "breathiness": 0.20,
    "brightness": 0.05,
    "projection": 0.15,
    "accent": "american",
    "breath_delta": 0.0,
    "warmth_db": 0.0,
    "presence_db": 0.0,
    "speed": 1.0,
    "expressivity": 1.0,
    "volume_db": 0.0,
    "pause_after_ms": 280,
    "seed": 42,
}

BUILTIN_PRESETS: dict[str, dict] = {
    "female": {**_BASE_DEFAULTS, "name": "female"},
    "male": {
        **_BASE_DEFAULTS,
        "name": "male",
        "pitch_st": -6.8,
        "formant_ratio": 0.85,
        "pitch_range": 0.88,
        "femininity": -0.95,
        "gravel": 0.22,
        "breathiness": 0.18,
        "brightness": -0.35,
        "projection": 0.10,
        "breath_delta": 0.02,
        "warmth_db": 2.8,
        "presence_db": -0.8,
        "speed": 0.93,
        "expressivity": 1.00,
        "volume_db": 0.6,
        "pause_after_ms": 320,
        "seed": 45,
    },
}


def _default_model_dir() -> Path:
    env = os.environ.get("SNICKERDOODLE_MODEL_DIR")
    if env:
        return Path(env)
    pkg_bundle = Path(__file__).resolve().parent.parent / "exports" / "snickerdoodle_v3_zbn"
    return pkg_bundle if pkg_bundle.exists() else Path("exports/snickerdoodle_v3_zbn")


def _parse_script_light(script_text: str) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for raw in script_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        m = re.match(r'^\[([^\]]+)\]\s*["“]?(.+?)["”]?\s*$', s)
        if not m:
            m = re.match(r'^([A-Za-z0-9 _-]+):\s*["“]?(.+?)["”]?\s*$', s)
        if m:
            spk, txt = m.group(1).strip(), m.group(2).strip().strip('"“”')
            if txt:
                lines.append((spk, txt))
        else:
            lines.append(("Narrator", s.strip('"“”')))
    return lines


def _play_wav(path: Path) -> None:
    if os.name == "nt":
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    else:
        print(f"(Playback via --play is built in on Windows; open {path} with your audio player.)")


def _try_rpc(server_url: str, endpoint: str, payload: dict) -> dict | None:
    """If a warm local `snickerdoodle studio` NPU daemon is running, execute instantly with ~0s load time."""
    try:
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _add_runtime_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cpu", action="store_true", help="Force portable CPU fallback (no NPU required)")
    p.add_argument("--model-dir", type=Path, default=None, help="Override path to exported Snickerdoodle bundle")
    p.add_argument("--no-clarifier", action="store_true", help="Bypass Graph 4 ComplexStudioClarifier2D")
    p.add_argument("--server", type=str, default="http://127.0.0.1:8766", help="Warm NPU studio/daemon URL (default: http://127.0.0.1:8766)")
    p.add_argument("--standalone", action="store_true", help="Always load ONNX graphs in-process instead of using a warm local server")
    p.add_argument("-v", "--verbose", action="store_true", help="Show raw ONNX Runtime / VitisAI compiler logs")


def _add_voice_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("voice layer controls")
    g.add_argument("--preset", choices=sorted(BUILTIN_PRESETS.keys()), default="female", help="Base voice preset: female or male (default: female)")
    g.add_argument("--pitch", type=float, default=None, help="Pitch register shift in semitones (-10..+8)")
    g.add_argument("--formant", type=float, default=None, help="Vocal-tract formant ratio (0.80 male .. 1.22 child)")
    g.add_argument("--pitch-range", type=float, default=None, help="Pitch contour excursion multiplier (0.6..1.5)")
    g.add_argument("--speed", type=float, default=None, help="Speaking rate multiplier (0.75..1.35)")
    g.add_argument("--expressivity", type=float, default=None, help="Emotion & pause strength (0.5..1.5)")
    g.add_argument("--warmth", type=float, default=None, help="Chest warmth shelf in dB (-4..+5)")
    g.add_argument("--presence", type=float, default=None, help="Vocal presence/air tilt in dB (-4..+4)")
    g.add_argument("--breath", type=float, default=None, help="Glottal breathiness shift (-0.20..+0.25)")
    g.add_argument("--volume", type=float, default=None, help="Relative output loudness in dB (-6..+6)")
    g.add_argument("--trait-mix", type=float, default=None, help="Blend into neural voice_projector traits (0.0..0.8)")
    g.add_argument("--femininity", type=float, default=None, help="Trait femininity (-1..+1, used when --trait-mix > 0)")
    g.add_argument("--gravel", type=float, default=None, help="Trait gravel (0..1, used when --trait-mix > 0)")
    g.add_argument("--accent", choices=ACCENTS, default=None, help="Trait accent (used when --trait-mix > 0)")
    g.add_argument("--seed", type=int, default=None, help="Deterministic synthesis RNG seed")


def _profile_dict_from_args(args: argparse.Namespace) -> dict:
    prof = dict(BUILTIN_PRESETS[args.preset])
    overrides = {
        "pitch_st": args.pitch,
        "formant_ratio": args.formant,
        "pitch_range": args.pitch_range,
        "speed": args.speed,
        "expressivity": args.expressivity,
        "warmth_db": args.warmth,
        "presence_db": args.presence,
        "breath_delta": args.breath,
        "volume_db": args.volume,
        "trait_mix": args.trait_mix,
        "femininity": args.femininity,
        "gravel": args.gravel,
        "accent": args.accent,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            prof[k] = v
    return prof


def _load_cast_dicts(path: Path | None) -> dict[str, dict]:
    cast: dict[str, dict] = {}
    if path is not None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            base_name = str(v.get("preset", "")).lower()
            base = BUILTIN_PRESETS.get(base_name, _BASE_DEFAULTS)
            cast[k] = {**base, **{ik: iv for ik, iv in v.items() if ik != "preset"}, "name": k}
    return cast


def _cmd_speak(args: argparse.Namespace) -> int:
    if args.file is not None:
        text = args.file.read_text(encoding="utf-8").strip()
    elif args.text:
        text = " ".join(args.text).strip()
    elif not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        print("Error: provide text, --file <path>, or pipe text via stdin.", file=sys.stderr)
        return 2

    if not text:
        print("Error: input text is empty.", file=sys.stderr)
        return 2

    prof_dict = _profile_dict_from_args(args)
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Zero-overhead warm-NPU fast path (no numpy/librosa import -> <0.6s total wall time!)
    if (not args.cpu) and (not args.standalone) and (not args.no_clarifier) and (args.model_dir is None):
        rpc = _try_rpc(args.server, "/api/speak", {"text": text, "profile": prof_dict})
        if rpc is not None and "wav_b64" in rpc:
            out_path.write_bytes(base64.b64decode(rpc["wav_b64"]))
            dur_s, ms = float(rpc["dur_s"]), float(rpc["synth_ms"])
            rtf = dur_s / max(ms / 1000.0, 1e-6)
            print(
                f"[{rpc['backend']} · warm] Saved {out_path} ({dur_s:.2f}s @ 24 kHz | "
                f"synth {ms:.0f} ms = {rtf:.1f}x RT | preset={prof_dict['name']} F0={rpc['median_f0_hz']:.0f} Hz)"
            )
            if args.play:
                _play_wav(out_path)
            return 0

    # Standalone local synthesis
    import numpy as np
    import soundfile as sf
    from snickerdoodle.features import SAMPLE_RATE
    from snickerdoodle.speak import split_into_sentences
    from snickerdoodle.voice_layer import SnickerdoodleVoiceLayer, VoiceProfile

    profile = VoiceProfile.from_dict(prof_dict)
    t_load = time.perf_counter()
    layer = SnickerdoodleVoiceLayer(
        prefer_npu=(not args.cpu),
        model_dir=args.model_dir,
        use_clarifier=(not args.no_clarifier),
        warmup=False,
    )
    load_s = time.perf_counter() - t_load
    provs = layer.eng.s3.get_providers()
    hw = "AMD XDNA 2 NPU" if "VitisAIExecutionProvider" in provs else "Portable CPU"

    chunks = [text] if len(text) <= 135 else split_into_sentences(text, max_chars=135)
    gap = np.zeros(int(0.20 * SAMPLE_RATE), dtype=np.float32)
    wavs, f0s, tot_ms = [], [], 0.0
    for idx, ch in enumerate(chunks):
        c_prof = VoiceProfile.from_dict({**profile.to_dict(), "seed": int(profile.seed) + idx * 7})
        w, info = layer.synthesize_line(ch, c_prof)
        wavs.append(w)
        if idx < len(chunks) - 1:
            wavs.append(gap)
        tot_ms += info["latency_ms"]
        if info["median_f0_hz"] > 0:
            f0s.append(info["median_f0_hz"])

    full = np.concatenate(wavs)
    sf.write(out_path, full, SAMPLE_RATE)

    dur_s = len(full) / SAMPLE_RATE
    rtf = dur_s / max(tot_ms / 1000.0, 1e-6)
    med_f0 = float(np.median(f0s)) if f0s else 0.0
    print(
        f"[{hw}] Saved {out_path} ({dur_s:.2f}s @ 24 kHz | synth {tot_ms:.0f} ms = {rtf:.1f}x RT | "
        f"load {load_s:.1f}s | preset={profile.name} F0={med_f0:.0f} Hz)"
    )
    if args.play:
        _play_wav(out_path)
    return 0


def _cmd_script(args: argparse.Namespace) -> int:
    if args.text:
        script_text = args.text
    elif args.script_file is not None:
        script_text = args.script_file.read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        script_text = sys.stdin.read()
    else:
        print("Error: provide a script file, --text, or pipe a script via stdin.", file=sys.stderr)
        return 2

    lines = _parse_script_light(script_text)
    if not lines:
        print("Error: no dialogue lines parsed from script.", file=sys.stderr)
        return 2

    cast_dicts = _load_cast_dicts(args.cast)
    for spk, _ in lines:
        if spk not in cast_dicts:
            low = spk.lower()
            cast_dicts[spk] = {**(BUILTIN_PRESETS.get(low) or _BASE_DEFAULTS), "name": spk}

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Zero-overhead warm-NPU fast path!
    if (not args.cpu) and (not args.standalone) and (not args.no_clarifier) and (args.model_dir is None):
        rpc = _try_rpc(
            args.server,
            "/api/script_rpc",
            {"script": script_text, "cast": cast_dicts, "split_lines": bool(args.split_lines)},
        )
        if rpc is not None and "wav_b64" in rpc:
            out_path.write_bytes(base64.b64decode(rpc["wav_b64"]))
            meta = rpc["lines"]
            if args.split_lines:
                for m in meta:
                    if "wav_b64" in m:
                        lp = out_path.parent / f"{out_path.stem}_line{m['index']+1}_{m['character'].lower()}.wav"
                        lp.write_bytes(base64.b64decode(m.pop("wav_b64")))
            if args.dump_cast is not None:
                args.dump_cast.parent.mkdir(parents=True, exist_ok=True)
                used = {spk: cast_dicts[spk] for spk, _ in lines}
                args.dump_cast.write_text(json.dumps(used, indent=2), encoding="utf-8")
            dur_s, ms = float(rpc["dur_s"]), float(rpc["synth_ms"])
            rtf = dur_s / max(ms / 1000.0, 1e-6)
            print(f"[{rpc['backend']} · warm] Rendered {len(meta)} lines -> {out_path} ({dur_s:.2f}s | synth {ms:.0f} ms = {rtf:.1f}x RT)")
            for m in meta:
                print(f"  L{m['index']+1} [{m['character']:<8s}] {m['start_s']:5.2f}-{m['end_s']:5.2f}s | F0={m['median_f0_hz']:5.1f} Hz | {m['text']}")
            if args.play:
                _play_wav(out_path)
            return 0

    # Standalone local script render
    import soundfile as sf
    from snickerdoodle.features import SAMPLE_RATE
    from snickerdoodle.voice_layer import SnickerdoodleVoiceLayer, VoiceProfile

    cast = {k: VoiceProfile.from_dict(v) for k, v in cast_dicts.items()}
    t_load = time.perf_counter()
    layer = SnickerdoodleVoiceLayer(
        prefer_npu=(not args.cpu),
        model_dir=args.model_dir,
        use_clarifier=(not args.no_clarifier),
        warmup=False,
    )
    load_s = time.perf_counter() - t_load
    provs = layer.eng.s3.get_providers()
    hw = "AMD XDNA 2 NPU" if "VitisAIExecutionProvider" in provs else "Portable CPU"

    t0 = time.perf_counter()
    full_wav, meta = layer.render_script(lines, cast)
    synth_ms = (time.perf_counter() - t0) * 1000.0
    sf.write(out_path, full_wav, SAMPLE_RATE)

    if args.split_lines:
        for m in meta:
            lp = out_path.parent / f"{out_path.stem}_line{m['index']+1}_{m['character'].lower()}.wav"
            sf.write(lp, m["wav"], SAMPLE_RATE)

    if args.dump_cast is not None:
        args.dump_cast.parent.mkdir(parents=True, exist_ok=True)
        used = {spk: cast[spk].to_dict() for spk, _ in lines}
        args.dump_cast.write_text(json.dumps(used, indent=2), encoding="utf-8")

    dur_s = len(full_wav) / SAMPLE_RATE
    rtf = dur_s / max(synth_ms / 1000.0, 1e-6)
    print(f"[{hw}] Rendered {len(meta)} lines -> {out_path} ({dur_s:.2f}s | synth {synth_ms:.0f} ms = {rtf:.1f}x RT | load {load_s:.1f}s)")
    for m in meta:
        print(f"  L{m['index']+1} [{m['character']:<8s}] {m['start_s']:5.2f}-{m['end_s']:5.2f}s | F0={m['median_f0_hz']:5.1f} Hz | {m['text']}")
    if args.play:
        _play_wav(out_path)
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from http.server import ThreadingHTTPServer
    from snickerdoodle.voice_layer import VoiceProfile
    from snickerdoodle.voice_studio import StudioState, make_handler

    init_script = args.script.read_text(encoding="utf-8") if args.script is not None else None
    init_cast = (
        {k: VoiceProfile.from_dict(v) for k, v in _load_cast_dicts(args.cast).items()}
        if args.cast is not None
        else None
    )
    print(f"Starting Snickerdoodle Voice Layer Studio on http://127.0.0.1:{args.port} ({'CPU' if args.cpu else 'AMD XDNA 2 NPU'})...", flush=True)
    studio = StudioState(
        args.out_dir,
        prefer_npu=(not args.cpu),
        model_dir=args.model_dir,
        initial_script=init_script,
        initial_cast=init_cast,
    )
    url = f"http://127.0.0.1:{args.port}"
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(studio))
    print(f"STUDIO_READY {url} (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped Snickerdoodle Voice Layer Studio.")
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    if args.export is not None:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        payload = {v["name"]: dict(v) for v in BUILTIN_PRESETS.values()}
        args.export.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Exported {len(payload)} voice presets -> {args.export}")
        return 0
    print(f"{'Preset':<10s} | {'Pitch(st)':>9s} | {'Formant':>7s} | {'Range':>5s} | {'Speed':>5s} | {'Warmth':>7s} | {'Presence':>8s} | {'Breath':>6s}")
    print("-" * 76)
    for k, p in BUILTIN_PRESETS.items():
        print(
            f"{k:<10s} | {p['pitch_st']:+9.1f} | {p['formant_ratio']:6.2f}x | {p['pitch_range']:5.2f} | "
            f"{p['speed']:5.2f} | {p['warmth_db']:+5.1f}dB | {p['presence_db']:+6.1f}dB | {p['breath_delta']:+6.2f}"
        )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from snickerdoodle.runtime import find_vitisai_ep_dll

    mdir = args.model_dir or _default_model_dir()
    cfg_p = mdir / "config.json"
    dll = find_vitisai_ep_dll()
    # Check if warm local daemon is running
    warm = False
    try:
        with urllib.request.urlopen("http://127.0.0.1:8766/api/state", timeout=0.4) as r:
            warm = r.status == 200
    except Exception:
        pass
    print("Snickerdoodle v1.0.0 (100% Original From-Scratch Expressive TTS)")
    print(f"  Model bundle : {mdir}")
    print(f"  AMD XDNA 2 EP: {'AVAILABLE (' + dll + ')' if dll else 'Not detected (portable CPU fallback active)'}")
    print(f"  Warm daemon  : {'RUNNING (http://127.0.0.1:8766 -> <0.6s CLI synthesis!)' if warm else 'Not running (start via `snickerdoodle studio`)'}")
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        print(f"  Name         : {cfg.get('name')}")
        print(f"  G4 Clarifier : {cfg.get('g4_mode', 'mag_v1')} ({cfg.get('graphs_qdq_int8', {}).get('g4_clarifier')})")
        tot = 0.0
        for fn in list(cfg.get("graphs_qdq_int8", {}).values()) + ["g1_emb_table.npy", "g2_emb_table.npy", "hero_voice_emb.npy", "voice_projector.npz"]:
            fp = mdir / fn
            if fp.exists():
                mb = fp.stat().st_size / 1048576.0
                tot += mb
                print(f"    - {fn:<42s} {mb:6.2f} MiB")
        print(f"  TOTAL QDQ INT8 RUNTIME FOOTPRINT : {tot:.2f} MiB")
    else:
        print(f"  WARNING: config.json not found in {mdir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snickerdoodle",
        description="Snickerdoodle — 100% Original AMD XDNA 2 NPU-Native & Portable CPU Expressive TTS CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Shorthand:\n"
            '  snickerdoodle "Finally... what a ridiculously long day!" -o out.wav --play\n'
            '  snickerdoodle "Honey, I think it would be okay..." --preset male -o male.wav\n'
            "  snickerdoodle script examples/dialogue.txt --cast examples/cast.json -o scene.wav --split-lines\n"
            "  snickerdoodle studio --port 8766 --open\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sp = sub.add_parser("speak", help="Synthesize plain English text (default when first arg isn't a subcommand)")
    p_sp.add_argument("text", nargs="*", help="Plain English text to speak (or pass --file / pipe stdin)")
    p_sp.add_argument("-f", "--file", type=Path, default=None, help="Read text from a UTF-8 file")
    p_sp.add_argument("-o", "--out", type=Path, default=Path("snickerdoodle_out.wav"), help="Output WAV path")
    p_sp.add_argument("--play", action="store_true", help="Play audio after synthesis (Windows)")
    _add_voice_flags(p_sp)
    _add_runtime_flags(p_sp)
    p_sp.set_defaults(func=_cmd_speak)

    p_sc = sub.add_parser("script", help='Render multi-character `[Speaker] "Line"` dialogue script')
    p_sc.add_argument("script_file", nargs="?", type=Path, default=None, help="Path to dialogue script file")
    p_sc.add_argument("--text", type=str, default=None, help="Inline multi-line script text")
    p_sc.add_argument("--cast", type=Path, default=None, help="JSON file with per-character VoiceProfile settings")
    p_sc.add_argument("-o", "--out", type=Path, default=Path("snickerdoodle_scene.wav"), help="Output stitched WAV path")
    p_sc.add_argument("--split-lines", action="store_true", help="Also write individual per-line WAVs next to output")
    p_sc.add_argument("--dump-cast", type=Path, default=None, help="Save resolved cast VoiceProfile JSON to path")
    p_sc.add_argument("--play", action="store_true", help="Play stitched scene after rendering (Windows)")
    _add_runtime_flags(p_sc)
    p_sc.set_defaults(func=_cmd_script)

    p_st = sub.add_parser("studio", help="Launch interactive Voice Layer Studio web UI & warm NPU server")
    p_st.add_argument("--port", type=int, default=8766, help="Local server port (default: 8766)")
    p_st.add_argument("--script", type=Path, default=None, help="Preload a dialogue script file")
    p_st.add_argument("--cast", type=Path, default=None, help="Preload a cast_profiles.json file")
    p_st.add_argument("--out-dir", type=Path, default=Path("snickerdoodle_studio_out"), help="Directory for rendered studio WAVs")
    p_st.add_argument("--open", action="store_true", help="Open studio automatically in default browser")
    _add_runtime_flags(p_st)
    p_st.set_defaults(func=_cmd_studio)

    p_pr = sub.add_parser("presets", help="List or export built-in base presets (female, male)")
    p_pr.add_argument("--export", type=Path, default=None, help="Export built-in presets to editable JSON file")
    p_pr.set_defaults(func=_cmd_presets)

    p_in = sub.add_parser("info", help="Show model bundle footprint, NPU status, and warm daemon status")
    p_in.add_argument("--model-dir", type=Path, default=None, help="Override bundle path")
    p_in.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if not raw_argv:
        if not sys.stdin.isatty():
            raw_argv = ["speak"]
        else:
            raw_argv = ["-h"]
    elif raw_argv[0] not in SUBCOMMANDS and raw_argv[0] not in ("-h", "--help"):
        raw_argv = ["speak"] + raw_argv

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if getattr(args, "verbose", False):
        os.environ["SNICKERDOODLE_VERBOSE"] = "1"
    else:
        os.environ.setdefault("SNICKERDOODLE_VERBOSE", "0")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
