# Snickerdoodle

**100% original, from-scratch, AMD XDNA 2 NPU-native & portable CPU expressive Text-to-Speech (`28.81 MiB` QDQ INT8).**

Snickerdoodle generates expressive, studio-clean `24 kHz` speech directly from **pure plain English text**—no paralinguistic tags, no external pretrained TTS checkpoints (`0%` third-party model weights), and commercially clean data provenance (`Apache-2.0` / `CC-BY-4.0` / `CC0` / `MIT`).

- **Ultra-compact:** **`28.81 MiB` total** across all 6 QDQ INT8 ONNX graphs + embeddings (included right in this repo under `exports/snickerdoodle_v3_zbn/`).
- **Fast on AMD XDNA 2 NPU & portable everywhere:** **`7.4×` real-time** end-to-end on AMD Ryzen AI XDNA 2 NPU (`VitisAIExecutionProvider`) and **`6.8×` real-time** on plain CPU (`--cpu`, no NPU required).
- **Automatic expressivity from plain text:** Punctuation (`!`, `?`, `...`), phrasing, and intentional letter stretches (`Mommmm`, `Pleaseeee`) automatically drive emotion, tempo, sighs, rising questions, pauses, and emphasis.
- **Voice Sculpting Layer & Multi-Character Scripts:** Two clean base presets (`female` and `male`) plus live acoustic controls (pitch register, vocal-tract formant scaling, dynamics, warmth, presence, breathiness, speed, and optional neural trait/accent blending) accessible via CLI, Python API, or the built-in interactive web studio.

---

## Quick Start

### 1. Clone & Install

Requires **Python 3.12**.

```bash
git clone https://github.com/rockwillck/snickerdoodle.git
cd snickerdoodle

# Create a virtual environment and install the `snickerdoodle` CLI
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e .
```

> **Windows shortcut:** You can also invoke `.\snickerdoodle` (via `snickerdoodle.cmd`) from the repository root without activating `.venv`.
>
> **AMD XDNA 2 NPU support (Windows):** Automatically detected when the AMD VitisAI Execution Provider (`WindowsWorkload.EP.AMD.VitisAI.Framework*`) is installed. On machines without an AMD NPU—or whenever you want instant `0.3s` standalone cold-start—pass `--cpu` (or Snickerdoodle will fall back to CPU automatically).

### 2. First Speech Synthesis

```bash
# Default female studio voice (auto-uses AMD XDNA 2 NPU if available, else CPU)
snickerdoodle "Finally... what a ridiculously long day that was." -o out.wav

# Male baritone preset + immediate Windows playback
snickerdoodle "Honey, I think it would be okay..." --preset male -o male.wav --play

# Portable CPU mode (no NPU needed, 0.3s cold start)
snickerdoodle "Wait, seriously? You actually got that running on the first try?" --cpu -o cpu.wav
```

---

## Full CLI Reference

Snickerdoodle exposes 5 subcommands (`speak`, `script`, `studio`, `presets`, `info`). Passing text directly without a subcommand defaults to `speak`.

### 1. `snickerdoodle speak` (Single-Voice Synthesis)

```bash
snickerdoodle [speak] [TEXT ...] [OPTIONS]
```

**Input & Output:**
- `TEXT`: Plain English text directly on the command line (long paragraphs are automatically split into sentences).
- `-f, --file <path>`: Read plain text from a UTF-8 file.
- Standard input: Pipe text directly (`echo "No way!" | snickerdoodle -o out.wav`).
- `-o, --out <path>`: Output `24 kHz` WAV file (default: `snickerdoodle_out.wav`).
- `--play`: Play the synthesized WAV immediately after generation (Windows `winsound`).

**Voice Sculpting Layer Options:**

| Flag | Range / Values | Default | Description |
| :--- | :--- | :---: | :--- |
| `--preset` | `female`, `male` | `female` | Base voice preset |
| `--pitch` | `-10.0` .. `+8.0` | `0.0` (`-6.8` male) | Pitch register shift in semitones (applied pre-Flow and directly to 32h/64h SineGen) |
| `--formant` | `0.80` .. `1.22` | `1.00` (`0.85` male) | Vocal-tract length scaling (`<1.0` longer/deeper tract, `>1.0` shorter/younger tract; sibilants protected) |
| `--pitch-range` | `0.60` .. `1.50` | `1.00` | Scales pitch contour expressivity around the speaker's median F0 |
| `--speed` | `0.75` .. `1.35` | `1.00` | Speaking rate multiplier |
| `--expressivity` | `0.50` .. `1.50` | `1.00` | Scales Graph 1 `MicroDirector` emotion and pause strength |
| `--warmth` | `-4.0` .. `+5.0` dB | `0.0` | Low-mid chest resonance shelf (`100–750 Hz`) |
| `--presence` | `-4.0` .. `+4.0` dB | `0.0` | Vocal presence/air bell (`2.2–5.2 kHz`) |
| `--breath` | `-0.20` .. `+0.25` | `0.0` | Glottal breathiness / aperiodicity shift |
| `--volume` | `-6.0` .. `+6.0` dB | `0.0` | Relative output loudness |
| `--trait-mix` | `0.0` .. `0.8` | `0.0` | Optional blend into the neural `voice_projector` continuous anatomical trait space |
| `--femininity` | `-1.0` .. `+1.0` | `0.5` | Neural trait femininity (used when `--trait-mix > 0`) |
| `--gravel` | `0.0` .. `1.0` | `0.15` | Neural trait vocal gravel/rasp (used when `--trait-mix > 0`) |
| `--accent` | `american`, `british`, `scottish_irish`, `south_asian`, `australian`, `east_asian`, `french` | `american` | Neural accent vector (used when `--trait-mix > 0`) |
| `--seed` | integer | `42` | Deterministic synthesis seed |

**Runtime Options (shared by `speak`, `script`, and `studio`):**
- `--cpu`: Force portable CPU execution (`0.3s` load time, ~`6.8× RT`).
- `--model-dir <dir>`: Override path to the exported ONNX bundle (also configurable via `SNICKERDOODLE_MODEL_DIR`).
- `--no-clarifier`: Bypass Graph 4 (`ComplexStudioClarifier2D`) for raw vocoder A/B comparison.
- `--server <url>`: Warm local `snickerdoodle studio` daemon URL for instant `<1s` NPU CLI calls (default: `http://127.0.0.1:8766`).
- `--standalone`: Always load ONNX sessions in-process instead of routing to a warm local studio daemon.
- `-v, --verbose`: Show raw ONNX Runtime / VitisAI compiler logs.

**Examples:**

```bash
# Higher, younger expressive voice sculpted from the female base
snickerdoodle "Mommmm, can I sleep over?" --preset female --pitch 3.8 --formant 1.13 --pitch-range 1.18 -o young.wav

# Warm baritone narrator from the male base
snickerdoodle --file chapter1.txt --preset male --speed 0.92 --warmth 3.0 -o chapter1.wav

# Pipe text from stdin
echo "No way! That worked on the very first run!" | snickerdoodle -o excited.wav --play
```

---

### 2. `snickerdoodle script` (Multi-Character Dialogue Rendering)

Render multi-speaker scripts formatted with `[Speaker] "Line..."` or `Speaker: Line...`:

```text
[Speaker A] "Wait, seriously? You actually got that running on the first try?"
[Speaker B] "No way! And it runs right on the NPU too."
[Speaker A] "Finally... what a ridiculously long day that was."
```

Define custom per-speaker voice tweaks in a JSON cast file (any field from `VoiceProfile` can be set, and `"preset": "female"` or `"preset": "male"` provides the base):

```json
{
  "Speaker A": {
    "preset": "female",
    "pitch_st": 0.0,
    "formant_ratio": 1.0,
    "expressivity": 1.08,
    "pause_after_ms": 280
  },
  "Speaker B": {
    "preset": "male",
    "pitch_st": -6.8,
    "formant_ratio": 0.85,
    "warmth_db": 2.8,
    "speed": 0.94,
    "pause_after_ms": 340
  }
}
```

Run it:

```bash
# Render stitched scene + individual per-line WAVs
snickerdoodle script examples/dialogue.txt --cast examples/cast.json -o scene.wav --split-lines --play

# Inline script text
snickerdoodle script --text '[A] "Hello?"' -o hello.wav

# Save resolved cast configuration for later editing
snickerdoodle script examples/dialogue.txt --dump-cast my_cast.json -o scene.wav
```

---

### 3. `snickerdoodle studio` (Interactive Voice Layer UI & Warm NPU Server)

Launch a local browser UI to edit dialogue scripts, tweak every speaker's voice sliders live, audition individual lines (`~400 ms` on NPU), download stitched scene WAVs, and copy cast JSON:

```bash
snickerdoodle studio --port 8766 --open

# Preload your own script and cast file
snickerdoodle studio --script examples/dialogue.txt --cast examples/cast.json --open

# Run studio on portable CPU
snickerdoodle studio --cpu --port 8766 --open
```

> **Warm NPU Daemon Tip:** On Windows, AMD VitisAI EP takes ~60s to compile/initialize all 6 NPU graphs when starting a fresh process. Keeping `snickerdoodle studio` running in the background keeps all 6 NPU graphs warm in memory—any subsequent `snickerdoodle "text"` or `snickerdoodle script ...` command automatically routes through `http://127.0.0.1:8766` and finishes in **`~0.7s` total wall time** (or `~2.6s` for a full 5-line scene).

---

### 4. `snickerdoodle presets` & `snickerdoodle info`

```bash
# View the two built-in base presets (female & male)
snickerdoodle presets

# Export base presets as an editable starter cast JSON
snickerdoodle presets --export my_cast.json

# Check bundle size, AMD XDNA 2 NPU availability, and warm daemon status
snickerdoodle info
```

---

## Expressive Plain-Text Conventions

No markup tags are required—write natural English:

- **Questions (`?`):** Automatic rising pitch inflection.
- **Excitement (`!`):** Energetic contour and emphasis.
- **Pauses & sighs (`...`):** Natural beat and softer reflective drop.
- **Intentional letter stretches (`Mommmm`, `Pleaseeee`, `Noooo`):** Normalized cleanly for pronunciation while automatically stretching the stressed vowel/sonorant duration in Graph 2A.
- **Honorifics (`Ms.`, `Mr.`, `Mrs.`, `Dr.`):** Pronounced naturally without inserting a stray sentence-ending pause.

---

## Python API

```python
import soundfile as sf
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.voice_layer import SnickerdoodleVoiceLayer, VOICE_PRESETS, VoiceProfile

layer = SnickerdoodleVoiceLayer(prefer_npu=True)  # auto-falls back to CPU if no AMD NPU

# Base female preset with custom vocal-tract & pitch tweaks
profile = VoiceProfile.from_dict({
    **VOICE_PRESETS["female"].to_dict(),
    "pitch_st": 2.5,
    "formant_ratio": 1.08,
    "expressivity": 1.1,
})
wav, info = layer.synthesize_line("Wait, seriously? That worked on the first try?", profile)
sf.write("out.wav", wav, SAMPLE_RATE)
print(f"{info['dur_s']:.2f}s in {info['latency_ms']:.0f} ms ({info['rtf']:.1f}x RT)")
```

---

## Architecture & Performance

Snickerdoodle is a **6-graph, `28.81 MiB` QDQ INT8** pipeline designed from scratch for the **AMD XDNA 2 (`AIE2P`) NPU**:

| Graph | Artifact (`exports/snickerdoodle_v3_zbn/`) | QDQ INT8 Size | Role |
| :--- | :--- | :---: | :--- |
| **Graph 1** | `g1_director_t128.qdq_int8.onnx` | `4.35 MiB` | `MicroDirector` — plain text → emotion (AVD), tempo & pause classes |
| **Graph 2A** | `g2a_prosody_t128.qdq_int8.onnx` | `4.82 MiB` | `TextProsodyEncoderV2` — phoneme durations & frame hidden states |
| **Graph 2B** | `g2b_prosody_f640.qdq_int8.onnx` | `1.76 MiB` | `ProsodyPredictorV3` — 18-semitone expressive F0, voicing, energy, aperiodicity |
| **Graph 2C** | `g2b_flow_f640.qdq_int8.onnx` | `8.03 MiB` | `MelFlowV3` — 10-step Sway CFG Rectified Flow (`80`-bin `100 Hz` log-mel) |
| **Graph 3** | `g3_zbn_istftnet_t32.qdq_int8.onnx` | `7.91 MiB` | `ZeroBNNsfISTFTNet` — 32-harmonic Schroeder streaming vocoder (`5.0 ms / 200 ms` chunk on NPU) |
| **Graph 4** | `g4_complex_clarifier_t64.qdq_int8.onnx` | `1.72 MiB` | `ComplexStudioClarifier2D` — 64-harmonic-guided Complex-STFT harmonic-comb clarifier (`8.3 ms / 480 ms` chunk on NPU) |
| **Assets** | `g1/g2_emb_table.npy`, `hero_voice_emb.npy`, `voice_projector.npz` | `0.22 MiB` | Token embeddings, base voice anchor & trait projector |
| **Total** | | **`28.81 MiB`** | **`7.43× RT` live AMD XDNA 2 NPU · `6.79× RT` portable CPU · `0.0%` WER (`whisper-tiny.en`)** |

See [ARCHITECTURE.md](ARCHITECTURE.md) for deep technical details on the AMD VitisAI 1.8 hardware co-design, continuant-safe prosody sanitization, and Complex-STFT clarification benchmarks.

---

## Licensing & Provenance

- **Model weights & architecture:** 100% original from-scratch Snickerdoodle weights (`0%` third-party pretrained TTS weights).
- **Training data & frontend provenance:** LibriTTS-R (`CC-BY-4.0`), LJSpeech-1.1 (`CC0` Public Domain), VoxCPM2-synthesized expressive cues (`Apache-2.0`), `g2p-en` (`Apache-2.0`).
