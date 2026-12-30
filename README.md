# Snickerdoodle

A from-scratch Text-to-Speech model under 26M parameters (`25.59M` total, `28.81 MiB` QDQ INT8). Largest single graph is ~8M parameters. Built natively for the AMD XDNA 2 NPU, and works on any plain CPU too.

Snickerdoodle is fast as hell on CPU, faster than hell on NPU, and surprisingly expressive for something this small. You just pass in plain English text. No `[sigh]` or `[laugh]` tags, no cloud API, no GPU required, and no third-party pretrained TTS weights.

[![Watch the Snickerdoodle demo video](assets/snickerdoodle_demo_poster.png)](https://github.com/rockwillck/snickerdoodle/raw/main/assets/snickerdoodle_cookies.mp4)

Click the image to watch with sound ([assets/snickerdoodle_cookies.mp4](assets/snickerdoodle_cookies.mp4)). Both cookie voices were generated offline by Snickerdoodle from plain text.

## Speed and Size

- **Fast on CPU (`6.8x` to `10x` real-time):** A 4-second line takes about `400-550 ms` on a regular laptop CPU (`--cpu`), with a `0.3s` load time. No GPU needed.
- **Faster on AMD XDNA 2 NPU (`7.43x` average, up to `8.1x` real-time):** All 6 graphs run natively on the NPU through VitisAI EP, leaving your CPU and GPU free. The vocoder runs at `39.7x` real-time (`5.0 ms` per `200 ms` chunk) and the clarifier runs at `58.2x` real-time (`8.3 ms` per `480 ms` chunk).
- **Sub-second CLI calls:** Leave `snickerdoodle studio` running in the background and any `snickerdoodle "..."` command reuses the warm NPU session and finishes in about `0.7s` total.
- **Tiny (`28.81 MiB` total):** The full 6-graph INT8 model and embeddings sit right in this repo (`exports/snickerdoodle_v3_zbn/`). No Git LFS or external downloads.
- **Expressive from plain text:** Punctuation (`?`, `!`, `...`) and stretched words (`Mommmm`, `Pleaseeee`) automatically control rising questions, excitement, pauses, and sighs. Tested at `0.0%` WER (`whisper-tiny.en`) on live NPU QA prompts.
- **Voice tweaks with zero extra weights:** Includes two base presets (`female` and `male`) plus pitch, vocal-tract formant, speed, warmth, presence, breathiness, and multi-speaker script support.

### Benchmarks

Measured end-to-end on 6 unseen plain-text prompts (`23.2s` of total audio, QDQ INT8):

| | AMD XDNA 2 NPU | Plain CPU (`--cpu`) |
| :--- | :---: | :---: |
| **Model size** | `28.81 MiB` (`25.59M` params) | `28.81 MiB` (`25.59M` params) |
| **End-to-end speed** | `7.43x` RT (up to `8.1x` RT) | `6.79x` RT (up to `10x` RT on short lines) |
| **Total time for 23.2s audio** | `3.13s` | `3.42s` |
| **Vocoder chunk speed** | `39.7x` RT (`5.04 ms / 200 ms`) | - |
| **Clarifier chunk speed** | `58.2x` RT (`8.25 ms / 480 ms`) | - |
| **WER (`whisper-tiny.en`)** | `0.0%` | `0.0%` |

## Quick Start

Requires **Python 3.12**.

```bash
git clone https://github.com/rockwillck/snickerdoodle.git
cd snickerdoodle

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e .
```

On Windows, you can also run `.\snickerdoodle` from the repo root without activating `.venv`.

AMD XDNA 2 NPU support is detected automatically on Windows when the AMD VitisAI Execution Provider (`WindowsWorkload.EP.AMD.VitisAI.Framework*`) is installed. On machines without an NPU, or when you want a fast `0.3s` one-off run, pass `--cpu` (it also falls back to CPU automatically).

### Try It

```bash
# Default female voice (uses AMD XDNA 2 NPU if available, otherwise CPU)
snickerdoodle "Finally... what a ridiculously long day that was." -o out.wav

# Male preset + play right away on Windows
snickerdoodle "Fair enough... you actually sound really good." --preset male -o male.wav --play

# Force CPU mode (0.3s startup, ~7-10x real-time)
snickerdoodle "Wait, seriously? You think I'm just a cookie?" --cpu -o cpu.wav
```

## CLI Usage

There are 5 commands: `speak`, `script`, `studio`, `presets`, and `info`. If you pass text directly without a command name, it runs `speak`.

### `snickerdoodle speak`

```bash
snickerdoodle [speak] [TEXT ...] [OPTIONS]
```

**Input / Output:**
- `TEXT`: Plain English text. Long text gets split into sentences automatically.
- `-f, --file <path>`: Read text from a UTF-8 file.
- Stdin: Pipe text in (`echo "No way!" | snickerdoodle -o out.wav`).
- `-o, --out <path>`: Output `24 kHz` WAV path (default: `snickerdoodle_out.wav`).
- `--play`: Play the output WAV on Windows.

**Voice Controls:**

| Flag | Range / Values | Default | What it does |
| :--- | :--- | :---: | :--- |
| `--preset` | `female`, `male` | `female` | Base voice preset |
| `--pitch` | `-10.0` to `+8.0` | `0.0` (`-6.8` male) | Pitch shift in semitones |
| `--formant` | `0.80` to `1.22` | `1.00` (`0.85` male) | Vocal tract scaling (`<1.0` deeper, `>1.0` younger/lighter) |
| `--pitch-range` | `0.60` to `1.50` | `1.00` | Widens or flattens pitch movement |
| `--speed` | `0.75` to `1.35` | `1.00` | Speaking speed multiplier |
| `--expressivity` | `0.50` to `1.50` | `1.00` | Strength of emotion and pauses |
| `--warmth` | `-4.0` to `+5.0` dB | `0.0` | Low-mid chest resonance (`100-750 Hz`) |
| `--presence` | `-4.0` to `+4.0` dB | `0.0` | Upper-mid presence (`2.2-5.2 kHz`) |
| `--breath` | `-0.20` to `+0.25` | `0.0` | Breathiness adjustment |
| `--volume` | `-6.0` to `+6.0` dB | `0.0` | Output volume |
| `--trait-mix` | `0.0` to `0.8` | `0.0` | Blend into neural trait/accent embeddings |
| `--femininity` | `-1.0` to `+1.0` | `0.5` | Neural femininity (when `--trait-mix > 0`) |
| `--gravel` | `0.0` to `1.0` | `0.15` | Neural rasp/gravel (when `--trait-mix > 0`) |
| `--accent` | `american`, `british`, `scottish_irish`, `south_asian`, `australian`, `east_asian`, `french` | `american` | Neural accent (when `--trait-mix > 0`) |
| `--seed` | integer | `42` | Random seed |

**Runtime Flags (work on `speak`, `script`, and `studio`):**
- `--cpu`: Run on CPU instead of NPU.
- `--model-dir <dir>`: Custom path to the ONNX bundle (or set `SNICKERDOODLE_MODEL_DIR`).
- `--no-clarifier`: Skip Graph 4 to hear the raw vocoder output.
- `--server <url>`: Warm local `snickerdoodle studio` URL (default: `http://127.0.0.1:8766`).
- `--standalone`: Load the model in-process instead of using a running studio server.
- `-v, --verbose`: Show raw ONNX Runtime / VitisAI logs.

**Examples:**

```bash
# Higher, younger voice starting from the female preset
snickerdoodle "Mommmm, can I sleep over?" --preset female --pitch 3.8 --formant 1.13 --pitch-range 1.18 -o young.wav

# Warm deeper voice starting from the male preset
snickerdoodle --file chapter1.txt --preset male --pitch -4.8 --formant 0.90 --warmth 2.2 -o chapter1.wav

# Pipe from stdin
echo "No way! That worked on the very first run!" | snickerdoodle -o excited.wav --play
```

### `snickerdoodle script`

Render multi-speaker scripts written as `[Speaker] "Line"` or `Speaker: Line`:

```text
[Speaker A] "Wait, seriously? You think I'm just a cookie?"
[Speaker B] "Look at me!"
[Speaker A] "Come on! I'm a snickerdoodle."
[Speaker B] "Fair enough... you actually sound really good."
```

Put per-speaker settings in a JSON file (set `"preset": "female"` or `"male"` as a base, then override any slider):

```json
{
  "Speaker A": {
    "preset": "female",
    "pitch_st": 0.2,
    "formant_ratio": 1.01,
    "expressivity": 1.12,
    "pause_after_ms": 280
  },
  "Speaker B": {
    "preset": "male",
    "pitch_st": -4.8,
    "formant_ratio": 0.90,
    "warmth_db": 2.2,
    "speed": 0.97,
    "pause_after_ms": 300
  }
}
```

```bash
# Render the full scene plus one WAV per line
snickerdoodle script examples/dialogue.txt --cast examples/cast.json -o scene.wav --split-lines --play

# Inline script text
snickerdoodle script --text '[A] "Hello?"' -o hello.wav

# Save resolved cast JSON
snickerdoodle script examples/dialogue.txt --dump-cast my_cast.json -o scene.wav
```

### `snickerdoodle studio`

Starts a minimal local web UI for editing scripts, adjusting voice sliders, playing lines back, and copying cast JSON:

```bash
snickerdoodle studio --port 8766 --open

# Preload a script and cast
snickerdoodle studio --script examples/dialogue.txt --cast examples/cast.json --open

# Run studio on CPU
snickerdoodle studio --cpu --port 8766 --open
```

On Windows, AMD VitisAI takes about 60s to compile the 6 NPU graphs on a cold start. Keeping `snickerdoodle studio` running in the background keeps those graphs loaded, so CLI calls automatically route to `http://127.0.0.1:8766` and finish in under a second.

### `snickerdoodle presets` and `snickerdoodle info`

```bash
# Print the female and male base presets
snickerdoodle presets

# Write them out as a starter cast JSON
snickerdoodle presets --export my_cast.json

# Check bundle size, NPU status, and whether the studio daemon is running
snickerdoodle info
```

## Plain-Text Expressivity

Just write normal English:

- `?` adds rising question inflection.
- `!` adds energy and emphasis.
- `...` adds a natural beat or softer drop.
- Stretched spellings like `Mommmm` or `Pleaseeee` hold the vowel longer without messing up pronunciation.
- Titles like `Ms.`, `Mr.`, `Mrs.`, and `Dr.` don't trigger a sentence pause.

## Python API

```python
import soundfile as sf
from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.voice_layer import SnickerdoodleVoiceLayer, VOICE_PRESETS, VoiceProfile

layer = SnickerdoodleVoiceLayer(prefer_npu=True)  # falls back to CPU if no NPU

profile = VoiceProfile.from_dict({
    **VOICE_PRESETS["female"].to_dict(),
    "pitch_st": 0.2,
    "formant_ratio": 1.01,
    "expressivity": 1.12,
})
wav, info = layer.synthesize_line("Wait, seriously? You think I'm just a cookie?", profile)
sf.write("out.wav", wav, SAMPLE_RATE)
print(f"{info['dur_s']:.2f}s in {info['latency_ms']:.0f} ms ({info['rtf']:.1f}x RT)")
```

## Model Layout (`25.59M` Params / `28.81 MiB` QDQ INT8)

| Graph | File (`exports/snickerdoodle_v3_zbn/`) | Size | Role |
| :--- | :--- | :---: | :--- |
| **Graph 1** | `g1_director_t128.qdq_int8.onnx` | `4.35 MiB` | `MicroDirector`: plain text to emotion, tempo, and pauses |
| **Graph 2A** | `g2a_prosody_t128.qdq_int8.onnx` | `4.82 MiB` | `TextProsodyEncoderV2`: phoneme durations and frame states |
| **Graph 2B** | `g2b_prosody_f640.qdq_int8.onnx` | `1.76 MiB` | `ProsodyPredictorV3`: F0 pitch, voicing, energy, aperiodicity |
| **Graph 2C** | `g2b_flow_f640.qdq_int8.onnx` | `8.03 MiB` | `MelFlowV3`: 10-step rectified flow log-mel generator |
| **Graph 3** | `g3_zbn_istftnet_t32.qdq_int8.onnx` | `7.91 MiB` | `ZeroBNNsfISTFTNet`: 32-harmonic streaming vocoder (`5.0 ms / 200 ms` chunk on NPU) |
| **Graph 4** | `g4_complex_clarifier_t64.qdq_int8.onnx` | `1.72 MiB` | `ComplexStudioClarifier2D`: 2D Complex-STFT clarifier (`8.3 ms / 480 ms` chunk on NPU) |
| **Assets** | `g1/g2_emb_table.npy`, `hero_voice_emb.npy`, `voice_projector.npz` | `0.22 MiB` | Token embeddings, base voice anchor, trait projector |
| **Total** | | **`28.81 MiB`** | **`7.43x` RT on AMD XDNA 2 NPU, `6.79x` RT on CPU, `0.0%` WER** |

See [ARCHITECTURE.md](ARCHITECTURE.md) for hardware notes and full QA numbers.

## Licensing & Data

- **Weights and code:** 100% trained from scratch (`0%` third-party pretrained TTS weights).
- **Training data and frontend:** LibriTTS-R (`CC-BY-4.0`), LJSpeech-1.1 (`CC0`), VoxCPM2-generated expressive cues (`Apache-2.0`), `g2p-en` (`Apache-2.0`).
