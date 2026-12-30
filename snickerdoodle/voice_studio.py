r"""Interactive Snickerdoodle Voice Layer & Multi-Character Script Studio (Live AMD XDNA 2 NPU Server).

Run:
    .\.venv\Scripts\python.exe -m snickerdoodle.voice_studio --port 8766

Opens a local studio UI backed directly by our 100%-original 6-graph AMD XDNA 2 NPU engine (`SnickerdoodleZBN`)
+ `SnickerdoodleVoiceLayer` so you can write any multi-character `[Speaker] "Line"` script, tweak each
character's vocal tract, pitch, expressivity, warmth, breathiness, neural trait blend, speed, and pauses
via live sliders, and re-render individual lines (~450 ms) or the full stitched scene (~2.3 s) in real time!
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)

import numpy as np
import soundfile as sf

from snickerdoodle.features import SAMPLE_RATE
from snickerdoodle.traits import ACCENTS
from snickerdoodle.voice_layer import (
    VOICE_PRESETS,
    SnickerdoodleVoiceLayer,
    VoiceProfile,
    parse_script_text,
)

DEFAULT_SCRIPT = """[Speaker A] "Wait, seriously? You actually got that running on the first try?"
[Speaker B] "No way! And it runs right on the NPU too."
[Speaker A] "Finally... what a ridiculously long day that was." """.strip()

ARCHETYPES: dict[str, dict] = {
    "Female": VOICE_PRESETS["female"].to_dict(),
    "Male": VOICE_PRESETS["male"].to_dict(),
}


def _wav_bytes(wav: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav.astype(np.float32), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class StudioState:
    def __init__(
        self,
        out_dir: Path,
        prefer_npu: bool = True,
        model_dir: Path | None = None,
        initial_script: str | None = None,
        initial_cast: dict[str, VoiceProfile] | None = None,
    ):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.layer = SnickerdoodleVoiceLayer(prefer_npu=prefer_npu, model_dir=model_dir)
        self.backend_label = "AMD XDNA 2 NPU (QDQ INT8)" if prefer_npu else "Portable CPU (QDQ INT8)"
        self.script_text = initial_script if initial_script else DEFAULT_SCRIPT
        self.cast: dict[str, VoiceProfile] = {
            "Speaker A": VoiceProfile.from_dict({**VOICE_PRESETS["female"].to_dict(), "name": "Speaker A"}),
            "Speaker B": VoiceProfile.from_dict({**VOICE_PRESETS["male"].to_dict(), "name": "Speaker B"}),
        }
        if initial_cast:
            self.cast = {k: VoiceProfile.from_dict({**v.to_dict(), "name": k}) for k, v in initial_cast.items()}
        self.line_wavs: dict[int, bytes] = {}
        self.line_arrays: dict[int, np.ndarray] = {}
        self.line_meta: list[dict] = []
        self.scene_wav: bytes = b""
        self.version = 0
        # Pre-render the default scene so it's instantly playable on page load!
        self.render_all(self.script_text, self.cast)

    def _stitch_from_arrays(self, lines: list[tuple[str, str]]) -> None:
        pieces: list[np.ndarray] = []
        t_cur = 0.0
        for idx, (spk, _) in enumerate(lines):
            w = self.line_arrays[idx]
            dur = len(w) / SAMPLE_RATE
            self.line_meta[idx]["start_s"] = round(t_cur, 3)
            self.line_meta[idx]["end_s"] = round(t_cur + dur, 3)
            pieces.append(w)
            t_cur += dur
            if idx < len(lines) - 1:
                prof = self.cast.get(spk) or VOICE_PRESETS.get(spk.lower()) or VoiceProfile(name=spk)
                pause_s = max(0.05, float(prof.pause_after_ms) / 1000.0)
                pieces.append(np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.float32))
                t_cur += pause_s
        full = np.concatenate(pieces) if pieces else np.zeros(240, dtype=np.float32)
        self.scene_wav = _wav_bytes(full)
        sf.write(self.out_dir / "scene_full.wav", full, SAMPLE_RATE)

    def render_all(self, script_text: str, cast_in: dict[str, VoiceProfile]) -> dict:
        with self.lock:
            self.script_text = script_text
            for k, v in cast_in.items():
                self.cast[k] = v
            lines = parse_script_text(script_text)
            for spk, _ in lines:
                if spk not in self.cast:
                    self.cast[spk] = VoiceProfile(name=spk)
            t0 = time.perf_counter()
            full_wav, meta = self.layer.render_script(lines, self.cast)
            tot_ms = (time.perf_counter() - t0) * 1000.0
            self.line_wavs.clear()
            self.line_arrays.clear()
            self.line_meta = []
            for m in meta:
                w = m.pop("wav")
                idx = m["index"]
                self.line_arrays[idx] = w
                self.line_wavs[idx] = _wav_bytes(w)
                sf.write(self.out_dir / f"line_{idx+1}_{m['character'].lower()}.wav", w, SAMPLE_RATE)
                self.line_meta.append(m)
            self.scene_wav = _wav_bytes(full_wav)
            sf.write(self.out_dir / "scene_full.wav", full_wav, SAMPLE_RATE)
            self.version += 1
            dur_s = len(full_wav) / SAMPLE_RATE
            # Save cast JSON snapshot
            (self.out_dir / "cast_profiles.json").write_text(
                json.dumps({k: v.to_dict() for k, v in self.cast.items()}, indent=2), encoding="utf-8"
            )
            return {
                "version": self.version,
                "scene_dur_s": round(dur_s, 2),
                "render_ms": round(tot_ms, 1),
                "rtf": round(dur_s / max(tot_ms / 1000.0, 1e-6), 2),
                "lines": self.line_meta,
                "cast": {k: v.to_dict() for k, v in self.cast.items()},
            }

    def render_single_line(self, index: int, speaker: str, text: str, profile: VoiceProfile, script_text: str) -> dict:
        with self.lock:
            self.script_text = script_text
            self.cast[speaker] = profile
            lines = parse_script_text(script_text)
            if index < 0 or index >= len(lines) or len(lines) != len(self.line_meta):
                # Structure changed -> fall back to full render
                pass
            else:
                line_prof = VoiceProfile.from_dict({**profile.to_dict(), "seed": int(profile.seed) + index * 7})
                w, info = self.layer.synthesize_line(text, line_prof)
                info["index"] = index
                self.line_arrays[index] = w
                self.line_wavs[index] = _wav_bytes(w)
                self.line_meta[index] = info
                sf.write(self.out_dir / f"line_{index+1}_{speaker.lower()}.wav", w, SAMPLE_RATE)
                self._stitch_from_arrays(lines)
                self.version += 1
                (self.out_dir / "cast_profiles.json").write_text(
                    json.dumps({k: v.to_dict() for k, v in self.cast.items()}, indent=2), encoding="utf-8"
                )
                return {
                    "version": self.version,
                    "line": self.line_meta[index],
                    "lines": self.line_meta,
                    "scene_dur_s": round(self.line_meta[-1]["end_s"], 2) if self.line_meta else 0.0,
                    "render_ms": round(info["latency_ms"], 1),
                }
        return self.render_all(script_text, self.cast)


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>Snickerdoodle Voice Layer Studio | Live AMD XDNA 2 NPU</title>
  <style>
    :root {
      --bg-light: #f6f7fb;
      --bg-dark: #0f1117;
      --surface-light: #ffffff;
      --surface-dark: #171a23;
      --surface2-light: #edf0f7;
      --surface2-dark: #1f2431;
      --border-light: #d5dbe8;
      --border-dark: #2c3345;
      --text-light: #121622;
      --text-dark: #eef1f8;
      --muted-light: #525d73;
      --muted-dark: #97a3bb;
      --accent-light: #4f46e5;
      --accent-dark: #818cf8;
      --accent-text-light: #ffffff;
      --accent-text-dark: #0d1024;
      --ok-light: #0f766e;
      --ok-dark: #2dd4bf;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface2: var(--surface2-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --accent: var(--accent-light);
      --accent-text: var(--accent-text-light);
      --ok: var(--ok-light);

      @media (prefers-color-scheme: dark) {
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --surface2: var(--surface2-dark);
        --border: var(--border-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --accent: var(--accent-dark);
        --accent-text: var(--accent-text-dark);
        --ok: var(--ok-dark);
      }

      @supports (color: light-dark(white, black)) {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface2: light-dark(var(--surface2-light), var(--surface2-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --accent-text: light-dark(var(--accent-text-light), var(--accent-text-dark));
        --ok: light-dark(var(--ok-light), var(--ok-dark));
      }

      color-scheme: light dark;
      accent-color: var(--accent);
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      min-block-size: 100dvb;
    }

    :where(a:any-link, button, input, select, textarea, summary):focus-visible {
      outline: 2.5px solid var(--accent);
      outline-offset: 2px;
    }

    header {
      background: var(--surface);
      border-block-end: 1px solid var(--border);
      padding-block: 0.85rem;
      padding-inline: 1.25rem;
      display: flex;
      flex-wrap: wrap;
      align-items: safe center;
      justify-content: space-between;
      gap: 0.75rem;
    }

    h1 {
      margin: 0;
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding-block: 0.25rem;
      padding-inline: 0.65rem;
      border-radius: 999px;
      background: var(--surface2);
      border: 1px solid var(--border);
      font-size: 0.8rem;
      color: var(--ok);
      font-weight: 600;
    }

    main {
      display: grid;
      grid-template-columns: minmax(320px, 1.05fr) minmax(340px, 1.25fr);
      gap: 1rem;
      padding: 1rem 1.25rem 2rem;
      max-inline-size: 1520px;
      margin-inline: auto;
    }

    @media (max-width: 960px) {
      main { grid-template-columns: 1fr; }
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      min-inline-size: 0;
    }

    h2 {
      margin: 0;
      font-size: 0.98rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }

    .hint {
      margin: 0;
      font-size: 0.82rem;
      color: var(--muted);
    }

    textarea#script-input {
      inline-size: 100%;
      min-block-size: 138px;
      resize: vertical;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface2);
      color: var(--text);
      padding: 0.7rem 0.8rem;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.88rem;
      line-height: 1.5;
    }

    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: safe center;
      gap: 0.55rem;
    }

    button {
      cursor: pointer;
      min-block-size: 34px;
      padding-block: 0.4rem;
      padding-inline: 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface2);
      color: var(--text);
      font-weight: 600;
      font-size: 0.84rem;
    }

    button.primary {
      background: var(--accent);
      color: var(--accent-text);
      border-color: transparent;
    }

    button:disabled {
      opacity: 0.55;
      cursor: progress;
    }

    a.dl-link {
      margin-inline-start: auto;
      font-size: 0.82rem;
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
      min-block-size: 34px;
      display: inline-flex;
      align-items: center;
    }
    a.dl-link:hover { text-decoration: underline; }

    .status-bar {
      font-size: 0.82rem;
      color: var(--muted);
      min-block-size: 1.3em;
    }

    audio {
      inline-size: 100%;
      display: block;
      block-size: 40px;
    }

    .line-list {
      list-style: none;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }

    .line-item {
      border: 1px solid var(--border);
      background: var(--surface2);
      border-radius: 9px;
      padding: 0.6rem 0.75rem;
      display: flex;
      flex-wrap: wrap;
      align-items: safe center;
      gap: 0.55rem;
      transition: border-color 0.15s ease;
    }

    .line-item.active {
      border-color: var(--accent);
      box-shadow: 0 0 0 1px var(--accent);
    }

    .spk-pill {
      font-size: 0.76rem;
      font-weight: 700;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
      background: var(--accent);
      color: var(--accent-text);
      flex-shrink: 0;
    }

    .line-text {
      flex: 1 1 180px;
      font-size: 0.9rem;
      min-inline-size: 0;
    }

    .line-meta {
      font-size: 0.74rem;
      color: var(--muted);
      inline-size: 100%;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
    }

    .cast-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 0.8rem;
      overflow-y: auto;
      scrollbar-gutter: stable;
    }

    .char-card {
      border: 1px solid var(--border);
      background: var(--surface2);
      border-radius: 10px;
      padding: 0.8rem;
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }

    .char-head {
      display: flex;
      flex-wrap: wrap;
      align-items: safe center;
      justify-content: space-between;
      gap: 0.4rem;
    }

    .char-head h3 {
      margin: 0;
      font-size: 0.96rem;
    }

    .char-head select {
      min-block-size: 28px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding-inline: 0.4rem;
      font-size: 0.78rem;
    }

    .slider-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 0.15rem 0.5rem;
      align-items: center;
    }

    .slider-row label {
      font-size: 0.78rem;
      font-weight: 600;
    }

    .slider-val {
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.76rem;
      color: var(--muted);
    }

    .slider-row input[type="range"] {
      grid-column: 1 / -1;
      inline-size: 100%;
      min-block-size: 24px;
      margin: 0;
    }

    @supports not (accent-color: #4f46e5) {
      input[type="range"] {
        -webkit-appearance: none;
        appearance: none;
        background: transparent;
      }
      input[type="range"]::-webkit-slider-runnable-track {
        block-size: 6px;
        background: var(--border);
        border-radius: 4px;
      }
      input[type="range"]::-webkit-slider-thumb {
        -webkit-appearance: none;
        block-size: 16px;
        inline-size: 16px;
        border-radius: 50%;
        background: var(--accent);
        margin-block-start: -5px;
      }
    }

    details {
      border-block-start: 1px solid var(--border);
      padding-block-start: 0.45rem;
    }

    summary {
      cursor: pointer;
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--muted);
      min-block-size: 24px;
      display: flex;
      align-items: center;
    }

    .adv-body {
      margin-block-start: 0.45rem;
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
    }
  </style>
</head>
<body>
  <header>
    <h1>Snickerdoodle Voice Layer Studio</h1>
    <span class="badge" id="backend-badge">Loading...</span>
  </header>

  <main>
    <section class="panel" aria-labelledby="script-heading">
      <h2 id="script-heading">Dialogue Script &amp; Scene Player</h2>
      <p class="hint">Format: <code>[Character] "Line..."</code> — repeated letters like <code>Mommmm</code> / <code>Pleaseeee</code> automatically stretch duration, and <code>...</code> inserts dramatic pauses.</p>
      <label for="script-input" class="hint">Script lines</label>
      <textarea id="script-input" spellcheck="true"></textarea>
      <div class="toolbar">
        <button type="button" class="primary" id="render-all-btn">Render Full Scene (NPU)</button>
        <button type="button" id="sync-cast-btn">Sync Characters</button>
        <a id="download-scene" class="dl-link" href="/audio/scene" download="snickerdoodle_scene.wav">Download Scene WAV</a>
      </div>
      <div id="status" class="status-bar" role="status" aria-live="polite">Ready.</div>
      <audio id="scene-audio" controls aria-label="Full stitched scene playback"></audio>
      <ul id="line-list" class="line-list" aria-label="Dialogue lines"></ul>
    </section>

    <section class="panel" aria-labelledby="cast-heading">
      <h2 id="cast-heading">
        <span>Character Voice Layer Controls</span>
        <button type="button" id="export-json-btn">Copy Cast JSON</button>
      </h2>
      <p class="hint">Source-filter vocal-tract formant scaling, pitch register, tonal warmth, breathiness, and optional neural trait blending — runs on top of Snickerdoodle G3 + G4 v2.1 without losing expressivity.</p>
      <div id="cast-grid" class="cast-grid"></div>
    </section>
  </main>

  <script>
    const SLIDERS = [
      { key: "pitch_st",      label: "Pitch Register",    min: -9.5, max: 7.5,  step: 0.1, unit: " st" },
      { key: "formant_ratio", label: "Vocal Tract (Formant)", min: 0.80, max: 1.22, step: 0.01, unit: "x" },
      { key: "pitch_range",   label: "Pitch Dynamics",    min: 0.60, max: 1.45, step: 0.02, unit: "x" },
      { key: "speed",         label: "Speaking Speed",    min: 0.75, max: 1.30, step: 0.01, unit: "x" },
      { key: "expressivity",  label: "Expressivity",      min: 0.50, max: 1.50, step: 0.02, unit: "x" },
      { key: "warmth_db",     label: "Chest Warmth",      min: -4.0, max: 5.0,  step: 0.2,  unit: " dB" },
      { key: "presence_db",   label: "Presence / Air",    min: -4.0, max: 4.0,  step: 0.2,  unit: " dB" },
      { key: "breath_delta",  label: "Breathiness",       min: -0.20, max: 0.25, step: 0.01, unit: "" },
      { key: "pause_after_ms",label: "Pause After Line",  min: 80,   max: 700,  step: 20,   unit: " ms" },
      { key: "volume_db",     label: "Line Volume",       min: -6.0, max: 6.0,  step: 0.2,  unit: " dB" },
    ];
    const ADV_SLIDERS = [
      { key: "trait_mix",   label: "Neural Trait Blend", min: 0.0, max: 0.75, step: 0.05, unit: "" },
      { key: "femininity",  label: "Trait Femininity",   min: -1.0, max: 1.0, step: 0.05, unit: "" },
      { key: "gravel",      label: "Trait Gravel",       min: 0.0, max: 1.0,  step: 0.05, unit: "" },
      { key: "breathiness", label: "Trait Airiness",     min: 0.0, max: 1.0,  step: 0.05, unit: "" },
    ];

    let state = { script: "", cast: {}, lines: [], archetypes: {}, accents: [], version: 0 };
    const lineAudio = new Audio();
    const sceneAudio = document.getElementById("scene-audio");
    const statusEl = document.getElementById("status");
    const scriptInput = document.getElementById("script-input");
    const renderAllBtn = document.getElementById("render-all-btn");

    function setStatus(msg) { statusEl.textContent = msg; }

    function parseSpeakers(text) {
      const spks = [];
      for (const raw of text.split(/\r?\n/)) {
        const s = raw.trim();
        if (!s) continue;
        const m = s.match(/^\[([^\]]+)\]/) || s.match(/^([A-Za-z0-9 _-]+):/);
        const name = m ? m[1].trim() : "Narrator";
        if (!spks.includes(name)) spks.push(name);
      }
      return spks;
    }

    function fmtVal(val, unit) {
      const n = Number(val);
      if (unit === " ms") return `${Math.round(n)}${unit}`;
      return `${n >= 0 && (unit === " st" || unit === " dB") ? "+" : ""}${n.toFixed(unit === "x" || unit === "" ? 2 : 1)}${unit}`;
    }

    function buildSlider(charName, spec, curVal) {
      const id = `sl-${charName.replace(/\W+/g, "_")}-${spec.key}`;
      const row = document.createElement("div");
      row.className = "slider-row";
      const lbl = document.createElement("label");
      lbl.htmlFor = id;
      lbl.textContent = spec.label;
      const valSpan = document.createElement("span");
      valSpan.className = "slider-val";
      valSpan.textContent = fmtVal(curVal, spec.unit);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.id = id;
      inp.min = spec.min;
      inp.max = spec.max;
      inp.step = spec.step;
      inp.value = curVal;
      inp.addEventListener("input", () => {
        const v = spec.unit === " ms" ? parseInt(inp.value, 10) : parseFloat(inp.value);
        state.cast[charName][spec.key] = v;
        valSpan.textContent = fmtVal(v, spec.unit);
      });
      row.append(lbl, valSpan, inp);
      return row;
    }

    function renderCastCards() {
      const grid = document.getElementById("cast-grid");
      grid.innerHTML = "";
      const activeSpeakers = parseSpeakers(scriptInput.value);
      for (const spk of activeSpeakers) {
        if (!state.cast[spk]) {
          state.cast[spk] = { ...state.archetypes["Female"], name: spk };
        }
        const prof = state.cast[spk];
        const card = document.createElement("article");
        card.className = "char-card";

        const head = document.createElement("div");
        head.className = "char-head";
        const h3 = document.createElement("h3");
        h3.textContent = spk;

        const presetSel = document.createElement("select");
        presetSel.setAttribute("aria-label", `Apply voice archetype to ${spk}`);
        const defOpt = document.createElement("option");
        defOpt.value = "";
        defOpt.textContent = "Base preset…";
        presetSel.appendChild(defOpt);
        for (const archName of Object.keys(state.archetypes)) {
          const opt = document.createElement("option");
          opt.value = archName;
          opt.textContent = archName;
          presetSel.appendChild(opt);
        }
        presetSel.addEventListener("change", () => {
          if (!presetSel.value) return;
          Object.assign(state.cast[spk], state.archetypes[presetSel.value]);
          renderCastCards();
          setStatus(`Applied "${presetSel.value}" archetype to ${spk}. Click Render to hear it.`);
        });

        head.append(h3, presetSel);
        card.appendChild(head);

        for (const spec of SLIDERS) {
          card.appendChild(buildSlider(spk, spec, prof[spec.key] ?? 0));
        }

        const det = document.createElement("details");
        const sum = document.createElement("summary");
        sum.textContent = "Advanced Neural Trait Blend & Accent";
        const adv = document.createElement("div");
        adv.className = "adv-body";
        for (const spec of ADV_SLIDERS) {
          adv.appendChild(buildSlider(spk, spec, prof[spec.key] ?? 0));
        }
        const accId = `acc-${spk.replace(/\W+/g, "_")}`;
        const accRow = document.createElement("div");
        accRow.className = "slider-row";
        const accLbl = document.createElement("label");
        accLbl.htmlFor = accId;
        accLbl.textContent = "Accent (when Blend > 0)";
        const accSel = document.createElement("select");
        accSel.id = accId;
        for (const a of state.accents) {
          const o = document.createElement("option");
          o.value = a;
          o.textContent = a;
          if ((prof.accent || "american") === a) o.selected = true;
          accSel.appendChild(o);
        }
        accSel.addEventListener("change", () => { state.cast[spk].accent = accSel.value; });
        accRow.append(accLbl, accSel);
        adv.appendChild(accRow);
        det.append(sum, adv);
        card.appendChild(det);

        grid.appendChild(card);
      }
    }

    function renderLineList() {
      const ul = document.getElementById("line-list");
      ul.innerHTML = "";
      for (const ln of state.lines) {
        const li = document.createElement("li");
        li.className = "line-item";
        li.dataset.index = ln.index;

        const pill = document.createElement("span");
        pill.className = "spk-pill";
        pill.textContent = ln.character;

        const txt = document.createElement("span");
        txt.className = "line-text";
        txt.textContent = ln.text;

        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.textContent = "Play";
        playBtn.setAttribute("aria-label", `Play line ${ln.index + 1} by ${ln.character}`);
        playBtn.addEventListener("click", () => {
          sceneAudio.pause();
          lineAudio.src = `/audio/line/${ln.index}?v=${state.version}`;
          lineAudio.play();
        });

        const renBtn = document.createElement("button");
        renBtn.type = "button";
        renBtn.textContent = "Re-render";
        renBtn.setAttribute("aria-label", `Re-render line ${ln.index + 1} by ${ln.character}`);
        renBtn.addEventListener("click", () => renderSingleLine(ln.index, ln.character, ln.text, renBtn));

        const meta = document.createElement("div");
        meta.className = "line-meta";
        meta.textContent = `F0 ${ln.median_f0_hz.toFixed(0)} Hz · ${ln.dur_s.toFixed(2)}s (${ln.latency_ms.toFixed(0)} ms, ${ln.rtf.toFixed(1)}× RT) · [${ln.start_s.toFixed(2)}s–${ln.end_s.toFixed(2)}s]`;

        li.append(pill, txt, playBtn, renBtn, meta);
        ul.appendChild(li);
      }
    }

    async function renderFullScene() {
      renderAllBtn.disabled = true;
      setStatus("Rendering full scene on AMD XDNA 2 NPU…");
      try {
        const res = await fetch("/api/render", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ script: scriptInput.value, cast: state.cast }),
        });
        const data = await res.json();
        state.lines = data.lines;
        state.cast = data.cast;
        state.version = data.version;
        sceneAudio.src = `/audio/scene?v=${state.version}`;
        document.getElementById("download-scene").href = `/audio/scene?v=${state.version}`;
        renderLineList();
        renderCastCards();
        setStatus(`Rendered ${data.scene_dur_s}s full scene in ${data.render_ms} ms (${data.rtf}× RT).`);
        sceneAudio.play().catch(() => {});
      } catch (err) {
        setStatus(`Render error: ${err}`);
      } finally {
        renderAllBtn.disabled = false;
      }
    }

    async function renderSingleLine(index, speaker, text, btn) {
      btn.disabled = true;
      setStatus(`Re-rendering line ${index + 1} [${speaker}]…`);
      try {
        const res = await fetch("/api/render_line", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ index, speaker, text, profile: state.cast[speaker], script: scriptInput.value }),
        });
        const data = await res.json();
        state.lines = data.lines;
        state.version = data.version;
        sceneAudio.src = `/audio/scene?v=${state.version}`;
        document.getElementById("download-scene").href = `/audio/scene?v=${state.version}`;
        renderLineList();
        setStatus(`Re-rendered [${speaker}] in ${data.render_ms} ms — playing line.`);
        lineAudio.src = `/audio/line/${index}?v=${state.version}`;
        lineAudio.play().catch(() => {});
      } catch (err) {
        setStatus(`Line render error: ${err}`);
      } finally {
        btn.disabled = false;
      }
    }

    // Highlight active speaker line during full-scene playback
    sceneAudio.addEventListener("timeupdate", () => {
      const t = sceneAudio.currentTime;
      for (const el of document.querySelectorAll(".line-item")) {
        const ln = state.lines[Number(el.dataset.index)];
        const on = ln && t >= ln.start_s && t <= ln.end_s + 0.05;
        el.classList.toggle("active", Boolean(on));
      }
    });

    renderAllBtn.addEventListener("click", renderFullScene);
    document.getElementById("sync-cast-btn").addEventListener("click", () => {
      renderCastCards();
      setStatus("Synced character list from script.");
    });
    document.getElementById("export-json-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(JSON.stringify(state.cast, null, 2));
        setStatus("Copied cast voice-layer JSON to clipboard!");
      } catch {
        setStatus("Cast profiles also saved automatically to cast_profiles.json in your studio output directory.");
      }
    });

    async function init() {
      const res = await fetch("/api/state");
      const data = await res.json();
      state = data;
      document.getElementById("backend-badge").textContent = data.backend;
      scriptInput.value = data.script;
      sceneAudio.src = `/audio/scene?v=${data.version}`;
      document.getElementById("download-scene").href = `/audio/scene?v=${data.version}`;
      renderCastCards();
      renderLineList();
      setStatus(`Loaded ${data.lines.length} pre-rendered lines (${data.scene_dur_s}s). Tweak any slider and hit Re-render or Render Full Scene!`);
    }
    init();
  </script>
</body>
</html>
"""


def make_handler(studio: StudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: dict, code: int = 200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(self, data: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._send_json(
                    {
                        "backend": studio.backend_label,
                        "script": studio.script_text,
                        "cast": {k: v.to_dict() for k, v in studio.cast.items()},
                        "lines": studio.line_meta,
                        "archetypes": ARCHETYPES,
                        "accents": ACCENTS,
                        "version": studio.version,
                        "scene_dur_s": round(studio.line_meta[-1]["end_s"], 2) if studio.line_meta else 0.0,
                    }
                )
            elif path == "/audio/scene":
                self._send_bytes(studio.scene_wav, "audio/wav")
            elif path.startswith("/audio/line/"):
                try:
                    idx = int(path.split("/")[-1])
                    self._send_bytes(studio.line_wavs[idx], "audio/wav")
                except Exception:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if path == "/api/render":
                script = body.get("script", studio.script_text)
                cast_in = {k: VoiceProfile.from_dict({**v, "name": k}) for k, v in body.get("cast", {}).items()}
                res = studio.render_all(script, cast_in)
                self._send_json(res)
            elif path == "/api/render_line":
                idx = int(body["index"])
                spk = str(body["speaker"])
                txt = str(body["text"])
                prof = VoiceProfile.from_dict({**body.get("profile", {}), "name": spk})
                script = body.get("script", studio.script_text)
                res = studio.render_single_line(idx, spk, txt, prof, script)
                self._send_json(res)
            elif path == "/api/speak":
                # Stateless warm-NPU RPC for instant (~400 ms) `snickerdoodle "text"` CLI calls!
                import base64
                from snickerdoodle.speak import split_into_sentences
                text = str(body.get("text", "")).strip()
                prof = VoiceProfile.from_dict(body.get("profile", {}))
                chunks = [text] if len(text) <= 135 else split_into_sentences(text, max_chars=135)
                gap = np.zeros(int(0.20 * SAMPLE_RATE), dtype=np.float32)
                wavs, f0s, tot_ms = [], [], 0.0
                with studio.lock:
                    for idx, ch in enumerate(chunks):
                        c_prof = VoiceProfile.from_dict({**prof.to_dict(), "seed": int(prof.seed) + idx * 7})
                        w, info = studio.layer.synthesize_line(ch, c_prof)
                        wavs.append(w)
                        if idx < len(chunks) - 1:
                            wavs.append(gap)
                        tot_ms += info["latency_ms"]
                        if info["median_f0_hz"] > 0:
                            f0s.append(info["median_f0_hz"])
                full = np.concatenate(wavs) if wavs else np.zeros(240, dtype=np.float32)
                self._send_json(
                    {
                        "backend": studio.backend_label,
                        "dur_s": round(len(full) / SAMPLE_RATE, 3),
                        "synth_ms": round(tot_ms, 1),
                        "median_f0_hz": round(float(np.median(f0s)), 1) if f0s else 0.0,
                        "wav_b64": base64.b64encode(_wav_bytes(full)).decode("ascii"),
                    }
                )
            elif path == "/api/script_rpc":
                # Stateless warm-NPU RPC for instant (~2s) `snickerdoodle script ...` CLI calls!
                import base64
                script_text = str(body.get("script", ""))
                cast_in = {k: VoiceProfile.from_dict({**v, "name": k}) for k, v in body.get("cast", {}).items()}
                split_lines = bool(body.get("split_lines", False))
                lines = parse_script_text(script_text)
                with studio.lock:
                    t0 = time.perf_counter()
                    full, meta = studio.layer.render_script(lines, cast_in)
                    synth_ms = (time.perf_counter() - t0) * 1000.0
                out_meta = []
                for m in meta:
                    w = m.pop("wav")
                    if split_lines:
                        m["wav_b64"] = base64.b64encode(_wav_bytes(w)).decode("ascii")
                    out_meta.append(m)
                self._send_json(
                    {
                        "backend": studio.backend_label,
                        "dur_s": round(len(full) / SAMPLE_RATE, 3),
                        "synth_ms": round(synth_ms, 1),
                        "lines": out_meta,
                        "wav_b64": base64.b64encode(_wav_bytes(full)).decode("ascii"),
                    }
                )
            else:
                self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--cpu", action="store_true", help="Use portable CPU fallback instead of AMD XDNA 2 NPU")
    ap.add_argument("--out-dir", type=Path, default=Path("snickerdoodle_studio_out"))
    args = ap.parse_args()

    print(f"Initializing Snickerdoodle Voice Layer Studio ({'CPU' if args.cpu else 'AMD XDNA 2 NPU'})...", flush=True)
    studio = StudioState(args.out_dir, prefer_npu=(not args.cpu))
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(studio))
    print(f"STUDIO_READY http://127.0.0.1:{args.port} (pre-rendered {len(studio.line_meta)} lines -> {args.out_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
