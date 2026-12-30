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
  <title>snickerdoodle</title>
  <style>
    :root {
      --bg-l: #fafafa;
      --bg-d: #0e0f12;
      --surf-l: #ffffff;
      --surf-d: #14161a;
      --line-l: #e5e7eb;
      --line-d: #23262e;
      --fg-l: #111318;
      --fg-d: #eceef2;
      --muted-l: #6b7280;
      --muted-d: #8b92a1;
      --ink-l: #111318;
      --ink-d: #eceef2;
      --inv-l: #ffffff;
      --inv-d: #0e0f12;
      --err-l: #b91c1c;
      --err-d: #f87171;

      --bg: var(--bg-l);
      --surf: var(--surf-l);
      --line: var(--line-l);
      --fg: var(--fg-l);
      --muted: var(--muted-l);
      --ink: var(--ink-l);
      --inv: var(--inv-l);
      --err: var(--err-l);

      @media (prefers-color-scheme: dark) {
        --bg: var(--bg-d);
        --surf: var(--surf-d);
        --line: var(--line-d);
        --fg: var(--fg-d);
        --muted: var(--muted-d);
        --ink: var(--ink-d);
        --inv: var(--inv-d);
        --err: var(--err-d);
      }

      @supports (color: light-dark(white, black)) {
        --bg: light-dark(var(--bg-l), var(--bg-d));
        --surf: light-dark(var(--surf-l), var(--surf-d));
        --line: light-dark(var(--line-l), var(--line-d));
        --fg: light-dark(var(--fg-l), var(--fg-d));
        --muted: light-dark(var(--muted-l), var(--muted-d));
        --ink: light-dark(var(--ink-l), var(--ink-d));
        --inv: light-dark(var(--inv-l), var(--inv-d));
        --err: light-dark(var(--err-l), var(--err-d));
      }

      color-scheme: light dark;
      accent-color: var(--ink);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-size: 14px;
      line-height: 1.5;
      min-block-size: 100dvb;
      display: grid;
      grid-template-rows: auto 1fr;
    }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }

    :where(a:any-link, button, input, select, textarea, summary):focus-visible {
      outline: 2px solid var(--ink);
      outline-offset: 2px;
    }

    header {
      border-block-end: 1px solid var(--line);
    }

    .header-inner {
      max-inline-size: 1240px;
      margin-inline: auto;
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 1rem;
      padding-block: 0.85rem;
      padding-inline: 1.75rem;
    }

    h1 {
      margin: 0;
      font-size: 0.95rem;
      font-weight: 600;
      letter-spacing: -0.015em;
    }

    .top-actions {
      display: flex;
      align-items: safe center;
      gap: 1.25rem;
    }

    .backend-meta {
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.75rem;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }

    main {
      display: grid;
      grid-template-columns: minmax(320px, 1.2fr) minmax(300px, 0.8fr);
      min-block-size: 0;
      max-inline-size: 1240px;
      inline-size: 100%;
      margin-inline: auto;
    }

    @media (max-width: 860px) {
      main { grid-template-columns: 1fr; }
      .pane-right { border-inline-start: 0; border-block-start: 1px solid var(--line); }
    }

    .pane-left,
    .pane-right {
      padding-block: 1.75rem;
      padding-inline: 1.75rem;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
      min-inline-size: 0;
    }

    .pane-right {
      border-inline-start: 1px solid var(--line);
    }

    textarea#script-input {
      inline-size: 100%;
      min-block-size: 144px;
      resize: vertical;
      padding: 0.85rem 0.95rem;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--surf);
      color: var(--fg);
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.84rem;
      line-height: 1.65;
    }

    .action-row {
      display: flex;
      flex-wrap: wrap;
      align-items: safe center;
      gap: 0.75rem;
    }

    button {
      cursor: pointer;
      min-block-size: 32px;
      padding-block: 0.35rem;
      padding-inline: 0.85rem;
      border-radius: 6px;
      border: 1px solid var(--line);
      background: transparent;
      color: var(--fg);
      font: inherit;
      font-size: 0.82rem;
      font-weight: 500;
    }

    button:not(.tab-btn):not(.primary):not(.ghost):hover:not(:disabled) {
      border-color: var(--muted);
    }

    button.primary {
      background: var(--ink);
      color: var(--inv);
      border-color: var(--ink);
    }

    button.primary:hover:not(:disabled) {
      opacity: 0.86;
    }

    button.ghost {
      border-color: transparent;
      color: var(--muted);
      padding-inline: 0.45rem;
    }

    button.ghost:hover:not(:disabled) {
      color: var(--fg);
    }

    button:disabled {
      opacity: 0.45;
      cursor: progress;
    }

    a.quiet-link {
      font-size: 0.82rem;
      color: var(--muted);
      text-decoration: none;
      min-block-size: 32px;
      display: inline-flex;
      align-items: center;
    }

    a.quiet-link:hover {
      color: var(--fg);
      text-decoration: underline;
    }

    .error-msg {
      margin: 0;
      font-size: 0.8rem;
      color: var(--err);
    }

    .error-msg:empty {
      display: none;
    }

    audio {
      inline-size: 100%;
      display: block;
      block-size: 36px;
    }

    .line-list {
      list-style: none;
      margin: 0;
      padding: 0;
      border-block-start: 1px solid var(--line);
    }

    .line-item {
      display: grid;
      grid-template-columns: 92px 1fr auto;
      align-items: baseline;
      gap: 0.4rem 0.9rem;
      padding-block: 0.75rem;
      padding-inline-start: 0.75rem;
      border-block-end: 1px solid var(--line);
      border-inline-start: 2px solid transparent;
    }

    .line-item.active {
      border-inline-start-color: var(--ink);
    }

    .line-spk {
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .line-text {
      font-size: 0.88rem;
      min-inline-size: 0;
    }

    .line-ops {
      display: flex;
      align-items: center;
      gap: 0.15rem;
      white-space: nowrap;
    }

    .line-num {
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.74rem;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      margin-inline-end: 0.35rem;
    }

    .tab-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.25rem 1.25rem;
      border-block-end: 1px solid var(--line);
    }

    .tab-btn {
      border: 0;
      border-radius: 0;
      border-block-end: 2px solid transparent;
      padding-block: 0.45rem;
      padding-inline: 0;
      margin-block-end: -1px;
      color: var(--muted);
      background: transparent;
      font-size: 0.86rem;
      font-weight: 500;
      min-block-size: 36px;
    }

    .tab-btn:hover { color: var(--fg); }

    .tab-btn[aria-selected="true"] {
      color: var(--fg);
      border-block-end-color: var(--ink);
      font-weight: 600;
    }

    .sheet-head {
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 0.75rem;
    }

    .preset-group {
      display: inline-flex;
      gap: 0.4rem;
    }

    .controls-sheet {
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
      overflow-y: auto;
      scrollbar-gutter: stable;
    }

    .slider-row {
      display: grid;
      grid-template-columns: 128px 1fr 56px;
      align-items: center;
      gap: 0.75rem;
    }

    .slider-row label {
      font-size: 0.82rem;
      color: var(--muted);
    }

    .slider-row input[type="range"] {
      inline-size: 100%;
      min-block-size: 24px;
      margin: 0;
    }

    .slider-val {
      text-align: end;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.78rem;
      font-variant-numeric: tabular-nums;
      color: var(--fg);
    }

    .select-row {
      display: grid;
      grid-template-columns: 128px 1fr;
      align-items: center;
      gap: 0.75rem;
    }

    .select-row label {
      font-size: 0.82rem;
      color: var(--muted);
    }

    .select-row select {
      min-block-size: 30px;
      padding-inline: 0.5rem;
      border-radius: 6px;
      border: 1px solid var(--line);
      background: var(--bg);
      color: var(--fg);
      font: inherit;
      font-size: 0.82rem;
    }

    @supports not (accent-color: #111318) {
      input[type="range"] {
        -webkit-appearance: none;
        appearance: none;
        background: transparent;
      }
      input[type="range"]::-webkit-slider-runnable-track {
        block-size: 4px;
        background: var(--line);
        border-radius: 2px;
      }
      input[type="range"]::-webkit-slider-thumb {
        -webkit-appearance: none;
        block-size: 14px;
        inline-size: 14px;
        border-radius: 50%;
        background: var(--ink);
        margin-block-start: -5px;
      }
    }

    details {
      margin-block-start: 0.5rem;
      padding-block-start: 0.75rem;
      border-block-start: 1px solid var(--line);
    }

    summary {
      cursor: pointer;
      font-size: 0.8rem;
      color: var(--muted);
      padding-block: 0.25rem;
    }

    summary:hover {
      color: var(--fg);
    }

    .preset-btn {
      color: var(--muted);
    }

    .preset-btn[aria-pressed="true"] {
      color: var(--fg);
      border-color: var(--muted);
    }

    .adv-body {
      margin-block-start: 0.7rem;
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <h1>snickerdoodle</h1>
      <div class="top-actions">
        <span id="backend-meta" class="backend-meta"></span>
        <a id="download-scene" class="quiet-link" href="/audio/scene" download="snickerdoodle.wav">Download WAV</a>
      </div>
    </div>
  </header>

  <main>
    <div class="pane-left">
      <label for="script-input" class="visually-hidden">Dialogue script</label>
      <textarea id="script-input" spellcheck="true"></textarea>
      <div class="action-row">
        <button type="button" class="primary" id="render-all-btn">Render</button>
        <button type="button" class="ghost" id="export-json-btn">Copy cast JSON</button>
        <span id="timing-meta" class="backend-meta" style="margin-inline-start: auto;"></span>
      </div>
      <p id="error-msg" class="error-msg" role="alert"></p>
      <audio id="scene-audio" controls aria-label="Full rendered scene"></audio>
      <ul id="line-list" class="line-list" aria-label="Script lines"></ul>
    </div>

    <div class="pane-right">
      <div id="tab-bar" class="tab-bar" role="tablist" aria-label="Speakers"></div>
      <div id="controls-panel" class="controls-sheet" role="tabpanel"></div>
    </div>
  </main>

  <script>
    const SLIDERS = [
      { key: "pitch_st",       label: "Pitch",         min: -9.5, max: 7.5,  step: 0.1,  unit: " st" },
      { key: "formant_ratio",  label: "Vocal tract",   min: 0.80, max: 1.22, step: 0.01, unit: "×" },
      { key: "pitch_range",    label: "Dynamics",      min: 0.60, max: 1.45, step: 0.02, unit: "×" },
      { key: "speed",          label: "Speed",         min: 0.75, max: 1.30, step: 0.01, unit: "×" },
      { key: "expressivity",   label: "Expressivity",  min: 0.50, max: 1.50, step: 0.02, unit: "×" },
      { key: "warmth_db",      label: "Warmth",        min: -4.0, max: 5.0,  step: 0.2,  unit: " dB" },
      { key: "presence_db",    label: "Presence",      min: -4.0, max: 4.0,  step: 0.2,  unit: " dB" },
      { key: "breath_delta",   label: "Breathiness",   min: -0.20, max: 0.25, step: 0.01, unit: "" },
      { key: "pause_after_ms", label: "Pause",         min: 80,   max: 700,  step: 20,   unit: " ms" },
      { key: "volume_db",      label: "Volume",        min: -6.0, max: 6.0,  step: 0.2,  unit: " dB" },
    ];
    const ADV_SLIDERS = [
      { key: "trait_mix",   label: "Trait blend",  min: 0.0,  max: 0.75, step: 0.01, unit: "" },
      { key: "femininity",  label: "Femininity",   min: -1.0, max: 1.0,  step: 0.01, unit: "" },
      { key: "gravel",      label: "Gravel",       min: 0.0,  max: 1.0,  step: 0.01, unit: "" },
      { key: "breathiness", label: "Airiness",     min: 0.0,  max: 1.0,  step: 0.01, unit: "" },
    ];

    let state = { script: "", cast: {}, lines: [], archetypes: {}, accents: [], version: 0 };
    let activeSpeaker = "";
    let renderedSpeakersKey = "";
    const lineAudio = new Audio();
    const sceneAudio = document.getElementById("scene-audio");
    const scriptInput = document.getElementById("script-input");
    const renderAllBtn = document.getElementById("render-all-btn");
    const errorEl = document.getElementById("error-msg");
    const timingEl = document.getElementById("timing-meta");

    function showError(msg) { errorEl.textContent = msg || ""; }

    function setActiveLine(index) {
      for (const el of document.querySelectorAll(".line-item")) {
        el.classList.toggle("active", Number(el.dataset.index) === index);
      }
    }

    function parseSpeakers(text) {
      const spks = [];
      for (const raw of text.split(/\r?\n/)) {
        const s = raw.trim();
        if (!s) continue;
        const m = s.match(/^\[([^\]]+)\]/) || s.match(/^([A-Za-z0-9 _-]+):/);
        const name = m ? m[1].trim() : "Speaker";
        if (!spks.includes(name)) spks.push(name);
      }
      return spks;
    }

    function fmtVal(val, unit) {
      const n = Number(val);
      if (unit === " ms") return `${Math.round(n)}${unit}`;
      const sign = n > 0 && (unit === " st" || unit === " dB") ? "+" : "";
      const digits = (unit === "×" || unit === "") ? 2 : 1;
      return `${sign}${n.toFixed(digits)}${unit}`;
    }

    function ensureSpeakers() {
      const spks = parseSpeakers(scriptInput.value);
      for (const spk of spks) {
        if (!state.cast[spk]) {
          state.cast[spk] = { ...state.archetypes["Female"], name: spk };
        }
      }
      if (!activeSpeaker || !spks.includes(activeSpeaker)) {
        activeSpeaker = spks[0] || "";
      }
      return spks;
    }

    function buildSlider(charName, spec, curVal) {
      const id = `sl-${charName.replace(/\W+/g, "_")}-${spec.key}`;
      const row = document.createElement("div");
      row.className = "slider-row";
      const lbl = document.createElement("label");
      lbl.htmlFor = id;
      lbl.textContent = spec.label;
      const inp = document.createElement("input");
      inp.type = "range";
      inp.id = id;
      inp.min = spec.min;
      inp.max = spec.max;
      inp.step = spec.step;
      inp.value = curVal;
      const valSpan = document.createElement("span");
      valSpan.className = "slider-val";
      valSpan.textContent = fmtVal(curVal, spec.unit);
      inp.addEventListener("input", () => {
        const v = spec.unit === " ms" ? parseInt(inp.value, 10) : parseFloat(inp.value);
        state.cast[charName][spec.key] = v;
        valSpan.textContent = fmtVal(v, spec.unit);
        updatePresetButtons();
      });
      row.append(lbl, inp, valSpan);
      return row;
    }

    function matchesPreset(prof, preset) {
      for (const spec of [...SLIDERS, ...ADV_SLIDERS]) {
        if (Math.abs(Number(prof[spec.key] ?? 0) - Number(preset[spec.key] ?? 0)) > 1e-3) return false;
      }
      return (prof.accent || "american") === (preset.accent || "american");
    }

    function updatePresetButtons() {
      const prof = state.cast[activeSpeaker];
      if (!prof) return;
      for (const btn of document.querySelectorAll(".preset-btn")) {
        const preset = state.archetypes[btn.dataset.preset];
        btn.setAttribute("aria-pressed", preset && matchesPreset(prof, preset) ? "true" : "false");
      }
    }

    function renderSpeakerTabsAndSheet() {
      const spks = ensureSpeakers();
      renderedSpeakersKey = spks.join("\0");
      const tabBar = document.getElementById("tab-bar");
      const panel = document.getElementById("controls-panel");
      tabBar.innerHTML = "";
      panel.innerHTML = "";

      spks.forEach((spk, i) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tab-btn";
        btn.setAttribute("role", "tab");
        btn.id = `tab-${i}`;
        btn.textContent = spk;
        btn.setAttribute("aria-selected", spk === activeSpeaker ? "true" : "false");
        btn.tabIndex = spk === activeSpeaker ? 0 : -1;
        btn.addEventListener("click", () => {
          activeSpeaker = spk;
          renderSpeakerTabsAndSheet();
        });
        btn.addEventListener("keydown", (e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            e.preventDefault();
            const next = (i + (e.key === "ArrowRight" ? 1 : -1) + spks.length) % spks.length;
            activeSpeaker = spks[next];
            renderSpeakerTabsAndSheet();
            document.getElementById(`tab-${next}`)?.focus();
          }
        });
        tabBar.appendChild(btn);
      });

      if (!activeSpeaker) return;
      const prof = state.cast[activeSpeaker];
      panel.setAttribute("aria-labelledby", `tab-${spks.indexOf(activeSpeaker)}`);

      const head = document.createElement("div");
      head.className = "sheet-head";
      const pGroup = document.createElement("div");
      pGroup.className = "preset-group";
      for (const presetName of Object.keys(state.archetypes)) {
        const pb = document.createElement("button");
        pb.type = "button";
        pb.className = "preset-btn";
        pb.dataset.preset = presetName;
        pb.textContent = presetName;
        pb.setAttribute("aria-pressed", matchesPreset(prof, state.archetypes[presetName]) ? "true" : "false");
        pb.addEventListener("click", () => {
          state.cast[activeSpeaker] = { ...state.archetypes[presetName], name: activeSpeaker };
          renderSpeakerTabsAndSheet();
        });
        pGroup.appendChild(pb);
      }
      head.appendChild(pGroup);
      panel.appendChild(head);

      for (const spec of SLIDERS) {
        panel.appendChild(buildSlider(activeSpeaker, spec, prof[spec.key] ?? 0));
      }

      const det = document.createElement("details");
      const sum = document.createElement("summary");
      sum.textContent = "Neural blend";
      const adv = document.createElement("div");
      adv.className = "adv-body";
      for (const spec of ADV_SLIDERS) {
        adv.appendChild(buildSlider(activeSpeaker, spec, prof[spec.key] ?? 0));
      }
      const accId = `acc-${activeSpeaker.replace(/\W+/g, "_")}`;
      const accRow = document.createElement("div");
      accRow.className = "select-row";
      const accLbl = document.createElement("label");
      accLbl.htmlFor = accId;
      accLbl.textContent = "Accent";
      const accSel = document.createElement("select");
      accSel.id = accId;
      for (const a of state.accents) {
        const o = document.createElement("option");
        o.value = a;
        o.textContent = a;
        if ((prof.accent || "american") === a) o.selected = true;
        accSel.appendChild(o);
      }
      accSel.addEventListener("change", () => {
        state.cast[activeSpeaker].accent = accSel.value;
        updatePresetButtons();
      });
      accRow.append(accLbl, accSel);
      adv.appendChild(accRow);
      det.append(sum, adv);
      panel.appendChild(det);
    }

    function renderLineList() {
      const ul = document.getElementById("line-list");
      ul.innerHTML = "";
      for (const ln of state.lines) {
        const li = document.createElement("li");
        li.className = "line-item";
        li.dataset.index = ln.index;

        const spk = document.createElement("span");
        spk.className = "line-spk";
        spk.textContent = ln.character;
        spk.title = ln.character;

        const txt = document.createElement("span");
        txt.className = "line-text";
        txt.textContent = ln.text;

        const ops = document.createElement("div");
        ops.className = "line-ops";

        const num = document.createElement("span");
        num.className = "line-num";
        num.textContent = ln.median_f0_hz > 0
          ? `${ln.median_f0_hz.toFixed(0)} Hz · ${ln.dur_s.toFixed(1)}s`
          : `${ln.dur_s.toFixed(1)}s`;

        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "ghost";
        playBtn.textContent = "Play";
        playBtn.setAttribute("aria-label", `Play line ${ln.index + 1}`);
        playBtn.addEventListener("click", () => {
          sceneAudio.pause();
          setActiveLine(ln.index);
          lineAudio.src = `/audio/line/${ln.index}?v=${state.version}`;
          lineAudio.play().catch(() => {});
        });

        const renBtn = document.createElement("button");
        renBtn.type = "button";
        renBtn.className = "ghost";
        renBtn.textContent = "Render";
        renBtn.setAttribute("aria-label", `Re-render line ${ln.index + 1}`);
        renBtn.addEventListener("click", () => renderSingleLine(ln.index, ln.character, ln.text, renBtn));

        ops.append(num, playBtn, renBtn);
        li.append(spk, txt, ops);
        ul.appendChild(li);
      }
    }

    async function renderFullScene() {
      showError("");
      renderAllBtn.disabled = true;
      renderAllBtn.textContent = "Rendering…";
      try {
        ensureSpeakers();
        const res = await fetch("/api/render", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ script: scriptInput.value, cast: state.cast }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        state.lines = data.lines;
        state.cast = data.cast;
        state.version = data.version;
        sceneAudio.src = `/audio/scene?v=${state.version}`;
        document.getElementById("download-scene").href = `/audio/scene?v=${state.version}`;
        timingEl.textContent = `${data.scene_dur_s}s · ${data.render_ms} ms (${data.rtf}×)`;
        renderLineList();
        renderSpeakerTabsAndSheet();
        sceneAudio.play().catch(() => {});
      } catch (err) {
        showError(`Render failed: ${err.message || err}`);
      } finally {
        renderAllBtn.disabled = false;
        renderAllBtn.textContent = "Render";
      }
    }

    async function renderSingleLine(index, speaker, text, btn) {
      showError("");
      btn.disabled = true;
      try {
        const res = await fetch("/api/render_line", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ index, speaker, text, profile: state.cast[speaker], script: scriptInput.value }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        state.lines = data.lines;
        state.version = data.version;
        sceneAudio.src = `/audio/scene?v=${state.version}`;
        document.getElementById("download-scene").href = `/audio/scene?v=${state.version}`;
        timingEl.textContent = `${data.scene_dur_s}s · ${data.render_ms} ms`;
        renderLineList();
        setActiveLine(index);
        lineAudio.src = `/audio/line/${index}?v=${state.version}`;
        lineAudio.play().catch(() => {});
      } catch (err) {
        showError(`Line render failed: ${err.message || err}`);
      } finally {
        btn.disabled = false;
      }
    }

    lineAudio.addEventListener("ended", () => setActiveLine(-1));

    sceneAudio.addEventListener("timeupdate", () => {
      const t = sceneAudio.currentTime;
      for (const el of document.querySelectorAll(".line-item")) {
        const ln = state.lines[Number(el.dataset.index)];
        el.classList.toggle("active", Boolean(ln && t >= ln.start_s && t <= ln.end_s + 0.05));
      }
    });

    sceneAudio.addEventListener("ended", () => setActiveLine(-1));

    scriptInput.addEventListener("input", () => {
      const spks = ensureSpeakers();
      if (spks.join("\0") !== renderedSpeakersKey) {
        renderSpeakerTabsAndSheet();
      }
    });

    scriptInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        renderFullScene();
      }
    });

    renderAllBtn.addEventListener("click", renderFullScene);

    const exportBtn = document.getElementById("export-json-btn");
    exportBtn.addEventListener("click", async () => {
      try {
        const spks = parseSpeakers(scriptInput.value);
        const out = {};
        for (const s of spks) if (state.cast[s]) out[s] = state.cast[s];
        await navigator.clipboard.writeText(JSON.stringify(out, null, 2));
        exportBtn.textContent = "Copied";
        setTimeout(() => { exportBtn.textContent = "Copy cast JSON"; }, 1200);
      } catch {
        showError("Clipboard unavailable — cast_profiles.json is written next to the output WAV.");
      }
    });

    async function init() {
      try {
        const res = await fetch("/api/state");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        state = data;
        document.getElementById("backend-meta").textContent = data.backend.toLowerCase().includes("npu") ? "xdna 2 npu" : "cpu";
        scriptInput.value = data.script;
        sceneAudio.src = `/audio/scene?v=${data.version}`;
        document.getElementById("download-scene").href = `/audio/scene?v=${data.version}`;
        timingEl.textContent = `${data.scene_dur_s}s`;
        renderSpeakerTabsAndSheet();
        renderLineList();
      } catch (err) {
        showError(`Failed to load studio state: ${err.message || err}`);
      }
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
