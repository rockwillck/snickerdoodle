"""Interactive Hold-to-Mark Warble Diagnostic Web App & Local Save Server.

Serves `http://127.0.0.1:8765` with:
  - 28s multi-style NPU audio (`long_diagnostic_npu.wav`) + A/B toggle for raw vocoder (`--no-clarifier`)
  - Interactive 0-6 kHz spectrogram + waveform timeline with live playhead & sentence captioning
  - Zero-latency Hold-to-Mark Warble button (mouse/touch pointer-captured OR hold [W] / [F] key)
  - Auto-saves exact millisecond intervals to `exports/snickerdoodle_v3_zbn/warble_diagnostic/warble_marks.json`
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

DIAG_DIR = Path("exports/snickerdoodle_v3_zbn/warble_diagnostic")

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  <title>Snickerdoodle Warble Diagnostic Tagger</title>
  <style>
    :root {
      --bg-light: #f6f7fb;
      --bg-dark: #0e1117;
      --card-light: #ffffff;
      --card-dark: #161b24;
      --border-light: #dce1ec;
      --border-dark: #283142;
      --text-light: #131823;
      --text-dark: #eef2f9;
      --muted-light: #5a657a;
      --muted-dark: #8f9bb3;
      --accent-light: #2563eb;
      --accent-dark: #60a5fa;
      --danger-light: #dc2626;
      --danger-dark: #ef4444;
      --ok-light: #16a34a;
      --ok-dark: #22c55e;

      --bg: var(--bg-light);
      --card: var(--card-light);
      --border: var(--border-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --accent: var(--accent-light);
      --danger: var(--danger-light);
      --ok: var(--ok-light);

      @media (prefers-color-scheme: dark) {
        --bg: var(--bg-dark);
        --card: var(--card-dark);
        --border: var(--border-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --accent: var(--accent-dark);
        --danger: var(--danger-dark);
        --ok: var(--ok-dark);
      }

      @supports (color: light-dark(white, black)) {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --card: light-dark(var(--card-light), var(--card-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --danger: light-dark(var(--danger-light), var(--danger-dark));
        --ok: light-dark(var(--ok-light), var(--ok-dark));
      }

      color-scheme: light dark;
      accent-color: var(--accent);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px 24px 40px;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }

    .wrap { max-width: 1120px; margin: 0 auto; display: grid; gap: 16px; }

    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    h1 { margin: 0; font-size: 1.35rem; letter-spacing: -0.02em; }
    .subtitle { margin: 2px 0 0; color: var(--muted); font-size: 0.9rem; }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
    }

    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    :where(button) {
      font: inherit;
      font-weight: 600;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      padding: 9px 14px;
      cursor: pointer;
      user-select: none;
      touch-action: manipulation;
      transition: transform 120ms ease-out, box-shadow 120ms ease-out, background-color 120ms ease-out;
    }
    button:hover { box-shadow: 0 2px 8px rgb(0 0 0 / 0.16); }
    button:active { transform: scale(0.97); }
    :where(button, [tabindex]):focus-visible {
      outline: 2px solid CanvasText;
      outline-offset: 3px;
    }

    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }
    button.save-btn {
      background: var(--ok);
      border-color: var(--ok);
      color: #ffffff;
      margin-left: auto;
    }
    button.active-pill {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }

    .time-readout {
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      font-size: 1rem;
      min-width: 120px;
    }

    .caption-box {
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: color-mix(in srgb, var(--accent) 8%, var(--card));
      font-size: 1rem;
      min-height: 44px;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .caption-tag {
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      padding: 3px 8px;
      border-radius: 6px;
      background: var(--accent);
      color: #fff;
      flex-shrink: 0;
    }

    .timeline-shell {
      position: relative;
      width: 100%;
      height: 220px;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid var(--border);
      background: #08090d;
      cursor: crosshair;
      user-select: none;
    }
    .timeline-shell img {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: fill;
      opacity: 0.9;
      pointer-events: none;
    }
    .timeline-shell canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }

    .hold-zone {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 14px;
      align-items: stretch;
    }
    @media (max-width: 720px) {
      .hold-zone { grid-template-columns: 1fr; }
    }

    #holdBtn {
      min-height: 92px;
      font-size: 1.2rem;
      letter-spacing: 0.01em;
      border-radius: 14px;
      border: 2px solid var(--danger);
      background: color-mix(in srgb, var(--danger) 14%, var(--card));
      color: var(--text);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 4px;
      touch-action: none;
    }
    #holdBtn.holding {
      background: var(--danger);
      color: #ffffff;
      transform: scale(0.985);
      box-shadow: 0 0 0 6px color-mix(in srgb, var(--danger) 30%, transparent);
    }
    #holdBtn small {
      font-size: 0.82rem;
      font-weight: 500;
      opacity: 0.85;
    }

    .kbd {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 5px;
      border: 1px solid currentColor;
      font-size: 0.78rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      opacity: 0.9;
    }

    .marks-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }
    .marks-list {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .mark-chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 10px;
      border-radius: 999px;
      border: 1px solid color-mix(in srgb, var(--danger) 55%, var(--border));
      background: color-mix(in srgb, var(--danger) 10%, var(--card));
      font-size: 0.86rem;
      font-variant-numeric: tabular-nums;
    }
    .mark-chip button {
      padding: 2px 7px;
      font-size: 0.78rem;
      border-radius: 999px;
    }

    .status-line {
      font-size: 0.86rem;
      color: var(--muted);
    }
    .status-line.ok { color: var(--ok); font-weight: 600; }

    @media (prefers-reduced-motion: reduce) {
      :where(button) { transition: none; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Snickerdoodle Warble Diagnostic Tagger</h1>
        <p class="subtitle">Press Play, then <strong>press &amp; hold</strong> whenever you hear warbling/graininess and <strong>let go</strong> when it sounds clean.</p>
      </div>
      <div class="controls-row">
        <button id="trackClrBtn" class="active-pill" type="button">NPU Full (G3 + G4 Clarifier)</button>
        <button id="trackRawBtn" type="button">NPU Raw Vocoder (No G4)</button>
      </div>
    </header>

    <section class="card">
      <div class="controls-row" style="margin-bottom: 12px;">
        <button id="playBtn" class="primary" type="button">Play <span class="kbd">Space</span></button>
        <button id="backBtn" type="button">-2s <span class="kbd">←</span></button>
        <button id="fwdBtn" type="button">+2s <span class="kbd">→</span></button>
        <button id="spd100Btn" class="active-pill" type="button">1.0×</button>
        <button id="spd75Btn" type="button">0.75×</button>
        <span class="time-readout" id="timeReadout">0.00s / 0.00s</span>
        <button id="saveBtn" class="save-btn" type="button">Save Marks for Analysis</button>
      </div>

      <div class="caption-box" id="captionBox" aria-live="polite">
        <span class="caption-tag" id="captionTag">READY</span>
        <span id="captionText">Click Play (or press Space) to start listening. Click anywhere on the spectrogram to jump.</span>
      </div>

      <div class="timeline-shell" id="timeline" style="margin-top: 12px;" role="slider" tabindex="0" aria-label="Audio timeline">
        <img src="/spectrogram_0_6khz.png" alt="0 to 6 kHz spectrogram" />
        <canvas id="overlay"></canvas>
      </div>
    </section>

    <section class="card">
      <div class="hold-zone">
        <button id="holdBtn" type="button">
          <span id="holdLabel">HOLD WHEN YOU HEAR WARBLING</span>
          <small>Hold mouse/touch here OR press &amp; hold <span class="kbd">W</span> or <span class="kbd">F</span> while audio plays</small>
        </button>
        <div style="display:flex; flex-direction:column; gap:8px; justify-content:center;">
          <button id="undoBtn" type="button">Undo Last <span class="kbd">Z</span></button>
          <button id="clearBtn" type="button">Clear All</button>
        </div>
      </div>
      <div class="status-line" id="statusLine" style="margin-top: 10px;">
        Marks auto-save to <code>exports/snickerdoodle_v3_zbn/warble_diagnostic/warble_marks.json</code>
      </div>
    </section>

    <section class="card">
      <div class="marks-header">
        <strong>Marked Warble Intervals (<span id="markCount">0</span>)</strong>
        <span class="status-line">Click any interval's Play button to re-check ±0.35s around it</span>
      </div>
      <div class="marks-list" id="marksList"></div>
    </section>
  </div>

  <audio id="audio" preload="auto" src="/long_diagnostic_npu.wav"></audio>

  <script>
    const audio = document.getElementById("audio");
    const playBtn = document.getElementById("playBtn");
    const backBtn = document.getElementById("backBtn");
    const fwdBtn = document.getElementById("fwdBtn");
    const spd100Btn = document.getElementById("spd100Btn");
    const spd75Btn = document.getElementById("spd75Btn");
    const trackClrBtn = document.getElementById("trackClrBtn");
    const trackRawBtn = document.getElementById("trackRawBtn");
    const holdBtn = document.getElementById("holdBtn");
    const holdLabel = document.getElementById("holdLabel");
    const undoBtn = document.getElementById("undoBtn");
    const clearBtn = document.getElementById("clearBtn");
    const saveBtn = document.getElementById("saveBtn");
    const timeReadout = document.getElementById("timeReadout");
    const captionTag = document.getElementById("captionTag");
    const captionText = document.getElementById("captionText");
    const timeline = document.getElementById("timeline");
    const canvas = document.getElementById("overlay");
    const ctx = canvas.getContext("2d");
    const marksList = document.getElementById("marksList");
    const markCount = document.getElementById("markCount");
    const statusLine = document.getElementById("statusLine");

    let meta = { duration_s: 28, sentences: [], peaks: [] };
    let marks = [];
    let activeTrack = "clarified";
    let holding = false;
    let holdStart = null;
    let replayEnd = null;

    async function init() {
      const [mRes, mkRes] = await Promise.all([
        fetch("/meta.json"),
        fetch("/api/marks"),
      ]);
      meta = await mRes.json();
      const saved = await mkRes.json();
      if (Array.isArray(saved.marks)) marks = saved.marks;
      renderMarks();
      resizeCanvas();
      requestAnimationFrame(drawLoop);
    }

    function resizeCanvas() {
      const r = timeline.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(r.width * dpr));
      canvas.height = Math.max(1, Math.round(r.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    window.addEventListener("resize", resizeCanvas);

    function dur() {
      return Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : meta.duration_s;
    }

    function currentSentence(t) {
      for (const s of meta.sentences) {
        if (t >= s.start_s - 0.05 && t <= s.end_s + 0.1) return s;
      }
      return null;
    }

    function startHold() {
      if (holding) return;
      if (audio.paused) audio.play();
      holding = true;
      holdStart = audio.currentTime;
      holdBtn.classList.add("holding");
      holdLabel.textContent = "RECORDING WARBLE... (RELEASE WHEN CLEAN)";
    }

    function endHold() {
      if (!holding) return;
      holding = false;
      const tEnd = audio.currentTime;
      holdBtn.classList.remove("holding");
      holdLabel.textContent = "HOLD WHEN YOU HEAR WARBLING";
      if (holdStart !== null) {
        const s = Math.min(holdStart, tEnd);
        const e = Math.max(holdStart, tEnd);
        // Keep even very quick taps (minimum 60ms marker)
        const eAdj = (e - s < 0.06) ? Math.min(dur(), s + 0.12) : e;
        const sent = currentSentence((s + eAdj) * 0.5);
        marks.push({
          start_s: Number(s.toFixed(3)),
          end_s: Number(eAdj.toFixed(3)),
          dur_s: Number((eAdj - s).toFixed(3)),
          track: activeTrack,
          rate: audio.playbackRate,
          sentence: sent ? sent.tag : "gap",
        });
        marks.sort((a, b) => a.start_s - b.start_s);
        renderMarks();
        persistMarks(false);
      }
      holdStart = null;
    }

    holdBtn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      holdBtn.setPointerCapture(e.pointerId);
      startHold();
    });
    holdBtn.addEventListener("pointerup", (e) => { e.preventDefault(); endHold(); });
    holdBtn.addEventListener("pointercancel", () => endHold());

    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
      if (e.code === "KeyW" || e.code === "KeyF") {
        e.preventDefault();
        if (!e.repeat) startHold();
      } else if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        audio.currentTime = Math.max(0, audio.currentTime - 2.0);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        audio.currentTime = Math.min(dur(), audio.currentTime + 2.0);
      } else if (e.code === "KeyZ" && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        undoLast();
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "KeyW" || e.code === "KeyF") {
        e.preventDefault();
        endHold();
      }
    });

    window.addEventListener("blur", () => endHold());

    function togglePlay() {
      replayEnd = null;
      if (audio.paused) audio.play();
      else audio.pause();
    }

    audio.addEventListener("play", () => { playBtn.innerHTML = 'Pause <span class="kbd">Space</span>'; });
    audio.addEventListener("pause", () => { playBtn.innerHTML = 'Play <span class="kbd">Space</span>'; endHold(); });
    audio.addEventListener("ended", () => { endHold(); });

    playBtn.addEventListener("click", togglePlay);
    backBtn.addEventListener("click", () => { audio.currentTime = Math.max(0, audio.currentTime - 2.0); });
    fwdBtn.addEventListener("click", () => { audio.currentTime = Math.min(dur(), audio.currentTime + 2.0); });

    spd100Btn.addEventListener("click", () => {
      audio.playbackRate = 1.0;
      spd100Btn.classList.add("active-pill");
      spd75Btn.classList.remove("active-pill");
    });
    spd75Btn.addEventListener("click", () => {
      audio.playbackRate = 0.75;
      spd75Btn.classList.add("active-pill");
      spd100Btn.classList.remove("active-pill");
    });

    function switchTrack(kind) {
      const t = audio.currentTime;
      const wasPlaying = !audio.paused;
      activeTrack = kind;
      audio.src = kind === "clarified" ? "/long_diagnostic_npu.wav" : "/long_diagnostic_npu_noclar.wav";
      trackClrBtn.classList.toggle("active-pill", kind === "clarified");
      trackRawBtn.classList.toggle("active-pill", kind === "raw");
      audio.addEventListener("loadedmetadata", () => {
        audio.currentTime = Math.min(t, dur());
        if (wasPlaying) audio.play();
      }, { once: true });
    }
    trackClrBtn.addEventListener("click", () => switchTrack("clarified"));
    trackRawBtn.addEventListener("click", () => switchTrack("raw"));

    timeline.addEventListener("pointerdown", (e) => {
      const r = timeline.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      replayEnd = null;
      audio.currentTime = frac * dur();
    });

    function undoLast() {
      if (!marks.length) return;
      marks.pop();
      renderMarks();
      persistMarks(false);
    }
    undoBtn.addEventListener("click", undoLast);
    clearBtn.addEventListener("click", () => {
      marks = [];
      renderMarks();
      persistMarks(false);
    });

    function renderMarks() {
      markCount.textContent = String(marks.length);
      marksList.innerHTML = "";
      marks.forEach((m, i) => {
        const el = document.createElement("div");
        el.className = "mark-chip";
        const label = document.createElement("span");
        label.textContent = `#${i + 1}  ${m.start_s.toFixed(2)}s–${m.end_s.toFixed(2)}s (${m.dur_s.toFixed(2)}s) · ${m.sentence}`;
        const pBtn = document.createElement("button");
        pBtn.type = "button";
        pBtn.textContent = "▶";
        pBtn.title = "Replay interval ±0.35s";
        pBtn.addEventListener("click", () => {
          audio.currentTime = Math.max(0, m.start_s - 0.35);
          replayEnd = Math.min(dur(), m.end_s + 0.35);
          audio.play();
        });
        const dBtn = document.createElement("button");
        dBtn.type = "button";
        dBtn.textContent = "×";
        dBtn.title = "Delete mark";
        dBtn.addEventListener("click", () => {
          marks.splice(i, 1);
          renderMarks();
          persistMarks(false);
        });
        el.append(label, pBtn, dBtn);
        marksList.appendChild(el);
      });
    }

    async function persistMarks(notifyUser) {
      try {
        const res = await fetch("/api/marks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ track: activeTrack, duration_s: dur(), marks }),
        });
        if (!res.ok) throw new Error("Save failed");
        statusLine.className = "status-line ok";
        statusLine.textContent = notifyUser
          ? `Saved ${marks.length} warble interval(s) to warble_marks.json! Tell Antigravity "done" to run the forensic breakdown.`
          : `Auto-saved ${marks.length} interval(s) to warble_marks.json`;
        if (notifyUser && navigator.clipboard) {
          navigator.clipboard.writeText(JSON.stringify(marks)).catch(() => {});
        }
      } catch (err) {
        statusLine.className = "status-line";
        statusLine.textContent = "Save error: " + err.message;
      }
    }
    saveBtn.addEventListener("click", () => persistMarks(true));

    function drawLoop() {
      const r = timeline.getBoundingClientRect();
      const W = r.width;
      const H = r.height;
      const D = dur();
      const t = audio.currentTime;

      if (replayEnd !== null && t >= replayEnd) {
        audio.pause();
        replayEnd = null;
      }

      timeReadout.textContent = `${t.toFixed(2)}s / ${D.toFixed(2)}s`;
      const sNow = currentSentence(t);
      if (sNow) {
        captionTag.textContent = sNow.tag;
        captionText.textContent = sNow.text;
      }

      ctx.clearRect(0, 0, W, H);

      // Subtle sentence boundary dividers
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      for (const s of meta.sentences) {
        const x = (s.start_s / D) * W;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }

      // Subtle waveform silhouette along bottom
      if (meta.peaks && meta.peaks.length) {
        ctx.fillStyle = "rgba(255,255,255,0.16)";
        const n = meta.peaks.length;
        for (let i = 0; i < n; i++) {
          const x = (i / n) * W;
          const bh = meta.peaks[i] * (H * 0.28);
          ctx.fillRect(x, H - bh, Math.max(1, W / n), bh);
        }
      }

      // Saved warble intervals (red translucent overlays)
      for (const m of marks) {
        const x0 = (m.start_s / D) * W;
        const x1 = (m.end_s / D) * W;
        ctx.fillStyle = "rgba(239, 68, 68, 0.40)";
        ctx.fillRect(x0, 0, Math.max(3, x1 - x0), H);
        ctx.strokeStyle = "rgba(254, 202, 202, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x0, 0.5, Math.max(3, x1 - x0), H - 1);
      }

      // Live active hold region
      if (holding && holdStart !== null) {
        const x0 = (Math.min(holdStart, t) / D) * W;
        const x1 = (Math.max(holdStart, t) / D) * W;
        ctx.fillStyle = "rgba(239, 68, 68, 0.65)";
        ctx.fillRect(x0, 0, Math.max(3, x1 - x0), H);
      }

      // Playhead line
      const px = (t / D) * W;
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, H);
      ctx.stroke();

      requestAnimationFrame(drawLoop);
    }

    init();
  </script>
</body>
</html>
"""


class TaggerHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/marks":
            p = DIAG_DIR / "warble_marks.json"
            if p.exists():
                self._send(200, p.read_bytes(), "application/json")
            else:
                self._send(200, b'{"marks": []}', "application/json")
        elif path in ("/meta.json", "/spectrogram_0_6khz.png", "/long_diagnostic_npu.wav", "/long_diagnostic_npu_noclar.wav"):
            fp = DIAG_DIR / path.lstrip("/")
            if not fp.exists():
                self._send(404, b"Not found", "text/plain")
                return
            ctype = {
                ".json": "application/json",
                ".png": "image/png",
                ".wav": "audio/wav",
            }[fp.suffix]
            data = fp.read_bytes()
            # Support Range requests for smooth HTML5 audio seeking!
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                parts = rng_hdr.replace("bytes=", "").split("-")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else len(data) - 1
                end = min(end, len(data) - 1)
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/marks":
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            data = json.loads(raw.decode("utf-8"))
            out_p = DIAG_DIR / "warble_marks.json"
            out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            self._send(200, b'{"ok": true}', "application/json")
        else:
            self._send(404, b"Not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), TaggerHandler)
    print(f"Warble Diagnostic Tagger ready at http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
