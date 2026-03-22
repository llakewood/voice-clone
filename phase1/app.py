"""
Phase 1: Zero-shot Voice Cloning with XTTS v2
==============================================
Drop in a short audio sample (~15-30s) of any voice,
type text, and hear it spoken back in that voice.

Run:  python phase1/app.py
Then visit http://localhost:5050
"""

import os
import sys
import uuid
import torch
from pathlib import Path
from flask import Flask, render_template_string, request, send_file, jsonify

# Auto-accept Coqui CPML license (non-commercial / research use)
os.environ["COQUI_TOS_AGREED"] = "1"

from TTS.api import TTS

# ── Config ──
SAMPLES_DIR = Path(__file__).parent.parent / "samples"
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# XTTS v2 — multilingual, zero-shot voice cloning
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

print("Loading XTTS v2 model (first run downloads ~2GB)...")
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS(model_name=MODEL_NAME).to(device)
print(f"Model loaded on {device}.")

# Find all reference audio samples
def find_all_samples():
    samples = []
    for ext in ["wav", "mp3", "flac", "ogg", "m4a"]:
        for f in SAMPLES_DIR.glob(f"*.{ext}"):
            samples.append(f.name)
    return sorted(samples)

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Voice Clone — Phase 1</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;700&display=swap" rel="stylesheet">
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
      font-family: 'DM Sans', system-ui, sans-serif;
      background: #0a0a0f;
      color: #c8c0d8;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .container {
      width: 100%; max-width: 580px;
      padding: 40px 28px;
    }
    h1 {
      font-size: 22px; font-weight: 700;
      color: #e8dcd0; letter-spacing: 0.5px;
      margin-bottom: 4px;
    }
    .subtitle {
      font-size: 13px; color: #6a5878;
      margin-bottom: 32px;
    }
    .phase-badge {
      display: inline-block;
      font-family: 'DM Mono', monospace;
      font-size: 10px; letter-spacing: 2px;
      color: #a870c0; background: #1a1428;
      padding: 4px 10px; border-radius: 4px;
      margin-bottom: 16px; text-transform: uppercase;
    }
    label {
      display: block; font-size: 12px;
      color: #8878a0; letter-spacing: 1px;
      text-transform: uppercase; margin-bottom: 6px;
    }
    select {
      width: 100%;
      font-family: 'DM Mono', monospace;
      font-size: 13px; color: #e8dcd0;
      background: #12101a; border: 1px solid #1e1828;
      border-radius: 6px; padding: 10px 14px;
      margin-bottom: 24px;
      appearance: none; -webkit-appearance: none;
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1l5 5 5-5' stroke='%23a870c0' fill='none' stroke-width='1.5'/%3E%3C/svg%3E");
      background-repeat: no-repeat;
      background-position: right 14px center;
      cursor: pointer;
      transition: border-color 0.2s;
    }
    select:focus { outline: none; border-color: #a870c0; }
    select option { background: #12101a; color: #e8dcd0; }
    textarea {
      width: 100%; height: 100px;
      font-family: 'DM Sans', system-ui, sans-serif;
      font-size: 15px; line-height: 1.5;
      color: #e8dcd0; background: #12101a;
      border: 1px solid #1e1828; border-radius: 8px;
      padding: 14px; resize: vertical;
      margin-bottom: 16px;
      transition: border-color 0.2s;
    }
    textarea:focus { outline: none; border-color: #a870c0; }
    textarea::placeholder { color: #3a2e48; }
    button {
      width: 100%; padding: 14px;
      font-family: 'DM Sans', system-ui, sans-serif;
      font-size: 14px; font-weight: 700;
      color: #0a0a0f; background: #a870c0;
      border: none; border-radius: 8px;
      cursor: pointer; letter-spacing: 0.5px;
      transition: background 0.2s, transform 0.1s;
    }
    button:hover { background: #b880d0; }
    button:active { transform: scale(0.98); }
    button:disabled {
      background: #2a2038; color: #5a4868;
      cursor: not-allowed; transform: none;
    }
    .status {
      font-family: 'DM Mono', monospace;
      font-size: 12px; color: #6a5878;
      text-align: center; margin-top: 14px;
      min-height: 18px;
    }
    .status.generating { color: #a870c0; }
    .status.error { color: #c04040; }
    .result {
      margin-top: 24px; padding: 18px;
      background: #12101a; border: 1px solid #1e1828;
      border-radius: 8px; display: none;
    }
    .result.show { display: block; }
    audio { width: 100%; margin-top: 8px; }
    .info-box {
      margin-top: 32px; padding: 16px;
      background: #0e0c16; border-left: 2px solid #2a2038;
      border-radius: 0 6px 6px 0;
      font-size: 12px; line-height: 1.6;
      color: #5a4a68;
    }
    .info-box strong { color: #8878a0; }
  </style>
</head>
<body>
  <div class="container">
    <div class="phase-badge">Phase 1 &mdash; Zero-shot</div>
    <h1>Voice Clone</h1>
    <p class="subtitle">Type text. Hear it spoken in the reference voice.</p>

    <label>Reference Audio</label>
    <select id="sample">
      {% for s in samples %}
      <option value="{{ s }}">{{ s }}</option>
      {% endfor %}
    </select>

    <label>Text to speak</label>
    <textarea id="text" placeholder="Type something for the cloned voice to say...">Hello, this is a test of the voice cloning system.</textarea>

    <button id="generate" onclick="generate()">Generate Speech</button>
    <div class="status" id="status"></div>

    <div class="result" id="result">
      <label>Output</label>
      <audio id="audio" controls></audio>
    </div>

    <div class="info-box">
      <strong>How this works:</strong> XTTS v2 analyzes the reference audio to capture
      vocal characteristics (pitch, timbre, pace), then synthesizes new speech
      matching those characteristics. No training required &mdash; just a short sample.
      <br><br>
      <strong>Limitations:</strong> Won't capture unique vocabulary or pronunciation
      quirks (like Moira's "beb-ay"). Accent reproduction is approximate.
      Generation takes a few seconds on CPU.
    </div>
  </div>

  <script>
    async function generate() {
      const text = document.getElementById('text').value.trim();
      if (!text) return;

      const btn = document.getElementById('generate');
      const status = document.getElementById('status');
      const result = document.getElementById('result');

      btn.disabled = true;
      status.className = 'status generating';
      status.textContent = 'Generating speech... (this may take 10-30 seconds on CPU)';
      result.classList.remove('show');

      try {
        const resp = await fetch('/synthesize', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text, sample: document.getElementById('sample').value })
        });

        if (!resp.ok) {
          const err = await resp.json();
          throw new Error(err.error || 'Generation failed');
        }

        const data = await resp.json();
        const audio = document.getElementById('audio');
        audio.src = data.audio_url + '?t=' + Date.now();
        audio.load();
        result.classList.add('show');
        status.className = 'status';
        status.textContent = 'Done \u2014 ' + data.duration;
      } catch (err) {
        status.className = 'status error';
        status.textContent = 'Error: ' + err.message;
      }

      btn.disabled = false;
    }
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    samples = find_all_samples()
    return render_template_string(HTML, samples=samples)

@app.route("/synthesize", methods=["POST"])
def synthesize():
    data = request.get_json()
    text = data.get("text", "").strip()

    sample_name = data.get("sample", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    if not sample_name or not (SAMPLES_DIR / sample_name).exists():
        return jsonify({"error": "No reference audio selected or file not found."}), 400

    sample = str(SAMPLES_DIR / sample_name)

    try:
        out_filename = f"clone_{uuid.uuid4().hex[:8]}.wav"
        out_path = str(OUTPUT_DIR / out_filename)

        tts.tts_to_file(
            text=text,
            speaker_wav=sample,
            language="en",
            file_path=out_path,
        )

        # Get duration
        import soundfile as sf
        audio_data, sr = sf.read(out_path)
        duration = len(audio_data) / sr

        return jsonify({
            "audio_url": f"/audio/{out_filename}",
            "duration": f"{duration:.1f}s"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/audio/<filename>")
def serve_audio(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        return "Not found", 404
    return send_file(str(path), mimetype="audio/wav")

if __name__ == "__main__":
    print("\n  Voice Clone Phase 1")
    print("  http://localhost:5050\n")
    app.run(host="0.0.0.0", port=5050, debug=False)
