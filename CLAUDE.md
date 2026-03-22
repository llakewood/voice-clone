# Voice Clone — Learning Project

3-phase learning project exploring voice cloning approaches, starting with Moira Rose (Schitt's Creek) as the target voice.

## Phases

1. **Phase 1 — Zero-shot** (current): Coqui XTTS v2. Drop in a short audio sample, type text, hear it spoken back. No training required.
2. **Phase 2 — Fine-tuned** (queued): GPT-SoVITS or similar. Train on more samples for better accuracy.
3. **Phase 3 — Voice conversion** (queued): RVC or OpenVoice. Convert existing speech into the target voice.

## Tech Stack

- Python 3.11 (x86_64 Intel Mac)
- Coqui TTS 0.22.0 / XTTS v2
- Flask web app
- Virtual env at `./venv/`

## Key Dependency Notes

- llvmlite 0.43.0 + numba 0.58.1 — specific versions required for x86_64 compatibility
- XTTS v2 model (~2GB) downloads on first run to `~/Library/Application Support/tts/`
- `COQUI_TOS_AGREED=1` env var auto-accepts CPML (non-commercial license)

## Running

```bash
source venv/bin/activate
python phase1/app.py
# Visit http://localhost:5050
```

## Important

- **Never commit audio samples** — especially personal voice recordings
- `samples/` and `output/` are gitignored
- Reference audio: Moira Rose clip (42.5s, 48kHz WAV) in `samples/moira_reference.wav`
