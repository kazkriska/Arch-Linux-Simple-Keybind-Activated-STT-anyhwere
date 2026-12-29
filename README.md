# Voice Input v2 (Arch Linux + Hyprland + HyDE)

Standalone local speech-to-text engine built on `faster-whisper` and PipeWire.
Branch `version-2` is a clean rewrite of the v1 prototype (`main` and `debug` remain untouched).

## Phase 1 Status: Base STT CLI Engine

- **System default audio input**: Captures one continuous 16 kHz mono s16 raw PCM stream from PipeWire (`pw-record --raw`, with `parecord` fallback). No hardcoded Bluetooth MACs or profile switching.
- **Model load order**: Loads Whisper (`small`, CPU `int8`) before recording starts (`Loading model ....` → `Model Loaded! Listening.....`).
- **Smart pause splitting (30s–60s)**: Splits after 30s on ~400ms of low-RMS silence, or forces a split at 60s, with zero dropped audio frames.
- **Crash-proof disk storage**: Streams each batch to `~/.local/state/voice-input/sessions/<id>/batch_NNN.wav`, flushing RIFF/WAV headers and `fsync` every 1s. Deletes each WAV only after `session.jsonl` read-back verification succeeds.
- **Background FIFO queue**: Queues sealed batches to a dedicated worker thread so recording never blocks on transcription.
- **Safe Wayland output**: Injects each batch via `wtype --` with a Hyprland focus guard (skips typing if you switch windows mid-turn) and copies the full concatenated turn via `wl-copy --` at turn end.

## Setup (Arch Linux)

1. Install system dependencies:
   ```bash
   sudo pacman -S --needed pipewire wtype wl-clipboard dunst socat python python-pip
   ```
2. Create a venv and install Phase 1:
   ```bash
   python -m venv ~/.local/share/voice-input/venv
   source ~/.local/share/voice-input/venv/bin/activate
   pip install -e .
   ```
3. Download the local Whisper `small` model (if not already present):
   ```bash
   pip install -U huggingface_hub
   mkdir -p ~/.local/share/voice-input/models
   huggingface-cli download Systran/faster-whisper-small \
     --local-dir ~/.local/share/voice-input/models/small
   ```

## Usage (Phase 1 CLI)

```bash
# Terminal debug mode (prints live logs, copies full text to clipboard, skips wtype)
voice-input --no-type

# Full live mode (types into the active Hyprland window + copies to clipboard)
voice-input

# Recover orphaned WAV batches left by a crash (e.g. kill -9)
voice-input --recover
```

Useful flags: `--soft-limit 30`, `--hard-limit 60`, `--no-focus-guard`, `--model-path`, `--state-dir`.

Press `Ctrl+C` once to stop recording and finish transcribing queued batches. Press `Ctrl+C` twice to abort immediately (preserving unprocessed WAV files on disk).

## Tests

```bash
pytest -v
```

## Roadmap

- **Phase 2 (Next)**: Background daemon (`voice-inputd`) with warm model, systemd user service, and Hyprland/HyDE **`SUPER + D`** keybind.
- **Phase 3**: Persistent `dunstify` notification overlay with live elapsed clock and end-of-turn summary preview.
