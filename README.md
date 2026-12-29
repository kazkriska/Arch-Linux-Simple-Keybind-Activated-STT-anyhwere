# Voice Input v2 (Arch Linux + Hyprland + HyDE)

Standalone local speech-to-text engine built on `faster-whisper` and PipeWire.
Branch `version-2` is a clean rewrite of the v1 prototype (`main` and `debug` remain untouched).

## Phase 1 Status: Base STT CLI Engine (v2.1 Streaming)

- **System default audio input**: Captures one continuous 16 kHz mono s16 raw PCM stream from PipeWire (`pw-record --raw`, with `parecord` fallback). No hardcoded Bluetooth MACs or profile switching.
- **Model load order**: Loads Whisper (`small`, CPU `int8`) before recording starts (`Loading model ....` → `Model Loaded! Listening.....`).
- **Demand-driven adaptive streaming**:
  - When the STT worker is idle and speech is present, cuts early on a brief pause between `3s–5s` (`--early-pause` / `--min-chunk`), or after `5s` waits up to `+1.5s` (`--grace-window`) for an inter-word energy dip before sealing.
  - When the STT worker is busy, keeps recording seamlessly into the active batch and queues up to `30s+pause` / `60s` max (`--soft-limit` / `--hard-limit`) with zero dropped frames.
- **Silence gate & Whisper tuning**: Skips Whisper on pure-silence batches (preventing `"You"` / `"Thank you."` hallucinations). Uses `temperature=0.0`, `beam_size=2` (`--beam-size`), and passes the last 20 words as `initial_prompt` (disabling `condition_on_previous_text` only when a cross-chunk prompt is supplied) to stop temperature-retry stalls.
- **Timing telemetry & crash-proof storage**: Streams each batch to `~/.local/state/voice-input/sessions/<id>/batch_NNN.wav`, flushing RIFF/WAV headers and `fsync` every 1s. Records per-batch `rec`, `stt`, and real-time factor (`RTF`) metrics—as well as failures and skipped-silence events—in `session.jsonl` and `~/.local/state/voice-input/history.log`. Deletes a WAV only after `session.jsonl` read-back verification succeeds.
- **Latched Hyprland focus guard & clipboard**: Injects each batch via `wtype --` into the starting window; if focus leaves that window mid-turn, `wtype` pauses for the rest of the turn so returning to press `Ctrl+C` never dumps only the final batch. Full concatenated turn text always copies via `wl-copy --` at turn end.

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
# Terminal debug mode (prints live logs + timings, copies full text to clipboard, skips wtype)
voice-input --no-type

# Full live mode (types into the active Hyprland window + copies to clipboard)
voice-input

# Recover orphaned WAV batches left by a crash (e.g. kill -9)
voice-input --recover
```

Useful flags:
- `--early-pause 3` / `--min-chunk 5` / `--grace-window 1.5`: Tune demand-driven adaptive cutting.
- `--soft-limit 30` / `--hard-limit 60`: Tune busy-backlog pause split, silence ceiling, and hard cap.
- `--silence-rms 150` / `--no-silence-skip`: Tune or disable pure-silence skipping.
- `--beam-size 2`: Adjust Whisper CPU speed vs. accuracy trade-off.
- `--no-focus-guard`, `--model-path`, `--state-dir`.

Press `Ctrl+C` once to stop recording and finish transcribing queued batches. Press `Ctrl+C` twice to abort immediately (preserving unprocessed WAV files on disk).

## Tests

```bash
pytest -v
```

## Roadmap

- **Phase 2 (Next)**: Background daemon (`voice-inputd`) with warm model, systemd user service, and Hyprland/HyDE **`SUPER + D`** keybind.
- **Phase 3**: Persistent `dunstify` notification overlay with live elapsed clock and end-of-turn summary preview.
