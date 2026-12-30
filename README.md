# Voice Input v2 — Rust Edition (Arch Linux + Hyprland + HyDE)

High-efficiency, low-memory local Speech-to-Text engine and background daemon written in Rust.

## Highlights

- **True Low-Latency Streaming (`chunking.mode = "stream"`)**:
  - Uses **LocalAgreement-2** over an intact rolling utterance buffer (never slices words mid-syllable!), committing 1–4 newly agreed words at a time every ~1 s with smooth `wtype` glide (`wtype_delay_ms = 6`) so text flows live into any text field.
  - Also supports **`mode = "batch"`** (clean 30 s–60 s batching with zero early micro-cuts, ideal for maximum Whisper accuracy) and **`mode = "adaptive"`** (pause-only worker cuts).
- **Pluggable STT Engines (both `whisper` and `onnx` built in by default)**:
  - **`parakeet`** (NVIDIA Parakeet TDT `int8` ONNX — **recommended on Intel laptops**: ~0.15–0.4 s per pass on AVX2/AVX-512 CPU with no 30 s Whisper padding floor, high English accuracy & punctuation).
  - **`moonshine`** (lightweight 123 MB English ONNX model designed for variable-length streaming).
  - **`sensevoice`** (fast multilingual ONNX model).
  - **`whisper`** (`whisper.cpp` via `whisper-rs`, CPU SIMD + optional `--features vulkan`/`cuda`/`openblas`).
  - **`command`** (plug in any external CLI STT binary/script via `[engine.command]`).
- **Ultra-Low Idle Memory Daemon (`voice-input daemon`)**:
  - ~1–5 MB idle RSS with automatic idle model offloading (`engine.idle_unload_secs = 300`), ~4 ms Unix-socket CLI (`voice-input toggle | start | stop | status | unload | quit`), and zero Python venv breakage.
- **Native D-Bus Live Notifications (`zbus`)**:
  - Persistent in-place `org.freedesktop.Notifications` overlay with live elapsed clock and summary preview (0 `dunstify` forks).
- **Crash-Proof Storage & Comprehensive JSON Schema**:
  - Streams 1 s `fsync`ed RIFF/WAV files, verifies `session.jsonl` tail read-back before deleting WAVs, supports `voice-input recover`, and auto-loads `~/.config/voice-input/config.toml` backed by [`config.schema.json`](./config.schema.json).

---

## Quick Setup (Arch Linux)

### 1. Install dependencies

```bash
sudo pacman -S --needed pipewire wtype wl-clipboard dunst curl rustup cmake clang base-devel
```

### 2. Build & install

```bash
# Recommended on Intel laptops (builds whisper + onnx and downloads parakeet-tdt-int8 for silky live streaming):
./scripts/install.sh

# Or choose another preset:
./scripts/install.sh --model moonshine-base
./scripts/install.sh --model small-q8_0
```

> **Note if upgrading an existing `~/.config/voice-input/config.toml`**: `install.sh` keeps your existing config intact. To switch an existing config to fast Parakeet streaming + smooth glide, update:
> ```toml
> [engine]
> backend = "parakeet"
> model_path = "~/.local/share/voice-input/models/parakeet-tdt-0.6b-v3-int8"
>
> [chunking]
> mode = "stream"
>
> [output]
> wtype_delay_ms = 6
> ```
> Then restart the daemon: `systemctl --user restart voice-input.service`.

### 3. Add Hyprland / HyDE keybind

```bash
voice-input hyprland-snippet
```

Paste into `~/.config/hypr/hyprland.lua` and run `hyprctl reload`.

---

## Benchmarking & Switching Modes

```bash
# Benchmark speed (RTF) and transcript quality right on your machine:
voice-input benchmark
voice-input --engine parakeet --model-path ~/.local/share/voice-input/models/parakeet-tdt-0.6b-v3-int8 benchmark

# Test modes live in terminal:
voice-input --mode stream --no-type     # LocalAgreement-2 live streaming (default)
voice-input --mode batch --no-type      # Clean 30s-60s batching

# Manage models & config:
voice-input download-model --list
voice-input download-model parakeet-tdt-int8
voice-input config validate
voice-input config show
voice-input status
voice-input reload
voice-input recover
```

## GUI Studio (`voice-input gui`)

Launch the native desktop workbench (`eframe`/`egui` over `glow` + Wayland/X11) to tweak any configuration field live, run safe in-GUI STT turns with a live RMS mic meter and pop-out Transcript Dialog, benchmark multiple models/configs on a reusable audio clip, and push changes directly to the running daemon via `voice-input reload`:

```bash
voice-input gui
```

- **Draft experimentation**: Test unsaved tweaks immediately using a warm cached model; click **Save & Reload Daemon** when satisfied to apply changes to `SUPER + D` without restarting `voice-input.service`.
- **Transcript Dialog**: Renders live LocalAgreement-2 committed words + muted tentative draft tail safely in-GUI, or switch to **Real `wtype`** mode to test keystroke glide inside the dialog's editable scratchpad.
- **Headless CLI-only build**: `cargo build --release --no-default-features --features whisper,onnx`
- **Optional Hyprland float rule** (`~/.config/hypr/hyprland.conf`):
  ```ini
  windowrulev2 = float, class:^(voice-input-gui)$
  ```

## Development & Tests

```bash
cargo test
```
