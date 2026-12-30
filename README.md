# Voice Input v2 — Rust Edition (Arch Linux + Hyprland + HyDE)

High-efficiency, low-memory local Speech-to-Text engine and background daemon written in Rust.
Branch `version-2-rust` is a full Rust port of `version-2` (`v2.1` adaptive streaming + crash recovery) extended with:

- **Pluggable STT engines**:
  - `whisper` (`whisper.cpp` via `whisper-rs`) with CPU SIMD and **Vulkan GPU acceleration** (ideal for **Intel integrated GPUs**, AMD, and NVIDIA via `--features vulkan`).
  - `parakeet`, `moonshine`, `sensevoice` (fast CPU ONNX engines via `transcribe-rs` + ONNX Runtime, `--features onnx`).
  - `command` (plug in any external CLI STT binary/script via `[engine.command]`).
- **Low-memory daemon (`voice-input daemon`) & idle model offloading**:
  - Drops idle RAM to **~4–10 MB RSS** automatically after `engine.idle_unload_secs` (default 5 min), reloading cleanly on the next turn.
  - Ultra-fast (~1–2 ms) Unix-socket CLI (`voice-input toggle | start | stop | status | unload | quit`) with zero Python venv fragility.
- **Native D-Bus live notifications (`zbus`)**:
  - Persistent in-place `org.freedesktop.Notifications` overlay with live elapsed clock and end-of-turn preview (0 `dunstify` forks; works with `dunst`, `mako`, `swaync`).
- **Full `version-2` streaming & crash-recovery parity**:
  - Continuous PipeWire `pw-record --raw` capture (with `parecord` fallback) cached once at daemon boot.
  - Demand-driven `v2.1` adaptive chunking (`early_pause`, `min_chunk`, `grace_window`, EMA amplitude dip detection, `30s`/`60s` backlog caps) + pure-silence skipping.
  - Simultaneous in-memory `f32` buffering (zero disk re-read) + 1 s `fsync`ed RIFF/WAV streaming + verified `session.jsonl` read-back before WAV deletion + `voice-input recover`.
- **Comprehensive TOML configuration & JSON Schema**:
  - Automatically loads `~/.config/voice-input/config.toml` (or `$XDG_CONFIG_HOME/voice-input/config.toml`) when present.
  - Ships with generated [`config.schema.json`](./config.schema.json) (Draft 2020-12) for full editor validation/autocomplete (`#:schema ./config.schema.json`) and [`config.example.toml`](./config.example.toml).

---

## Quick Setup (Arch Linux)

### 1. Install dependencies

```bash
# Core runtime + Rust build tools
sudo pacman -S --needed pipewire wtype wl-clipboard dunst curl rustup cmake clang base-devel

# Recommended on Intel laptops with integrated GPU (enables Vulkan acceleration!)
sudo pacman -S --needed vulkan-intel vulkan-icd-loader shaderc vulkan-headers
```

### 2. Build & install

```bash
# Recommended on Intel laptops with iGPU:
./scripts/install.sh --vulkan

# Include fast-CPU ONNX engines (Parakeet, Moonshine, SenseVoice) too:
./scripts/install.sh --vulkan --onnx

# Pure CPU-only build:
./scripts/install.sh
```

The installer compiles `--release`, installs `~/.local/bin/voice-input`, initializes `~/.config/voice-input/config.toml` + `config.schema.json`, downloads `ggml-small-q8_0.bin` (~264 MB), enables `voice-input.service`, and prints your Hyprland keybind snippet.

### 3. Add Hyprland / HyDE keybind

Generate the snippet matching your `[hyprland]` config (`keybind` & `keybind_mode`):

```bash
voice-input hyprland-snippet
```

Default (`SUPER + D`, toggle mode) for HyDE `~/.config/hypr/hyprland.lua`:

```lua
hl.bind(
	"SUPER + D",
	hl.dsp.exec_cmd("~/.local/bin/voice-input toggle"),
	{ description = "[Audio] toggle local voice-input STT" }
)
```

Then run `hyprctl reload`.

---

## Configuration (`~/.config/voice-input/config.toml`)

`voice-input` automatically loads `~/.config/voice-input/config.toml` (or `$XDG_CONFIG_HOME/voice-input/config.toml`) if present. Override only the fields you want—unspecified keys inherit safe defaults, and typos are rejected immediately.

```bash
voice-input config init      # Write default config.toml + config.schema.json into ~/.config/voice-input/
voice-input config path      # Show active/default config file path
voice-input config show      # Print effective merged config
voice-input config validate  # Validate your config file
voice-input config schema    # Emit full Draft 2020-12 JSON Schema
```

Key configurable areas (see [`config.example.toml`](./config.example.toml) and [`config.schema.json`](./config.schema.json)):

- **`[engine]`**: `backend` (`whisper` | `parakeet` | `moonshine` | `sensevoice` | `command`), `model_path`, `language`, `beam_size`, `threads`, `use_gpu`, `flash_attention`, `idle_unload_secs`, `preload_on_daemon_start`, `prompt_context_words`, `initial_prompt_prefix`.
- **`[audio]`**: `backend` (`auto` | `pw-record` | `parecord`), `target_device`, `sample_rate`, `flush_interval_s`, `keep_wav_on_success`.
- **`[chunking]`**: `early_pause_seconds`, `min_chunk_seconds`, `grace_window_seconds`, `dip_rms_ratio`, `soft_chunk_seconds`, `hard_chunk_seconds`, `silence_rms_threshold`, `silence_skip`.
- **`[output]`**: `type_text`, `typing_backend` (`wtype` | `ydotool` | `dotool` | `none`), `wtype_delay_ms`, `wtype_extra_args`, `prepend_space_between_chunks`, `trailing_space`, `copy_to_clipboard`, `clipboard_backend`, `clipboard_copy_each_batch`.
- **`[hyprland]`**: `focus_guard`, `focus_guard_mode` (`latch` | `per_batch` | `off`), `keybind`, `keybind_mode` (`toggle` | `hold`).
- **`[daemon]`**: `socket_path`, `max_turn_seconds`, `reject_start_while_draining`, `auto_recover_on_start`.
- **`[notifications]`**: `enabled`, `backend` (`dbus` | `dunstify` | `none`), `show_elapsed_clock`, `clock_interval_ms`, `show_batch_updates`, `show_preview_on_done`, `done_timeout_ms`.
- **`[storage]`**: `state_dir`, `verify_jsonl_before_delete`, `write_history_log`, `log_level`.

---

## CLI Usage

```bash
# Background daemon + fast client controls
voice-input daemon
voice-input toggle            # Start if idle, stop & drain if recording
voice-input start             # Push-to-talk start
voice-input stop              # Push-to-talk stop
voice-input status            # JSON state, loaded model flag, live VmRSS (KiB)
voice-input unload            # Manually offload model from RAM while idle
voice-input quit              # Gracefully stop daemon

# Standalone foreground mode (v2 Phase 1 workflow)
voice-input --no-type         # Terminal debug mode (copies full text to clipboard)
voice-input                   # Live foreground mode with Hyprland focus guard

# Crash recovery & models
voice-input recover           # Transcribe orphaned WAVs from crashes (also: --recover)
voice-input download-model --list
voice-input download-model small-q8_0
```

## Development & Tests

```bash
# Run all unit & integration tests
cargo test

# Verify ONNX backend compilation as well
cargo check --features onnx
```
