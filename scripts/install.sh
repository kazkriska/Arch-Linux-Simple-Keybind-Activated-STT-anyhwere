#!/usr/bin/env bash
set -euo pipefail

# Arch Linux installer for voice-input v2 (Rust)
#
# Usage:
#   ./scripts/install.sh                 # Default CPU build (whisper.cpp SIMD)
#   ./scripts/install.sh --vulkan        # Intel iGPU / AMD / NVIDIA Vulkan GPU acceleration (RECOMMENDED on Intel laptops!)
#   ./scripts/install.sh --onnx          # Include fast-CPU ONNX engines (Parakeet, Moonshine, SenseVoice)
#   ./scripts/install.sh --vulkan --onnx # Both Vulkan Whisper + ONNX engines
#   ./scripts/install.sh --model small-q5_1 --skip-download

FEATURES=()
MODEL_PRESET="small-q8_0"
SKIP_DOWNLOAD=false
SKIP_SYSTEMD=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vulkan)
      FEATURES+=("vulkan")
      shift
      ;;
    --cuda)
      FEATURES+=("cuda")
      shift
      ;;
    --openblas)
      FEATURES+=("openblas")
      shift
      ;;
    --onnx)
      FEATURES+=("onnx")
      shift
      ;;
    --model)
      MODEL_PRESET="$2"
      shift 2
      ;;
    --skip-download)
      SKIP_DOWNLOAD=true
      shift
      ;;
    --skip-systemd)
      SKIP_SYSTEMD=true
      shift
      ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

CARGO_ARGS=(build --release)
USE_VULKAN=false
for feat in "${FEATURES[@]}"; do
  if [[ "$feat" == "vulkan" ]]; then
    USE_VULKAN=true
  fi
done

if [[ "$USE_VULKAN" == "true" ]]; then
  # Workaround for upstream whisper-rs-sys 0.15.0 + newer Arch shaderc/glslc:
  # copy_to_quant.comp includes rte.glsl directly AND via generic_binary_head.glsl,
  # emitting duplicate RoundingModeRTE directives that spirv-opt (-O) rejects.
  echo "==> Checking whisper-rs-sys Vulkan shader header (rte.glsl include guard)..."
  cargo metadata --format-version 1 >/dev/null 2>&1 || true
  CARGO_REG="${CARGO_HOME:-$HOME/.cargo}/registry/src"
  PATCHED_ANY=false
  if [[ -d "$CARGO_REG" ]]; then
    while IFS= read -r -d '' rte_file; do
      if ! grep -q "RTE_GLSL_GUARD" "$rte_file"; then
        echo "==> Patching $rte_file with include guard (fixes set_rows_*_rte linker error)..."
        cat <<'EOF' > "$rte_file"
#ifndef RTE_GLSL_GUARD
#define RTE_GLSL_GUARD
#if RTE16
#extension GL_EXT_spirv_intrinsics : enable
spirv_execution_mode(capabilities = [4467], 4462, 16); // RoundingModeRTE, 16 bits
#endif // RTE16
#endif // RTE_GLSL_GUARD
EOF
        PATCHED_ANY=true
      fi
    done < <(find "$CARGO_REG" -path "*/whisper-rs-sys-*/whisper.cpp/ggml/src/ggml-vulkan/vulkan-shaders/rte.glsl" -print0 2>/dev/null)
  fi
  if [[ "$PATCHED_ANY" == "true" ]]; then
    echo "==> Cleaning stale whisper-rs-sys build artifacts so Vulkan shaders regenerate..."
    cargo clean --release -p whisper-rs-sys >/dev/null 2>&1 || true
    rm -rf target/release/build/whisper-rs-sys* target/debug/build/whisper-rs-sys*
  fi
fi

if [[ ${#FEATURES[@]} -gt 0 ]]; then
  JOINED=$(IFS=,; echo "${FEATURES[*]}")
  CARGO_ARGS+=(--features "$JOINED")
  echo "==> Building voice-input (release, features: ${JOINED})..."
else
  echo "==> Building voice-input (release, default CPU whisper)..."
fi

cargo "${CARGO_ARGS[@]}"

mkdir -p "$HOME/.local/bin"
install -m 755 target/release/voice-input "$HOME/.local/bin/voice-input"
echo "==> Installed binary to $HOME/.local/bin/voice-input"

CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/voice-input"
if [[ ! -f "$CONFIG_DIR/config.toml" ]]; then
  "$HOME/.local/bin/voice-input" config init
else
  mkdir -p "$CONFIG_DIR"
  "$HOME/.local/bin/voice-input" config schema --out "$CONFIG_DIR/config.schema.json"
  echo "==> Kept existing $CONFIG_DIR/config.toml (updated config.schema.json)"
fi

if [[ "$SKIP_DOWNLOAD" == "false" ]]; then
  MODEL_FILE="$HOME/.local/share/voice-input/models/ggml-${MODEL_PRESET}.bin"
  if [[ ! -f "$MODEL_FILE" ]]; then
    "$HOME/.local/bin/voice-input" download-model "$MODEL_PRESET"
  else
    echo "==> Model already present: $MODEL_FILE"
  fi
fi

if [[ "$SKIP_SYSTEMD" == "false" ]] && command -v systemctl >/dev/null 2>&1; then
  mkdir -p "$HOME/.config/systemd/user"
  install -m 644 systemd/voice-input.service "$HOME/.config/systemd/user/voice-input.service"
  systemctl --user daemon-reload
  systemctl --user enable --now voice-input.service || true
  echo "==> Enabled systemd user service: voice-input.service"
fi

echo ""
echo "==> Hyprland keybind snippet (from your active config):"
"$HOME/.local/bin/voice-input" hyprland-snippet
echo ""
echo "Done! Check daemon status & RAM with: voice-input status"
