#!/usr/bin/env bash
set -euo pipefail

# Arch Linux installer for voice-input v2 (Rust)
#
# Usage:
#   ./scripts/install.sh                           # Default: Whisper + ONNX (Parakeet/Moonshine/SenseVoice) CPU build
#   ./scripts/install.sh --model parakeet-tdt-int8 # Download & recommend fast Intel-CPU Parakeet TDT ONNX (DEFAULT)
#   ./scripts/install.sh --model moonshine-base    # Lightweight 123 MB English streaming ONNX model
#   ./scripts/install.sh --model small-q8_0        # Multilingual GGML Whisper small model
#   ./scripts/install.sh --vulkan                  # Add Vulkan GPU support for Whisper (discrete/newer GPUs)
#   ./scripts/install.sh --skip-download           # Rebuild/reinstall binary only

FEATURES=()
MODEL_PRESET="parakeet-tdt-int8"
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
      # ONNX is enabled by default now, accept flag for backward compatibility.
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
  echo "==> Building voice-input (release, default whisper+onnx + ${JOINED})..."
else
  echo "==> Building voice-input (release, default whisper+onnx CPU)..."
fi

cargo "${CARGO_ARGS[@]}"

mkdir -p "$HOME/.local/bin"
install -m 755 target/release/voice-input "$HOME/.local/bin/voice-input"
echo "==> Installed binary to $HOME/.local/bin/voice-input"

CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/voice-input"
if [[ ! -f "$CONFIG_DIR/config.toml" ]]; then
  "$HOME/.local/bin/voice-input" config init
  if [[ "$MODEL_PRESET" == "parakeet-tdt-int8" ]]; then
    sed -i 's|^backend = "whisper"|backend = "parakeet"|' "$CONFIG_DIR/config.toml"
    sed -i 's|^model_path = .*|model_path = "~/.local/share/voice-input/models/parakeet-tdt-0.6b-v3-int8"|' "$CONFIG_DIR/config.toml"
    echo "==> Configured default backend = parakeet (fast CPU streaming) in $CONFIG_DIR/config.toml"
  elif [[ "$MODEL_PRESET" == "moonshine-base" ]]; then
    sed -i 's|^backend = "whisper"|backend = "moonshine"|' "$CONFIG_DIR/config.toml"
    sed -i 's|^model_path = .*|model_path = "~/.local/share/voice-input/models/moonshine-base"|' "$CONFIG_DIR/config.toml"
    echo "==> Configured default backend = moonshine in $CONFIG_DIR/config.toml"
  fi
else
  mkdir -p "$CONFIG_DIR"
  "$HOME/.local/bin/voice-input" config schema --out "$CONFIG_DIR/config.schema.json"
  echo "==> Kept existing $CONFIG_DIR/config.toml (updated config.schema.json)"
fi

if [[ "$SKIP_DOWNLOAD" == "false" ]]; then
  "$HOME/.local/bin/voice-input" download-model "$MODEL_PRESET"
fi

if [[ "$SKIP_SYSTEMD" == "false" ]] && command -v systemctl >/dev/null 2>&1; then
  mkdir -p "$HOME/.config/systemd/user"
  install -m 644 systemd/voice-input.service "$HOME/.config/systemd/user/voice-input.service"
  systemctl --user daemon-reload
  systemctl --user enable --now voice-input.service || true
  systemctl --user restart voice-input.service || true
  echo "==> Enabled & restarted systemd user service: voice-input.service"
fi

echo ""
echo "==> Hyprland keybind snippet (from your active config):"
"$HOME/.local/bin/voice-input" hyprland-snippet
echo ""
echo "Done! Check daemon status & RAM with: voice-input status"
echo "Benchmark engines on your laptop with: voice-input benchmark"
