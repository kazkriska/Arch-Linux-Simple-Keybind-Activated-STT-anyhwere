//! Model downloader helper (`voice-input download-model`) for GGML Whisper models
//! and setup hints for ONNX models.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

pub struct ModelPreset {
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_hint: &'static str,
    pub notes: &'static str,
}

pub const WHISPER_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        name: "small-q8_0",
        filename: "ggml-small-q8_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q8_0.bin",
        size_hint: "~264 MB",
        notes: "Recommended default: multilingual (great Hinglish with language=\"en\"), fast on Intel CPU & Vulkan iGPU",
    },
    ModelPreset {
        name: "small-q5_1",
        filename: "ggml-small-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        size_hint: "~190 MB",
        notes: "Lowest RAM multilingual small model",
    },
    ModelPreset {
        name: "small",
        filename: "ggml-small.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        size_hint: "~488 MB",
        notes: "Full fp16 multilingual small model",
    },
    ModelPreset {
        name: "base-q8_0",
        filename: "ggml-base-q8_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q8_0.bin",
        size_hint: "~82 MB",
        notes: "Very fast multilingual base model",
    },
    ModelPreset {
        name: "tiny.en-q8_0",
        filename: "ggml-tiny.en-q8_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin",
        size_hint: "~44 MB",
        notes: "Ultra-fast English-only model (great for CI / low-power testing)",
    },
    ModelPreset {
        name: "large-v3-turbo-q5_0",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        size_hint: "~574 MB",
        notes: "High accuracy multilingual turbo model (best with --features vulkan on Intel iGPU / GPU)",
    },
];

pub fn list_presets() {
    println!("Available GGML Whisper model presets:\n");
    for p in WHISPER_PRESETS {
        println!("  {:<22} {:<10} {}", p.name, p.size_hint, p.notes);
    }
    println!("\nFor ONNX engines (`--features onnx`), download the model directory and set `engine.backend` + `engine.model_path` in ~/.config/voice-input/config.toml:");
    println!("  - parakeet   : istupakov/parakeet-tdt-0.6b-v3-onnx (encoder-model.int8.onnx, decoder_joint-model.int8.onnx, nemo128.onnx, vocab.txt)");
    println!("  - moonshine  : onnx-community/moonshine-base-ONNX (encoder_model_quantized.onnx, decoder_model_merged_quantized.onnx, tokenizer.json)");
    println!("  - sensevoice : sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 (model.int8.onnx, tokens.txt)");
}

pub fn download_whisper_preset(preset_name: &str, dest_dir: &Path) -> Result<PathBuf> {
    let preset = WHISPER_PRESETS
        .iter()
        .find(|p| p.name == preset_name)
        .with_context(|| {
            format!(
                "Unknown model preset '{preset_name}'. Run `voice-input download-model --list` to see presets."
            )
        })?;

    fs::create_dir_all(dest_dir)
        .with_context(|| format!("Failed to create models directory {}", dest_dir.display()))?;

    let target = dest_dir.join(preset.filename);
    let tmp_target = dest_dir.join(format!("{}.part", preset.filename));

    println!(
        "Downloading {} ({}) -> {}",
        preset.name,
        preset.size_hint,
        target.display()
    );

    let status = Command::new("curl")
        .args(["-fL", "--progress-bar", "-o"])
        .arg(&tmp_target)
        .arg(preset.url)
        .status()
        .context("Failed to execute `curl`. Install curl or download the model manually.")?;

    if !status.success() {
        let _ = fs::remove_file(&tmp_target);
        bail!("curl download failed with status {status}");
    }

    fs::rename(&tmp_target, &target)
        .with_context(|| format!("Failed to finalize model file {}", target.display()))?;

    println!("Saved model to {}", target.display());
    Ok(target)
}
