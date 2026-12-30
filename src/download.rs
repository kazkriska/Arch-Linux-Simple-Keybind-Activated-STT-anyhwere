//! Model downloader helper (`voice-input download-model`) supporting both:
//! - Fast-CPU ONNX models (`parakeet-tdt-int8`, `moonshine-base`, `sensevoice-int8`)
//! - GGML Whisper models (`small-q8_0`, `small-q5_1`, `small`, `base-q8_0`, `tiny.en-q8_0`, `large-v3-turbo-q5_0`)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

pub struct WhisperPreset {
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_hint: &'static str,
    pub notes: &'static str,
}

pub struct OnnxFilesPreset {
    pub name: &'static str,
    pub backend_key: &'static str,
    pub subdir: &'static str,
    pub size_hint: &'static str,
    pub notes: &'static str,
    /// Either direct `(filename, url)` files or a single tarball URL.
    pub source: OnnxSource,
}

pub enum OnnxSource {
    Files(&'static [(&'static str, &'static str)]),
    Tarball(&'static str),
}

pub const ONNX_PRESETS: &[OnnxFilesPreset] = &[
    OnnxFilesPreset {
        name: "parakeet-tdt-int8",
        backend_key: "parakeet",
        subdir: "parakeet-tdt-0.6b-v3-int8",
        size_hint: "~660 MB",
        notes: "RECOMMENDED for Intel CPU live streaming: ~0.15-0.4s per pass (15-30x real time), high English accuracy & punctuation",
        source: OnnxSource::Files(&[
            (
                "encoder-model.int8.onnx",
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.int8.onnx",
            ),
            (
                "decoder_joint-model.int8.onnx",
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/decoder_joint-model.int8.onnx",
            ),
            (
                "nemo128.onnx",
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/nemo128.onnx",
            ),
            (
                "vocab.txt",
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/vocab.txt",
            ),
        ]),
    },
    OnnxFilesPreset {
        name: "moonshine-base",
        backend_key: "moonshine",
        subdir: "moonshine-base",
        size_hint: "~123 MB",
        notes: "Lightweight English ONNX model built for variable-length streaming (no 30s padding)",
        source: OnnxSource::Tarball("https://blob.handy.computer/moonshine-base.tar.gz"),
    },
    OnnxFilesPreset {
        name: "sensevoice-int8",
        backend_key: "sensevoice",
        subdir: "sense-voice",
        size_hint: "~160 MB",
        notes: "Fast multilingual ONNX model (en/zh/ja/ko/yue)",
        source: OnnxSource::Tarball("https://blob.handy.computer/sense-voice-int8.tar.gz"),
    },
];

pub const WHISPER_PRESETS: &[WhisperPreset] = &[
    WhisperPreset {
        name: "small-q8_0",
        filename: "ggml-small-q8_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q8_0.bin",
        size_hint: "~264 MB",
        notes: "Multilingual Whisper small (best in `batch` 30-60s mode; handles Hinglish with language=\"en\")",
    },
    WhisperPreset {
        name: "small-q5_1",
        filename: "ggml-small-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        size_hint: "~190 MB",
        notes: "Lowest RAM multilingual Whisper small model",
    },
    WhisperPreset {
        name: "small",
        filename: "ggml-small.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        size_hint: "~488 MB",
        notes: "Full fp16 multilingual Whisper small model",
    },
    WhisperPreset {
        name: "base-q8_0",
        filename: "ggml-base-q8_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q8_0.bin",
        size_hint: "~82 MB",
        notes: "Faster multilingual Whisper base model",
    },
    WhisperPreset {
        name: "tiny.en-q8_0",
        filename: "ggml-tiny.en-q8_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin",
        size_hint: "~44 MB",
        notes: "Ultra-fast English-only Whisper model",
    },
    WhisperPreset {
        name: "large-v3-turbo-q5_0",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        size_hint: "~574 MB",
        notes: "High-accuracy multilingual turbo model (best with discrete GPU)",
    },
];

pub fn list_presets() {
    println!("Fast-CPU ONNX model presets (recommended for `stream` mode on Intel laptops):\n");
    for p in ONNX_PRESETS {
        println!("  {:<22} {:<10} {}", p.name, p.size_hint, p.notes);
    }
    println!("\nGGML Whisper model presets:\n");
    for p in WHISPER_PRESETS {
        println!("  {:<22} {:<10} {}", p.name, p.size_hint, p.notes);
    }
    println!("\nUsage: voice-input download-model <preset>");
}

fn curl_download(url: &str, target: &Path, show_progress_bar: bool) -> Result<()> {
    let tmp_target = target.with_extension("part");
    let mut cmd = Command::new("curl");
    if show_progress_bar {
        cmd.args(["-fL", "--progress-bar", "-o"]);
    } else {
        cmd.args(["-fL", "-sS", "-o"]);
    }
    let output = cmd
        .arg(&tmp_target)
        .arg(url)
        .output()
        .context("Failed to execute `curl`. Install curl or download the model manually.")?;

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_target);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        if detail.is_empty() {
            bail!("curl download failed with status {} for {url}", output.status);
        }
        bail!("curl download failed ({}): {detail}", output.status);
    }

    fs::rename(&tmp_target, target)
        .with_context(|| format!("Failed to finalize {}", target.display()))?;
    Ok(())
}

/// Download either an ONNX preset or a Whisper GGML preset into `dest_dir`.
///
/// Returns `(backend_key, installed_model_path)`.
pub fn download_model_preset(preset_name: &str, dest_dir: &Path) -> Result<(&'static str, PathBuf)> {
    download_model_preset_impl(preset_name, dest_dir, true, |msg| println!("{msg}"))
}

/// Download a model preset while streaming human-readable progress messages to `on_status`.
pub fn download_model_preset_with_log(
    preset_name: &str,
    dest_dir: &Path,
    on_status: impl FnMut(&str),
) -> Result<(&'static str, PathBuf)> {
    download_model_preset_impl(preset_name, dest_dir, false, on_status)
}

fn download_model_preset_impl(
    preset_name: &str,
    dest_dir: &Path,
    show_progress_bar: bool,
    mut on_status: impl FnMut(&str),
) -> Result<(&'static str, PathBuf)> {
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("Failed to create models directory {}", dest_dir.display()))?;

    if let Some(onnx) = ONNX_PRESETS.iter().find(|p| p.name == preset_name) {
        let model_dir = dest_dir.join(onnx.subdir);
        fs::create_dir_all(&model_dir)?;
        on_status(&format!(
            "Downloading ONNX preset {} ({}) -> {}",
            onnx.name,
            onnx.size_hint,
            model_dir.display()
        ));

        match onnx.source {
            OnnxSource::Files(files) => {
                for (fname, url) in files {
                    let target = model_dir.join(fname);
                    if target.is_file() {
                        on_status(&format!("  [exists] {fname}"));
                        continue;
                    }
                    on_status(&format!("  Downloading {fname}..."));
                    curl_download(url, &target, show_progress_bar)?;
                }
            }
            OnnxSource::Tarball(url) => {
                let archive = dest_dir.join(format!("{}.tar.gz", onnx.name));
                on_status(&format!("  Downloading archive {}...", onnx.name));
                curl_download(url, &archive, show_progress_bar)?;
                on_status("  Extracting archive...");
                let tmp_extract = dest_dir.join(format!(".extract-{}", onnx.name));
                let _ = fs::remove_dir_all(&tmp_extract);
                fs::create_dir_all(&tmp_extract)?;

                let status = Command::new("tar")
                    .args(["-xzf"])
                    .arg(&archive)
                    .arg("-C")
                    .arg(&tmp_extract)
                    .status()
                    .context("Failed to execute `tar` to extract ONNX model archive")?;
                let _ = fs::remove_file(&archive);
                if !status.success() {
                    let _ = fs::remove_dir_all(&tmp_extract);
                    bail!("tar extraction failed with status {status}");
                }

                // If tarball wrapped everything in a single top-level directory, unwrap it cleanly.
                let entries: Vec<PathBuf> = fs::read_dir(&tmp_extract)?
                    .flatten()
                    .map(|e| e.path())
                    .collect();
                let source_root = if entries.len() == 1 && entries[0].is_dir() {
                    entries[0].clone()
                } else {
                    tmp_extract.clone()
                };
                for item in fs::read_dir(&source_root)?.flatten() {
                    let dst = model_dir.join(item.file_name());
                    let _ = fs::remove_file(&dst);
                    let _ = fs::remove_dir_all(&dst);
                    fs::rename(item.path(), dst)?;
                }
                let _ = fs::remove_dir_all(&tmp_extract);
            }
        }

        on_status(&format!("Saved ONNX model to {}", model_dir.display()));
        on_status(&format!(
            "To activate it in ~/.config/voice-input/config.toml:\n\n  [engine]\n  backend = \"{}\"\n  model_path = \"{}\"\n",
            onnx.backend_key,
            model_dir.display()
        ));
        return Ok((onnx.backend_key, model_dir));
    }

    if let Some(preset) = WHISPER_PRESETS.iter().find(|p| p.name == preset_name) {
        let target = dest_dir.join(preset.filename);
        on_status(&format!(
            "Downloading Whisper preset {} ({}) -> {}",
            preset.name,
            preset.size_hint,
            target.display()
        ));
        curl_download(preset.url, &target, show_progress_bar)?;
        on_status(&format!("Saved model to {}", target.display()));
        return Ok(("whisper", target));
    }

    bail!(
        "Unknown model preset '{preset_name}'. Run `voice-input download-model --list` to see available presets."
    );
}
