//! Pluggable speech-to-text engine abstraction supporting:
//! - `whisper` (`whisper.cpp` via `whisper-rs`, CPU SIMD + Vulkan/CUDA/OpenBLAS/Intel-SYCL)
//! - `parakeet`, `moonshine`, `sensevoice` (ONNX Runtime via `transcribe-rs`, `--features onnx`)
//! - `command` (arbitrary external CLI binary/script template)

#[cfg(feature = "whisper")]
pub mod whisper;

#[cfg(feature = "onnx")]
pub mod onnx;

pub mod command;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use crate::config::{Config, EngineBackend};

/// Input passed to a transcription engine.
///
/// Normal streaming runs supply in-memory `samples_f32` directly (zero disk re-read).
/// Crash recovery (`--recover`) or external CLI engines can fall back to `wav_path`.
pub struct TranscribeInput<'a> {
    pub wav_path: &'a Path,
    pub samples_f32: Option<&'a [f32]>,
    pub initial_prompt: Option<&'a str>,
}

/// Thread-safe pluggable speech-to-text engine interface.
pub trait TranscriptionEngine: Send + Sync {
    /// Human-readable backend identifier (e.g. `"whisper"`, `"parakeet"`, `"command"`).
    fn backend_name(&self) -> &'static str;

    /// Load model weights into memory (no-op if already loaded).
    fn load(&self) -> Result<()>;

    /// Deterministically drop model weights to release RAM back to the OS (for daemon idle offloading).
    fn unload(&self);

    /// Whether the model is currently resident in memory.
    fn is_loaded(&self) -> bool;

    /// Transcribe a sealed audio batch (either from in-memory `f32` samples or WAV path).
    fn transcribe(&self, input: TranscribeInput<'_>) -> Result<String>;
}

/// Build the configured [`TranscriptionEngine`] from [`Config`].
pub fn build_engine(config: &Config) -> Result<Arc<dyn TranscriptionEngine>> {
    match config.engine.backend {
        EngineBackend::Whisper => {
            #[cfg(feature = "whisper")]
            {
                Ok(Arc::new(whisper::WhisperCppEngine::new(
                    config.engine.clone(),
                )))
            }
            #[cfg(not(feature = "whisper"))]
            {
                bail!(
                    "engine.backend = 'whisper' requires compiling with `--features whisper` (default)."
                );
            }
        }
        EngineBackend::Parakeet | EngineBackend::Moonshine | EngineBackend::Sensevoice => {
            #[cfg(feature = "onnx")]
            {
                Ok(Arc::new(onnx::OnnxEngine::new(config.engine.clone())))
            }
            #[cfg(not(feature = "onnx"))]
            {
                bail!(
                    "engine.backend = '{:?}' requires compiling with `--features onnx` (e.g. `cargo build --release --features onnx`).",
                    config.engine.backend
                );
            }
        }
        EngineBackend::Command => Ok(Arc::new(command::CommandEngine::new(
            config.engine.clone(),
        ))),
    }
}

/// Build the rolling `initial_prompt` from prior chunk transcripts + optional static prefix.
pub fn build_initial_prompt(
    texts: &[String],
    max_words: usize,
    static_prefix: Option<&str>,
) -> Option<String> {
    let prefix = static_prefix.map(str::trim).filter(|s| !s.is_empty());

    let tail = if max_words > 0 && !texts.is_empty() {
        let joined = texts.join(" ");
        let words: Vec<&str> = joined.split_whitespace().collect();
        if words.is_empty() {
            None
        } else {
            let start = words.len().saturating_sub(max_words);
            Some(words[start..].join(" "))
        }
    } else {
        None
    };

    match (prefix, tail) {
        (Some(p), Some(t)) => Some(format!("{p} {t}")),
        (Some(p), None) => Some(p.to_string()),
        (None, Some(t)) => Some(t),
        (None, None) => None,
    }
}

/// Directly decode a 16-bit signed PCM mono WAV file into normalized `[-1.0, 1.0]` `f32` samples.
///
/// Used for crash recovery (`--recover`) or when an engine needs samples from a WAV file on disk.
pub fn load_wav_pcm_f32(wav_path: &Path, expected_rate: u32) -> Result<Vec<f32>> {
    let mut file = File::open(wav_path)
        .with_context(|| format!("Failed to open WAV file {}", wav_path.display()))?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)
        .with_context(|| format!("Failed to read WAV file {}", wav_path.display()))?;

    if buf.len() < 44 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        bail!("{} is not a valid RIFF/WAVE file", wav_path.display());
    }

    let mut pos = 12usize;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut audio_format: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= buf.len() {
        let chunk_id = &buf[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_size).min(buf.len());
        let payload = &buf[pos..end];

        if chunk_id == b"fmt " && payload.len() >= 16 {
            audio_format = Some(u16::from_le_bytes([payload[0], payload[1]]));
            channels = Some(u16::from_le_bytes([payload[2], payload[3]]));
            sample_rate = Some(u32::from_le_bytes([
                payload[4], payload[5], payload[6], payload[7],
            ]));
            bits_per_sample = Some(u16::from_le_bytes([payload[14], payload[15]]));
        } else if chunk_id == b"data" {
            // If file was truncated mid-crash, remaining bytes after `data` header are valid PCM.
            data_slice = Some(if chunk_size == 0 { &buf[pos..] } else { payload });
            break;
        }

        // RIFF chunks are word-aligned (padded to even size).
        pos = end + (chunk_size % 2);
    }

    let fmt = audio_format.context("WAV missing fmt chunk")?;
    let ch = channels.context("WAV missing channel count")?;
    let sr = sample_rate.context("WAV missing sample rate")?;
    let bps = bits_per_sample.context("WAV missing bits_per_sample")?;
    let raw = data_slice.context("WAV missing data chunk")?;

    if fmt != 1 || ch != 1 || bps != 16 || sr != expected_rate {
        bail!(
            "Unsupported WAV format in {}: fmt={fmt}, channels={ch}, bits={bps}, rate={sr} (expected PCM mono 16-bit {expected_rate}Hz)",
            wav_path.display()
        );
    }

    let mut samples = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        let s = i16::from_le_bytes([pair[0], pair[1]]);
        samples.push(s as f32 / 32768.0);
    }
    Ok(samples)
}

/// Read duration in seconds from a PCM WAV header (returns `0.0` on unreadable/invalid files).
pub fn wav_duration_seconds(wav_path: &Path) -> f64 {
    let Ok(mut file) = File::open(wav_path) else {
        return 0.0;
    };
    let mut hdr = [0u8; 44];
    if file.read_exact(&mut hdr).is_err() {
        return 0.0;
    }
    if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
        return 0.0;
    }
    let byte_rate = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
    let data_bytes = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]);
    if byte_rate == 0 {
        return 0.0;
    }
    data_bytes as f64 / byte_rate as f64
}
