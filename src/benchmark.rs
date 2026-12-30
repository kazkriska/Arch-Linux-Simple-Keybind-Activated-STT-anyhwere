//! Reusable benchmarking engine, clip recorder, and local model discovery
//! shared between the `voice-input benchmark` CLI and `voice-input gui`.

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};

use crate::config::{Config, EngineBackend, expand_tilde};
use crate::daemon::current_rss_kb;
use crate::download::{ONNX_PRESETS, WHISPER_PRESETS};
use crate::engine::{TranscribeInput, TranscriptionEngine, build_engine};
use crate::recorder::{
    CaptureController, StreamingWavWriter, compute_rms, resolve_and_check_audio_backend,
    terminate_child,
};

/// One benchmark configuration to execute against a shared audio clip.
#[derive(Debug, Clone)]
pub struct BenchmarkSpec {
    pub label: String,
    pub params_summary: String,
    pub config: Config,
}

/// Metrics and transcript produced by one benchmark run.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub label: String,
    pub params_summary: String,
    pub backend: String,
    pub model_name: String,
    pub load_ms: u128,
    pub stt_s: f64,
    pub audio_s: f64,
    pub rtf: f64,
    pub word_count: usize,
    pub rss_after_kb: Option<u64>,
    pub text: String,
}

/// Known preset or user-supplied local model entry discovered on disk.
#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub backend: EngineBackend,
    pub label: String,
    pub path: PathBuf,
    pub preset_name: Option<&'static str>,
    pub installed: bool,
    pub size_hint: String,
}

/// Default directory where `voice-input download-model` stores models.
pub fn default_models_dir() -> PathBuf {
    expand_tilde(Path::new("~/.local/share/voice-input/models"))
}

/// Concise human-readable summary of key engine inference parameters.
pub fn params_summary_for(cfg: &Config) -> String {
    let e = &cfg.engine;
    let thr = if e.threads == 0 {
        "auto".to_string()
    } else {
        e.threads.to_string()
    };
    match e.backend {
        EngineBackend::Whisper => {
            let dev = if e.use_gpu {
                if e.flash_attention {
                    "GPU+FA"
                } else {
                    "GPU"
                }
            } else {
                "CPU"
            };
            format!("beam={}, {}, thr={}", e.beam_size, dev, thr)
        }
        EngineBackend::Parakeet => {
            let q = match e.parakeet_quantization {
                crate::config::ParakeetQuantization::Int8 => "int8",
                crate::config::ParakeetQuantization::Fp32 => "fp32",
            };
            format!("{q}, thr={thr}")
        }
        EngineBackend::Moonshine => {
            let v = match e.moonshine_variant {
                crate::config::MoonshineVariant::Tiny => "tiny",
                crate::config::MoonshineVariant::Base => "base",
            };
            format!("{v}, thr={thr}")
        }
        EngineBackend::Sensevoice => format!("int8, thr={thr}"),
        EngineBackend::Command => format!("cmd={}", e.command.program),
    }
}

/// Short display name for a model path.
pub fn model_display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.display().to_string())
}

/// Record a 16-bit PCM mono WAV clip from the configured capture backend.
///
/// Supports optional early stop via `controller` and progress callbacks `(elapsed_s, rms)`.
pub fn record_benchmark_wav(
    cfg: &Config,
    seconds: u64,
    out_wav: &Path,
    controller: Option<CaptureController>,
    on_progress: Option<Arc<dyn Fn(f64, f64) + Send + Sync>>,
) -> Result<f64> {
    let cmd = resolve_and_check_audio_backend(&cfg.audio)?;
    let mut child = Command::new(&cmd.program)
        .args(&cmd.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Failed to spawn {}", cmd.program.display()))?;

    if let Some(ctrl) = &controller {
        ctrl.set_child_pid(Some(child.id()));
    }

    let mut stdout = child.stdout.take().context("Missing stdout pipe")?;
    let mut writer =
        StreamingWavWriter::create(out_wav, cfg.audio.sample_rate, cfg.audio.channels, 2)?;
    let target_bytes = cfg.audio.bytes_per_second() * seconds as usize;
    let mut read_buf = vec![0u8; cfg.audio.bytes_per_read()];
    let mut total = 0usize;

    let read_res: Result<()> = (|| {
        while total < target_bytes {
            if controller.as_ref().is_some_and(CaptureController::is_stopped) {
                break;
            }
            let to_read = read_buf.len().min(target_bytes - total);
            let n = match stdout.read(&mut read_buf[..to_read]) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("Failed reading audio bytes for benchmark"),
            };
            let chunk = &read_buf[..n];
            writer.write(chunk)?;
            total += n;
            if let Some(cb) = &on_progress {
                let rms = compute_rms(chunk);
                cb(writer.duration_s(), rms);
            }
        }
        Ok(())
    })();

    let _ = writer.close();
    terminate_child(&mut child);
    if let Some(ctrl) = &controller {
        ctrl.set_child_pid(None);
    }
    read_res?;
    Ok(writer.duration_s())
}

/// Build default CLI/GUI benchmark comparison variants for `base_cfg`.
pub fn build_default_variants(base_cfg: &Config) -> Vec<BenchmarkSpec> {
    let mut variants = Vec::new();
    if base_cfg.engine.backend == EngineBackend::Whisper {
        let mut cpu_g = base_cfg.clone();
        cpu_g.engine.use_gpu = false;
        cpu_g.engine.flash_attention = false;
        cpu_g.engine.beam_size = 1;
        variants.push(BenchmarkSpec {
            label: "whisper CPU (beam=1)".to_string(),
            params_summary: params_summary_for(&cpu_g),
            config: cpu_g,
        });

        let mut cpu_b5 = base_cfg.clone();
        cpu_b5.engine.use_gpu = false;
        cpu_b5.engine.flash_attention = false;
        cpu_b5.engine.beam_size = 5;
        variants.push(BenchmarkSpec {
            label: "whisper CPU (beam=5)".to_string(),
            params_summary: params_summary_for(&cpu_b5),
            config: cpu_b5,
        });

        if cfg!(any(
            feature = "vulkan",
            feature = "cuda",
            feature = "hipblas",
            feature = "intel-sycl"
        )) {
            let mut gpu_no_fa = base_cfg.clone();
            gpu_no_fa.engine.use_gpu = true;
            gpu_no_fa.engine.flash_attention = false;
            gpu_no_fa.engine.beam_size = 1;
            variants.push(BenchmarkSpec {
                label: "whisper GPU (flash_attn=false, beam=1)".to_string(),
                params_summary: params_summary_for(&gpu_no_fa),
                config: gpu_no_fa,
            });

            let mut gpu_fa = base_cfg.clone();
            gpu_fa.engine.use_gpu = true;
            gpu_fa.engine.flash_attention = true;
            gpu_fa.engine.beam_size = 1;
            variants.push(BenchmarkSpec {
                label: "whisper GPU (flash_attn=true, beam=1)".to_string(),
                params_summary: params_summary_for(&gpu_fa),
                config: gpu_fa,
            });
        }
    } else {
        variants.push(BenchmarkSpec {
            label: format!(
                "{} ({})",
                base_cfg.engine.backend_label(),
                model_display_name(&base_cfg.engine.model_path)
            ),
            params_summary: params_summary_for(base_cfg),
            config: base_cfg.clone(),
        });
    }
    variants
}

/// Build and run a single benchmark variant, measuring load latency, STT time, RTF, and RSS.
pub fn run_single_benchmark(
    spec: &BenchmarkSpec,
    wav_path: &Path,
    samples: &[f32],
    audio_s: f64,
) -> Result<BenchmarkResult> {
    let engine = build_engine(&spec.config)?;
    run_single_benchmark_with_engine(spec, engine.as_ref(), wav_path, samples, audio_s)
}

/// Run a single benchmark variant against an already constructed [`TranscriptionEngine`].
pub fn run_single_benchmark_with_engine(
    spec: &BenchmarkSpec,
    engine: &dyn TranscriptionEngine,
    wav_path: &Path,
    samples: &[f32],
    audio_s: f64,
) -> Result<BenchmarkResult> {
    let t_load = Instant::now();
    engine.load()?;
    let load_ms = t_load.elapsed().as_millis();

    let t_stt = Instant::now();
    let text = engine.transcribe(TranscribeInput {
        wav_path,
        samples_f32: Some(samples),
        initial_prompt: None,
    })?;
    let stt_s = t_stt.elapsed().as_secs_f64();
    let rss_after_kb = current_rss_kb();
    let backend = engine.backend_name().to_string();
    engine.unload();

    let cleaned = text.trim().to_string();
    let word_count = cleaned.split_whitespace().count();
    let rtf = if audio_s > 0.0 { stt_s / audio_s } else { 0.0 };

    Ok(BenchmarkResult {
        label: spec.label.clone(),
        params_summary: spec.params_summary.clone(),
        backend,
        model_name: model_display_name(&spec.config.engine.model_path),
        load_ms,
        stt_s,
        audio_s,
        rtf,
        word_count,
        rss_after_kb,
        text: cleaned,
    })
}

fn dir_contains_onnx(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("onnx")
    })
}

fn backend_from_key(key: &str) -> EngineBackend {
    match key {
        "parakeet" => EngineBackend::Parakeet,
        "moonshine" => EngineBackend::Moonshine,
        "sensevoice" => EngineBackend::Sensevoice,
        _ => EngineBackend::Whisper,
    }
}

/// Discover known preset models (installed or downloadable) plus any custom local models in `models_dir`.
pub fn discover_models(models_dir: &Path) -> Vec<DiscoveredModel> {
    let mut found = Vec::new();
    let mut seen_paths = HashSet::new();

    for preset in ONNX_PRESETS {
        let path = models_dir.join(preset.subdir);
        let installed = path.is_dir() && dir_contains_onnx(&path);
        seen_paths.insert(path.clone());
        found.push(DiscoveredModel {
            backend: backend_from_key(preset.backend_key),
            label: preset.name.to_string(),
            path,
            preset_name: Some(preset.name),
            installed,
            size_hint: preset.size_hint.to_string(),
        });
    }

    for preset in WHISPER_PRESETS {
        let path = models_dir.join(preset.filename);
        let installed = path.is_file();
        seen_paths.insert(path.clone());
        found.push(DiscoveredModel {
            backend: EngineBackend::Whisper,
            label: preset.name.to_string(),
            path,
            preset_name: Some(preset.name),
            installed,
            size_hint: preset.size_hint.to_string(),
        });
    }

    if let Ok(entries) = fs::read_dir(models_dir) {
        let mut extras: Vec<DiscoveredModel> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if seen_paths.contains(&path) {
                continue;
            }
            if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("bin") {
                let label = model_display_name(&path);
                let size_hint = fs::metadata(&path)
                    .map(|m| format!("{} MB", m.len() / (1024 * 1024)))
                    .unwrap_or_else(|_| "local".to_string());
                extras.push(DiscoveredModel {
                    backend: EngineBackend::Whisper,
                    label,
                    path,
                    preset_name: None,
                    installed: true,
                    size_hint,
                });
            } else if path.is_dir() && dir_contains_onnx(&path) {
                let name = model_display_name(&path);
                let lower = name.to_ascii_lowercase();
                let backend = if lower.contains("moonshine") {
                    EngineBackend::Moonshine
                } else if lower.contains("sense") {
                    EngineBackend::Sensevoice
                } else {
                    EngineBackend::Parakeet
                };
                extras.push(DiscoveredModel {
                    backend,
                    label: name,
                    path,
                    preset_name: None,
                    installed: true,
                    size_hint: "local".to_string(),
                });
            }
        }
        extras.sort_by(|a, b| a.label.cmp(&b.label));
        found.extend(extras);
    }

    found
}
