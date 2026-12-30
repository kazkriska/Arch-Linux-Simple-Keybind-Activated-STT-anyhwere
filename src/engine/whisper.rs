//! Native `whisper.cpp` transcription engine via `whisper-rs`.
//!
//! Supports deterministic model unloading (`Drop` -> `whisper_free()`),
//! CPU SIMD (AVX2/AVX-512), and Vulkan/CUDA/OpenBLAS/Intel-SYCL GPU acceleration.

use std::borrow::Cow;
use std::sync::{Mutex, Once};

use anyhow::{Context, Result, bail};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::config::EngineConfig;
use crate::engine::{TranscribeInput, TranscriptionEngine, load_wav_pcm_f32};

static LOG_HOOK_INIT: Once = Once::new();

fn install_quiet_whisper_logging() {
    LOG_HOOK_INIT.call_once(|| {
        // Route whisper.cpp C++ logs through tracing (keeps stdout clean unless RUST_LOG=debug).
        whisper_rs::install_logging_hooks();
    });
}

/// Local `whisper.cpp` engine with lazy load and deterministic idle unload.
pub struct WhisperCppEngine {
    config: EngineConfig,
    ctx: Mutex<Option<WhisperContext>>,
}

impl WhisperCppEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self {
            config,
            ctx: Mutex::new(None),
        }
    }

    fn effective_threads(&self) -> i32 {
        if self.config.threads > 0 {
            return self.config.threads as i32;
        }
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Leave headroom for OS/PipeWire on laptops while saturating performance cores.
        avail.clamp(1, 8) as i32
    }

    fn build_context(&self) -> Result<WhisperContext> {
        install_quiet_whisper_logging();

        if !self.config.model_path.is_file() {
            bail!(
                "Whisper GGML model not found at {}. Run `voice-input download-model` or set `engine.model_path` in ~/.config/voice-input/config.toml.",
                self.config.model_path.display()
            );
        }

        let gpu_compiled = cfg!(any(
            feature = "vulkan",
            feature = "cuda",
            feature = "hipblas",
            feature = "intel-sycl"
        ));
        let want_gpu = self.config.use_gpu && gpu_compiled;

        let mut params = WhisperContextParameters::default();
        params.use_gpu(want_gpu);
        params.flash_attn(self.config.flash_attention);
        params.gpu_device(self.config.gpu_device);

        match WhisperContext::new_with_params(&self.config.model_path, params) {
            Ok(ctx) => Ok(ctx),
            Err(err) if want_gpu => {
                tracing::warn!(
                    "GPU Whisper initialization failed ({err}); falling back to CPU mode."
                );
                let mut cpu_params = WhisperContextParameters::default();
                cpu_params.use_gpu(false);
                cpu_params.flash_attn(self.config.flash_attention);
                WhisperContext::new_with_params(&self.config.model_path, cpu_params).with_context(
                    || {
                        format!(
                            "Failed to initialize Whisper model {}",
                            self.config.model_path.display()
                        )
                    },
                )
            }
            Err(err) => Err(err).with_context(|| {
                format!(
                    "Failed to initialize Whisper model {}",
                    self.config.model_path.display()
                )
            }),
        }
    }
}

impl TranscriptionEngine for WhisperCppEngine {
    fn backend_name(&self) -> &'static str {
        if cfg!(feature = "vulkan") && self.config.use_gpu {
            "whisper-vulkan"
        } else if cfg!(feature = "cuda") && self.config.use_gpu {
            "whisper-cuda"
        } else if cfg!(feature = "intel-sycl") && self.config.use_gpu {
            "whisper-sycl"
        } else if cfg!(feature = "openblas") {
            "whisper-openblas"
        } else {
            "whisper-cpu"
        }
    }

    fn load(&self) -> Result<()> {
        let mut guard = self.ctx.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        let ctx = self.build_context()?;
        *guard = Some(ctx);
        Ok(())
    }

    fn unload(&self) {
        let mut guard = self.ctx.lock().unwrap();
        if guard.take().is_some() {
            tracing::info!("Offloaded Whisper model from memory.");
        }
    }

    fn is_loaded(&self) -> bool {
        self.ctx.lock().unwrap().is_some()
    }

    fn transcribe(&self, input: TranscribeInput<'_>) -> Result<String> {
        let owned_samples: Vec<f32>;
        let samples: &[f32] = match input.samples_f32 {
            Some(slice) => slice,
            None => {
                owned_samples = load_wav_pcm_f32(input.wav_path, 16_000)?;
                &owned_samples
            }
        };

        if samples.is_empty() {
            return Ok(String::new());
        }

        // Whisper requires at least ~100ms of audio; pad ultra-short clips with trailing silence.
        let padded: Cow<'_, [f32]> = if samples.len() < 1600 {
            let mut v = Vec::with_capacity(1600);
            v.extend_from_slice(samples);
            v.resize(1600, 0.0);
            Cow::Owned(v)
        } else {
            Cow::Borrowed(samples)
        };

        let mut guard = self.ctx.lock().unwrap();
        if guard.is_none() {
            let ctx = self.build_context()?;
            *guard = Some(ctx);
        }
        let ctx = guard.as_ref().unwrap();
        let mut state = ctx
            .create_state()
            .context("Failed to create Whisper inference state")?;

        let strategy = if self.config.beam_size <= 1 {
            SamplingStrategy::Greedy { best_of: 1 }
        } else {
            SamplingStrategy::BeamSearch {
                beam_size: self.config.beam_size as i32,
                patience: -1.0,
            }
        };

        let mut params = FullParams::new(strategy);
        params.set_n_threads(self.effective_threads());
        params.set_temperature(self.config.temperature);
        params.set_temperature_inc(self.config.temperature_inc);
        if self.config.audio_ctx > 0 {
            params.set_audio_ctx(self.config.audio_ctx as i32);
        }
        params.set_translate(self.config.translate_to_english);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        params.set_suppress_nst(self.config.suppress_non_speech_tokens);

        match self.config.language.as_deref() {
            Some("auto") | None => {
                params.set_language(None);
            }
            Some(lang) => {
                params.set_language(Some(lang));
            }
        }

        // Exact version-2 behavior: disable internal cross-segment conditioning when an explicit
        // cross-chunk `initial_prompt` is supplied, preventing repetition/temperature stalls.
        if let Some(prompt) = input.initial_prompt.filter(|p| !p.trim().is_empty()) {
            params.set_initial_prompt(prompt);
            params.set_no_context(true);
        } else {
            params.set_no_context(!self.config.condition_on_previous_text);
        }

        state
            .full(params, &padded)
            .context("whisper.cpp inference failed")?;

        let mut parts = Vec::new();
        for segment in state.as_iter() {
            if let Ok(text) = segment.to_str_lossy() {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed.to_string());
                }
            }
        }

        Ok(parts.join(" ").trim().to_string())
    }
}
