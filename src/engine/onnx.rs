//! Fast-CPU ONNX speech-to-text engines (`Parakeet`, `Moonshine`, `SenseVoice`)
//! powered by `transcribe-rs` + ONNX Runtime (`ort`), gated behind `--features onnx`.

use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use transcribe_rs::onnx::Quantization;
use transcribe_rs::onnx::moonshine::{MoonshineModel, MoonshineVariant as TrMoonshineVariant};
use transcribe_rs::onnx::parakeet::ParakeetModel;
use transcribe_rs::onnx::sense_voice::SenseVoiceModel;
use transcribe_rs::{SpeechModel, TranscribeOptions};

use crate::config::{EngineBackend, EngineConfig, MoonshineVariant, ParakeetQuantization};
use crate::engine::{TranscribeInput, TranscriptionEngine, load_wav_pcm_f32};

/// Pluggable ONNX Runtime engine supporting Parakeet, Moonshine, and SenseVoice.
pub struct OnnxEngine {
    config: EngineConfig,
    model: Mutex<Option<Box<dyn SpeechModel + Send>>>,
}

impl OnnxEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self {
            config,
            model: Mutex::new(None),
        }
    }

    fn load_model(&self) -> Result<Box<dyn SpeechModel + Send>> {
        let dir = &self.config.model_path;
        if !dir.exists() {
            bail!(
                "ONNX model directory not found at {}. Download the model files for `{:?}` or update `engine.model_path` in ~/.config/voice-input/config.toml.",
                dir.display(),
                self.config.backend
            );
        }

        let quant = match self.config.parakeet_quantization {
            ParakeetQuantization::Int8 => Quantization::Int8,
            ParakeetQuantization::Fp32 => Quantization::FP32,
        };

        let boxed: Box<dyn SpeechModel + Send> = match self.config.backend {
            EngineBackend::Parakeet => Box::new(
                ParakeetModel::load(dir, &quant)
                    .with_context(|| format!("Failed to load Parakeet model from {}", dir.display()))?,
            ),
            EngineBackend::Moonshine => {
                let variant = match self.config.moonshine_variant {
                    MoonshineVariant::Tiny => TrMoonshineVariant::Tiny,
                    MoonshineVariant::Base => TrMoonshineVariant::Base,
                };
                Box::new(
                    MoonshineModel::load(dir, variant, &quant).with_context(|| {
                        format!("Failed to load Moonshine model from {}", dir.display())
                    })?,
                )
            }
            EngineBackend::Sensevoice => Box::new(
                SenseVoiceModel::load(dir, &quant).with_context(|| {
                    format!("Failed to load SenseVoice model from {}", dir.display())
                })?,
            ),
            other => bail!("OnnxEngine does not support backend {:?}", other),
        };

        Ok(boxed)
    }
}

impl TranscriptionEngine for OnnxEngine {
    fn backend_name(&self) -> &'static str {
        match self.config.backend {
            EngineBackend::Parakeet => "onnx-parakeet",
            EngineBackend::Moonshine => "onnx-moonshine",
            EngineBackend::Sensevoice => "onnx-sensevoice",
            _ => "onnx",
        }
    }

    fn load(&self) -> Result<()> {
        let mut guard = self.model.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        let m = self.load_model()?;
        *guard = Some(m);
        Ok(())
    }

    fn unload(&self) {
        let mut guard = self.model.lock().unwrap();
        if guard.take().is_some() {
            tracing::info!("Offloaded ONNX model ({}) from memory.", self.backend_name());
        }
    }

    fn is_loaded(&self) -> bool {
        self.model.lock().unwrap().is_some()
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

        let mut guard = self.model.lock().unwrap();
        if guard.is_none() {
            let m = self.load_model()?;
            *guard = Some(m);
        }
        let model = guard.as_mut().unwrap();

        let opts = TranscribeOptions {
            language: self
                .config
                .language
                .clone()
                .filter(|l| l != "auto"),
            translate: self.config.translate_to_english,
            ..Default::default()
        };

        let result = model
            .transcribe(samples, &opts)
            .with_context(|| format!("ONNX ({}) inference failed", self.backend_name()))?;
        Ok(result.text.trim().to_string())
    }
}
