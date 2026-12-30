use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::Result;
use tempfile::TempDir;
use voice_input::benchmark::{
    BenchmarkSpec, build_default_variants, discover_models, run_single_benchmark_with_engine,
};
use voice_input::config::{Config, EngineBackend};
use voice_input::engine::{TranscribeInput, TranscriptionEngine, load_wav_pcm_f32};
use voice_input::recorder::StreamingWavWriter;

struct BenchMockEngine {
    loaded: AtomicBool,
    delay: Duration,
}

impl TranscriptionEngine for BenchMockEngine {
    fn backend_name(&self) -> &'static str {
        "mock-bench"
    }
    fn load(&self) -> Result<()> {
        self.loaded.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn unload(&self) {
        self.loaded.store(false, Ordering::SeqCst);
    }
    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }
    fn transcribe(&self, _input: TranscribeInput<'_>) -> Result<String> {
        std::thread::sleep(self.delay);
        Ok("benchmark test transcript".to_string())
    }
}

#[test]
fn test_run_single_benchmark_with_mock_engine() {
    let tmp = TempDir::new().unwrap();
    let wav_path = tmp.path().join("clip.wav");
    let mut writer = StreamingWavWriter::create(&wav_path, 16_000, 1, 2).unwrap();
    let pcm = vec![0u8; 16_000 * 2]; // 1.0s silence PCM
    writer.write(&pcm).unwrap();
    writer.close().unwrap();

    let samples = load_wav_pcm_f32(&wav_path, 16_000).unwrap();
    let audio_s = samples.len() as f64 / 16_000.0;
    let spec = BenchmarkSpec {
        label: "Mock Bench".to_string(),
        params_summary: "test".to_string(),
        config: Config::default(),
    };
    let engine = BenchMockEngine {
        loaded: AtomicBool::new(false),
        delay: Duration::from_millis(25),
    };

    let res = run_single_benchmark_with_engine(&spec, &engine, &wav_path, &samples, audio_s).unwrap();
    assert_eq!(res.label, "Mock Bench");
    assert_eq!(res.backend, "mock-bench");
    assert_eq!(res.text, "benchmark test transcript");
    assert_eq!(res.word_count, 3);
    assert!((res.audio_s - 1.0).abs() < 0.01);
    assert!(res.stt_s >= 0.02);
    assert!(res.rtf > 0.0);
    assert!(!engine.is_loaded(), "engine must be unloaded after benchmark");
}

#[test]
fn test_discover_models_and_default_variants() {
    let tmp = TempDir::new().unwrap();
    // Installed preset ONNX dir.
    let parakeet_dir = tmp.path().join("parakeet-tdt-0.6b-v3-int8");
    fs::create_dir_all(&parakeet_dir).unwrap();
    fs::write(parakeet_dir.join("encoder-model.int8.onnx"), b"onnx").unwrap();

    // Installed preset Whisper model.
    let whisper_bin = tmp.path().join("ggml-small-q8_0.bin");
    fs::write(&whisper_bin, b"ggml").unwrap();

    // Custom local Whisper model.
    let custom_bin = tmp.path().join("custom-my-whisper.bin");
    fs::write(&custom_bin, b"custom").unwrap();

    let found = discover_models(tmp.path());
    let parakeet = found
        .iter()
        .find(|m| m.preset_name == Some("parakeet-tdt-int8"))
        .unwrap();
    assert!(parakeet.installed);
    assert_eq!(parakeet.backend, EngineBackend::Parakeet);

    let moonshine = found
        .iter()
        .find(|m| m.preset_name == Some("moonshine-base"))
        .unwrap();
    assert!(!moonshine.installed);

    let whisper = found
        .iter()
        .find(|m| m.preset_name == Some("small-q8_0"))
        .unwrap();
    assert!(whisper.installed);

    let custom = found
        .iter()
        .find(|m| m.path == custom_bin)
        .unwrap();
    assert!(custom.installed);
    assert!(custom.preset_name.is_none());

    let mut cfg = Config::default();
    cfg.engine.backend = EngineBackend::Whisper;
    assert!(build_default_variants(&cfg).len() >= 2);

    cfg.engine.backend = EngineBackend::Parakeet;
    assert_eq!(build_default_variants(&cfg).len(), 1);
}
