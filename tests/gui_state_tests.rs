#![cfg(feature = "gui")]

use std::sync::Arc;
use std::sync::mpsc;

use tempfile::TempDir;
use voice_input::benchmark::BenchmarkResult;
use voice_input::config::{ChunkingMode, Config, EngineBackend, OutputConfig};
use voice_input::gui::backend::GuiOutputBackend;
use voice_input::gui::state::{GuiEvent, GuiState, MAX_RMS_HISTORY, QuickPreset, TurnPhase};
use voice_input::gui::theme::{self, GuiPalette, ThemeMode};
use voice_input::output::{CopyOutcome, InjectOutcome, OutputBackend};
use voice_input::pipeline::TurnResult;

#[test]
fn test_config_save_atomic_roundtrip_and_auto_fix_bounds() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("voice-input/config.toml");

    let mut cfg = Config::default();
    cfg.engine.beam_size = 0;
    cfg.engine.temperature = 2.5;
    cfg.chunking.early_pause_seconds = 15.0;
    cfg.chunking.min_chunk_seconds = 4.0;
    cfg.chunking.soft_chunk_seconds = 90.0;
    cfg.chunking.hard_chunk_seconds = 10.0;
    assert!(cfg.validate().is_err());

    cfg.auto_fix_bounds();
    assert!(cfg.validate().is_ok());

    cfg.save_to_path(&cfg_path).unwrap();
    assert!(cfg_path.is_file());
    assert!(cfg_path.with_file_name("config.schema.json").is_file());

    let (reloaded, loaded_from) = Config::load(Some(&cfg_path)).unwrap();
    assert_eq!(loaded_from.as_deref(), Some(cfg_path.as_path()));
    assert_eq!(reloaded.engine.beam_size, 1);
    assert!((reloaded.engine.temperature - 1.0).abs() < 1e-6);
}

#[test]
fn test_gui_state_dirty_presets_revert_and_events() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config.toml");
    let wav_copy = tmp.path().join("last_turn.wav");
    std::fs::write(&wav_copy, b"RIFF").unwrap();

    let mut state = GuiState::new(Config::default(), Some(cfg_path.clone()));
    assert!(!state.is_dirty());

    state.apply_preset(QuickPreset::WhisperBatch);
    assert!(state.is_dirty());
    assert_eq!(state.draft_config.engine.backend, EngineBackend::Whisper);
    assert_eq!(state.draft_config.chunking.mode, ChunkingMode::Batch);

    state.revert_draft();
    assert!(!state.is_dirty());

    // Stream updates merge committed words and replace tentative draft tail.
    state.apply_event(GuiEvent::StreamUpdate {
        batch_id: 1,
        committed_delta: "Hello".to_string(),
        draft_tail: "world".to_string(),
        pass_ms: 120,
    });
    assert_eq!(state.committed_text, "Hello");
    assert_eq!(state.draft_tail, "world");
    assert_eq!(state.active_display_text(), "Hello world");

    state.apply_event(GuiEvent::StreamUpdate {
        batch_id: 1,
        committed_delta: "world!".to_string(),
        draft_tail: String::new(),
        pass_ms: 95,
    });
    assert_eq!(state.committed_text, "Hello world!");
    assert!(state.draft_tail.is_empty());

    // RMS history stays bounded.
    for i in 0..(MAX_RMS_HISTORY + 15) {
        state.apply_event(GuiEvent::AudioLevel {
            rms: i as f64,
            peak_rms: i as f64,
            is_speech: i > 10,
            silence_ms: 0.0,
            speech_ms: 500.0,
        });
    }
    assert_eq!(state.rms_history.len(), MAX_RMS_HISTORY);

    // Turn completion updates history, resets phase, and records reusable WAV copy.
    state.apply_event(GuiEvent::TurnPhaseChanged(TurnPhase::Listening));
    state.apply_event(GuiEvent::TurnCompleted {
        result: TurnResult {
            session_id: "s1".to_string(),
            session_dir: tmp.path().to_path_buf(),
            text: "Hello world!".to_string(),
            word_count: 2,
            duration_s: 2.0,
            batches_processed: 1,
            batches_skipped: 0,
            batches_failed: 0,
            batches_preserved: 0,
            transcribe_s: 0.2,
            copied_to_clipboard: false,
        },
        wav_copy: Some(wav_copy.clone()),
    });
    assert_eq!(state.turn_phase, TurnPhase::Idle);
    assert_eq!(state.turn_history.len(), 1);
    assert_eq!(state.last_turn_wav.as_deref(), Some(wav_copy.as_path()));

    // Benchmark rows populate Markdown export table.
    state.apply_event(GuiEvent::BenchmarkRowDone(BenchmarkResult {
        label: "Parakeet".to_string(),
        params_summary: "int8".to_string(),
        backend: "onnx-parakeet".to_string(),
        model_name: "parakeet".to_string(),
        load_ms: 420,
        stt_s: 0.35,
        audio_s: 5.0,
        rtf: 0.07,
        word_count: 10,
        rss_after_kb: Some(512 * 1024),
        text: "hello | world".to_string(),
    }));
    assert_eq!(state.benchmark_selected_row, Some(0));
    let md = state.benchmark_markdown_table();
    assert!(md.contains("| 1 | Parakeet | int8 | 420 | 0.35 | 0.07x | 10 | 512.0 | hello \\| world |"));
}

#[test]
fn test_gui_output_backend_captures_safely_without_spawning_wtype() {
    let (tx, rx) = mpsc::channel();
    let backend = GuiOutputBackend::new(tx, false, Arc::new(|| {}));
    let out_cfg = OutputConfig::default();

    assert_eq!(backend.active_window_address(1), Some("gui-direct".to_string()));
    assert_eq!(backend.type_payload(&out_cfg, "hello safe gui"), InjectOutcome::Ok);
    assert_eq!(backend.copy_clipboard(&out_cfg, "hello"), CopyOutcome::Disabled);

    match rx.try_recv().unwrap() {
        GuiEvent::TypedPayload(txt) => assert_eq!(txt, "hello safe gui"),
        other => panic!("unexpected event: {other:?}"),
    }
}

#[test]
fn test_theme_defaults_light_palette_and_font_resolution() {
    let state = GuiState::new(Config::default(), None);
    assert_eq!(state.theme_mode, ThemeMode::Light);
    assert!((state.ui_zoom - 1.0).abs() < f32::EPSILON);

    let light = GuiPalette::light();
    assert!(light.canvas_bg.r() > 200 && light.canvas_bg.g() > 200 && light.canvas_bg.b() > 200);
    assert!(
        light.text_primary.r() < 50 && light.text_primary.g() < 50 && light.text_primary.b() < 50
    );

    let font_path =
        theme::find_system_font_file(theme::sans_font_queries(), theme::sans_font_fallbacks())
            .expect("expected a readable system sans .ttf/.otf font");
    assert!(font_path.is_file());
    let ext = font_path.extension().and_then(|e| e.to_str()).unwrap_or("");
    assert!(
        ext.eq_ignore_ascii_case("ttf") || ext.eq_ignore_ascii_case("otf"),
        "unexpected font extension: {font_path:?}"
    );
}

