use std::fs;
use std::path::Path;

use serde_json::Value;
use tempfile::TempDir;
use voice_input::config::{
    Config, EngineBackend, FocusGuardMode, KeybindMode, OutputConfig, TypingBackend,
};
use voice_input::engine::{TranscribeInput, build_engine};
use voice_input::output::{format_typing_payload, generate_hyprland_snippets};

#[test]
fn test_partial_toml_override_inherits_defaults() {
    let toml_str = r#"
[engine]
backend = "whisper"
beam_size = 1
idle_unload_secs = 120
use_gpu = true

[output]
wtype_delay_ms = 8
trailing_space = true

[hyprland]
keybind = "ALT + T"
keybind_mode = "hold"
focus_guard_mode = "per_batch"
"#;
    let cfg = Config::from_toml_str(toml_str).unwrap();
    assert_eq!(cfg.engine.backend, EngineBackend::Whisper);
    assert_eq!(cfg.engine.beam_size, 1);
    assert_eq!(cfg.engine.idle_unload_secs, 120);
    assert_eq!(cfg.output.wtype_delay_ms, 8);
    assert!(cfg.output.trailing_space);
    assert_eq!(cfg.hyprland.keybind, "ALT + T");
    assert_eq!(cfg.hyprland.keybind_mode, KeybindMode::Hold);
    assert_eq!(cfg.hyprland.effective_focus_guard_mode(), FocusGuardMode::PerBatch);
    // Unspecified fields retain defaults.
    assert_eq!(cfg.chunking.early_pause_seconds, 3.0);
    assert_eq!(cfg.chunking.hard_chunk_seconds, 60.0);
    assert_eq!(cfg.output.typing_backend, TypingBackend::Wtype);
}

#[test]
fn test_unknown_config_key_rejected() {
    let bad = r#"
[engine]
idle_unlaod_secs = 60
"#;
    assert!(Config::from_toml_str(bad).is_err());
}

#[test]
fn test_invalid_chunk_limits_rejected() {
    let bad = r#"
[chunking]
early_pause_seconds = 10.0
min_chunk_seconds = 5.0
"#;
    assert!(Config::from_toml_str(bad).is_err());
}

#[test]
fn test_config_file_load_from_explicit_path() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config.toml");
    fs::write(
        &cfg_path,
        "[engine]\nbeam_size = 3\n[notifications]\nenabled = false\n",
    )
    .unwrap();

    let (cfg, loaded) = Config::load(Some(&cfg_path)).unwrap();
    assert_eq!(loaded.as_deref(), Some(cfg_path.as_path()));
    assert_eq!(cfg.engine.beam_size, 3);
    assert!(!cfg.notifications.enabled);
}

#[test]
fn test_json_schema_contains_all_sections_and_descriptions() {
    let schema_str = Config::json_schema_pretty().unwrap();
    let schema: Value = serde_json::from_str(&schema_str).unwrap();
    let props = schema["properties"].as_object().unwrap();
    for section in [
        "engine",
        "audio",
        "chunking",
        "output",
        "hyprland",
        "daemon",
        "notifications",
        "storage",
    ] {
        assert!(props.contains_key(section), "missing section {section}");
    }
    let defs = schema["$defs"].as_object().unwrap();
    assert!(defs.contains_key("EngineBackend"));
    assert!(defs.contains_key("FocusGuardMode"));
    assert!(defs.contains_key("TypingBackend"));
}

#[test]
fn test_format_typing_payload_and_hyprland_snippets() {
    let mut out_cfg = OutputConfig::default();
    assert_eq!(format_typing_payload(&out_cfg, "hello", false), "hello");
    assert_eq!(format_typing_payload(&out_cfg, "world", true), " world");
    out_cfg.trailing_space = true;
    assert_eq!(format_typing_payload(&out_cfg, "world", true), " world ");

    let mut hypr = voice_input::config::HyprlandConfig::default();
    let (lua_toggle, conf_toggle) = generate_hyprland_snippets(&hypr, "~/.local/bin/voice-input");
    assert!(lua_toggle.contains("SUPER + D"));
    assert!(lua_toggle.contains("voice-input toggle"));
    assert!(conf_toggle.contains("bind = SUPER, D, exec, ~/.local/bin/voice-input toggle"));

    hypr.keybind = "ALT + T".to_string();
    hypr.keybind_mode = KeybindMode::Hold;
    let (lua_hold, conf_hold) = generate_hyprland_snippets(&hypr, "~/.local/bin/voice-input");
    assert!(lua_hold.contains("voice-input start"));
    assert!(lua_hold.contains("voice-input stop"));
    assert!(lua_hold.contains("release = true"));
    assert!(conf_hold.contains("bindr = ALT, T, exec, ~/.local/bin/voice-input stop"));
}

#[test]
fn test_command_engine_executes_template() {
    let mut cfg = Config::default();
    cfg.engine.backend = EngineBackend::Command;
    cfg.engine.command.program = "printf".to_string();
    cfg.engine.command.args = vec!["transcribed %s (%s)".to_string(), "{wav}".to_string(), "{language}".to_string()];

    let engine = build_engine(&cfg).unwrap();
    engine.load().unwrap();
    assert!(engine.is_loaded());
    let text = engine
        .transcribe(TranscribeInput {
            wav_path: Path::new("/tmp/sample.wav"),
            samples_f32: None,
            initial_prompt: None,
        })
        .unwrap();
    assert_eq!(text, "transcribed /tmp/sample.wav (en)");
    engine.unload();
    assert!(!engine.is_loaded());
}
