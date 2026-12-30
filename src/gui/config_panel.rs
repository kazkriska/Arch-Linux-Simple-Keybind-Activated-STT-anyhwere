//! Left-pane configuration tweaker with quick presets, validation banner + auto-fix,
//! context-aware Engine/Chunking/Output/System tabs, model discovery, and Hyprland snippets.

use std::path::PathBuf;
use std::sync::mpsc::Sender;

use egui::{
    ComboBox, CornerRadius, DragValue, Frame, Margin, RichText, ScrollArea, Slider, Stroke,
    TextEdit, Ui,
};

use crate::config::{
    AudioBackendKind, ChunkingMode, ClipboardBackend, EngineBackend, FocusGuardMode, KeybindMode,
    MoonshineVariant, NotificationBackend, ParakeetQuantization, TypingBackend,
};
use crate::gui::state::{ConfigTab, GuiCommand, GuiState, QuickPreset};
use crate::gui::theme::GuiPalette;
use crate::output::generate_hyprland_snippets;

pub fn show_config_panel(
    ui: &mut Ui,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) {
    ui.spacing_mut().item_spacing.y = 7.0;

    // 1. Quick Presets strip.
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Presets:").color(pal.text_muted).small());
        if ui.small_button("Parakeet Stream").clicked() {
            state.apply_preset(QuickPreset::ParakeetStream);
        }
        if ui.small_button("Whisper Batch").clicked() {
            state.apply_preset(QuickPreset::WhisperBatch);
        }
        if ui.small_button("Moonshine Lite").clicked() {
            state.apply_preset(QuickPreset::MoonshineLite);
        }
    });

    // 2. Inline validation banner with one-click Auto-fix.
    if let Some(err) = state.validation_error.clone() {
        Frame::new()
            .fill(pal.error_bg)
            .stroke(Stroke::new(1.0, pal.red))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Invalid config:").strong().color(pal.red));
                    ui.label(RichText::new(err).small());
                });
                if ui.small_button("Auto-fix Bounds").clicked() {
                    state.draft_config.auto_fix_bounds();
                    state.revalidate();
                    state.set_toast("Adjusted invalid bounds (unsaved draft)", false);
                }
            });
    }

    // 3. Category Tabs.
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.active_config_tab, ConfigTab::Engine, "Engine");
        ui.selectable_value(
            &mut state.active_config_tab,
            ConfigTab::Chunking,
            "Chunking",
        );
        ui.selectable_value(&mut state.active_config_tab, ConfigTab::Output, "Output");
        ui.selectable_value(&mut state.active_config_tab, ConfigTab::System, "System");
    });
    ui.separator();

    let mut changed = false;
    ScrollArea::vertical()
        .id_salt("config_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            match state.active_config_tab {
                ConfigTab::Engine => changed |= show_engine_tab(ui, state, cmd_tx, pal),
                ConfigTab::Chunking => changed |= show_chunking_tab(ui, state, cmd_tx, pal),
                ConfigTab::Output => changed |= show_output_tab(ui, state, pal),
                ConfigTab::System => changed |= show_system_tab(ui, state, cmd_tx, pal),
            }
            ui.add_space(12.0);
        });

    if changed {
        state.revalidate();
    }
}

fn show_engine_tab(
    ui: &mut Ui,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) -> bool {
    let mut changed = false;

    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("Backend & Model").strong());
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.label("Backend:");
            let prev = state.draft_config.engine.backend;
            ComboBox::from_id_salt("engine_backend")
                .selected_text(backend_label(prev))
                .show_ui(ui, |ui| {
                    for b in [
                        EngineBackend::Parakeet,
                        EngineBackend::Moonshine,
                        EngineBackend::Sensevoice,
                        EngineBackend::Whisper,
                        EngineBackend::Command,
                    ] {
                        ui.selectable_value(
                            &mut state.draft_config.engine.backend,
                            b,
                            backend_label(b),
                        );
                    }
                });
            if state.draft_config.engine.backend != prev {
                changed = true;
            }
        });

        // Discovered model presets picker.
        ui.horizontal(|ui| {
            ui.label("Models:");
            let current_path = state.draft_config.engine.model_path.clone();
            let selected_label = state
                .discovered_models
                .iter()
                .find(|m| m.path == current_path)
                .map(|m| {
                    let tag = if m.installed { "[OK]" } else { "[DL]" };
                    format!("{tag} {} ({})", m.label, m.size_hint)
                })
                .unwrap_or_else(|| "Select preset or local model...".to_string());

            let combo_w = (ui.available_width() - 105.0).max(160.0);
            let mut pick_model = None;
            ComboBox::from_id_salt("model_picker")
                .width(combo_w)
                .selected_text(selected_label)
                .show_ui(ui, |ui| {
                    for m in &state.discovered_models {
                        let tag = if m.installed { "[OK]" } else { "[DL]" };
                        let text = format!("{tag} {} ({})", m.label, m.size_hint);
                        if ui.selectable_label(m.path == current_path, text).clicked() {
                            pick_model = Some((m.backend, m.path.clone()));
                        }
                    }
                });
            if let Some((b, p)) = pick_model {
                state.draft_config.engine.backend = b;
                state.draft_config.engine.model_path = p;
                changed = true;
            }
            if ui.small_button("Rescan").clicked() {
                state.refresh_local_assets();
            }
        });

        // Download button when selected model is a missing preset.
        if let Some(m) = state
            .discovered_models
            .iter()
            .find(|m| m.path == state.draft_config.engine.model_path && !m.installed)
            .cloned()
            && let Some(preset) = m.preset_name
        {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Preset missing ({})", m.size_hint))
                        .small()
                        .color(pal.amber),
                );
                let dl_busy = state.downloading_preset.is_some();
                let btn_label = if dl_busy {
                    "Downloading..."
                } else {
                    "Download Preset"
                };
                if ui
                    .add_enabled(!dl_busy, egui::Button::new(btn_label).small())
                    .clicked()
                {
                    state.downloading_preset = Some(preset.to_string());
                    let _ = cmd_tx.send(GuiCommand::DownloadModel {
                        preset: preset.to_string(),
                        dest_dir: state.models_dir.clone(),
                    });
                }
            });
        }

        // Model path input + rfd browse button.
        let mut path_str = state
            .draft_config
            .engine
            .model_path
            .to_string_lossy()
            .into_owned();
        ui.horizontal(|ui| {
            ui.label("Path:");
            let path_w = (ui.available_width() - 95.0).max(160.0);
            if ui
                .add(TextEdit::singleline(&mut path_str).desired_width(path_w))
                .changed()
            {
                state.draft_config.engine.model_path = PathBuf::from(path_str.trim());
                changed = true;
            }
            if ui.small_button("Browse...").clicked() {
                let picked = if state.draft_config.engine.backend == EngineBackend::Whisper {
                    rfd::FileDialog::new()
                        .add_filter("GGML Whisper Model", &["bin"])
                        .pick_file()
                } else {
                    rfd::FileDialog::new().pick_folder()
                };
                if let Some(p) = picked {
                    state.draft_config.engine.model_path = p;
                    changed = true;
                }
            }
        });

        let expanded_model_path =
            crate::config::expand_tilde(&state.draft_config.engine.model_path);
        let exists = if state.draft_config.engine.backend == EngineBackend::Whisper {
            expanded_model_path.is_file()
        } else if state.draft_config.engine.backend == EngineBackend::Command {
            true
        } else {
            expanded_model_path.is_dir()
        };
        if state.draft_config.engine.backend != EngineBackend::Command {
            let (msg, col) = if exists {
                ("Model path exists on disk", pal.green)
            } else {
                ("Model path not found - download or browse", pal.amber)
            };
            ui.label(RichText::new(msg).small().color(col));
        }

        ui.separator();

        // Language & quick chips.
        let mut lang = state
            .draft_config
            .engine
            .language
            .clone()
            .unwrap_or_default();
        ui.horizontal(|ui| {
            ui.label("Language:");
            if ui
                .add(TextEdit::singleline(&mut lang).desired_width(64.0))
                .changed()
            {
                let trimmed = lang.trim();
                state.draft_config.engine.language = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
                changed = true;
            }
            for quick in ["en", "hi", "auto"] {
                if ui.small_button(quick).clicked() {
                    state.draft_config.engine.language = Some(quick.to_string());
                    changed = true;
                }
            }
        });

        ui.horizontal(|ui| {
            ui.label("Idle unload (s):");
            changed |= ui
                .add(
                    DragValue::new(&mut state.draft_config.engine.idle_unload_secs)
                        .speed(5)
                        .range(0..=3600),
                )
                .changed();
            ui.label(
                RichText::new("(0 = keep resident)")
                    .small()
                    .color(pal.text_muted),
            );
        });

        changed |= ui
            .checkbox(
                &mut state.draft_config.engine.preload_on_daemon_start,
                "Preload model on daemon startup",
            )
            .changed();
    });

    ui.add_space(6.0);

    // Backend-specific essential controls.
    pal.card_frame().show(ui, |ui| {
        match state.draft_config.engine.backend {
            EngineBackend::Whisper => {
                ui.label(RichText::new("Whisper Settings").strong());
                ui.horizontal(|ui| {
                    ui.label("Beam size:");
                    changed |= ui
                        .add(Slider::new(&mut state.draft_config.engine.beam_size, 1..=8))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("CPU threads:");
                    changed |= ui
                        .add(
                            DragValue::new(&mut state.draft_config.engine.threads)
                                .range(0..=64),
                        )
                        .changed();
                    ui.label(RichText::new("(0 = auto)").small().color(pal.text_muted));
                });
                changed |= ui
                    .checkbox(&mut state.draft_config.engine.use_gpu, "Use GPU acceleration")
                    .changed();
                let gpu_compiled = cfg!(any(
                    feature = "vulkan",
                    feature = "cuda",
                    feature = "hipblas",
                    feature = "intel-sycl"
                ));
                if !gpu_compiled && state.draft_config.engine.use_gpu {
                    ui.label(
                        RichText::new("Note: binary built without GPU feature; falls back to CPU.")
                            .small()
                            .color(pal.amber),
                    );
                }
            }
            EngineBackend::Parakeet => {
                ui.label(RichText::new("Parakeet ONNX Settings").strong());
                ui.horizontal(|ui| {
                    ui.label("Quantization:");
                    changed |= ui
                        .selectable_value(
                            &mut state.draft_config.engine.parakeet_quantization,
                            ParakeetQuantization::Int8,
                            "int8 (Fast)",
                        )
                        .changed();
                    changed |= ui
                        .selectable_value(
                            &mut state.draft_config.engine.parakeet_quantization,
                            ParakeetQuantization::Fp32,
                            "fp32",
                        )
                        .changed();
                });
            }
            EngineBackend::Moonshine => {
                ui.label(RichText::new("Moonshine ONNX Settings").strong());
                ui.horizontal(|ui| {
                    ui.label("Variant:");
                    changed |= ui
                        .selectable_value(
                            &mut state.draft_config.engine.moonshine_variant,
                            MoonshineVariant::Tiny,
                            "tiny",
                        )
                        .changed();
                    changed |= ui
                        .selectable_value(
                            &mut state.draft_config.engine.moonshine_variant,
                            MoonshineVariant::Base,
                            "base",
                        )
                        .changed();
                });
            }
            EngineBackend::Sensevoice => {
                ui.label(RichText::new("SenseVoice ONNX Settings").strong());
                ui.label(
                    RichText::new("Fast multilingual ONNX backend (en/zh/ja/ko/yue).")
                        .small()
                        .color(pal.text_muted),
                );
            }
            EngineBackend::Command => {
                ui.label(RichText::new("External Command Engine").strong());
                ui.horizontal(|ui| {
                    ui.label("Program:");
                    changed |= ui
                        .text_edit_singleline(&mut state.draft_config.engine.command.program)
                        .changed();
                });
                ui.label(
                    RichText::new("Args (one per line; supports {wav}, {model}, {language}, {prompt}):")
                        .small()
                        .color(pal.text_muted),
                );
                let mut args_joined = state.draft_config.engine.command.args.join("\n");
                if ui
                    .add(
                        TextEdit::multiline(&mut args_joined)
                            .desired_rows(4)
                            .desired_width(f32::INFINITY),
                    )
                    .changed()
                {
                    state.draft_config.engine.command.args = args_joined
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .map(ToOwned::to_owned)
                        .collect();
                    changed = true;
                }
                ui.horizontal(|ui| {
                    ui.label("Timeout (s):");
                    changed |= ui
                        .add(
                            DragValue::new(&mut state.draft_config.engine.command.timeout_secs)
                                .range(1..=600),
                        )
                        .changed();
                });
            }
        }
    });

    ui.add_space(6.0);

    // Collapsible Advanced Engine controls.
    egui::CollapsingHeader::new("Advanced Engine")
        .default_open(false)
        .show(ui, |ui| {
            let e = &mut state.draft_config.engine;
            changed |= ui
                .checkbox(&mut e.translate_to_english, "Translate non-English to English")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Temperature:");
                changed |= ui.add(Slider::new(&mut e.temperature, 0.0..=1.0)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Temp fallback inc:");
                changed |= ui
                    .add(Slider::new(&mut e.temperature_inc, 0.0..=1.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("GPU device index:");
                changed |= ui
                    .add(DragValue::new(&mut e.gpu_device).range(0..=16))
                    .changed();
            });
            changed |= ui
                .checkbox(&mut e.flash_attention, "Flash attention (Whisper)")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Audio ctx (0=full 30s):");
                changed |= ui
                    .add(DragValue::new(&mut e.audio_ctx).speed(16).range(0..=1500))
                    .changed();
            });
            changed |= ui
                .checkbox(&mut e.condition_on_previous_text, "Condition on previous text")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Prompt context words:");
                changed |= ui
                    .add(DragValue::new(&mut e.prompt_context_words).range(0..=200))
                    .changed();
            });
            let mut prefix = e.initial_prompt_prefix.clone().unwrap_or_default();
            ui.label(
                RichText::new("Initial prompt prefix (jargon/names):")
                    .small()
                    .color(pal.text_muted),
            );
            if ui
                .add(TextEdit::singleline(&mut prefix).desired_width(f32::INFINITY))
                .changed()
            {
                let t = prefix.trim();
                e.initial_prompt_prefix = if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                };
                changed = true;
            }
            changed |= ui
                .checkbox(&mut e.suppress_non_speech_tokens, "Suppress non-speech tokens")
                .changed();
        });

    changed
}

fn show_chunking_tab(
    ui: &mut Ui,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) -> bool {
    let mut changed = false;

    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("Operating Mode").strong());
        ui.horizontal(|ui| {
            changed |= ui
                .selectable_value(
                    &mut state.draft_config.chunking.mode,
                    ChunkingMode::Stream,
                    "Stream",
                )
                .changed();
            changed |= ui
                .selectable_value(
                    &mut state.draft_config.chunking.mode,
                    ChunkingMode::Batch,
                    "Batch",
                )
                .changed();
            changed |= ui
                .selectable_value(
                    &mut state.draft_config.chunking.mode,
                    ChunkingMode::Adaptive,
                    "Adaptive",
                )
                .changed();
        });
        let hint = match state.draft_config.chunking.mode {
            ChunkingMode::Stream => {
                "LocalAgreement-2 live streaming: commits agreed words every ~1s (best with Parakeet/Moonshine)."
            }
            ChunkingMode::Batch => {
                "Clean 30s-60s batching with full sentence context (best accuracy with Whisper)."
            }
            ChunkingMode::Adaptive => {
                "Demand-driven pause cuts whenever the transcription worker is idle."
            }
        };
        ui.label(RichText::new(hint).small().color(pal.text_muted));
    });

    ui.add_space(6.0);

    // Silence Gate card.
    pal.card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Silence Gate").strong());
            if !state.turn_phase.is_active() && ui.small_button("Mic Check").clicked() {
                let _ = cmd_tx.send(GuiCommand::StartMicCheck {
                    audio: state.draft_config.audio.clone(),
                    silence_rms: state.draft_config.chunking.silence_rms_threshold,
                    min_speech_ms: state.draft_config.chunking.min_speech_ms,
                });
            }
        });
        let c = &mut state.draft_config.chunking;
        ui.horizontal(|ui| {
            ui.label("RMS threshold:");
            changed |= ui
                .add(Slider::new(&mut c.silence_rms_threshold, 0.0..=2000.0).step_by(5.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label("Min speech (ms):");
            changed |= ui
                .add(Slider::new(&mut c.min_speech_ms, 0..=2000))
                .changed();
        });
        changed |= ui
            .checkbox(&mut c.silence_skip, "Skip silent chunks (prevents hallucinations)")
            .changed();
    });

    ui.add_space(6.0);

    // Mode-specific parameters.
    pal.card_frame().show(ui, |ui| {
        let c = &mut state.draft_config.chunking;
        match c.mode {
            ChunkingMode::Stream => {
                ui.label(RichText::new("Streaming (LocalAgreement-2)").strong());
                ui.horizontal(|ui| {
                    ui.label("Step interval (ms):");
                    changed |= ui
                        .add(Slider::new(&mut c.stream_step_ms, 250..=4000))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Min audio (ms):");
                    changed |= ui
                        .add(Slider::new(&mut c.stream_min_audio_ms, 200..=4000))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Pause commit (ms):");
                    changed |= ui
                        .add(Slider::new(&mut c.stream_pause_commit_ms, 200..=3000))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Max utterance (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.stream_max_utterance_secs, 3.0..=60.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Agreement passes:");
                    changed |= ui
                        .add(Slider::new(&mut c.stream_agreement_passes, 1..=4))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Holdback words:");
                    changed |= ui
                        .add(Slider::new(&mut c.stream_holdback_words, 0..=5))
                        .changed();
                });
            }
            ChunkingMode::Batch => {
                ui.label(RichText::new("Batch Limits").strong());
                ui.horizontal(|ui| {
                    ui.label("Soft chunk (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.soft_chunk_seconds, 1.0..=120.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Hard chunk (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.hard_chunk_seconds, 2.0..=180.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Silence split (ms):");
                    changed |= ui
                        .add(Slider::new(&mut c.silence_split_ms, 100..=2000))
                        .changed();
                });
            }
            ChunkingMode::Adaptive => {
                ui.label(RichText::new("Adaptive Chunking").strong());
                ui.horizontal(|ui| {
                    ui.label("Early pause (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.early_pause_seconds, 0.2..=30.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Min chunk (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.min_chunk_seconds, 0.5..=60.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Grace window (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.grace_window_seconds, 0.0..=10.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Short pause (ms):");
                    changed |= ui
                        .add(Slider::new(&mut c.short_pause_ms, 50..=1500))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Soft chunk (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.soft_chunk_seconds, 1.0..=120.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Hard chunk (s):");
                    changed |= ui
                        .add(Slider::new(&mut c.hard_chunk_seconds, 2.0..=180.0))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Silence split (ms):");
                    changed |= ui
                        .add(Slider::new(&mut c.silence_split_ms, 100..=2000))
                        .changed();
                });
                changed |= ui
                    .checkbox(&mut c.enable_dip_split, "Enable amplitude dip splitting")
                    .changed();
                if c.enable_dip_split {
                    ui.horizontal(|ui| {
                        ui.label("Dip RMS ratio:");
                        changed |= ui
                            .add(Slider::new(&mut c.dip_rms_ratio, 0.05..=0.95))
                            .changed();
                    });
                }
            }
        }
    });

    changed
}

fn show_output_tab(ui: &mut Ui, state: &mut GuiState, pal: &GuiPalette) -> bool {
    let mut changed = false;

    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("Typing Injection").strong());
        let o = &mut state.draft_config.output;
        changed |= ui
            .checkbox(&mut o.type_text, "Type text live into focused window")
            .changed();
        ui.horizontal(|ui| {
            ui.label("Typing backend:");
            let prev = o.typing_backend;
            ComboBox::from_id_salt("typing_backend")
                .selected_text(format!("{prev:?}").to_lowercase())
                .show_ui(ui, |ui| {
                    for b in [
                        TypingBackend::Wtype,
                        TypingBackend::Ydotool,
                        TypingBackend::Dotool,
                        TypingBackend::None,
                    ] {
                        ui.selectable_value(
                            &mut o.typing_backend,
                            b,
                            format!("{b:?}").to_lowercase(),
                        );
                    }
                });
            if o.typing_backend != prev {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Key delay (ms):");
            changed |= ui.add(Slider::new(&mut o.wtype_delay_ms, 0..=30)).changed();
        });
        ui.label(
            RichText::new("0 = instant dump, 6 = smooth live glide (avoids Electron dropped keys)")
                .small()
                .color(pal.text_muted),
        );
    });

    ui.add_space(6.0);

    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("Clipboard").strong());
        let o = &mut state.draft_config.output;
        changed |= ui
            .checkbox(
                &mut o.copy_to_clipboard,
                "Copy full transcript to clipboard at turn end",
            )
            .changed();
        ui.horizontal(|ui| {
            ui.label("Clipboard tool:");
            let prev = o.clipboard_backend;
            ComboBox::from_id_salt("clipboard_backend")
                .selected_text(clipboard_label(prev))
                .show_ui(ui, |ui| {
                    for b in [
                        ClipboardBackend::WlCopy,
                        ClipboardBackend::Xclip,
                        ClipboardBackend::Xsel,
                        ClipboardBackend::None,
                    ] {
                        ui.selectable_value(&mut o.clipboard_backend, b, clipboard_label(b));
                    }
                });
            if o.clipboard_backend != prev {
                changed = true;
            }
        });
        changed |= ui
            .checkbox(
                &mut o.clipboard_copy_each_batch,
                "Update clipboard after each batch",
            )
            .changed();
    });

    ui.add_space(6.0);

    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("Hyprland Integration").strong());
        let h = &mut state.draft_config.hyprland;
        changed |= ui
            .checkbox(&mut h.focus_guard, "Enable active-window focus guard")
            .changed();
        ui.horizontal(|ui| {
            ui.label("Focus guard mode:");
            let prev = h.focus_guard_mode;
            ComboBox::from_id_salt("focus_guard_mode")
                .selected_text(focus_guard_label(prev))
                .show_ui(ui, |ui| {
                    for m in [
                        FocusGuardMode::Latch,
                        FocusGuardMode::PerBatch,
                        FocusGuardMode::Off,
                    ] {
                        ui.selectable_value(&mut h.focus_guard_mode, m, focus_guard_label(m));
                    }
                });
            if h.focus_guard_mode != prev {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Keybind:");
            changed |= ui
                .add(TextEdit::singleline(&mut h.keybind).desired_width(140.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label("Keybind mode:");
            changed |= ui
                .selectable_value(&mut h.keybind_mode, KeybindMode::Toggle, "Toggle")
                .changed();
            changed |= ui
                .selectable_value(&mut h.keybind_mode, KeybindMode::Hold, "Hold (PTT)")
                .changed();
        });
    });

    ui.add_space(6.0);

    egui::CollapsingHeader::new("Hyprland Keybind Snippets")
        .default_open(false)
        .show(ui, |ui| {
            let (lua, conf) = generate_hyprland_snippets(
                &state.draft_config.hyprland,
                "~/.local/bin/voice-input",
            );
            ui.horizontal(|ui| {
                if ui.small_button("Copy Lua (HyDE)").clicked() {
                    ui.ctx().copy_text(lua.clone());
                    state.set_toast("Copied hyprland.lua snippet", false);
                }
                if ui.small_button("Copy Conf").clicked() {
                    ui.ctx().copy_text(conf.clone());
                    state.set_toast("Copied hyprland.conf snippet", false);
                }
            });
            ui.add(
                TextEdit::multiline(&mut lua.clone())
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY)
                    .desired_rows(5),
            );
            ui.add(
                TextEdit::multiline(&mut conf.clone())
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY)
                    .desired_rows(3),
            );
        });

    egui::CollapsingHeader::new("Advanced Output")
        .default_open(false)
        .show(ui, |ui| {
            let o = &mut state.draft_config.output;
            changed |= ui
                .checkbox(
                    &mut o.prepend_space_between_chunks,
                    "Prepend space between chunks",
                )
                .changed();
            changed |= ui
                .checkbox(&mut o.trailing_space, "Append trailing space")
                .changed();
            changed |= ui
                .checkbox(&mut o.trim_whitespace, "Trim whitespace")
                .changed();
            ui.label(
                RichText::new("Extra typing args (one per line):")
                    .small()
                    .color(pal.text_muted),
            );
            let mut extra = o.wtype_extra_args.join("\n");
            if ui
                .add(
                    TextEdit::multiline(&mut extra)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY),
                )
                .changed()
            {
                o.wtype_extra_args = extra
                    .lines()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                changed = true;
            }
            ui.horizontal(|ui| {
                ui.label("Typing timeout (s):");
                changed |= ui
                    .add(DragValue::new(&mut o.typing_timeout_secs).range(1..=60))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("Clipboard timeout (s):");
                changed |= ui
                    .add(DragValue::new(&mut o.clipboard_timeout_secs).range(1..=60))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("hyprctl timeout (s):");
                changed |= ui
                    .add(
                        DragValue::new(&mut state.draft_config.hyprland.hyprctl_timeout_secs)
                            .range(1..=30),
                    )
                    .changed();
            });
        });

    changed
}

fn show_system_tab(
    ui: &mut Ui,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) -> bool {
    let mut changed = false;

    egui::CollapsingHeader::new("Audio Capture")
        .default_open(true)
        .show(ui, |ui| {
            let a = &mut state.draft_config.audio;
            ui.horizontal(|ui| {
                ui.label("Backend:");
                let prev = a.backend;
                ComboBox::from_id_salt("audio_backend")
                    .selected_text(audio_backend_label(prev))
                    .show_ui(ui, |ui| {
                        for b in [
                            AudioBackendKind::Auto,
                            AudioBackendKind::PwRecord,
                            AudioBackendKind::Parecord,
                        ] {
                            ui.selectable_value(&mut a.backend, b, audio_backend_label(b));
                        }
                    });
                if a.backend != prev {
                    changed = true;
                }
            });

            ui.horizontal(|ui| {
                ui.label("Target device:");
                let mut dev = a.target_device.clone().unwrap_or_default();
                let w = (ui.available_width() - 115.0).max(120.0);
                if ui
                    .add(
                        TextEdit::singleline(&mut dev)
                            .desired_width(w)
                            .hint_text("system default"),
                    )
                    .changed()
                {
                    let t = dev.trim();
                    a.target_device = if t.is_empty() {
                        None
                    } else {
                        Some(t.to_string())
                    };
                    changed = true;
                }
                if ui.small_button("Detect Mics").clicked() {
                    let _ = cmd_tx.send(GuiCommand::DetectAudioSources);
                }
            });

            if !state.detected_audio_sources.is_empty() {
                ui.horizontal(|ui| {
                    ui.label("Detected:");
                    ComboBox::from_id_salt("detected_sources")
                        .width((ui.available_width() - 20.0).max(180.0))
                        .selected_text("Pick input device...")
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(a.target_device.is_none(), "(system default)")
                                .clicked()
                            {
                                a.target_device = None;
                                changed = true;
                            }
                            for (id, label) in &state.detected_audio_sources {
                                let selected = a.target_device.as_deref() == Some(id.as_str());
                                if ui.selectable_label(selected, label).clicked() {
                                    a.target_device = Some(id.clone());
                                    changed = true;
                                }
                            }
                        });
                });
            }

            ui.horizontal(|ui| {
                ui.label("Sample rate (Hz):");
                changed |= ui
                    .add(
                        DragValue::new(&mut a.sample_rate)
                            .speed(100)
                            .range(8000..=48000),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("Channels:");
                changed |= ui.add(DragValue::new(&mut a.channels).range(1..=2)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Read chunk (ms):");
                changed |= ui
                    .add(DragValue::new(&mut a.chunk_read_ms).range(20..=1000))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("WAV fsync (s):");
                changed |= ui
                    .add(
                        DragValue::new(&mut a.flush_interval_s)
                            .speed(0.1)
                            .range(0.1..=10.0),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("parecord latency (ms):");
                changed |= ui
                    .add(DragValue::new(&mut a.parecord_latency_ms).range(10..=500))
                    .changed();
            });
            changed |= ui
                .checkbox(
                    &mut a.keep_wav_on_success,
                    "Keep WAV files after transcription",
                )
                .changed();
        });

    egui::CollapsingHeader::new("Daemon")
        .default_open(false)
        .show(ui, |ui| {
            let d = &mut state.draft_config.daemon;
            let mut sock = d.socket_path.to_string_lossy().into_owned();
            ui.horizontal(|ui| {
                ui.label("Socket:");
                let w = (ui.available_width() - 16.0).max(160.0);
                if ui
                    .add(TextEdit::singleline(&mut sock).desired_width(w))
                    .changed()
                {
                    d.socket_path = PathBuf::from(sock.trim());
                    changed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Max turn (s, 0=unlim):");
                changed |= ui
                    .add(DragValue::new(&mut d.max_turn_seconds).range(0..=3600))
                    .changed();
            });
            changed |= ui
                .checkbox(
                    &mut d.reject_start_while_draining,
                    "Reject start while draining",
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut d.auto_recover_on_start,
                    "Auto-recover orphaned WAVs on start",
                )
                .changed();

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Orphaned crash WAVs: {}", state.orphaned_wav_count))
                        .small()
                        .color(if state.orphaned_wav_count > 0 {
                            pal.amber
                        } else {
                            pal.text_muted
                        }),
                );
                if state.orphaned_wav_count > 0 && ui.small_button("Recover Now").clicked() {
                    let _ = cmd_tx.send(GuiCommand::RecoverOrphans {
                        config: state.draft_config.clone(),
                    });
                }
            });
        });

    egui::CollapsingHeader::new("Notifications")
        .default_open(false)
        .show(ui, |ui| {
            let n = &mut state.draft_config.notifications;
            changed |= ui
                .checkbox(&mut n.enabled, "Enable desktop notifications")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Backend:");
                let prev = n.backend;
                ComboBox::from_id_salt("notif_backend")
                    .selected_text(format!("{prev:?}").to_lowercase())
                    .show_ui(ui, |ui| {
                        for b in [
                            NotificationBackend::Dbus,
                            NotificationBackend::Dunstify,
                            NotificationBackend::None,
                        ] {
                            ui.selectable_value(
                                &mut n.backend,
                                b,
                                format!("{b:?}").to_lowercase(),
                            );
                        }
                    });
                if n.backend != prev {
                    changed = true;
                }
            });
            changed |= ui
                .checkbox(&mut n.show_elapsed_clock, "Show live elapsed clock")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Clock interval (ms):");
                changed |= ui
                    .add(
                        DragValue::new(&mut n.clock_interval_ms)
                            .speed(50)
                            .range(100..=10000),
                    )
                    .changed();
            });
            changed |= ui
                .checkbox(&mut n.show_batch_updates, "Show batch updates")
                .changed();
            changed |= ui
                .checkbox(&mut n.show_preview_on_done, "Show preview on done")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Preview max chars:");
                changed |= ui
                    .add(DragValue::new(&mut n.preview_max_chars).range(20..=500))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("Done timeout (ms):");
                changed |= ui
                    .add(
                        DragValue::new(&mut n.done_timeout_ms)
                            .speed(100)
                            .range(0..=30000),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("Error timeout (ms):");
                changed |= ui
                    .add(
                        DragValue::new(&mut n.error_timeout_ms)
                            .speed(100)
                            .range(0..=30000),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("App name:");
                changed |= ui.text_edit_singleline(&mut n.app_name).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Icon:");
                changed |= ui.text_edit_singleline(&mut n.icon).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Stack tag:");
                changed |= ui.text_edit_singleline(&mut n.stack_tag).changed();
            });
        });

    egui::CollapsingHeader::new("Storage & Logging")
        .default_open(false)
        .show(ui, |ui| {
            let s = &mut state.draft_config.storage;
            let mut dir = s.state_dir.to_string_lossy().into_owned();
            ui.horizontal(|ui| {
                ui.label("State dir:");
                let w = (ui.available_width() - 16.0).max(160.0);
                if ui
                    .add(TextEdit::singleline(&mut dir).desired_width(w))
                    .changed()
                {
                    s.state_dir = PathBuf::from(dir.trim());
                    changed = true;
                }
            });
            changed |= ui
                .checkbox(
                    &mut s.verify_jsonl_before_delete,
                    "Verify session.jsonl before deleting WAV",
                )
                .changed();
            changed |= ui
                .checkbox(&mut s.write_history_log, "Write history.log")
                .changed();
            changed |= ui
                .checkbox(&mut s.remove_empty_session_dir, "Remove empty session dirs")
                .changed();
            ui.horizontal(|ui| {
                ui.label("Log level:");
                ComboBox::from_id_salt("log_level")
                    .selected_text(&s.log_level)
                    .show_ui(ui, |ui| {
                        for lvl in ["error", "warn", "info", "debug", "trace"] {
                            if ui.selectable_label(s.log_level == lvl, lvl).clicked() {
                                s.log_level = lvl.to_string();
                                changed = true;
                            }
                        }
                    });
            });
        });

    egui::CollapsingHeader::new("Raw TOML Preview")
        .default_open(false)
        .show(ui, |ui| {
            let mut preview = state
                .draft_config
                .to_toml_pretty()
                .unwrap_or_else(|e| format!("# Serialization error: {e}"));
            if ui.small_button("Copy TOML").clicked() {
                ui.ctx().copy_text(preview.clone());
                state.set_toast("Copied TOML preview", false);
            }
            ui.add(
                TextEdit::multiline(&mut preview)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY)
                    .desired_rows(14),
            );
        });

    changed
}

fn backend_label(b: EngineBackend) -> &'static str {
    match b {
        EngineBackend::Parakeet => "Parakeet ONNX",
        EngineBackend::Moonshine => "Moonshine ONNX",
        EngineBackend::Sensevoice => "SenseVoice ONNX",
        EngineBackend::Whisper => "Whisper (whisper.cpp)",
        EngineBackend::Command => "External Command",
    }
}

fn audio_backend_label(b: AudioBackendKind) -> &'static str {
    match b {
        AudioBackendKind::Auto => "auto (pw-record -> parecord)",
        AudioBackendKind::PwRecord => "pw-record",
        AudioBackendKind::Parecord => "parecord",
    }
}

fn clipboard_label(b: ClipboardBackend) -> &'static str {
    match b {
        ClipboardBackend::WlCopy => "wl-copy",
        ClipboardBackend::Xclip => "xclip",
        ClipboardBackend::Xsel => "xsel",
        ClipboardBackend::None => "none",
    }
}

fn focus_guard_label(m: FocusGuardMode) -> &'static str {
    match m {
        FocusGuardMode::Latch => "latch (pause rest of turn)",
        FocusGuardMode::PerBatch => "per_batch (resume on return)",
        FocusGuardMode::Off => "off",
    }
}
