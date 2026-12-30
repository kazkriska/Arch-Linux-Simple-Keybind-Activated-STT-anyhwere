//! Right-pane live workbench: pinned Turn/Mic control bar with custom-painted RMS meter,
//! always-visible Live Transcript view, reusable Benchmark Studio, and Activity Log.

use std::path::PathBuf;
use std::sync::mpsc::Sender;

use egui::text::{LayoutJob, TextFormat};
use egui::{
    Color32, CornerRadius, FontId, Grid, Pos2, Rect, RichText, ScrollArea, Sense, Stroke,
    StrokeKind, Ui, Vec2,
};

use crate::gui::state::{
    BenchmarkSortColumn, GuiCommand, GuiState, RightTab, TranscriptRenderMode, TurnPhase,
};
use crate::gui::theme::{GuiPalette, paint_status_dot};

/// Dispatch Record/Stop for the active draft config (shared with the floating Transcript Dialog).
pub fn trigger_record_or_stop(state: &mut GuiState, cmd_tx: &Sender<GuiCommand>) {
    match state.turn_phase {
        TurnPhase::Idle => {
            if state.validation_error.is_some() {
                state.set_toast("Fix config validation errors before recording", true);
                return;
            }
            if state.render_mode == TranscriptRenderMode::InGuiDirect {
                state.clear_transcript();
            } else {
                state.focus_scratchpad_next_frame = true;
                state.dialog_open = true;
            }
            if state.auto_open_dialog {
                state.dialog_open = true;
            }
            let wav_copy = Some(std::env::temp_dir().join("voice-input-gui-last-turn.wav"));
            state.turn_phase = TurnPhase::LoadingModel;
            let _ = cmd_tx.send(GuiCommand::StartTurn {
                config: state.draft_config.clone(),
                render_mode: state.render_mode,
                copy_clipboard: state.in_gui_copy_clipboard,
                capture_wav_copy: wav_copy,
            });
        }
        TurnPhase::Listening | TurnPhase::MicCheck => {
            let _ = cmd_tx.send(GuiCommand::StopActive);
        }
        TurnPhase::LoadingModel | TurnPhase::Draining => {}
    }
}

/// Render a smooth custom-painted RMS level meter with a vertical threshold marker
/// and high-contrast pill readout legible on both light and soft-dark palettes.
pub fn paint_rms_meter(ui: &mut Ui, state: &GuiState, pal: &GuiPalette, height: f32) {
    let desired = Vec2::new(ui.available_width().max(120.0), height);
    let (rect, _resp) = ui.allocate_exact_size(desired, Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    let thr = state.draft_config.chunking.silence_rms_threshold;
    let max_vis = (thr * 4.0).max(3000.0);
    let map_x = |val: f64| -> f32 {
        let norm = (val.max(0.0) / max_vis).sqrt().clamp(0.0, 1.0) as f32;
        rect.left() + norm * rect.width()
    };

    painter.rect_filled(rect, CornerRadius::same(5), pal.rms_track_bg);
    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, pal.border),
        StrokeKind::Inside,
    );

    // Current RMS fill.
    let bar_right = map_x(state.rms_current);
    if bar_right > rect.left() + 1.0 {
        let fill = if state.rms_is_speech {
            pal.rms_speech_bar
        } else if state.rms_current >= thr {
            pal.rms_debounce_bar
        } else {
            pal.rms_silence_bar
        };
        let fill_rect = Rect::from_min_max(rect.min, Pos2::new(bar_right, rect.max.y));
        painter.rect_filled(fill_rect, CornerRadius::same(5), fill);
    }

    // Peak hold tick.
    if state.rms_peak > 1.0 {
        let px = map_x(state.rms_peak);
        painter.line_segment(
            [
                Pos2::new(px, rect.top() + 2.0),
                Pos2::new(px, rect.bottom() - 2.0),
            ],
            Stroke::new(2.0, pal.rms_peak_tick),
        );
    }

    // Configured silence_rms_threshold marker.
    let tx = map_x(thr);
    painter.line_segment(
        [Pos2::new(tx, rect.top()), Pos2::new(tx, rect.bottom())],
        Stroke::new(2.0, pal.red),
    );

    // Centered numeric readout with a translucent pill backdrop for crisp legibility.
    let tag = if state.rms_is_speech {
        "SPEECH"
    } else if state.rms_current >= thr {
        "DEBOUNCE"
    } else {
        "SILENCE"
    };
    let text = format!(
        "RMS: {:.0} | Peak: {:.0} | Thr: {:.0} ({tag})",
        state.rms_current, state.rms_peak, thr
    );
    let galley = painter.layout_no_wrap(text, FontId::monospace(13.0), pal.text_primary);
    let pill_pad = Vec2::new(10.0, 2.0);
    let pill_rect = Rect::from_center_size(rect.center(), galley.size() + pill_pad * 2.0);
    painter.rect_filled(pill_rect, CornerRadius::same(4), pal.rms_text_bg);
    painter.galley(
        rect.center() - galley.size() * 0.5,
        galley,
        pal.text_primary,
    );
}

/// Build a `LayoutJob` rendering committed words cleanly followed by muted italic tentative draft tail.
pub fn build_transcript_layout_job(
    committed: &str,
    draft: &str,
    font_size: f32,
    pal: &GuiPalette,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    if !committed.is_empty() {
        job.append(
            committed,
            0.0,
            TextFormat {
                font_id: FontId::proportional(font_size),
                color: pal.text_primary,
                ..Default::default()
            },
        );
    }
    if !draft.is_empty() {
        let prefix = if committed.is_empty() { "" } else { " " };
        job.append(
            &format!("{prefix}{draft}"),
            0.0,
            TextFormat {
                font_id: FontId::proportional(font_size),
                color: pal.draft_text,
                italics: true,
                ..Default::default()
            },
        );
    }
    job
}

pub fn show_workbench(
    ui: &mut Ui,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) {
    ui.spacing_mut().item_spacing.y = 8.0;

    // 1. Pinned Live Turn & Mic Control Bar.
    pal.card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            let (btn_text, btn_color, enabled) = match state.turn_phase {
                TurnPhase::Idle => ("Record Turn", pal.record_btn, state.validation_error.is_none()),
                TurnPhase::LoadingModel => ("Loading...", pal.disabled_btn, false),
                TurnPhase::Listening => ("Stop Turn", pal.stop_btn, true),
                TurnPhase::Draining => ("Finalizing...", pal.disabled_btn, false),
                TurnPhase::MicCheck => ("Stop Mic Check", pal.stop_btn, true),
            };
            let btn = egui::Button::new(RichText::new(btn_text).strong().color(Color32::WHITE))
                .fill(btn_color)
                .min_size(Vec2::new(136.0, 32.0));
            if ui.add_enabled(enabled, btn).clicked() {
                trigger_record_or_stop(state, cmd_tx);
            }

            let mic_label = if state.turn_phase == TurnPhase::MicCheck {
                "Stop Mic Check"
            } else {
                "Mic Check"
            };
            let mic_enabled =
                state.turn_phase == TurnPhase::Idle || state.turn_phase == TurnPhase::MicCheck;
            if ui
                .add_enabled(
                    mic_enabled,
                    egui::Button::new(mic_label).min_size(Vec2::new(96.0, 32.0)),
                )
                .clicked()
            {
                if state.turn_phase == TurnPhase::MicCheck {
                    let _ = cmd_tx.send(GuiCommand::StopActive);
                } else {
                    state.rms_peak = 0.0;
                    let _ = cmd_tx.send(GuiCommand::StartMicCheck {
                        audio: state.draft_config.audio.clone(),
                        silence_rms: state.draft_config.chunking.silence_rms_threshold,
                        min_speech_ms: state.draft_config.chunking.min_speech_ms,
                    });
                }
            }

            ui.separator();
            ui.label(RichText::new("Render:").color(pal.text_muted));
            ui.selectable_value(
                &mut state.render_mode,
                TranscriptRenderMode::InGuiDirect,
                "In-GUI Safe",
            );
            ui.selectable_value(
                &mut state.render_mode,
                TranscriptRenderMode::RealWtypeScratchpad,
                "Real wtype (Dialog)",
            );
        });

        ui.add_space(4.0);
        paint_rms_meter(ui, state, pal, 26.0);
        ui.add_space(2.0);

        ui.horizontal_wrapped(|ui| {
            let phase_color = match state.turn_phase {
                TurnPhase::Idle => pal.text_muted,
                TurnPhase::LoadingModel | TurnPhase::Draining => pal.amber,
                TurnPhase::Listening => pal.red,
                TurnPhase::MicCheck => pal.green,
            };
            let mins = state.elapsed_s / 60;
            let secs = state.elapsed_s % 60;
            paint_status_dot(ui, phase_color, state.turn_phase.is_active());
            ui.label(
                RichText::new(state.turn_phase.label())
                    .strong()
                    .color(phase_color),
            );
            ui.label(
                RichText::new(format!("| {mins:02}:{secs:02}"))
                    .monospace()
                    .color(pal.text_muted),
            );
            ui.label(
                RichText::new(format!(
                    "| {} / {:?}",
                    state.draft_config.engine.backend_label(),
                    state.draft_config.chunking.mode
                ))
                .small()
                .color(pal.text_muted),
            );
            if let Some(ms) = state.active_stream_pass_ms {
                ui.label(
                    RichText::new(format!("| pass {ms}ms"))
                        .small()
                        .color(pal.draft_text),
                );
            }
            if state.render_mode == TranscriptRenderMode::InGuiDirect {
                ui.checkbox(&mut state.in_gui_copy_clipboard, "Copy to OS clipboard");
            }
        });
    });

    // 2. Workbench Sub-Tabs.
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.active_right_tab,
            RightTab::Transcript,
            "Live Transcript",
        );
        ui.selectable_value(&mut state.active_right_tab, RightTab::Benchmark, "Benchmark");
        ui.selectable_value(&mut state.active_right_tab, RightTab::Activity, "Activity");
    });
    ui.separator();

    match state.active_right_tab {
        RightTab::Transcript => show_transcript_view(ui, state, pal),
        RightTab::Benchmark => show_benchmark_view(ui, state, cmd_tx, pal),
        RightTab::Activity => show_activity_view(ui, state, pal),
    }
}

fn show_transcript_view(ui: &mut Ui, state: &mut GuiState, pal: &GuiPalette) {
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Copy").clicked() {
            ui.ctx().copy_text(state.active_display_text());
            state.set_toast("Copied transcript", false);
        }
        if ui.small_button("Clear").clicked() {
            state.clear_transcript();
        }
        let has_wav = state.last_turn_wav.as_ref().is_some_and(|p| p.is_file());
        if ui
            .add_enabled(
                has_wav,
                egui::Button::new("Send Audio to Benchmark").small(),
            )
            .clicked()
            && let Some(p) = state.last_turn_wav.clone()
        {
            let dur = crate::engine::wav_duration_seconds(&p);
            state.benchmark_wav = Some((p, dur));
            state.active_right_tab = RightTab::Benchmark;
        }
        ui.separator();
        if ui.small_button("Open Dialog").clicked() {
            state.dialog_open = true;
        }
        ui.checkbox(&mut state.auto_open_dialog, "Auto-open dialog on turn");
    });

    // Main Transcript Box.
    let available_h = (ui.available_height() - 185.0).max(170.0);
    pal.transcript_frame().show(ui, |ui| {
        ScrollArea::vertical()
            .id_salt("main_transcript_scroll")
            .stick_to_bottom(true)
            .min_scrolled_height(available_h)
            .max_height(available_h)
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                if state.render_mode == TranscriptRenderMode::RealWtypeScratchpad {
                    ui.label(
                        RichText::new(
                            "Real wtype mode active - switch focus to the Transcript Dialog scratchpad to receive live keystrokes.",
                        )
                        .small()
                        .color(pal.amber),
                    );
                    ui.add_space(6.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(&state.scratchpad_text)
                                .size(17.5)
                                .color(pal.text_primary),
                        )
                        .selectable(true),
                    );
                } else if state.committed_text.is_empty() && state.draft_tail.is_empty() {
                    ui.label(
                        RichText::new(
                            "Press Record Turn (or Space) to test your unsaved draft config live.\nCommitted words render here; tentative LocalAgreement-2 drafts appear in teal italics.",
                        )
                        .size(15.5)
                        .color(pal.text_muted),
                    );
                } else {
                    let job = build_transcript_layout_job(
                        &state.committed_text,
                        &state.draft_tail,
                        17.5,
                        pal,
                    );
                    ui.add(egui::Label::new(job).selectable(true).wrap());
                }
            });
    });

    // Per-batch chips (useful in Batch / Adaptive / long multi-utterance turns).
    if !state.batch_items.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Batches:").small().color(pal.text_muted));
            for b in &state.batch_items {
                let extra = match (b.transcribe_s, b.rtf) {
                    (Some(ts), Some(rtf)) => format!(" {ts:.2}s ({rtf:.2}x)"),
                    _ => String::new(),
                };
                let color = if b.status.starts_with("failed") {
                    pal.red
                } else if b.status.starts_with("skipped") {
                    pal.text_muted
                } else if b.status == "processed" {
                    pal.green
                } else {
                    pal.amber
                };
                ui.label(
                    RichText::new(format!("[#{} {}{extra}]", b.batch_id, b.status))
                        .monospace()
                        .small()
                        .color(color),
                );
            }
        });
    }

    // Last turn telemetry strip.
    pal.card_frame().show(ui, |ui| {
        if let Some(t) = &state.last_turn {
            let rtf = if t.duration_s > 0.0 {
                t.transcribe_s / t.duration_s
            } else {
                0.0
            };
            let color = rtf_color(rtf, pal);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Words: {}", t.word_count)).strong());
                ui.separator();
                ui.label(format!("Rec: {:.2}s", t.duration_s));
                ui.separator();
                ui.label(format!("STT: {:.2}s", t.transcribe_s));
                ui.separator();
                ui.label(RichText::new(format!("RTF: {rtf:.2}x")).strong().color(color));
                ui.separator();
                ui.label(format!(
                    "Batches: {} ok / {} silent / {} fail",
                    t.batches_processed, t.batches_skipped, t.batches_failed
                ));
            });
        } else {
            ui.label(
                RichText::new("No completed turn yet in this session.")
                    .small()
                    .color(pal.text_muted),
            );
        }
    });

    // Recent turns history.
    egui::CollapsingHeader::new(format!("Recent Turns History ({})", state.turn_history.len()))
        .default_open(false)
        .show(ui, |ui| {
            let mut copy_item: Option<String> = None;
            let mut load_item: Option<String> = None;
            ScrollArea::vertical()
                .id_salt("history_scroll")
                .max_height(180.0)
                .show(ui, |ui| {
                    for entry in state.turn_history.iter().rev() {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "[{}] {} ({}) {:.2}x | {}w:",
                                    entry.timestamp,
                                    entry.backend,
                                    entry.mode,
                                    entry.rtf,
                                    entry.word_count
                                ))
                                .monospace()
                                .small()
                                .color(pal.text_muted),
                            );
                            if ui.small_button("Copy").clicked() {
                                copy_item = Some(entry.text.clone());
                            }
                            if ui.small_button("Show").clicked() {
                                load_item = Some(entry.text.clone());
                            }
                        });
                        let preview = crate::notify::truncate_preview(&entry.text, 140);
                        ui.label(RichText::new(preview).small());
                        ui.separator();
                    }
                });
            if let Some(txt) = copy_item {
                ui.ctx().copy_text(txt);
                state.set_toast("Copied turn transcript", false);
            }
            if let Some(txt) = load_item {
                state.committed_text = txt;
                state.draft_tail.clear();
            }
        });
}

fn show_benchmark_view(
    ui: &mut Ui,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) {
    // 1. Audio Clip Source Card.
    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("1. Benchmark Audio Clip").strong());
        ui.horizontal_wrapped(|ui| {
            ui.label("Duration:");
            for secs in [3u64, 5, 10] {
                ui.selectable_value(&mut state.benchmark_clip_secs, secs, format!("{secs}s"));
            }
            let recording_clip = state.benchmark_recording_progress.is_some();
            if recording_clip {
                if ui.button("Stop Clip").clicked() {
                    let _ = cmd_tx.send(GuiCommand::StopActive);
                }
            } else if ui
                .add_enabled(
                    !state.turn_phase.is_active() && !state.benchmark_running,
                    egui::Button::new(format!("Record {}s Clip", state.benchmark_clip_secs)),
                )
                .clicked()
            {
                let out_wav = std::env::temp_dir().join("voice-input-gui-bench-clip.wav");
                state.rms_peak = 0.0;
                state.benchmark_recording_progress = Some((0.0, state.benchmark_clip_secs as f64));
                let _ = cmd_tx.send(GuiCommand::RecordBenchmarkClip {
                    config: state.draft_config.clone(),
                    seconds: state.benchmark_clip_secs,
                    out_wav,
                });
            }

            if ui.button("Load WAV...").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("WAV Audio", &["wav"])
                    .pick_file()
            {
                let dur = crate::engine::wav_duration_seconds(&path);
                state.benchmark_wav = Some((path, dur));
            }

            let has_last = state.last_turn_wav.as_ref().is_some_and(|p| p.is_file());
            if ui
                .add_enabled(has_last, egui::Button::new("Use Last Live Turn"))
                .clicked()
                && let Some(p) = state.last_turn_wav.clone()
            {
                let dur = crate::engine::wav_duration_seconds(&p);
                state.benchmark_wav = Some((p, dur));
            }
        });

        if let Some((elapsed, target)) = state.benchmark_recording_progress {
            let frac = (elapsed / target.max(0.1)).clamp(0.0, 1.0) as f32;
            ui.add(
                egui::ProgressBar::new(frac)
                    .text(format!("Recording {elapsed:.1}s / {target:.0}s")),
            );
        } else if let Some((path, dur)) = &state.benchmark_wav {
            ui.label(
                RichText::new(format!("Loaded: {} ({dur:.2}s)", path.display()))
                    .small()
                    .color(pal.green),
            );
        } else {
            ui.label(
                RichText::new(
                    "No clip loaded yet - record a short clip, load a 16kHz mono WAV, or reuse your last live turn.",
                )
                .small()
                .color(pal.text_muted),
            );
        }
    });

    // 2. Matrix Selection Card.
    pal.card_frame().show(ui, |ui| {
        ui.label(RichText::new("2. Compare Engines & Configs").strong());
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut state.bench_include_draft, "Current Draft");
            ui.checkbox(&mut state.bench_include_saved, "Saved Config (if dirty)");
            ui.checkbox(
                &mut state.bench_include_whisper_variants,
                "Include Whisper beam/GPU variants",
            );
        });

        let installed: Vec<(PathBuf, String)> = state
            .discovered_models
            .iter()
            .filter(|m| m.installed)
            .map(|m| (m.path.clone(), format!("{} ({})", m.label, m.size_hint)))
            .collect();
        if !installed.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Installed models:").small().color(pal.text_muted));
                for (path, label) in installed {
                    let mut checked = state.bench_selected_models.contains(&path);
                    if ui.checkbox(&mut checked, label).changed() {
                        if checked {
                            state.bench_selected_models.push(path);
                        } else {
                            state.bench_selected_models.retain(|p| p != &path);
                        }
                    }
                }
            });
        }

        let clip_ready = state.benchmark_wav.as_ref().is_some_and(|(p, _)| p.is_file());
        let can_run = clip_ready && !state.benchmark_running && !state.turn_phase.is_active();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(can_run, egui::Button::new("Benchmark Current Draft"))
                .clicked()
                && let Some((wav_path, _)) = &state.benchmark_wav
            {
                let spec = crate::benchmark::BenchmarkSpec {
                    label: format!(
                        "Draft: {} ({})",
                        state.draft_config.engine.backend_label(),
                        crate::benchmark::model_display_name(&state.draft_config.engine.model_path)
                    ),
                    params_summary: crate::benchmark::params_summary_for(&state.draft_config),
                    config: state.draft_config.clone(),
                };
                state.benchmark_running = true;
                let _ = cmd_tx.send(GuiCommand::RunBenchmarks {
                    wav_path: wav_path.clone(),
                    specs: vec![spec],
                });
            }

            if ui
                .add_enabled(can_run, egui::Button::new("Run Comparison Matrix"))
                .clicked()
                && let Some((wav_path, _)) = &state.benchmark_wav
            {
                let specs = state.build_benchmark_matrix();
                state.benchmark_running = true;
                let _ = cmd_tx.send(GuiCommand::RunBenchmarks {
                    wav_path: wav_path.clone(),
                    specs,
                });
            }

            if !state.benchmark_status.is_empty() {
                ui.label(RichText::new(&state.benchmark_status).small().color(pal.amber));
            }
        });
    });

    // 3. Sortable Results Table.
    let mut indices: Vec<usize> = (0..state.benchmark_rows.len()).collect();
    indices.sort_by(|&a, &b| {
        let ra = &state.benchmark_rows[a];
        let rb = &state.benchmark_rows[b];
        let ord = match state.benchmark_sort_col {
            BenchmarkSortColumn::Order => a.cmp(&b),
            BenchmarkSortColumn::Label => ra.label.cmp(&rb.label),
            BenchmarkSortColumn::LoadMs => ra.load_ms.cmp(&rb.load_ms),
            BenchmarkSortColumn::SttS => ra.stt_s.total_cmp(&rb.stt_s),
            BenchmarkSortColumn::Rtf => ra.rtf.total_cmp(&rb.rtf),
            BenchmarkSortColumn::Words => ra.word_count.cmp(&rb.word_count),
        };
        if state.benchmark_sort_asc {
            ord
        } else {
            ord.reverse()
        }
    });

    pal.card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("3. Results").strong());
            if ui
                .add_enabled(
                    !state.benchmark_rows.is_empty(),
                    egui::Button::new("Copy Markdown").small(),
                )
                .clicked()
            {
                ui.ctx().copy_text(state.benchmark_markdown_table());
                state.set_toast("Copied benchmark Markdown table", false);
            }
            if ui
                .add_enabled(
                    !state.benchmark_rows.is_empty(),
                    egui::Button::new("Clear").small(),
                )
                .clicked()
            {
                state.benchmark_rows.clear();
                state.benchmark_selected_row = None;
                state.benchmark_status.clear();
            }
        });

        if state.benchmark_rows.is_empty() {
            ui.label(
                RichText::new("No benchmark results yet.")
                    .small()
                    .color(pal.text_muted),
            );
        } else {
            ScrollArea::both()
                .id_salt("bench_table_scroll")
                .max_height(220.0)
                .show(ui, |ui| {
                    Grid::new("bench_grid")
                        .striped(true)
                        .min_col_width(48.0)
                        .spacing([12.0, 5.0])
                        .show(ui, |ui| {
                            sort_header(ui, state, BenchmarkSortColumn::Order, "#");
                            sort_header(ui, state, BenchmarkSortColumn::Label, "Label");
                            ui.label(RichText::new("Params").strong().small());
                            sort_header(ui, state, BenchmarkSortColumn::LoadMs, "Load ms");
                            sort_header(ui, state, BenchmarkSortColumn::SttS, "STT s");
                            sort_header(ui, state, BenchmarkSortColumn::Rtf, "RTF");
                            sort_header(ui, state, BenchmarkSortColumn::Words, "Words");
                            ui.label(RichText::new("RSS MB").strong().small());
                            ui.label(RichText::new("Transcript").strong().small());
                            ui.end_row();

                            for idx in &indices {
                                let row = &state.benchmark_rows[*idx];
                                let selected = state.benchmark_selected_row == Some(*idx);
                                if ui.selectable_label(selected, format!("{}", idx + 1)).clicked() {
                                    state.benchmark_selected_row = Some(*idx);
                                }
                                if ui.selectable_label(selected, &row.label).clicked() {
                                    state.benchmark_selected_row = Some(*idx);
                                }
                                ui.label(
                                    RichText::new(&row.params_summary)
                                        .small()
                                        .color(pal.text_muted),
                                );
                                ui.monospace(format!("{}", row.load_ms));
                                ui.monospace(format!("{:.2}", row.stt_s));
                                ui.label(
                                    RichText::new(format!("{:.2}x", row.rtf))
                                        .monospace()
                                        .strong()
                                        .color(rtf_color(row.rtf, pal)),
                                );
                                ui.monospace(format!("{}", row.word_count));
                                let rss = row
                                    .rss_after_kb
                                    .map(|kb| format!("{:.0}", kb as f64 / 1024.0))
                                    .unwrap_or_else(|| "-".to_string());
                                ui.monospace(rss);
                                ui.label(
                                    RichText::new(crate::notify::truncate_preview(&row.text, 56))
                                        .small(),
                                );
                                ui.end_row();
                            }
                        });
                });
        }
    });

    // Selected row full transcript inspector.
    if let Some(sel_idx) = state.benchmark_selected_row
        && let Some(row) = state.benchmark_rows.get(sel_idx).cloned()
    {
        pal.card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Transcript: {}", row.label)).strong());
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(row.text.clone());
                    state.set_toast("Copied benchmark transcript", false);
                }
                if ui.small_button("Show in Dialog").clicked() {
                    state.committed_text = row.text.clone();
                    state.draft_tail.clear();
                    state.render_mode = TranscriptRenderMode::InGuiDirect;
                    state.dialog_open = true;
                }
            });
            ui.add(
                egui::Label::new(RichText::new(&row.text).size(15.5))
                    .selectable(true)
                    .wrap(),
            );
        });
    }
}

fn show_activity_view(ui: &mut Ui, state: &mut GuiState, pal: &GuiPalette) {
    ui.horizontal(|ui| {
        if ui.small_button("Copy Log").clicked() {
            let text = state
                .activity_log
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");
            ui.ctx().copy_text(text);
            state.set_toast("Copied activity log", false);
        }
        if ui.small_button("Clear").clicked() {
            state.activity_log.clear();
        }
    });
    pal.transcript_frame().show(ui, |ui| {
        ScrollArea::vertical()
            .id_salt("activity_log_scroll")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                for line in &state.activity_log {
                    ui.monospace(RichText::new(line).small().color(pal.text_primary));
                }
            });
    });
}

fn sort_header(ui: &mut Ui, state: &mut GuiState, col: BenchmarkSortColumn, label: &str) {
    let arrow = if state.benchmark_sort_col == col {
        if state.benchmark_sort_asc { " ^" } else { " v" }
    } else {
        ""
    };
    if ui.small_button(format!("{label}{arrow}")).clicked() {
        if state.benchmark_sort_col == col {
            state.benchmark_sort_asc = !state.benchmark_sort_asc;
        } else {
            state.benchmark_sort_col = col;
            state.benchmark_sort_asc = true;
        }
    }
}

fn rtf_color(rtf: f64, pal: &GuiPalette) -> Color32 {
    if rtf < 0.25 {
        pal.green
    } else if rtf < 0.80 {
        pal.amber
    } else {
        pal.red
    }
}
