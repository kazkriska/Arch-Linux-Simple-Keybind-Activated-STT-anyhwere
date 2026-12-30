//! Dedicated floating, resizable Transcript Dialog rendered inside the main window
//! so Hyprland never splits or tiles it away from the workbench.

use std::sync::mpsc::Sender;

use egui::{Color32, RichText, ScrollArea, TextEdit, Vec2};

use crate::gui::state::{GuiCommand, GuiState, TranscriptRenderMode, TurnPhase};
use crate::gui::theme::{GuiPalette, paint_status_dot};
use crate::gui::workbench::{build_transcript_layout_job, paint_rms_meter, trigger_record_or_stop};

pub fn show_transcript_dialog(
    ctx: &egui::Context,
    state: &mut GuiState,
    cmd_tx: &Sender<GuiCommand>,
    pal: &GuiPalette,
) {
    if !state.dialog_open {
        return;
    }

    let mut open = state.dialog_open;
    let mut should_close = false;

    egui::Window::new("Live Transcript Dialog")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_size([680.0, 440.0])
        .min_size([400.0, 260.0])
        .show(ctx, |ui| {
            // Header strip: phase badge, mode pill, elapsed clock, mini RMS meter.
            ui.horizontal_wrapped(|ui| {
                let phase_color = match state.turn_phase {
                    TurnPhase::Idle => pal.text_muted,
                    TurnPhase::LoadingModel | TurnPhase::Draining => pal.amber,
                    TurnPhase::Listening => pal.red,
                    TurnPhase::MicCheck => pal.green,
                };
                paint_status_dot(ui, phase_color, state.turn_phase.is_active());
                ui.label(
                    RichText::new(state.turn_phase.label())
                        .strong()
                        .color(phase_color),
                );
                let mins = state.elapsed_s / 60;
                let secs = state.elapsed_s % 60;
                ui.label(
                    RichText::new(format!("{mins:02}:{secs:02}"))
                        .monospace()
                        .color(pal.text_muted),
                );
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "{} | {:?}",
                        state.draft_config.engine.backend_label(),
                        state.draft_config.chunking.mode
                    ))
                    .small()
                    .color(pal.text_muted),
                );
                ui.separator();
                ui.selectable_value(
                    &mut state.render_mode,
                    TranscriptRenderMode::InGuiDirect,
                    "Direct Render (Safe)",
                );
                ui.selectable_value(
                    &mut state.render_mode,
                    TranscriptRenderMode::RealWtypeScratchpad,
                    "Real wtype",
                );
            });

            paint_rms_meter(ui, state, pal, 20.0);
            ui.add_space(6.0);

            // Rendered text canvas.
            let body_h = (ui.available_height() - 52.0).max(140.0);
            match state.render_mode {
                TranscriptRenderMode::InGuiDirect => {
                    pal.transcript_frame().show(ui, |ui| {
                        ScrollArea::vertical()
                            .id_salt("dialog_transcript_scroll")
                            .stick_to_bottom(true)
                            .min_scrolled_height(body_h)
                            .max_height(body_h)
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                if state.committed_text.is_empty() && state.draft_tail.is_empty() {
                                    ui.label(
                                        RichText::new(
                                            "Ready - press Record below to stream text directly into this dialog.",
                                        )
                                        .size(16.0)
                                        .color(pal.text_muted),
                                    );
                                } else {
                                    let job = build_transcript_layout_job(
                                        &state.committed_text,
                                        &state.draft_tail,
                                        19.0,
                                        pal,
                                    );
                                    ui.add(egui::Label::new(job).selectable(true).wrap());
                                }
                            });
                    });
                }
                TranscriptRenderMode::RealWtypeScratchpad => {
                    ui.label(
                        RichText::new(
                            "Real wtype test active - keep cursor focused in the box below while speaking.",
                        )
                        .small()
                        .color(pal.amber),
                    );
                    let resp = ui.add_sized(
                        Vec2::new(ui.available_width(), (body_h - 20.0).max(110.0)),
                        TextEdit::multiline(&mut state.scratchpad_text)
                            .font(egui::TextStyle::Body)
                            .hint_text("wtype / ydotool / dotool will type live right here..."),
                    );
                    if state.focus_scratchpad_next_frame {
                        resp.request_focus();
                        state.focus_scratchpad_next_frame = false;
                    }
                }
            }

            ui.add_space(6.0);

            // Footer controls.
            ui.horizontal(|ui| {
                let (label, color, enabled) = match state.turn_phase {
                    TurnPhase::Idle => ("Record", pal.record_btn, state.validation_error.is_none()),
                    TurnPhase::Listening | TurnPhase::MicCheck => ("Stop", pal.stop_btn, true),
                    TurnPhase::LoadingModel => ("Loading...", pal.disabled_btn, false),
                    TurnPhase::Draining => ("Finalizing...", pal.disabled_btn, false),
                };
                if ui
                    .add_enabled(
                        enabled,
                        egui::Button::new(RichText::new(label).strong().color(Color32::WHITE))
                            .fill(color)
                            .min_size(Vec2::new(84.0, 30.0)),
                    )
                    .clicked()
                {
                    trigger_record_or_stop(state, cmd_tx);
                }

                if ui.button("Copy").clicked() {
                    ctx.copy_text(state.active_display_text());
                    state.set_toast("Copied dialog transcript", false);
                }
                if ui.button("Clear").clicked() {
                    match state.render_mode {
                        TranscriptRenderMode::InGuiDirect => state.clear_transcript(),
                        TranscriptRenderMode::RealWtypeScratchpad => state.scratchpad_text.clear(),
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Close").clicked() {
                        should_close = true;
                    }
                    let word_count = state.active_display_text().split_whitespace().count();
                    if let Some(last) = &state.last_turn {
                        let rtf = if last.duration_s > 0.0 {
                            last.transcribe_s / last.duration_s
                        } else {
                            0.0
                        };
                        ui.label(
                            RichText::new(format!("{word_count} words | last RTF {rtf:.2}x"))
                                .small()
                                .color(pal.text_muted),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!("{word_count} words"))
                                .small()
                                .color(pal.text_muted),
                        );
                    }
                });
            });
        });

    state.dialog_open = open && !should_close;
}
