//! Native desktop GUI studio (`voice-input gui`) built with `eframe`/`egui` (`glow` + Wayland/X11).

pub mod backend;
pub mod config_panel;
pub mod dialog;
pub mod state;
pub mod workbench;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use egui::{Color32, CornerRadius, Key, Modifiers, RichText, Stroke, Visuals};

use crate::config::Config;
use crate::daemon::DaemonPhase;
use crate::gui::backend::BackendHandle;
use crate::gui::state::{GuiCommand, GuiEvent, GuiState};

const BG_DARK: Color32 = Color32::from_rgb(24, 24, 37);
const PANEL_BG: Color32 = Color32::from_rgb(30, 30, 46);
const GREEN: Color32 = Color32::from_rgb(166, 227, 161);
const AMBER: Color32 = Color32::from_rgb(249, 226, 175);
const RED: Color32 = Color32::from_rgb(243, 139, 168);
const MUTED: Color32 = Color32::from_rgb(166, 173, 200);

/// Launch the native `Voice Input Studio` desktop window.
pub fn run_gui(initial_config: Config, loaded_from: Option<PathBuf>) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Voice Input Studio")
            .with_app_id("voice-input-gui")
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([860.0, 560.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    eframe::run_native(
        "Voice Input Studio",
        options,
        Box::new(move |cc| {
            setup_theme(&cc.egui_ctx);
            Ok(Box::new(VoiceInputApp::new(cc, initial_config, loaded_from)))
        }),
    )
    .map_err(|err| anyhow!("GUI error: {err}"))
}

fn setup_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.window_fill = PANEL_BG;
    visuals.panel_fill = BG_DARK;
    visuals.faint_bg_color = Color32::from_rgb(38, 40, 56);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(49, 50, 68);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(69, 71, 90);
    visuals.widgets.active.bg_fill = Color32::from_rgb(88, 91, 112);
    visuals.selection.bg_fill = Color32::from_rgb(76, 108, 170);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(137, 180, 250));
    ctx.set_visuals(visuals);

    ctx.global_style_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(8.0, 4.0);
    });
}

struct VoiceInputApp {
    state: GuiState,
    cmd_tx: Sender<GuiCommand>,
    event_rx: Receiver<GuiEvent>,
    last_daemon_poll: Instant,
}

impl VoiceInputApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        initial_config: Config,
        loaded_from: Option<PathBuf>,
    ) -> Self {
        let egui_ctx = cc.egui_ctx.clone();
        let wake = Arc::new(move || egui_ctx.request_repaint());
        let handle = BackendHandle::spawn(wake);
        let state = GuiState::new(initial_config, loaded_from);

        let _ = handle.cmd_tx.send(GuiCommand::RefreshDaemonStatus {
            socket_path: state.saved_config.daemon.socket_path.clone(),
        });

        Self {
            state,
            cmd_tx: handle.cmd_tx,
            event_rx: handle.event_rx,
            last_daemon_poll: Instant::now(),
        }
    }
}

impl eframe::App for VoiceInputApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(ev) = self.event_rx.try_recv() {
            self.state.apply_event(ev);
        }

        if self.last_daemon_poll.elapsed() >= Duration::from_secs(3) {
            self.last_daemon_poll = Instant::now();
            let _ = self.cmd_tx.send(GuiCommand::RefreshDaemonStatus {
                socket_path: self.state.saved_config.daemon.socket_path.clone(),
            });
        }

        // Expire transient status toast after 4 seconds.
        if let Some((_, _, at)) = &self.state.toast
            && at.elapsed() >= Duration::from_secs(4)
        {
            self.state.toast = None;
        }

        // Keep daemon status polling and toast expiry advancing even when the pointer is idle.
        let wakeup = if self.state.toast.is_some() {
            Duration::from_secs(1)
        } else {
            Duration::from_secs(3)
        };
        ctx.request_repaint_after(wakeup);

        // Keyboard shortcuts when not typing in a text field.
        let wants_kb = ctx.egui_wants_keyboard_input();
        let (toggle_space, close_esc, save_ctrl_s) = ctx.input(|i| {
            (
                !wants_kb && i.key_pressed(Key::Space),
                i.key_pressed(Key::Escape),
                i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::S),
            )
        });

        if toggle_space {
            workbench::trigger_record_or_stop(&mut self.state, &self.cmd_tx);
        }
        if close_esc && self.state.dialog_open {
            self.state.dialog_open = false;
        }
        if save_ctrl_s
            && self.state.validation_error.is_none()
            && self.state.is_dirty()
            && let Err(err) = self.state.save_draft_to_disk()
        {
            self.state.set_toast(format!("Save failed: {err:#}"), true);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Top Header Bar.
        egui::Panel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.heading(RichText::new("Voice Input Studio").strong());
                    ui.separator();

                    // Live Daemon Status Badge.
                    match &self.state.daemon_status {
                        Some(Ok(st)) => {
                            let (dot_col, phase_lbl) = match st.state {
                                DaemonPhase::Idle => (GREEN, "Idle"),
                                DaemonPhase::Recording => (RED, "Recording"),
                                DaemonPhase::Draining => (AMBER, "Draining"),
                            };
                            let rss = st
                                .rss_kb
                                .map(|kb| format!("{:.1} MB", kb as f64 / 1024.0))
                                .unwrap_or_else(|| "?".to_string());
                            let loaded_txt = if st.model_loaded { "loaded" } else { "unloaded" };
                            ui.label(
                                RichText::new(format!(
                                    "● Daemon: {phase_lbl} ({rss}, {}, {loaded_txt})",
                                    st.engine_backend
                                ))
                                .color(dot_col),
                            );
                            if ui.small_button("Reload").clicked() {
                                let _ = self.cmd_tx.send(GuiCommand::ReloadDaemon {
                                    socket_path: self.state.saved_config.daemon.socket_path.clone(),
                                });
                            }
                            if st.model_loaded && ui.small_button("Unload").clicked() {
                                let _ = self.cmd_tx.send(GuiCommand::UnloadDaemon {
                                    socket_path: self.state.saved_config.daemon.socket_path.clone(),
                                });
                            }
                        }
                        Some(Err(_)) => {
                            ui.label(RichText::new("○ Daemon: Offline").color(MUTED));
                        }
                        None => {
                            ui.label(RichText::new("○ Daemon: Checking…").color(MUTED));
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let dialog_label = if self.state.dialog_open {
                            "Hide Dialog"
                        } else {
                            "Transcript Dialog ↗"
                        };
                        if ui.button(dialog_label).clicked() {
                            self.state.dialog_open = !self.state.dialog_open;
                        }

                        let can_save = self.state.validation_error.is_none()
                            && (self.state.is_dirty() || !self.state.config_existed_on_disk);
                        if ui
                            .add_enabled(can_save, egui::Button::new("Save & Reload Daemon"))
                            .clicked()
                        {
                            match self.state.save_draft_to_disk() {
                                Ok(()) => {
                                    let _ = self.cmd_tx.send(GuiCommand::ReloadDaemon {
                                        socket_path: self
                                            .state
                                            .saved_config
                                            .daemon
                                            .socket_path
                                            .clone(),
                                    });
                                }
                                Err(err) => {
                                    self.state.set_toast(format!("Save failed: {err:#}"), true);
                                }
                            }
                        }
                        if ui
                            .add_enabled(can_save, egui::Button::new("Save"))
                            .clicked()
                            && let Err(err) = self.state.save_draft_to_disk()
                        {
                            self.state.set_toast(format!("Save failed: {err:#}"), true);
                        }
                        if ui
                            .add_enabled(self.state.is_dirty(), egui::Button::new("Revert"))
                            .clicked()
                        {
                            self.state.revert_draft();
                        }
                    });
                });

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(self.state.config_path.display().to_string())
                            .monospace()
                            .small()
                            .color(MUTED),
                    );
                    if self.state.is_dirty() {
                        ui.label(RichText::new("● Unsaved changes").small().color(AMBER));
                    } else if !self.state.config_existed_on_disk {
                        ui.label(RichText::new("(defaults — not yet saved)").small().color(MUTED));
                    } else {
                        ui.label(RichText::new("✓ Saved").small().color(GREEN));
                    }
                });
            });

        // Bottom Status Bar.
        egui::Panel::bottom("status_bar")
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(12, 5)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let warm_txt = if self.state.warm_engine_loaded {
                        format!("Warm Engine: {} (Loaded)", self.state.warm_engine_label)
                    } else {
                        format!("Warm Engine: {} (Not loaded)", self.state.warm_engine_label)
                    };
                    ui.label(RichText::new(warm_txt).small().color(if self.state.warm_engine_loaded {
                        GREEN
                    } else {
                        MUTED
                    }));
                    if self.state.warm_engine_loaded
                        && !self.state.turn_phase.is_active()
                        && ui.small_button("Unload Model").clicked()
                    {
                        let _ = self.cmd_tx.send(GuiCommand::UnloadWarmEngine);
                    }
                    ui.separator();
                    if self.state.validation_error.is_none() {
                        ui.label(RichText::new("Config Valid ✓").small().color(GREEN));
                    } else {
                        ui.label(RichText::new("Config Invalid ✕").small().color(RED));
                    }
                    if let Some((msg, is_err, _)) = &self.state.toast {
                        ui.separator();
                        ui.label(
                            RichText::new(msg)
                                .small()
                                .color(if *is_err { RED } else { GREEN }),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Space: Record/Stop  •  Ctrl+S: Save  •  Esc: Close Dialog")
                                .small()
                                .color(MUTED),
                        );
                    });
                });
            });

        // Left Resizable Configuration Tweaker.
        egui::Panel::left("config_pane")
            .resizable(true)
            .default_size(440.0)
            .min_size(340.0)
            .max_size(620.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_DARK)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ui, |ui| {
                config_panel::show_config_panel(ui, &mut self.state, &self.cmd_tx);
            });

        // Right Flexible Live Workbench.
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG_DARK)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ui, |ui| {
                workbench::show_workbench(ui, &mut self.state, &self.cmd_tx);
            });

        // Floating Resizable Transcript Dialog.
        dialog::show_transcript_dialog(ui.ctx(), &mut self.state, &self.cmd_tx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.cmd_tx.send(GuiCommand::StopActive);
        let _ = self.cmd_tx.send(GuiCommand::Shutdown);
    }
}
