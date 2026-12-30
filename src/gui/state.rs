//! Headless-testable state, commands, events, and reducers for the native GUI studio.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use chrono::Local;

use crate::benchmark::{
    BenchmarkResult, BenchmarkSpec, DiscoveredModel, build_default_variants, default_models_dir,
    discover_models, model_display_name, params_summary_for,
};
use crate::config::{AudioConfig, ChunkingMode, Config, EngineBackend, MoonshineVariant, ParakeetQuantization};
use crate::daemon::DaemonStatus;
use crate::gui::theme::ThemeMode;
use crate::pipeline::TurnResult;
use crate::recovery::find_orphaned_batches;

/// Maximum RMS history points retained for live visualization.
pub const MAX_RMS_HISTORY: usize = 60;
/// Maximum recent completed turns kept in memory.
pub const MAX_TURN_HISTORY: usize = 20;
/// Maximum activity log lines retained in memory.
pub const MAX_ACTIVITY_LOG: usize = 500;

/// Left-pane configuration category tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigTab {
    Engine,
    Chunking,
    Output,
    System,
}

/// Right-pane workbench sub-views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Transcript,
    Benchmark,
    Activity,
}

/// Active phase of the in-GUI audio/STT runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnPhase {
    Idle,
    LoadingModel,
    Listening,
    Draining,
    MicCheck,
}

impl TurnPhase {
    pub fn is_active(self) -> bool {
        self != Self::Idle
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::LoadingModel => "Loading Model",
            Self::Listening => "Listening",
            Self::Draining => "Finalizing",
            Self::MicCheck => "Mic Check",
        }
    }
}

/// Where transcribed text is emitted during an in-GUI live test turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptRenderMode {
    /// Safe default: renders live committed words and tentative draft tail inside the GUI without spawning `wtype`.
    InGuiDirect,
    /// Opt-in test mode: invokes the real OS typing backend (`wtype`/`ydotool`/`dotool`) into the dialog scratchpad.
    RealWtypeScratchpad,
}

/// One-click tuning presets (applied to draft config only; does not overwrite disk until saved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickPreset {
    ParakeetStream,
    WhisperBatch,
    MoonshineLite,
}

/// Sort column for the benchmark results table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkSortColumn {
    Order,
    Label,
    LoadMs,
    SttS,
    Rtf,
    Words,
}

/// Summary row for a recent live turn inside the GUI.
#[derive(Debug, Clone)]
pub struct TurnHistoryEntry {
    pub timestamp: String,
    pub backend: String,
    pub mode: String,
    pub text: String,
    pub word_count: usize,
    pub duration_s: f64,
    pub transcribe_s: f64,
    pub rtf: f64,
    pub batches_processed: usize,
    pub batches_skipped: usize,
    pub batches_failed: usize,
}

/// Per-batch lifecycle entry displayed under the transcript box for batch/adaptive diagnostics.
#[derive(Debug, Clone)]
pub struct BatchLogItem {
    pub batch_id: usize,
    pub status: String,
    pub text: String,
    pub duration_s: f64,
    pub transcribe_s: Option<f64>,
    pub rtf: Option<f64>,
}

/// Commands dispatched from the UI thread to the background coordinator thread.
#[derive(Debug, Clone)]
pub enum GuiCommand {
    StartTurn {
        config: Config,
        render_mode: TranscriptRenderMode,
        copy_clipboard: bool,
        capture_wav_copy: Option<PathBuf>,
    },
    StopActive,
    StartMicCheck {
        audio: AudioConfig,
        silence_rms: f64,
        min_speech_ms: u64,
    },
    UnloadWarmEngine,
    RecordBenchmarkClip {
        config: Config,
        seconds: u64,
        out_wav: PathBuf,
    },
    RunBenchmarks {
        wav_path: PathBuf,
        specs: Vec<BenchmarkSpec>,
    },
    DownloadModel {
        preset: String,
        dest_dir: PathBuf,
    },
    RefreshDaemonStatus {
        socket_path: PathBuf,
    },
    ReloadDaemon {
        socket_path: PathBuf,
    },
    UnloadDaemon {
        socket_path: PathBuf,
    },
    RecoverOrphans {
        config: Config,
    },
    DetectAudioSources,
    Shutdown,
}

/// Events sent from background workers back to the UI thread.
#[derive(Debug, Clone)]
pub enum GuiEvent {
    TurnPhaseChanged(TurnPhase),
    WarmEngineState {
        loaded: bool,
        label: String,
    },
    AudioLevel {
        rms: f64,
        peak_rms: f64,
        is_speech: bool,
        silence_ms: f64,
        speech_ms: f64,
    },
    RecordingTick {
        batch_id: usize,
        batch_elapsed_s: u64,
        total_elapsed_s: u64,
    },
    BatchSealed {
        batch_id: usize,
        duration_s: f64,
        reason: String,
        has_speech: bool,
    },
    BatchTranscribing {
        batch_id: usize,
    },
    StreamUpdate {
        batch_id: usize,
        committed_delta: String,
        draft_tail: String,
        pass_ms: u64,
    },
    TypedPayload(String),
    BatchProcessed {
        batch_id: usize,
        text: String,
        transcribe_s: f64,
        rtf: f64,
    },
    BatchSkipped {
        batch_id: usize,
        duration_s: f64,
        peak_rms: f64,
    },
    BatchFailed {
        batch_id: usize,
        error: String,
    },
    TurnCompleted {
        result: TurnResult,
        wav_copy: Option<PathBuf>,
    },
    TurnFailed(String),
    MicCheckStopped(Option<String>),
    BenchmarkClipProgress {
        elapsed_s: f64,
        target_s: f64,
        rms: f64,
    },
    BenchmarkClipReady {
        wav_path: PathBuf,
        duration_s: f64,
    },
    BenchmarkProgress {
        index: usize,
        total: usize,
        label: String,
    },
    BenchmarkRowDone(BenchmarkResult),
    BenchmarkBatchDone(Option<String>),
    DownloadProgress(String),
    DownloadFinished(Result<(String, PathBuf), String>),
    DaemonStatusUpdated(Result<DaemonStatus, String>),
    DaemonActionResult(Result<String, String>),
    AudioSourcesDetected(Vec<(String, String)>),
    OrphanRecoveryDone(Result<usize, String>),
    LogLine(String),
}

/// Complete pure UI state mutated only on the UI thread via widgets or [`Self::apply_event`].
pub struct GuiState {
    pub saved_config: Config,
    pub draft_config: Config,
    pub config_path: PathBuf,
    pub config_existed_on_disk: bool,
    pub validation_error: Option<String>,

    pub active_config_tab: ConfigTab,
    pub active_right_tab: RightTab,

    pub turn_phase: TurnPhase,
    pub render_mode: TranscriptRenderMode,
    pub dialog_open: bool,
    pub auto_open_dialog: bool,
    pub in_gui_copy_clipboard: bool,
    pub focus_scratchpad_next_frame: bool,

    pub committed_text: String,
    pub draft_tail: String,
    pub scratchpad_text: String,
    pub streamed_batches: HashSet<usize>,
    pub active_stream_pass_ms: Option<u64>,

    pub rms_current: f64,
    pub rms_peak: f64,
    pub rms_is_speech: bool,
    pub rms_speech_ms: f64,
    pub rms_silence_ms: f64,
    pub rms_history: VecDeque<f64>,

    pub elapsed_s: u64,
    pub active_batch_id: usize,
    pub batch_items: Vec<BatchLogItem>,
    pub last_turn: Option<TurnResult>,
    pub turn_history: VecDeque<TurnHistoryEntry>,
    pub last_turn_wav: Option<PathBuf>,

    pub benchmark_clip_secs: u64,
    pub benchmark_wav: Option<(PathBuf, f64)>,
    pub benchmark_recording_progress: Option<(f64, f64)>,
    pub benchmark_running: bool,
    pub benchmark_status: String,
    pub benchmark_rows: Vec<BenchmarkResult>,
    pub benchmark_selected_row: Option<usize>,
    pub benchmark_sort_col: BenchmarkSortColumn,
    pub benchmark_sort_asc: bool,
    pub bench_include_draft: bool,
    pub bench_include_saved: bool,
    pub bench_include_whisper_variants: bool,
    pub bench_selected_models: Vec<PathBuf>,

    pub discovered_models: Vec<DiscoveredModel>,
    pub models_dir: PathBuf,
    pub detected_audio_sources: Vec<(String, String)>,
    pub orphaned_wav_count: usize,
    pub daemon_status: Option<Result<DaemonStatus, String>>,
    pub downloading_preset: Option<String>,

    pub activity_log: VecDeque<String>,
    pub toast: Option<(String, bool, Instant)>,

    pub warm_engine_loaded: bool,
    pub warm_engine_label: String,

    pub theme_mode: ThemeMode,
    pub ui_zoom: f32,
}

impl GuiState {
    pub fn new(initial_config: Config, loaded_from: Option<PathBuf>) -> Self {
        let config_existed_on_disk = loaded_from.is_some();
        let config_path = loaded_from.unwrap_or_else(Config::default_config_path);
        let models_dir = default_models_dir();
        let discovered_models = discover_models(&models_dir);
        let bench_selected_models: Vec<PathBuf> = discovered_models
            .iter()
            .filter(|m| m.installed)
            .map(|m| m.path.clone())
            .collect();
        let orphaned_wav_count = find_orphaned_batches(&initial_config.sessions_dir()).len();
        let validation_error = initial_config.validate().err().map(|e| format!("{e:#}"));
        let warm_engine_label = initial_config.engine.backend_label().to_string();

        Self {
            saved_config: initial_config.clone(),
            draft_config: initial_config,
            config_path,
            config_existed_on_disk,
            validation_error,
            active_config_tab: ConfigTab::Engine,
            active_right_tab: RightTab::Transcript,
            turn_phase: TurnPhase::Idle,
            render_mode: TranscriptRenderMode::InGuiDirect,
            dialog_open: false,
            auto_open_dialog: true,
            in_gui_copy_clipboard: false,
            focus_scratchpad_next_frame: false,
            committed_text: String::new(),
            draft_tail: String::new(),
            scratchpad_text: String::new(),
            streamed_batches: HashSet::new(),
            active_stream_pass_ms: None,
            rms_current: 0.0,
            rms_peak: 0.0,
            rms_is_speech: false,
            rms_speech_ms: 0.0,
            rms_silence_ms: 0.0,
            rms_history: VecDeque::with_capacity(MAX_RMS_HISTORY),
            elapsed_s: 0,
            active_batch_id: 1,
            batch_items: Vec::new(),
            last_turn: None,
            turn_history: VecDeque::with_capacity(MAX_TURN_HISTORY),
            last_turn_wav: None,
            benchmark_clip_secs: 5,
            benchmark_wav: None,
            benchmark_recording_progress: None,
            benchmark_running: false,
            benchmark_status: String::new(),
            benchmark_rows: Vec::new(),
            benchmark_selected_row: None,
            benchmark_sort_col: BenchmarkSortColumn::Order,
            benchmark_sort_asc: true,
            bench_include_draft: true,
            bench_include_saved: false,
            bench_include_whisper_variants: true,
            bench_selected_models,
            discovered_models,
            models_dir,
            detected_audio_sources: Vec::new(),
            orphaned_wav_count,
            daemon_status: None,
            downloading_preset: None,
            activity_log: VecDeque::with_capacity(MAX_ACTIVITY_LOG),
            toast: None,
            warm_engine_loaded: false,
            warm_engine_label,
            theme_mode: ThemeMode::Light,
            ui_zoom: 1.0,
        }
    }

    /// True if `draft_config` differs from `saved_config`.
    pub fn is_dirty(&self) -> bool {
        self.draft_config != self.saved_config
    }

    /// Re-run `draft_config.validate()` and cache any error message.
    pub fn revalidate(&mut self) {
        self.validation_error = self.draft_config.validate().err().map(|e| format!("{e:#}"));
    }

    /// Re-scan `~/.local/share/voice-input/models` and orphan WAV directory.
    pub fn refresh_local_assets(&mut self) {
        self.discovered_models = discover_models(&self.models_dir);
        self.orphaned_wav_count = find_orphaned_batches(&self.draft_config.sessions_dir()).len();
    }

    /// Apply a quick preset to `draft_config` without modifying disk.
    pub fn apply_preset(&mut self, preset: QuickPreset) {
        match preset {
            QuickPreset::ParakeetStream => {
                self.draft_config.engine.backend = EngineBackend::Parakeet;
                self.draft_config.engine.model_path =
                    self.models_dir.join("parakeet-tdt-0.6b-v3-int8");
                self.draft_config.engine.parakeet_quantization = ParakeetQuantization::Int8;
                self.draft_config.chunking.mode = ChunkingMode::Stream;
                self.draft_config.chunking.stream_step_ms = 1000;
                self.draft_config.chunking.stream_agreement_passes = 2;
                self.draft_config.chunking.stream_holdback_words = 1;
                self.draft_config.output.wtype_delay_ms = 6;
                self.set_toast("Applied preset: Parakeet Stream (unsaved draft)", false);
            }
            QuickPreset::WhisperBatch => {
                self.draft_config.engine.backend = EngineBackend::Whisper;
                self.draft_config.engine.model_path =
                    self.models_dir.join("ggml-small-q8_0.bin");
                self.draft_config.engine.beam_size = 5;
                self.draft_config.engine.use_gpu = false;
                self.draft_config.chunking.mode = ChunkingMode::Batch;
                self.draft_config.chunking.soft_chunk_seconds = 30.0;
                self.draft_config.chunking.hard_chunk_seconds = 60.0;
                self.draft_config.output.wtype_delay_ms = 4;
                self.set_toast("Applied preset: Whisper Batch (unsaved draft)", false);
            }
            QuickPreset::MoonshineLite => {
                self.draft_config.engine.backend = EngineBackend::Moonshine;
                self.draft_config.engine.model_path = self.models_dir.join("moonshine-base");
                self.draft_config.engine.moonshine_variant = MoonshineVariant::Base;
                self.draft_config.chunking.mode = ChunkingMode::Stream;
                self.draft_config.chunking.stream_step_ms = 800;
                self.draft_config.chunking.stream_agreement_passes = 2;
                self.draft_config.output.wtype_delay_ms = 6;
                self.set_toast("Applied preset: Moonshine Lite (unsaved draft)", false);
            }
        }
        self.revalidate();
    }

    /// Discard unsaved edits and restore `saved_config`.
    pub fn revert_draft(&mut self) {
        self.draft_config = self.saved_config.clone();
        self.revalidate();
        self.set_toast("Reverted unsaved changes", false);
    }

    /// Atomically validate and persist `draft_config` to `config_path`.
    pub fn save_draft_to_disk(&mut self) -> Result<()> {
        self.draft_config.save_to_path(&self.config_path)?;
        self.saved_config = self.draft_config.clone();
        self.config_existed_on_disk = true;
        self.validation_error = None;
        self.push_log(format!("Saved config to {}", self.config_path.display()));
        self.set_toast(format!("Saved {}", self.config_path.display()), false);
        Ok(())
    }

    /// Clear rendered transcript text and batch telemetry before/between turns.
    pub fn clear_transcript(&mut self) {
        self.committed_text.clear();
        self.draft_tail.clear();
        self.streamed_batches.clear();
        self.batch_items.clear();
        self.active_stream_pass_ms = None;
        self.elapsed_s = 0;
        self.active_batch_id = 1;
        self.rms_peak = 0.0;
    }

    /// Return the currently active transcript text depending on render mode.
    pub fn active_display_text(&self) -> String {
        match self.render_mode {
            TranscriptRenderMode::InGuiDirect => {
                if self.draft_tail.is_empty() {
                    self.committed_text.clone()
                } else if self.committed_text.is_empty() {
                    self.draft_tail.clone()
                } else {
                    format!("{} {}", self.committed_text, self.draft_tail)
                }
            }
            TranscriptRenderMode::RealWtypeScratchpad => self.scratchpad_text.clone(),
        }
    }

    /// Push a short transient toast notification shown in the bottom status bar.
    pub fn set_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        self.toast = Some((msg.into(), is_error, Instant::now()));
    }

    /// Append a line to the bounded activity log.
    pub fn push_log(&mut self, line: impl Into<String>) {
        let s = line.into();
        if self.activity_log.len() >= MAX_ACTIVITY_LOG {
            self.activity_log.pop_front();
        }
        self.activity_log.push_back(s);
    }

    /// Reduce one background [`GuiEvent`] into UI state.
    pub fn apply_event(&mut self, ev: GuiEvent) {
        match ev {
            GuiEvent::TurnPhaseChanged(phase) => {
                self.turn_phase = phase;
                if phase == TurnPhase::Listening && self.render_mode == TranscriptRenderMode::RealWtypeScratchpad {
                    self.focus_scratchpad_next_frame = true;
                }
            }
            GuiEvent::WarmEngineState { loaded, label } => {
                self.warm_engine_loaded = loaded;
                self.warm_engine_label = label;
            }
            GuiEvent::AudioLevel {
                rms,
                peak_rms,
                is_speech,
                silence_ms,
                speech_ms,
            } => {
                self.rms_current = rms;
                self.rms_peak = self.rms_peak.max(peak_rms);
                self.rms_is_speech = is_speech;
                self.rms_silence_ms = silence_ms;
                self.rms_speech_ms = speech_ms;
                if self.rms_history.len() >= MAX_RMS_HISTORY {
                    self.rms_history.pop_front();
                }
                self.rms_history.push_back(rms);
            }
            GuiEvent::RecordingTick {
                batch_id,
                total_elapsed_s,
                ..
            } => {
                self.active_batch_id = batch_id;
                self.elapsed_s = total_elapsed_s;
            }
            GuiEvent::BatchSealed {
                batch_id,
                duration_s,
                reason,
                has_speech,
            } => {
                let status = if has_speech {
                    format!("queued ({reason})")
                } else {
                    "silence?".to_string()
                };
                self.upsert_batch_item(batch_id, status, String::new(), duration_s, None, None);
            }
            GuiEvent::BatchTranscribing { batch_id } => {
                if let Some(item) = self.batch_items.iter_mut().find(|b| b.batch_id == batch_id) {
                    item.status = "transcribing".to_string();
                } else {
                    self.batch_items.push(BatchLogItem {
                        batch_id,
                        status: "transcribing".to_string(),
                        text: String::new(),
                        duration_s: 0.0,
                        transcribe_s: None,
                        rtf: None,
                    });
                }
            }
            GuiEvent::StreamUpdate {
                batch_id,
                committed_delta,
                draft_tail,
                pass_ms,
            } => {
                self.active_stream_pass_ms = Some(pass_ms);
                if !committed_delta.is_empty() {
                    self.streamed_batches.insert(batch_id);
                    append_spaced(&mut self.committed_text, &committed_delta);
                }
                self.draft_tail = draft_tail;
            }
            GuiEvent::TypedPayload(_) => {
                // In-GUI direct mode renders from StreamUpdate / BatchProcessed cleanly.
            }
            GuiEvent::BatchProcessed {
                batch_id,
                text,
                transcribe_s,
                rtf,
            } => {
                if !self.streamed_batches.contains(&batch_id) && !text.is_empty() {
                    append_spaced(&mut self.committed_text, &text);
                }
                let dur = if rtf > 0.0 { transcribe_s / rtf } else { 0.0 };
                self.upsert_batch_item(
                    batch_id,
                    "processed".to_string(),
                    text,
                    dur,
                    Some(transcribe_s),
                    Some(rtf),
                );
            }
            GuiEvent::BatchSkipped {
                batch_id,
                duration_s,
                ..
            } => {
                self.upsert_batch_item(
                    batch_id,
                    "skipped (silence)".to_string(),
                    String::new(),
                    duration_s,
                    None,
                    None,
                );
            }
            GuiEvent::BatchFailed { batch_id, error } => {
                self.upsert_batch_item(batch_id, format!("failed: {error}"), String::new(), 0.0, None, None);
            }
            GuiEvent::TurnCompleted { result, wav_copy } => {
                self.turn_phase = TurnPhase::Idle;
                self.draft_tail.clear();
                self.rms_current = 0.0;
                self.rms_is_speech = false;
                if !result.text.is_empty() {
                    self.committed_text = result.text.clone();
                }
                if let Some(wav) = wav_copy.filter(|p| p.is_file()) {
                    self.last_turn_wav = Some(wav);
                }
                let rtf = if result.duration_s > 0.0 {
                    result.transcribe_s / result.duration_s
                } else {
                    0.0
                };
                let entry = TurnHistoryEntry {
                    timestamp: Local::now().format("%H:%M:%S").to_string(),
                    backend: self.draft_config.engine.backend_label().to_string(),
                    mode: format!("{:?}", self.draft_config.chunking.mode).to_lowercase(),
                    text: result.text.clone(),
                    word_count: result.word_count,
                    duration_s: result.duration_s,
                    transcribe_s: result.transcribe_s,
                    rtf,
                    batches_processed: result.batches_processed,
                    batches_skipped: result.batches_skipped,
                    batches_failed: result.batches_failed,
                };
                if self.turn_history.len() >= MAX_TURN_HISTORY {
                    self.turn_history.pop_front();
                }
                self.turn_history.push_back(entry);
                self.elapsed_s = result.duration_s.floor() as u64;
                self.last_turn = Some(result);
                self.orphaned_wav_count = find_orphaned_batches(&self.draft_config.sessions_dir()).len();
            }
            GuiEvent::TurnFailed(err) => {
                self.turn_phase = TurnPhase::Idle;
                self.draft_tail.clear();
                self.rms_current = 0.0;
                self.rms_is_speech = false;
                self.push_log(format!("Turn failed: {err}"));
                self.set_toast(format!("Turn failed: {err}"), true);
            }
            GuiEvent::MicCheckStopped(maybe_err) => {
                self.turn_phase = TurnPhase::Idle;
                self.rms_current = 0.0;
                self.rms_is_speech = false;
                if let Some(err) = maybe_err {
                    self.push_log(format!("Mic check error: {err}"));
                    self.set_toast(format!("Mic check failed: {err}"), true);
                }
            }
            GuiEvent::BenchmarkClipProgress {
                elapsed_s,
                target_s,
                rms,
            } => {
                self.benchmark_recording_progress = Some((elapsed_s, target_s));
                self.rms_current = rms;
                self.rms_peak = self.rms_peak.max(rms);
                self.rms_is_speech = rms >= self.draft_config.chunking.silence_rms_threshold;
                if self.rms_history.len() >= MAX_RMS_HISTORY {
                    self.rms_history.pop_front();
                }
                self.rms_history.push_back(rms);
            }
            GuiEvent::BenchmarkClipReady {
                wav_path,
                duration_s,
            } => {
                self.benchmark_recording_progress = None;
                self.turn_phase = TurnPhase::Idle;
                self.rms_current = 0.0;
                self.rms_is_speech = false;
                self.benchmark_wav = Some((wav_path.clone(), duration_s));
                self.push_log(format!(
                    "Recorded benchmark clip ({duration_s:.2}s): {}",
                    wav_path.display()
                ));
                self.set_toast(format!("Recorded {duration_s:.1}s benchmark clip"), false);
            }
            GuiEvent::BenchmarkProgress {
                index,
                total,
                label,
            } => {
                self.benchmark_running = true;
                self.benchmark_status = format!("Running {index}/{total}: {label}...");
            }
            GuiEvent::BenchmarkRowDone(row) => {
                self.benchmark_rows.push(row);
                if self.benchmark_selected_row.is_none() {
                    self.benchmark_selected_row = Some(0);
                }
            }
            GuiEvent::BenchmarkBatchDone(maybe_err) => {
                self.benchmark_running = false;
                if let Some(err) = maybe_err {
                    self.benchmark_status = format!("Stopped: {err}");
                    self.push_log(format!("Benchmark error: {err}"));
                    self.set_toast(format!("Benchmark error: {err}"), true);
                } else {
                    self.benchmark_status =
                        format!("Done ({} result(s))", self.benchmark_rows.len());
                    self.set_toast("Benchmark suite completed", false);
                }
            }
            GuiEvent::DownloadProgress(msg) => {
                self.push_log(msg);
            }
            GuiEvent::DownloadFinished(res) => {
                self.downloading_preset = None;
                match res {
                    Ok((backend_key, path)) => {
                        self.refresh_local_assets();
                        if !self.bench_selected_models.contains(&path) {
                            self.bench_selected_models.push(path.clone());
                        }
                        self.set_toast(
                            format!("Downloaded {backend_key} model to {}", path.display()),
                            false,
                        );
                    }
                    Err(err) => {
                        self.push_log(format!("Download failed: {err}"));
                        self.set_toast(format!("Download failed: {err}"), true);
                    }
                }
            }
            GuiEvent::DaemonStatusUpdated(res) => {
                self.daemon_status = Some(res);
            }
            GuiEvent::DaemonActionResult(res) => match res {
                Ok(msg) => {
                    let clean = msg.trim().to_string();
                    self.push_log(format!("Daemon: {clean}"));
                    self.set_toast(format!("Daemon: {clean}"), clean.starts_with("error:") || clean.starts_with("busy:"));
                }
                Err(err) => {
                    self.push_log(format!("Daemon error: {err}"));
                    self.set_toast(format!("Daemon error: {err}"), true);
                }
            },
            GuiEvent::AudioSourcesDetected(sources) => {
                let count = sources.len();
                self.detected_audio_sources = sources;
                self.set_toast(format!("Detected {count} audio input source(s)"), false);
            }
            GuiEvent::OrphanRecoveryDone(res) => {
                self.orphaned_wav_count = find_orphaned_batches(&self.draft_config.sessions_dir()).len();
                match res {
                    Ok(n) => self.set_toast(format!("Recovered {n} orphaned batch(es)"), false),
                    Err(err) => self.set_toast(format!("Recovery failed: {err}"), true),
                }
            }
            GuiEvent::LogLine(line) => {
                self.push_log(line);
            }
        }
    }

    fn upsert_batch_item(
        &mut self,
        batch_id: usize,
        status: String,
        text: String,
        duration_s: f64,
        transcribe_s: Option<f64>,
        rtf: Option<f64>,
    ) {
        if let Some(item) = self.batch_items.iter_mut().find(|b| b.batch_id == batch_id) {
            item.status = status;
            if !text.is_empty() {
                item.text = text;
            }
            if duration_s > 0.0 {
                item.duration_s = duration_s;
            }
            if transcribe_s.is_some() {
                item.transcribe_s = transcribe_s;
            }
            if rtf.is_some() {
                item.rtf = rtf;
            }
        } else {
            self.batch_items.push(BatchLogItem {
                batch_id,
                status,
                text,
                duration_s,
                transcribe_s,
                rtf,
            });
        }
    }

    /// Construct deduplicated benchmark matrix specs from the active selection checkboxes.
    pub fn build_benchmark_matrix(&self) -> Vec<BenchmarkSpec> {
        let mut specs = Vec::new();
        let mut seen = HashSet::new();

        let mut push_unique = |spec: BenchmarkSpec| {
            let key = format!(
                "{:?}|{}|{}|{}|{}",
                spec.config.engine.backend,
                spec.config.engine.model_path.display(),
                spec.config.engine.beam_size,
                spec.config.engine.use_gpu,
                spec.config.engine.flash_attention
            );
            if seen.insert(key) {
                specs.push(spec);
            }
        };

        if self.bench_include_draft {
            if self.bench_include_whisper_variants && self.draft_config.engine.backend == EngineBackend::Whisper {
                for spec in build_default_variants(&self.draft_config) {
                    push_unique(spec);
                }
            } else {
                push_unique(BenchmarkSpec {
                    label: format!(
                        "Draft: {} ({})",
                        self.draft_config.engine.backend_label(),
                        model_display_name(&self.draft_config.engine.model_path)
                    ),
                    params_summary: params_summary_for(&self.draft_config),
                    config: self.draft_config.clone(),
                });
            }
        }

        if self.bench_include_saved && self.is_dirty() {
            push_unique(BenchmarkSpec {
                label: format!(
                    "Saved: {} ({})",
                    self.saved_config.engine.backend_label(),
                    model_display_name(&self.saved_config.engine.model_path)
                ),
                params_summary: params_summary_for(&self.saved_config),
                config: self.saved_config.clone(),
            });
        }

        for model in &self.discovered_models {
            if !model.installed || !self.bench_selected_models.contains(&model.path) {
                continue;
            }
            let mut cfg = self.draft_config.clone();
            cfg.engine.backend = model.backend;
            cfg.engine.model_path = model.path.clone();
            if model.backend == EngineBackend::Whisper && self.bench_include_whisper_variants {
                for spec in build_default_variants(&cfg) {
                    push_unique(BenchmarkSpec {
                        label: format!("{} - {}", model.label, spec.label),
                        ..spec
                    });
                }
            } else {
                push_unique(BenchmarkSpec {
                    label: format!("{} ({})", cfg.engine.backend_label(), model.label),
                    params_summary: params_summary_for(&cfg),
                    config: cfg,
                });
            }
        }

        specs
    }

    /// Format benchmark results as a copyable Markdown table.
    pub fn benchmark_markdown_table(&self) -> String {
        let mut out = String::from(
            "| # | Label | Params | Load (ms) | STT (s) | RTF | Words | RSS (MB) | Transcript |\n|---|---|---|---|---|---|---|---|---|\n",
        );
        for (i, r) in self.benchmark_rows.iter().enumerate() {
            let rss = r
                .rss_after_kb
                .map(|kb| format!("{:.1}", kb as f64 / 1024.0))
                .unwrap_or_else(|| "-".to_string());
            let clean_text = r.text.replace('|', "\\|").replace('\n', " ");
            out.push_str(&format!(
                "| {} | {} | {} | {} | {:.2} | {:.2}x | {} | {} | {} |\n",
                i + 1,
                r.label,
                r.params_summary,
                r.load_ms,
                r.stt_s,
                r.rtf,
                r.word_count,
                rss,
                clean_text
            ));
        }
        out
    }
}

fn append_spaced(dst: &mut String, piece: &str) {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return;
    }
    if !dst.is_empty() && !dst.ends_with(char::is_whitespace) {
        dst.push(' ');
    }
    dst.push_str(trimmed);
}
