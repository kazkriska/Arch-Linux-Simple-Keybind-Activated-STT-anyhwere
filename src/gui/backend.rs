//! Background coordinator thread, warm cached STT engine, safe `GuiOutputBackend`,
//! log forwarding sink, daemon IPC client calls, and audio source detection.

use std::io;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::benchmark::record_benchmark_wav;
use crate::config::{Config, EngineConfig, OutputConfig};
use crate::daemon::{query_daemon_status, send_client_command};
use crate::download::download_model_preset_with_log;
use crate::engine::{TranscriptionEngine, build_engine, load_wav_pcm_f32};
use crate::gui::state::{GuiCommand, GuiEvent, TranscriptRenderMode, TurnPhase};
use crate::logger::LogSink;
use crate::output::{CopyOutcome, InjectOutcome, OutputBackend, SystemOutputBackend};
use crate::pipeline::{PipelineEvent, VoiceInputPipeline};
use crate::recorder::{CaptureController, RecorderEvent, stream_mic_levels};
use crate::recovery::recover_orphaned_batches;
use crate::worker::WorkerEvent;

type WakeFn = Arc<dyn Fn() + Send + Sync>;
type CachedEngine = Arc<Mutex<Option<(EngineConfig, Arc<dyn TranscriptionEngine>)>>>;

/// Safe output backend used in `InGuiDirect` mode so tests never inject keystrokes into OS windows.
pub struct GuiOutputBackend {
    tx: Sender<GuiEvent>,
    allow_clipboard: bool,
    wake: WakeFn,
}

impl GuiOutputBackend {
    pub fn new(tx: Sender<GuiEvent>, allow_clipboard: bool, wake: WakeFn) -> Self {
        Self {
            tx,
            allow_clipboard,
            wake,
        }
    }
}

impl OutputBackend for GuiOutputBackend {
    fn active_window_address(&self, _timeout_secs: u64) -> Option<String> {
        Some("gui-direct".to_string())
    }

    fn type_payload(&self, _cfg: &OutputConfig, payload: &str) -> InjectOutcome {
        if payload.is_empty() {
            return InjectOutcome::Empty;
        }
        let _ = self.tx.send(GuiEvent::TypedPayload(payload.to_string()));
        (self.wake)();
        InjectOutcome::Ok
    }

    fn copy_clipboard(&self, cfg: &OutputConfig, text: &str) -> CopyOutcome {
        if self.allow_clipboard {
            SystemOutputBackend.copy_clipboard(cfg, text)
        } else {
            CopyOutcome::Disabled
        }
    }
}

struct GuiLogWriter {
    tx: Sender<GuiEvent>,
    wake: WakeFn,
    buf: Vec<u8>,
}

impl io::Write for GuiLogWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(data);
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line = String::from_utf8_lossy(&self.buf[..pos])
                .trim_end_matches('\r')
                .to_string();
            self.buf.drain(..=pos);
            if !line.trim().is_empty() {
                let _ = self.tx.send(GuiEvent::LogLine(line));
                (self.wake)();
            }
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            let line = String::from_utf8_lossy(&self.buf).trim().to_string();
            self.buf.clear();
            if !line.is_empty() {
                let _ = self.tx.send(GuiEvent::LogLine(line));
                (self.wake)();
            }
        }
        Ok(())
    }
}

/// Handle owning the GUI background coordinator channels.
pub struct BackendHandle {
    pub cmd_tx: Sender<GuiCommand>,
    pub event_rx: Receiver<GuiEvent>,
}

impl BackendHandle {
    pub fn spawn(wake: WakeFn) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<GuiCommand>();
        let (event_tx, event_rx) = mpsc::channel::<GuiEvent>();

        thread::Builder::new()
            .name("voice-input-gui-coord".to_string())
            .spawn(move || coordinator_loop(cmd_rx, event_tx, wake))
            .expect("failed to spawn GUI coordinator thread");

        Self { cmd_tx, event_rx }
    }
}

fn emit(tx: &Sender<GuiEvent>, wake: &WakeFn, ev: GuiEvent) {
    let _ = tx.send(ev);
    wake();
}

fn coordinator_loop(cmd_rx: Receiver<GuiCommand>, tx: Sender<GuiEvent>, wake: WakeFn) {
    let active_controller: Arc<Mutex<Option<CaptureController>>> = Arc::new(Mutex::new(None));
    let cached_engine: CachedEngine = Arc::new(Mutex::new(None));
    let audio_busy = Arc::new(AtomicBool::new(false));
    let bench_busy = Arc::new(AtomicBool::new(false));

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            GuiCommand::Shutdown => {
                if let Some(ctrl) = active_controller.lock().unwrap().take() {
                    ctrl.request_stop();
                }
                if let Some((_, eng)) = cached_engine.lock().unwrap().take() {
                    eng.unload();
                }
                break;
            }
            GuiCommand::StopActive => {
                if let Some(ctrl) = active_controller.lock().unwrap().as_ref() {
                    ctrl.request_stop();
                    emit(&tx, &wake, GuiEvent::TurnPhaseChanged(TurnPhase::Draining));
                }
            }
            GuiCommand::UnloadWarmEngine => {
                if audio_busy.load(Ordering::SeqCst) || bench_busy.load(Ordering::SeqCst) {
                    emit(
                        &tx,
                        &wake,
                        GuiEvent::LogLine("Cannot unload warm engine while busy.".to_string()),
                    );
                    continue;
                }
                let tx_u = tx.clone();
                let wake_u = wake.clone();
                let cache_u = cached_engine.clone();
                thread::spawn(move || {
                    if let Some((_, eng)) = cache_u.lock().unwrap().take() {
                        let label = eng.backend_name().to_string();
                        eng.unload();
                        emit(
                            &tx_u,
                            &wake_u,
                            GuiEvent::WarmEngineState {
                                loaded: false,
                                label,
                            },
                        );
                        emit(
                            &tx_u,
                            &wake_u,
                            GuiEvent::LogLine("Unloaded warm GUI engine from RAM.".to_string()),
                        );
                    }
                });
            }
            GuiCommand::StartTurn {
                mut config,
                render_mode,
                copy_clipboard,
                capture_wav_copy,
            } => {
                config.expand_paths();
                if audio_busy.swap(true, Ordering::SeqCst) {
                    emit(
                        &tx,
                        &wake,
                        GuiEvent::TurnFailed("Audio capture already active".to_string()),
                    );
                    continue;
                }
                let ctrl = CaptureController::new();
                *active_controller.lock().unwrap() = Some(ctrl.clone());

                // Avoid spamming desktop notifications while testing interactively in the GUI.
                config.notifications.enabled = false;
                let output: Arc<dyn OutputBackend> = match render_mode {
                    TranscriptRenderMode::InGuiDirect => {
                        config.output.type_text = true;
                        config.hyprland.focus_guard = false;
                        Arc::new(GuiOutputBackend::new(
                            tx.clone(),
                            copy_clipboard,
                            wake.clone(),
                        ))
                    }
                    TranscriptRenderMode::RealWtypeScratchpad => {
                        config.output.type_text = true;
                        Arc::new(SystemOutputBackend)
                    }
                };

                let tx_w = tx.clone();
                let wake_w = wake.clone();
                let active_w = active_controller.clone();
                let cache_w = cached_engine.clone();
                let busy_w = audio_busy.clone();

                thread::Builder::new()
                    .name("voice-input-gui-turn".to_string())
                    .spawn(move || {
                        let eng_res = get_or_build_engine(&cache_w, &config);
                        let engine = match eng_res {
                            Ok(e) => e,
                            Err(err) => {
                                *active_w.lock().unwrap() = None;
                                busy_w.store(false, Ordering::SeqCst);
                                emit(&tx_w, &wake_w, GuiEvent::TurnFailed(format!("{err:#}")));
                                return;
                            }
                        };

                        let sink: LogSink = Arc::new(Mutex::new(Box::new(GuiLogWriter {
                            tx: tx_w.clone(),
                            wake: wake_w.clone(),
                            buf: Vec::new(),
                        })));
                        let tx_ev = tx_w.clone();
                        let wake_ev = wake_w.clone();
                        let eng_label = engine.backend_name().to_string();

                        let pipeline = VoiceInputPipeline::new(config, engine.clone())
                            .with_output_backend(output)
                            .with_controller(ctrl)
                            .with_capture_wav_copy(capture_wav_copy.clone())
                            .with_log_sink(sink)
                            .with_event_callback(move |ev| {
                                if let Some(gui_ev) = map_pipeline_event(ev) {
                                    emit(&tx_ev, &wake_ev, gui_ev);
                                }
                            });

                        let res = pipeline.run_live();
                        emit(
                            &tx_w,
                            &wake_w,
                            GuiEvent::WarmEngineState {
                                loaded: engine.is_loaded(),
                                label: eng_label,
                            },
                        );
                        *active_w.lock().unwrap() = None;
                        busy_w.store(false, Ordering::SeqCst);

                        match res {
                            Ok(result) => {
                                emit(
                                    &tx_w,
                                    &wake_w,
                                    GuiEvent::TurnCompleted {
                                        result,
                                        wav_copy: capture_wav_copy,
                                    },
                                );
                            }
                            Err(err) => {
                                emit(&tx_w, &wake_w, GuiEvent::TurnFailed(format!("{err:#}")));
                            }
                        }
                    })
                    .ok();
            }
            GuiCommand::StartMicCheck {
                audio,
                silence_rms,
                min_speech_ms,
            } => {
                if audio_busy.swap(true, Ordering::SeqCst) {
                    emit(
                        &tx,
                        &wake,
                        GuiEvent::MicCheckStopped(Some("Audio capture already active".to_string())),
                    );
                    continue;
                }
                let ctrl = CaptureController::new();
                *active_controller.lock().unwrap() = Some(ctrl.clone());
                emit(&tx, &wake, GuiEvent::TurnPhaseChanged(TurnPhase::MicCheck));

                let tx_m = tx.clone();
                let wake_m = wake.clone();
                let active_m = active_controller.clone();
                let busy_m = audio_busy.clone();
                thread::Builder::new()
                    .name("voice-input-gui-mic".to_string())
                    .spawn(move || {
                        let tx_cb = tx_m.clone();
                        let wake_cb = wake_m.clone();
                        let res = stream_mic_levels(&audio, silence_rms, min_speech_ms, ctrl, move |ev| {
                            if let RecorderEvent::AudioLevel {
                                rms,
                                peak_rms,
                                is_speech,
                                silence_ms,
                                speech_ms,
                            } = ev
                            {
                                emit(
                                    &tx_cb,
                                    &wake_cb,
                                    GuiEvent::AudioLevel {
                                        rms,
                                        peak_rms,
                                        is_speech,
                                        silence_ms,
                                        speech_ms,
                                    },
                                );
                            }
                        });
                        *active_m.lock().unwrap() = None;
                        busy_m.store(false, Ordering::SeqCst);
                        emit(
                            &tx_m,
                            &wake_m,
                            GuiEvent::MicCheckStopped(res.err().map(|e| format!("{e:#}"))),
                        );
                    })
                    .ok();
            }
            GuiCommand::RecordBenchmarkClip {
                mut config,
                seconds,
                out_wav,
            } => {
                config.expand_paths();
                if audio_busy.swap(true, Ordering::SeqCst) {
                    emit(
                        &tx,
                        &wake,
                        GuiEvent::BenchmarkBatchDone(Some(
                            "Audio capture already active".to_string(),
                        )),
                    );
                    continue;
                }
                let ctrl = CaptureController::new();
                *active_controller.lock().unwrap() = Some(ctrl.clone());
                emit(&tx, &wake, GuiEvent::TurnPhaseChanged(TurnPhase::MicCheck));

                let tx_b = tx.clone();
                let wake_b = wake.clone();
                let active_b = active_controller.clone();
                let busy_b = audio_busy.clone();
                thread::Builder::new()
                    .name("voice-input-gui-rec-bench".to_string())
                    .spawn(move || {
                        let tx_cb = tx_b.clone();
                        let wake_cb = wake_b.clone();
                        let target_s = seconds as f64;
                        let on_prog = Arc::new(move |elapsed_s: f64, rms: f64| {
                            emit(
                                &tx_cb,
                                &wake_cb,
                                GuiEvent::BenchmarkClipProgress {
                                    elapsed_s,
                                    target_s,
                                    rms,
                                },
                            );
                        });
                        let res = record_benchmark_wav(
                            &config,
                            seconds,
                            &out_wav,
                            Some(ctrl),
                            Some(on_prog),
                        );
                        *active_b.lock().unwrap() = None;
                        busy_b.store(false, Ordering::SeqCst);
                        match res {
                            Ok(duration_s) => emit(
                                &tx_b,
                                &wake_b,
                                GuiEvent::BenchmarkClipReady {
                                    wav_path: out_wav,
                                    duration_s,
                                },
                            ),
                            Err(err) => emit(
                                &tx_b,
                                &wake_b,
                                GuiEvent::BenchmarkBatchDone(Some(format!(
                                    "Clip recording failed: {err:#}"
                                ))),
                            ),
                        }
                    })
                    .ok();
            }
            GuiCommand::RunBenchmarks { wav_path, specs } => {
                if bench_busy.swap(true, Ordering::SeqCst) {
                    continue;
                }
                if specs.is_empty() {
                    bench_busy.store(false, Ordering::SeqCst);
                    emit(
                        &tx,
                        &wake,
                        GuiEvent::BenchmarkBatchDone(Some("No benchmark variants selected".to_string())),
                    );
                    continue;
                }
                let tx_b = tx.clone();
                let wake_b = wake.clone();
                let busy_b = bench_busy.clone();
                thread::Builder::new()
                    .name("voice-input-gui-bench".to_string())
                    .spawn(move || {
                        let sample_rate = specs[0].config.audio.sample_rate;
                        let samples = match load_wav_pcm_f32(&wav_path, sample_rate) {
                            Ok(s) => s,
                            Err(err) => {
                                busy_b.store(false, Ordering::SeqCst);
                                emit(
                                    &tx_b,
                                    &wake_b,
                                    GuiEvent::BenchmarkBatchDone(Some(format!("{err:#}"))),
                                );
                                return;
                            }
                        };
                        let audio_s = samples.len() as f64 / sample_rate as f64;
                        let total = specs.len();
                        let mut first_err = None;
                        for (idx, mut spec) in specs.into_iter().enumerate() {
                            spec.config.expand_paths();
                            emit(
                                &tx_b,
                                &wake_b,
                                GuiEvent::BenchmarkProgress {
                                    index: idx + 1,
                                    total,
                                    label: spec.label.clone(),
                                },
                            );
                            match crate::benchmark::run_single_benchmark(
                                &spec, &wav_path, &samples, audio_s,
                            ) {
                                Ok(row) => emit(&tx_b, &wake_b, GuiEvent::BenchmarkRowDone(row)),
                                Err(err) => {
                                    let msg = format!("{}: {err:#}", spec.label);
                                    emit(&tx_b, &wake_b, GuiEvent::LogLine(format!("Benchmark failed: {msg}")));
                                    if first_err.is_none() {
                                        first_err = Some(msg);
                                    }
                                }
                            }
                        }
                        busy_b.store(false, Ordering::SeqCst);
                        emit(&tx_b, &wake_b, GuiEvent::BenchmarkBatchDone(first_err));
                    })
                    .ok();
            }
            GuiCommand::DownloadModel { preset, dest_dir } => {
                let tx_d = tx.clone();
                let wake_d = wake.clone();
                thread::Builder::new()
                    .name("voice-input-gui-dl".to_string())
                    .spawn(move || {
                        let tx_log = tx_d.clone();
                        let wake_log = wake_d.clone();
                        let res = download_model_preset_with_log(&preset, &dest_dir, |msg| {
                            emit(&tx_log, &wake_log, GuiEvent::DownloadProgress(msg.to_string()));
                        });
                        match res {
                            Ok((backend, path)) => emit(
                                &tx_d,
                                &wake_d,
                                GuiEvent::DownloadFinished(Ok((backend.to_string(), path))),
                            ),
                            Err(err) => emit(
                                &tx_d,
                                &wake_d,
                                GuiEvent::DownloadFinished(Err(format!("{err:#}"))),
                            ),
                        }
                    })
                    .ok();
            }
            GuiCommand::RefreshDaemonStatus { socket_path } => {
                let socket_path = crate::config::expand_tilde(&socket_path);
                let tx_s = tx.clone();
                let wake_s = wake.clone();
                thread::spawn(move || {
                    let res = query_daemon_status(&socket_path).map_err(|e| format!("{e:#}"));
                    emit(&tx_s, &wake_s, GuiEvent::DaemonStatusUpdated(res));
                });
            }
            GuiCommand::ReloadDaemon { socket_path } => {
                let socket_path = crate::config::expand_tilde(&socket_path);
                let tx_s = tx.clone();
                let wake_s = wake.clone();
                thread::spawn(move || {
                    let res = send_client_command(&socket_path, "reload")
                        .map_err(|e| format!("{e:#}"));
                    emit(&tx_s, &wake_s, GuiEvent::DaemonActionResult(res));
                    let st = query_daemon_status(&socket_path).map_err(|e| format!("{e:#}"));
                    emit(&tx_s, &wake_s, GuiEvent::DaemonStatusUpdated(st));
                });
            }
            GuiCommand::UnloadDaemon { socket_path } => {
                let socket_path = crate::config::expand_tilde(&socket_path);
                let tx_s = tx.clone();
                let wake_s = wake.clone();
                thread::spawn(move || {
                    let res = send_client_command(&socket_path, "unload")
                        .map_err(|e| format!("{e:#}"));
                    emit(&tx_s, &wake_s, GuiEvent::DaemonActionResult(res));
                    let st = query_daemon_status(&socket_path).map_err(|e| format!("{e:#}"));
                    emit(&tx_s, &wake_s, GuiEvent::DaemonStatusUpdated(st));
                });
            }
            GuiCommand::RecoverOrphans { mut config } => {
                config.expand_paths();
                let tx_r = tx.clone();
                let wake_r = wake.clone();
                thread::spawn(move || {
                    let res = (|| {
                        let eng = build_engine(&config)?;
                        let recovered = recover_orphaned_batches(
                            &config,
                            eng,
                            Arc::new(SystemOutputBackend),
                            None,
                        )?;
                        Ok::<usize, anyhow::Error>(recovered.len())
                    })()
                    .map_err(|e| format!("{e:#}"));
                    emit(&tx_r, &wake_r, GuiEvent::OrphanRecoveryDone(res));
                });
            }
            GuiCommand::DetectAudioSources => {
                let tx_a = tx.clone();
                let wake_a = wake.clone();
                thread::spawn(move || {
                    let sources = detect_audio_sources();
                    emit(&tx_a, &wake_a, GuiEvent::AudioSourcesDetected(sources));
                });
            }
        }
    }
}

fn engine_config_matches(a: &EngineConfig, b: &EngineConfig) -> bool {
    let mut lhs = a.clone();
    let mut rhs = b.clone();
    lhs.model_path = crate::config::expand_tilde(&lhs.model_path);
    rhs.model_path = crate::config::expand_tilde(&rhs.model_path);
    lhs.idle_unload_secs = 0;
    rhs.idle_unload_secs = 0;
    lhs.preload_on_daemon_start = false;
    rhs.preload_on_daemon_start = false;
    lhs == rhs
}

fn get_or_build_engine(
    cache: &CachedEngine,
    config: &Config,
) -> anyhow::Result<Arc<dyn TranscriptionEngine>> {
    let mut guard = cache.lock().unwrap();
    if let Some((cached_cfg, eng)) = guard.as_ref()
        && engine_config_matches(cached_cfg, &config.engine)
    {
        return Ok(eng.clone());
    }
    if let Some((_, old)) = guard.take() {
        old.unload();
    }
    let eng = build_engine(config)?;
    *guard = Some((config.engine.clone(), eng.clone()));
    Ok(eng)
}

fn map_pipeline_event(ev: PipelineEvent) -> Option<GuiEvent> {
    match ev {
        PipelineEvent::LoadingModel => Some(GuiEvent::TurnPhaseChanged(TurnPhase::LoadingModel)),
        PipelineEvent::Listening => Some(GuiEvent::TurnPhaseChanged(TurnPhase::Listening)),
        PipelineEvent::Recorder(RecorderEvent::RecordingTick {
            batch_id,
            batch_elapsed_s,
            total_elapsed_s,
        }) => Some(GuiEvent::RecordingTick {
            batch_id,
            batch_elapsed_s,
            total_elapsed_s,
        }),
        PipelineEvent::Recorder(RecorderEvent::BatchSealed {
            batch_id,
            duration_s,
            reason,
            has_speech,
            ..
        }) => Some(GuiEvent::BatchSealed {
            batch_id,
            duration_s,
            reason: reason.as_str().to_string(),
            has_speech,
        }),
        PipelineEvent::Recorder(RecorderEvent::AudioLevel {
            rms,
            peak_rms,
            is_speech,
            silence_ms,
            speech_ms,
        }) => Some(GuiEvent::AudioLevel {
            rms,
            peak_rms,
            is_speech,
            silence_ms,
            speech_ms,
        }),
        PipelineEvent::Worker(WorkerEvent::BatchTranscribing { batch_id }) => {
            Some(GuiEvent::BatchTranscribing { batch_id })
        }
        PipelineEvent::Worker(WorkerEvent::StreamUpdate {
            batch_id,
            committed_delta,
            draft_tail,
            pass_ms,
        }) => Some(GuiEvent::StreamUpdate {
            batch_id,
            committed_delta,
            draft_tail,
            pass_ms,
        }),
        PipelineEvent::Worker(WorkerEvent::BatchProcessed {
            batch_id,
            text,
            transcribe_s,
            rtf,
        }) => Some(GuiEvent::BatchProcessed {
            batch_id,
            text,
            transcribe_s,
            rtf,
        }),
        PipelineEvent::Worker(WorkerEvent::BatchSkipped {
            batch_id,
            duration_s,
            peak_rms,
        }) => Some(GuiEvent::BatchSkipped {
            batch_id,
            duration_s,
            peak_rms,
        }),
        PipelineEvent::Worker(WorkerEvent::BatchFailed { batch_id, error }) => {
            Some(GuiEvent::BatchFailed { batch_id, error })
        }
        // Emitted with wav_copy metadata after pipeline.run_live() returns.
        PipelineEvent::TurnComplete(_) => None,
    }
}

fn detect_audio_sources() -> Vec<(String, String)> {
    let mut sources = Vec::new();
    if let Ok(out) = Command::new("pactl")
        .args(["list", "short", "sources"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        for line in stdout.lines() {
            let mut cols = line.split('\t');
            let _id = cols.next();
            if let Some(name) = cols.next() {
                let name = name.trim();
                if !name.is_empty() && !name.ends_with(".monitor") {
                    sources.push((name.to_string(), name.to_string()));
                }
            }
        }
    }
    if sources.is_empty()
        && let Ok(out) = Command::new("wpctl")
            .arg("status")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut in_sources = false;
        for line in stdout.lines() {
            if line.contains("Sources:") {
                in_sources = true;
                continue;
            }
            if in_sources && (line.contains("Filters:") || line.contains("Streams:") || line.trim().is_empty() || line.starts_with("Video")) {
                if !line.trim().is_empty() && !line.contains("Sources:") {
                    in_sources = false;
                }
                continue;
            }
            if in_sources {
                let trimmed = line.trim().trim_start_matches(['│', '*', ' ']);
                if let Some((id_part, rest)) = trimmed.split_once('.') {
                    let id = id_part.trim();
                    if id.chars().all(|c| c.is_ascii_digit()) {
                        let label = rest.split('[').next().unwrap_or(rest).trim();
                        sources.push((id.to_string(), format!("{id}: {label}")));
                    }
                }
            }
        }
    }
    sources
}
