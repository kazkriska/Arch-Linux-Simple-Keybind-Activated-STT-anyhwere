//! Phase 2 background daemon (`voice-input daemon`) over Unix domain socket
//! with warm model management, idle model offloading (`idle_unload_secs`),
//! cached PipeWire capture detection, live D-Bus notifications, and fast CLI IPC.

use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex, oneshot};

use crate::config::Config;
use crate::engine::{TranscriptionEngine, build_engine};
use crate::notify::{Notifier, Urgency, truncate_preview};
use crate::output::{OutputBackend, SystemOutputBackend};
use crate::pipeline::{PipelineEvent, TurnResult, VoiceInputPipeline};
use crate::recorder::{
    CaptureController, RecorderEvent, ResolvedCaptureCmd, resolve_and_check_audio_backend,
};
use crate::recovery::{find_orphaned_batches, recover_orphaned_batches};
use crate::worker::WorkerEvent;

/// Current lifecycle phase of the background daemon.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DaemonPhase {
    Idle,
    Recording,
    Draining,
}

/// JSON response returned by `voice-input status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub state: DaemonPhase,
    pub engine_backend: String,
    pub model_loaded: bool,
    pub idle_unload_secs: u64,
    pub rss_kb: Option<u64>,
    pub turns_completed: u64,
    pub socket_path: String,
}

/// Read current process resident set size (`VmRSS`) in KiB from `/proc/self/status`.
pub fn current_rss_kb() -> Option<u64> {
    let content = fs::read_to_string("/proc/self/status").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb);
        }
    }
    None
}

/// Pluggable turn executor so integration tests can run the real Unix-socket daemon
/// with synthetic PCM streams instead of spawning `pw-record`.
pub type TurnRunnerFn = Arc<
    dyn Fn(
            Config,
            Arc<dyn TranscriptionEngine>,
            Arc<dyn OutputBackend>,
            CaptureController,
            Option<ResolvedCaptureCmd>,
            Arc<dyn Fn(PipelineEvent) + Send + Sync>,
        ) -> Result<TurnResult>
        + Send
        + Sync,
>;

fn default_turn_runner() -> TurnRunnerFn {
    Arc::new(
        |cfg, engine, output, controller, cached_cmd, on_event| {
            VoiceInputPipeline::new(cfg, engine)
                .with_output_backend(output)
                .with_controller(controller)
                .with_cached_capture_cmd(cached_cmd)
                .with_event_callback(move |ev| on_event(ev))
                .run_live()
        },
    )
}

struct DaemonInner {
    phase: DaemonPhase,
    active_controller: Option<CaptureController>,
    last_activity: Instant,
    turns_completed: u64,
    cached_capture_cmd: Option<ResolvedCaptureCmd>,
    config: Config,
    config_path: Option<PathBuf>,
    engine: Arc<dyn TranscriptionEngine>,
    notifier: Arc<Notifier>,
}

/// Run the Phase 2 Unix-socket daemon until `quit`, `SIGTERM`, or `SIGINT`.
pub async fn run_daemon(
    config: Config,
    engine: Arc<dyn TranscriptionEngine>,
    output: Option<Arc<dyn OutputBackend>>,
    turn_runner: Option<TurnRunnerFn>,
) -> Result<()> {
    run_daemon_with_config_path(config, None, engine, output, turn_runner).await
}

/// Run the Unix-socket daemon remembering `config_path` so IPC `reload` re-reads it live.
pub async fn run_daemon_with_config_path(
    mut config: Config,
    config_path: Option<PathBuf>,
    engine: Arc<dyn TranscriptionEngine>,
    output: Option<Arc<dyn OutputBackend>>,
    turn_runner: Option<TurnRunnerFn>,
) -> Result<()> {
    config.expand_paths();
    let output: Arc<dyn OutputBackend> = output.unwrap_or_else(|| Arc::new(SystemOutputBackend));
    let runner: TurnRunnerFn = turn_runner.unwrap_or_else(default_turn_runner);
    let notifier = Notifier::new(config.notifications.clone());

    let socket_path = config.daemon.socket_path.clone();
    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create socket parent dir {}", parent.display()))?;
    }
    if socket_path.exists() {
        // Check if another daemon is already actively listening.
        if StdUnixStream::connect(&socket_path).is_ok() {
            bail!(
                "Another voice-input daemon is already running at {}",
                socket_path.display()
            );
        }
        tracing::warn!(
            "Removing stale socket file from previous run: {}",
            socket_path.display()
        );
        let _ = fs::remove_file(&socket_path);
    }

    // Cache PipeWire/PulseAudio backend detection once at daemon boot (zero keypress probe latency).
    let cached_capture_cmd = match resolve_and_check_audio_backend(&config.audio) {
        Ok(cmd) => {
            tracing::info!("Cached audio backend: {}", cmd.program.display());
            Some(cmd)
        }
        Err(err) => {
            tracing::warn!(
                "Audio backend not available at startup ({err}); will retry on recording start."
            );
            None
        }
    };

    // Check for orphaned crash WAVs from previous sessions.
    let orphans = find_orphaned_batches(&config.sessions_dir());
    if !orphans.is_empty() {
        if config.daemon.auto_recover_on_start {
            tracing::info!(
                "Auto-recovering {} orphaned batch(es) on daemon startup...",
                orphans.len()
            );
            let cfg_clone = config.clone();
            let eng_clone = engine.clone();
            let out_clone = output.clone();
            let _ = tokio::task::spawn_blocking(move || {
                if let Err(e) = recover_orphaned_batches(&cfg_clone, eng_clone, out_clone, None) {
                    tracing::error!("Auto-recovery failed: {e:#}");
                }
            })
            .await;
        } else {
            tracing::warn!(
                "Found {} orphaned batch(es) in {}. Run `voice-input recover` to transcribe them.",
                orphans.len(),
                config.sessions_dir().display()
            );
        }
    }

    if config.engine.preload_on_daemon_start {
        tracing::info!(
            "Preloading {} model on daemon startup...",
            engine.backend_name()
        );
        let eng = engine.clone();
        tokio::task::spawn_blocking(move || eng.load())
            .await
            .context("Model preload task panicked")??;
    }

    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("Failed to bind Unix socket {}", socket_path.display()))?;
    fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
        .with_context(|| format!("Failed to chmod 0600 {}", socket_path.display()))?;

    let initial_backend = engine.backend_name();
    let initial_unload_secs = config.engine.idle_unload_secs;

    let state = Arc::new(Mutex::new(DaemonInner {
        phase: DaemonPhase::Idle,
        active_controller: None,
        last_activity: Instant::now(),
        turns_completed: 0,
        cached_capture_cmd,
        config,
        config_path,
        engine,
        notifier,
    }));

    tracing::info!(
        "voice-input daemon listening on {} (engine={}, idle_unload={}s, rss={} KiB)",
        socket_path.display(),
        initial_backend,
        initial_unload_secs,
        current_rss_kb().unwrap_or(0)
    );

    // Background idle model offloading watchdog (dynamically reads config/engine so `reload` applies immediately).
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let shutdown_tx = Arc::new(Mutex::new(Some(shutdown_tx)));

    let watchdog_handle = {
        let st = state.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(1));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                let maybe_unload = {
                    let guard = st.lock().await;
                    let unload_secs = guard.config.engine.idle_unload_secs;
                    if unload_secs > 0
                        && guard.phase == DaemonPhase::Idle
                        && guard.engine.is_loaded()
                        && guard.last_activity.elapsed() >= Duration::from_secs(unload_secs)
                    {
                        Some((guard.engine.clone(), unload_secs))
                    } else {
                        None
                    }
                };
                if let Some((eng_bg, unload_secs)) = maybe_unload {
                    let rss_before = current_rss_kb().unwrap_or(0);
                    let _ = tokio::task::spawn_blocking(move || eng_bg.unload()).await;
                    let rss_after = current_rss_kb().unwrap_or(0);
                    tracing::info!(
                        "Idle model offload complete after {unload_secs}s (VmRSS: {rss_before} KiB -> {rss_after} KiB)"
                    );
                }
            }
        })
    };

    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut sigint =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, _)) => {
                        let st = state.clone();
                        let out = output.clone();
                        let run_fn = runner.clone();
                        let shut = shutdown_tx.clone();
                        tokio::spawn(async move {
                            handle_client(stream, st, out, run_fn, shut).await;
                        });
                    }
                    Err(err) => {
                        tracing::error!("Unix socket accept error: {err}");
                    }
                }
            }
            _ = sigterm.recv() => {
                tracing::info!("Received SIGTERM, shutting down daemon...");
                break;
            }
            _ = sigint.recv() => {
                tracing::info!("Received SIGINT, shutting down daemon...");
                break;
            }
            _ = &mut shutdown_rx => {
                tracing::info!("Received quit command, shutting down daemon...");
                break;
            }
        }
    }

    watchdog_handle.abort();

    // Stop any active recording cleanly before exiting.
    let active_eng = {
        let guard = state.lock().await;
        if let Some(ctrl) = &guard.active_controller {
            ctrl.request_stop();
        }
        guard.engine.clone()
    };
    active_eng.unload();
    let _ = fs::remove_file(&socket_path);
    Ok(())
}

async fn handle_client(
    mut stream: UnixStream,
    state: Arc<Mutex<DaemonInner>>,
    output: Arc<dyn OutputBackend>,
    runner: TurnRunnerFn,
    shutdown_tx: Arc<Mutex<Option<oneshot::Sender<()>>>>,
) {
    let mut buf = [0u8; 256];
    let n = match tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await {
        Ok(Ok(n)) if n > 0 => n,
        _ => return,
    };
    let cmd = String::from_utf8_lossy(&buf[..n]).trim().to_ascii_lowercase();

    let response = match cmd.as_str() {
        "toggle" => {
            let (phase, cfg, eng, notif) = {
                let guard = state.lock().await;
                (
                    guard.phase,
                    guard.config.clone(),
                    guard.engine.clone(),
                    guard.notifier.clone(),
                )
            };
            match phase {
                DaemonPhase::Idle => start_turn(cfg, state, eng, output, runner, notif).await,
                DaemonPhase::Recording => stop_turn(state, notif).await,
                DaemonPhase::Draining => {
                    let msg = "Still finishing previous transcription, please wait...";
                    notif
                        .send(
                            "Voice Input: Busy",
                            msg,
                            Urgency::Normal,
                            cfg.notifications.error_timeout_ms,
                            None,
                        )
                        .await;
                    format!("busy: {msg}\n")
                }
            }
        }
        "start" => {
            let (cfg, eng, notif) = {
                let guard = state.lock().await;
                (
                    guard.config.clone(),
                    guard.engine.clone(),
                    guard.notifier.clone(),
                )
            };
            start_turn(cfg, state, eng, output, runner, notif).await
        }
        "stop" => {
            let notif = state.lock().await.notifier.clone();
            stop_turn(state, notif).await
        }
        "status" => {
            let guard = state.lock().await;
            let status = DaemonStatus {
                state: guard.phase,
                engine_backend: guard.engine.backend_name().to_string(),
                model_loaded: guard.engine.is_loaded(),
                idle_unload_secs: guard.config.engine.idle_unload_secs,
                rss_kb: current_rss_kb(),
                turns_completed: guard.turns_completed,
                socket_path: guard.config.daemon.socket_path.to_string_lossy().into_owned(),
            };
            serde_json::to_string_pretty(&status).unwrap_or_else(|_| "{}".to_string()) + "\n"
        }
        "unload" => {
            let maybe_eng = {
                let guard = state.lock().await;
                if guard.phase == DaemonPhase::Idle {
                    Some(guard.engine.clone())
                } else {
                    None
                }
            };
            if let Some(eng) = maybe_eng {
                let _ = tokio::task::spawn_blocking(move || eng.unload()).await;
                "ok: unloaded\n".to_string()
            } else {
                "busy: cannot unload while recording or draining\n".to_string()
            }
        }
        "reload" => reload_daemon_config(state).await,
        "quit" => {
            if let Some(tx) = shutdown_tx.lock().await.take() {
                let _ = tx.send(());
            }
            "ok: shutting down\n".to_string()
        }
        other => format!("error: unknown command '{other}'\n"),
    };

    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.shutdown().await;
}

async fn reload_daemon_config(state: Arc<Mutex<DaemonInner>>) -> String {
    let (cfg_path, old_cfg, old_eng) = {
        let guard = state.lock().await;
        if guard.phase != DaemonPhase::Idle {
            return "busy: cannot reload while recording or draining\n".to_string();
        }
        (
            guard.config_path.clone(),
            guard.config.clone(),
            guard.engine.clone(),
        )
    };

    let (new_cfg, _loaded) = match Config::load(cfg_path.as_deref()) {
        Ok(res) => res,
        Err(err) => return format!("error: reload failed: {err:#}\n"),
    };

    let engine_changed = engine_requires_rebuild(&old_cfg.engine, &new_cfg.engine);
    let audio_changed = new_cfg.audio != old_cfg.audio;
    let notif_changed = new_cfg.notifications != old_cfg.notifications;
    let socket_changed = new_cfg.daemon.socket_path != old_cfg.daemon.socket_path;

    let new_engine = if engine_changed {
        match build_engine(&new_cfg) {
            Ok(eng) => Some(eng),
            Err(err) => return format!("error: reload failed: {err:#}\n"),
        }
    } else {
        None
    };

    let new_capture_cmd = if audio_changed {
        match resolve_and_check_audio_backend(&new_cfg.audio) {
            Ok(cmd) => Some(cmd),
            Err(err) => {
                tracing::warn!("Audio backend refresh failed during reload: {err}");
                None
            }
        }
    } else {
        None
    };

    let preload_engine = {
        let mut guard = state.lock().await;
        if guard.phase != DaemonPhase::Idle {
            return "busy: recording started during reload\n".to_string();
        }
        let preload = if let Some(eng) = new_engine {
            guard.engine = eng.clone();
            guard.last_activity = Instant::now();
            if new_cfg.engine.preload_on_daemon_start {
                Some(eng)
            } else {
                None
            }
        } else {
            None
        };
        if audio_changed {
            guard.cached_capture_cmd = new_capture_cmd;
        }
        if notif_changed {
            guard.notifier = Notifier::new(new_cfg.notifications.clone());
        }
        guard.config = new_cfg;
        preload
    };

    if engine_changed {
        let _ = tokio::task::spawn_blocking(move || old_eng.unload()).await;
    }
    if let Some(eng) = preload_engine {
        tokio::spawn(async move {
            if let Err(err) = tokio::task::spawn_blocking(move || eng.load())
                .await
                .unwrap_or_else(|e| Err(anyhow::anyhow!("preload panic: {e}")))
            {
                tracing::error!("Model preload after reload failed: {err:#}");
            }
        });
    }

    if socket_changed {
        "ok: reloaded (restart daemon to apply socket_path change)\n".to_string()
    } else {
        "ok: reloaded\n".to_string()
    }
}

fn engine_requires_rebuild(
    old: &crate::config::EngineConfig,
    new: &crate::config::EngineConfig,
) -> bool {
    let mut a = old.clone();
    let mut b = new.clone();
    a.model_path = crate::config::expand_tilde(&a.model_path);
    b.model_path = crate::config::expand_tilde(&b.model_path);
    a.idle_unload_secs = 0;
    b.idle_unload_secs = 0;
    a.preload_on_daemon_start = false;
    b.preload_on_daemon_start = false;
    a != b
}

async fn start_turn(
    config: Config,
    state: Arc<Mutex<DaemonInner>>,
    engine: Arc<dyn TranscriptionEngine>,
    output: Arc<dyn OutputBackend>,
    runner: TurnRunnerFn,
    notifier: Arc<Notifier>,
) -> String {
    let (controller, cached_cmd) = {
        let mut guard = state.lock().await;
        match guard.phase {
            DaemonPhase::Recording => {
                let hint = format!(
                    "Already recording! Press {} to stop.",
                    config.hyprland.keybind
                );
                drop(guard);
                notifier
                    .send(
                        "Voice Input: Already Recording",
                        &hint,
                        Urgency::Normal,
                        config.notifications.error_timeout_ms,
                        None,
                    )
                    .await;
                return "busy: already recording\n".to_string();
            }
            DaemonPhase::Draining if config.daemon.reject_start_while_draining => {
                drop(guard);
                notifier
                    .send(
                        "Voice Input: Busy",
                        "Still processing previous turn, please wait...",
                        Urgency::Normal,
                        config.notifications.error_timeout_ms,
                        None,
                    )
                    .await;
                return "busy: draining previous turn\n".to_string();
            }
            _ => {}
        }

        let ctrl = CaptureController::new();
        guard.phase = DaemonPhase::Recording;
        guard.active_controller = Some(ctrl.clone());
        guard.last_activity = Instant::now();
        (ctrl, guard.cached_capture_cmd.clone())
    };

    notifier.reset_clock().await;
    let handle = tokio::runtime::Handle::current();
    let notif_ev = notifier.clone();
    let cfg_ev = config.clone();

    let on_event: Arc<dyn Fn(PipelineEvent) + Send + Sync> = Arc::new(move |event| {
        let notif = notif_ev.clone();
        let cfg = cfg_ev.clone();
        handle.spawn(async move {
            match event {
                PipelineEvent::LoadingModel => {
                    notif
                        .send(
                            "Voice Input: Loading Model...",
                            &format!("Preparing {} engine...", cfg.engine.backend_label()),
                            Urgency::Normal,
                            0,
                            None,
                        )
                        .await;
                }
                PipelineEvent::Listening => {
                    let body = format!(
                        "Listening... ({} to stop)",
                        cfg.hyprland.keybind
                    );
                    notif
                        .send("Voice Input: Listening", &body, Urgency::Normal, 0, None)
                        .await;
                }
                PipelineEvent::Recorder(RecorderEvent::RecordingTick {
                    batch_id,
                    total_elapsed_s,
                    ..
                }) => {
                    let mins = total_elapsed_s / 60;
                    let secs = total_elapsed_s % 60;
                    let body = format!(
                        "Batch #{batch_id} • {mins:02}:{secs:02} ({} to stop)",
                        cfg.hyprland.keybind
                    );
                    let progress = if cfg.daemon.max_turn_seconds > 0 {
                        let rem = cfg.daemon.max_turn_seconds.saturating_sub(total_elapsed_s);
                        Some(((rem * 100) / cfg.daemon.max_turn_seconds) as i32)
                    } else {
                        None
                    };
                    notif
                        .send_clock_tick("Voice Input: Listening", &body, progress)
                        .await;
                }
                PipelineEvent::Worker(WorkerEvent::BatchProcessed {
                    batch_id,
                    text,
                    transcribe_s,
                    ..
                }) if cfg.notifications.show_batch_updates && !text.is_empty() => {
                    let preview = truncate_preview(&text, cfg.notifications.preview_max_chars);
                    notif
                        .send(
                            &format!("Voice Input: Batch #{batch_id} ({transcribe_s:.1}s)"),
                            &preview,
                            Urgency::Normal,
                            0,
                            None,
                        )
                        .await;
                }
                PipelineEvent::Worker(WorkerEvent::BatchFailed { batch_id, error }) => {
                    notif
                        .send(
                            &format!("Voice Input: Batch #{batch_id} Failed"),
                            &truncate_preview(&error, cfg.notifications.preview_max_chars),
                            Urgency::Critical,
                            cfg.notifications.error_timeout_ms,
                            None,
                        )
                        .await;
                }
                PipelineEvent::TurnComplete(res) => {
                    let body = if cfg.notifications.show_preview_on_done && !res.text.is_empty() {
                        truncate_preview(&res.text, cfg.notifications.preview_max_chars)
                    } else if res.text.is_empty() {
                        "(no speech detected)".to_string()
                    } else {
                        format!(
                            "{} words ({:.1}s rec, {:.1}s stt)",
                            res.word_count, res.duration_s, res.transcribe_s
                        )
                    };
                    notif
                        .send(
                            "Voice Input: Done",
                            &body,
                            Urgency::Low,
                            cfg.notifications.done_timeout_ms,
                            None,
                        )
                        .await;
                }
                _ => {}
            }
        });
    });

    let st_bg = state.clone();
    let notif_err = notifier.clone();
    let err_timeout = config.notifications.error_timeout_ms;
    tokio::spawn(async move {
        let turn_res = tokio::task::spawn_blocking(move || {
            runner(config, engine, output, controller, cached_cmd, on_event)
        })
        .await;

        let mut guard = st_bg.lock().await;
        guard.phase = DaemonPhase::Idle;
        guard.active_controller = None;
        guard.last_activity = Instant::now();

        match turn_res {
            Ok(Ok(summary)) => {
                guard.turns_completed += 1;
                tracing::info!(
                    "Turn {} complete: {} batch(es), {} words, rec {:.1}s, stt {:.2}s",
                    summary.session_id,
                    summary.batches_processed,
                    summary.word_count,
                    summary.duration_s,
                    summary.transcribe_s
                );
            }
            Ok(Err(err)) => {
                tracing::error!("Recording turn failed: {err:#}");
                drop(guard);
                notif_err
                    .send(
                        "Voice Input: Error",
                        &format!("{err:#}"),
                        Urgency::Critical,
                        err_timeout,
                        None,
                    )
                    .await;
            }
            Err(join_err) => {
                tracing::error!("Recording turn task panicked: {join_err}");
                drop(guard);
                notif_err
                    .send(
                        "Voice Input: Error",
                        &format!("Worker panicked: {join_err}"),
                        Urgency::Critical,
                        err_timeout,
                        None,
                    )
                    .await;
            }
        }
    });

    "ok: recording\n".to_string()
}

async fn stop_turn(state: Arc<Mutex<DaemonInner>>, notifier: Arc<Notifier>) -> String {
    let ctrl = {
        let mut guard = state.lock().await;
        if guard.phase != DaemonPhase::Recording {
            return "ok: not recording\n".to_string();
        }
        guard.phase = DaemonPhase::Draining;
        guard.active_controller.clone()
    };

    if let Some(c) = ctrl {
        c.request_stop();
    }
    notifier
        .send(
            "Voice Input: Finalizing...",
            "Draining remaining speech batches...",
            Urgency::Normal,
            0,
            None,
        )
        .await;
    "ok: stopping\n".to_string()
}

/// Ultra-fast synchronous Unix-socket client used by `voice-input toggle|start|stop|status|quit`.
///
/// Avoids starting a Tokio runtime or initializing STT libraries (~1–2 ms total runtime).
pub fn send_client_command(socket_path: &Path, command: &str) -> Result<String> {
    let mut stream = StdUnixStream::connect(socket_path).with_context(|| {
        format!(
            "Could not connect to voice-input daemon at {}. Start it with `voice-input daemon` or `systemctl --user start voice-input.service`.",
            socket_path.display()
        )
    })?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    stream.write_all(command.as_bytes())?;
    let _ = stream.shutdown(std::net::Shutdown::Write);

    let mut reply = String::new();
    stream.read_to_string(&mut reply)?;
    Ok(reply)
}

/// Query and deserialize [`DaemonStatus`] from a running daemon socket.
pub fn query_daemon_status(socket_path: &Path) -> Result<DaemonStatus> {
    let raw = send_client_command(socket_path, "status")?;
    let status: DaemonStatus =
        serde_json::from_str(&raw).context("Failed to parse daemon status JSON response")?;
    Ok(status)
}

impl crate::config::EngineConfig {
    pub fn backend_label(&self) -> &'static str {
        match self.backend {
            crate::config::EngineBackend::Whisper => "Whisper",
            crate::config::EngineBackend::Parakeet => "Parakeet ONNX",
            crate::config::EngineBackend::Moonshine => "Moonshine ONNX",
            crate::config::EngineBackend::Sensevoice => "SenseVoice ONNX",
            crate::config::EngineBackend::Command => "External Command",
        }
    }
}
