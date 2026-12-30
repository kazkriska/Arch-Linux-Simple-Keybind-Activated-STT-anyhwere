use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::Result;
use tempfile::TempDir;
use voice_input::config::Config;
use voice_input::daemon::{
    DaemonPhase, DaemonStatus, TurnRunnerFn, run_daemon, send_client_command,
};
use voice_input::engine::{TranscribeInput, TranscriptionEngine};
use voice_input::pipeline::{PipelineEvent, TurnResult};

struct TrackingMockEngine {
    loaded: AtomicBool,
    unload_count: AtomicUsize,
}

impl TrackingMockEngine {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            loaded: AtomicBool::new(false),
            unload_count: AtomicUsize::new(0),
        })
    }
}

impl TranscriptionEngine for TrackingMockEngine {
    fn backend_name(&self) -> &'static str {
        "mock-tracking"
    }
    fn load(&self) -> Result<()> {
        self.loaded.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn unload(&self) {
        if self.loaded.swap(false, Ordering::SeqCst) {
            self.unload_count.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }
    fn transcribe(&self, _input: TranscribeInput<'_>) -> Result<String> {
        Ok("daemon hello".to_string())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_daemon_ipc_lifecycle_and_idle_model_offload() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().join("state");
    cfg.daemon.socket_path = tmp.path().join("voice-input.sock");
    cfg.notifications.enabled = false;
    cfg.engine.idle_unload_secs = 1; // Fast 1s idle offload for test verification.

    let engine = TrackingMockEngine::new();
    let sock = cfg.daemon.socket_path.clone();

    // Synthetic runner that loads the model, waits until stopped, then completes.
    let runner: TurnRunnerFn = Arc::new(
        |cfg, eng, _output, controller, _cached, on_event| {
            eng.load()?;
            on_event(PipelineEvent::Listening);
            while !controller.is_stopped() {
                std::thread::sleep(Duration::from_millis(20));
            }
            let res = TurnResult {
                session_id: "test-sess".to_string(),
                session_dir: cfg.sessions_dir().join("test-sess"),
                text: "daemon hello".to_string(),
                word_count: 2,
                duration_s: 1.0,
                batches_processed: 1,
                batches_skipped: 0,
                batches_failed: 0,
                batches_preserved: 0,
                transcribe_s: 0.1,
                copied_to_clipboard: true,
            };
            on_event(PipelineEvent::TurnComplete(res.clone()));
            Ok(res)
        },
    );

    let daemon_cfg = cfg.clone();
    let daemon_engine = engine.clone();
    let daemon_task = tokio::spawn(async move {
        run_daemon(daemon_cfg, daemon_engine, None, Some(runner)).await
    });

    // Wait for Unix socket to come up.
    for _ in 0..50 {
        if sock.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(sock.exists());

    // 1. Initial status: idle, model not yet loaded.
    let raw_status = send_client_command(&sock, "status").unwrap();
    let st: DaemonStatus = serde_json::from_str(&raw_status).unwrap();
    assert_eq!(st.state, DaemonPhase::Idle);
    assert!(!st.model_loaded);
    assert!(st.rss_kb.is_some());

    // 2. Toggle ON -> starts recording & loads model.
    let reply = send_client_command(&sock, "toggle").unwrap();
    assert!(reply.contains("ok: recording"));
    tokio::time::sleep(Duration::from_millis(80)).await;

    let st_rec: DaemonStatus =
        serde_json::from_str(&send_client_command(&sock, "status").unwrap()).unwrap();
    assert_eq!(st_rec.state, DaemonPhase::Recording);
    assert!(st_rec.model_loaded);

    // 3. Toggle OFF -> stops recording & finishes turn.
    let stop_reply = send_client_command(&sock, "toggle").unwrap();
    assert!(stop_reply.contains("ok: stopping"));
    tokio::time::sleep(Duration::from_millis(120)).await;

    let st_done: DaemonStatus =
        serde_json::from_str(&send_client_command(&sock, "status").unwrap()).unwrap();
    assert_eq!(st_done.state, DaemonPhase::Idle);
    assert_eq!(st_done.turns_completed, 1);
    assert!(st_done.model_loaded);

    // 4. Wait past idle_unload_secs (1s) -> watchdog offloads model automatically!
    let mut unloaded = false;
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if !engine.is_loaded() {
            unloaded = true;
            break;
        }
    }
    assert!(unloaded, "expected daemon watchdog to offload model after idle timeout");
    assert!(engine.unload_count.load(Ordering::SeqCst) >= 1);

    // 5. Quit cleans up socket file.
    let quit_reply = send_client_command(&sock, "quit").unwrap();
    assert!(quit_reply.contains("ok: shutting down"));
    daemon_task.await.unwrap().unwrap();
    assert!(!sock.exists());
}
