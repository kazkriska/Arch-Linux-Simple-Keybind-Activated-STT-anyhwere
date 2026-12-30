//! End-to-end single-turn pipeline wiring model load, capture, FIFO worker,
//! verified logging, focus-guarded typing, and end-of-turn clipboard copy.

use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::thread;

use anyhow::Result;
use chrono::Local;

use crate::config::{Config, FocusGuardMode};
use crate::engine::TranscriptionEngine;
use crate::logger::{LogSink, SessionLogger};
use crate::output::{CopyOutcome, OutputBackend, SystemOutputBackend};
use crate::recorder::{
    AudioChunker, BatchJob, BatchSink, CaptureController, RecorderEvent, ResolvedCaptureCmd,
};
use crate::worker::{TranscriptionWorker, WorkerBusyFlag, WorkerEvent};

/// Summary of a completed voice-input recording turn.
#[derive(Debug, Clone)]
pub struct TurnResult {
    pub session_id: String,
    pub session_dir: PathBuf,
    pub text: String,
    pub word_count: usize,
    pub duration_s: f64,
    pub batches_processed: usize,
    pub batches_skipped: usize,
    pub batches_failed: usize,
    pub batches_preserved: usize,
    pub transcribe_s: f64,
    pub copied_to_clipboard: bool,
}

/// Unified pipeline event forwarded to UI/D-Bus notifiers or daemon telemetry.
#[derive(Debug, Clone)]
pub enum PipelineEvent {
    LoadingModel,
    Listening,
    Recorder(RecorderEvent),
    Worker(WorkerEvent),
    TurnComplete(TurnResult),
}

struct ChannelBatchSink {
    tx: Option<Sender<BatchJob>>,
    busy: WorkerBusyFlag,
}

impl BatchSink for ChannelBatchSink {
    fn is_busy(&self) -> bool {
        self.busy.is_busy()
    }

    fn enqueue(&mut self, job: BatchJob) {
        self.busy.mark_enqueued();
        if let Some(tx) = self.tx.as_ref() {
            let _ = tx.send(job);
        }
    }

    fn finish(&mut self) {
        self.tx = None;
    }
}

pub fn make_session_id() -> String {
    let raw = Local::now().format("%Y%m%d-%H%M%S-%6f").to_string();
    raw.chars().take(19).collect()
}

/// Runs one full recording turn: load model -> capture -> FIFO transcribe -> drain -> clipboard.
pub struct VoiceInputPipeline {
    config: Config,
    engine: Arc<dyn TranscriptionEngine>,
    output: Arc<dyn OutputBackend>,
    controller: CaptureController,
    cached_capture_cmd: Option<ResolvedCaptureCmd>,
    capture_wav_copy: Option<PathBuf>,
    custom_sink: Option<LogSink>,
    on_event: Option<Arc<dyn Fn(PipelineEvent) + Send + Sync>>,
}

impl VoiceInputPipeline {
    pub fn new(config: Config, engine: Arc<dyn TranscriptionEngine>) -> Self {
        Self {
            config,
            engine,
            output: Arc::new(SystemOutputBackend),
            controller: CaptureController::new(),
            cached_capture_cmd: None,
            capture_wav_copy: None,
            custom_sink: None,
            on_event: None,
        }
    }

    pub fn with_output_backend(mut self, output: Arc<dyn OutputBackend>) -> Self {
        self.output = output;
        self
    }

    pub fn with_controller(mut self, controller: CaptureController) -> Self {
        self.controller = controller;
        self
    }

    pub fn with_cached_capture_cmd(mut self, cmd: Option<ResolvedCaptureCmd>) -> Self {
        self.cached_capture_cmd = cmd;
        self
    }

    pub fn with_capture_wav_copy(mut self, path: Option<PathBuf>) -> Self {
        self.capture_wav_copy = path;
        self
    }

    pub fn with_log_sink(mut self, sink: LogSink) -> Self {
        self.custom_sink = Some(sink);
        self
    }

    pub fn with_event_callback<F>(mut self, cb: F) -> Self
    where
        F: Fn(PipelineEvent) + Send + Sync + 'static,
    {
        self.on_event = Some(Arc::new(cb));
        self
    }

    pub fn controller(&self) -> CaptureController {
        self.controller.clone()
    }

    fn emit_event(&self, event: PipelineEvent) {
        if let Some(cb) = &self.on_event {
            cb(event);
        }
    }

    /// Run live capture via PipeWire / PulseAudio.
    pub fn run_live(&self) -> Result<TurnResult> {
        self.run_internal::<std::io::Empty>(None)
    }

    /// Run over a synthetic PCM `Read` stream (for tests or stdin piping).
    pub fn run_with_reader<R: Read + Send>(&self, reader: R) -> Result<TurnResult> {
        self.run_internal(Some(reader))
    }

    fn run_internal<R: Read + Send>(&self, reader: Option<R>) -> Result<TurnResult> {
        let session_id = make_session_id();
        let session_dir = self.config.sessions_dir().join(&session_id);
        let logger = match &self.custom_sink {
            Some(sink) => SessionLogger::with_sink(
                &session_id,
                &session_dir,
                self.config.history_log_path(),
                sink.clone(),
                false,
                self.config.storage.verify_jsonl_before_delete,
                self.config.storage.write_history_log,
            ),
            None => SessionLogger::new_stdout(
                &session_id,
                &session_dir,
                self.config.history_log_path(),
                self.config.storage.verify_jsonl_before_delete,
                self.config.storage.write_history_log,
            ),
        };

        if self.config.chunking.mode == crate::config::ChunkingMode::Stream {
            return crate::streaming::run_streaming_turn(
                &self.config,
                session_id,
                session_dir,
                logger,
                self.engine.clone(),
                self.output.clone(),
                self.controller.clone(),
                self.cached_capture_cmd.clone(),
                self.capture_wav_copy.clone(),
                reader,
                self.on_event.clone(),
            );
        }

        // Load model BEFORE starting audio capture (locked v2 design decision).
        logger.emit("Loading model ....");
        self.emit_event(PipelineEvent::LoadingModel);
        self.engine.load()?;
        logger.emit("Model Loaded! Listening.....");
        self.emit_event(PipelineEvent::Listening);

        let expected_window = if self.config.output.type_text
            && self.config.hyprland.effective_focus_guard_mode() != FocusGuardMode::Off
        {
            self.output
                .active_window_address(self.config.hyprland.hyprctl_timeout_secs)
        } else {
            None
        };

        let (tx, rx) = mpsc::channel::<BatchJob>();
        let busy = WorkerBusyFlag::new();

        let worker_cfg = self.config.clone();
        let worker_engine = self.engine.clone();
        let worker_logger = logger.clone();
        let worker_output = self.output.clone();
        let worker_busy = busy.clone();
        let worker_event_cb = self.on_event.clone();

        let worker_handle = thread::Builder::new()
            .name("voice-input-transcriber".to_string())
            .spawn(move || {
                let mut worker = TranscriptionWorker::new(
                    &worker_cfg,
                    worker_engine,
                    worker_logger,
                    worker_output,
                    expected_window,
                    worker_busy,
                );
                if let Some(cb) = worker_event_cb {
                    worker = worker.with_event_callback(move |ev| cb(PipelineEvent::Worker(ev)));
                }
                worker.run(rx)
            })?;

        let mut sink = ChannelBatchSink {
            tx: Some(tx),
            busy,
        };

        let rec_event_cb = self.on_event.clone();
        let mut chunker = AudioChunker::new(
            &self.config,
            &session_dir,
            logger.clone(),
            self.controller.clone(),
        )
        .with_cached_cmd(self.cached_capture_cmd.clone())
        .with_capture_wav_copy(self.capture_wav_copy.clone());

        if let Some(cb) = rec_event_cb {
            chunker = chunker.with_event_callback(move |ev| cb(PipelineEvent::Recorder(ev)));
        }

        let chunker_res = match reader {
            Some(r) => chunker.run_with_reader(r, &mut sink),
            None => chunker.run_live(&mut sink),
        };
        // Ensure channel is closed even if chunker errored early.
        sink.finish();

        let worker_summary = worker_handle
            .join()
            .unwrap_or_default();
        let chunker_summary = chunker_res?;

        let full_text = worker_summary.texts.join(" ").trim().to_string();
        let word_count = full_text.split_whitespace().count();
        let mut copied = false;
        if !full_text.is_empty() && self.config.output.copy_to_clipboard {
            match self.output.copy_clipboard(&self.config.output, &full_text) {
                CopyOutcome::Ok => copied = true,
                CopyOutcome::Failed(reason) => {
                    logger.emit(&format!("Warning: clipboard copy failed ({reason})."));
                }
                CopyOutcome::Empty | CopyOutcome::Disabled => {}
            }
        }

        if self.config.storage.remove_empty_session_dir {
            if let Ok(mut entries) = fs::read_dir(&session_dir)
                && entries.next().is_none()
            {
                let _ = fs::remove_dir(&session_dir);
            }
        }

        let clip_note = if copied {
            " — copied to clipboard"
        } else {
            ""
        };
        let skip_note = if worker_summary.skipped_count > 0 {
            format!(" ({} silent)", worker_summary.skipped_count)
        } else {
            String::new()
        };
        logger.emit(&format!(
            "Turn complete: {} batch(es){skip_note}, {word_count} words, rec {:.1}s, stt {:.1}s{clip_note}",
            worker_summary.processed_count,
            chunker_summary.total_duration_s,
            worker_summary.total_transcribe_s
        ));
        if worker_summary.preserved_count > 0 {
            logger.emit(&format!(
                "Preserved {} unverified/failed batch(es) in {}",
                worker_summary.preserved_count,
                session_dir.display()
            ));
        }

        let result = TurnResult {
            session_id,
            session_dir,
            text: full_text,
            word_count,
            duration_s: chunker_summary.total_duration_s,
            batches_processed: worker_summary.processed_count,
            batches_skipped: worker_summary.skipped_count,
            batches_failed: worker_summary.failed_count,
            batches_preserved: worker_summary.preserved_count,
            transcribe_s: worker_summary.total_transcribe_s,
            copied_to_clipboard: copied,
        };
        self.emit_event(PipelineEvent::TurnComplete(result.clone()));
        Ok(result)
    }
}
