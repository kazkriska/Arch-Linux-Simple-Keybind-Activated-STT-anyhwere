//! FIFO background transcription worker with silence skipping, timing telemetry,
//! verified log-before-delete, and configurable Hyprland focus guard.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

use crate::config::{Config, FocusGuardMode};
use crate::engine::{TranscribeInput, TranscriptionEngine, build_initial_prompt};
use crate::logger::SessionLogger;
use crate::output::{CopyOutcome, InjectOutcome, OutputBackend, inject_with_focus_guard};
use crate::recorder::BatchJob;

/// Events emitted by [`TranscriptionWorker`] for notifications or telemetry hooks.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    BatchTranscribing {
        batch_id: usize,
    },
    BatchSkipped {
        batch_id: usize,
        duration_s: f64,
        peak_rms: f64,
    },
    BatchProcessed {
        batch_id: usize,
        text: String,
        transcribe_s: f64,
        rtf: f64,
    },
    BatchFailed {
        batch_id: usize,
        error: String,
    },
    StreamUpdate {
        batch_id: usize,
        committed_delta: String,
        draft_tail: String,
        pass_ms: u64,
    },
}

/// Statistics accumulated across one turn by [`TranscriptionWorker`].
#[derive(Debug, Clone, Default)]
pub struct WorkerSummary {
    pub texts: Vec<String>,
    pub processed_count: usize,
    pub skipped_count: usize,
    pub failed_count: usize,
    pub preserved_count: usize,
    pub total_transcribe_s: f64,
    pub focus_lost: bool,
}

/// Shared atomic pending counter so `AudioChunker` knows immediately if the worker is busy.
#[derive(Clone, Default)]
pub struct WorkerBusyFlag {
    pending: Arc<AtomicUsize>,
}

impl WorkerBusyFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_enqueued(&self) {
        self.pending.fetch_add(1, Ordering::SeqCst);
    }

    pub fn mark_done(&self) {
        let _ = self
            .pending
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.saturating_sub(1))
            });
    }

    pub fn is_busy(&self) -> bool {
        self.pending.load(Ordering::SeqCst) > 0
    }
}

/// Consumes sealed [`BatchJob`] items in strict FIFO order.
pub struct TranscriptionWorker<'a> {
    config: &'a Config,
    engine: Arc<dyn TranscriptionEngine>,
    logger: SessionLogger,
    output: Arc<dyn OutputBackend>,
    expected_window: Option<String>,
    busy: WorkerBusyFlag,
    on_event: Option<Box<dyn FnMut(WorkerEvent) + Send + 'a>>,
}

impl<'a> TranscriptionWorker<'a> {
    pub fn new(
        config: &'a Config,
        engine: Arc<dyn TranscriptionEngine>,
        logger: SessionLogger,
        output: Arc<dyn OutputBackend>,
        expected_window: Option<String>,
        busy: WorkerBusyFlag,
    ) -> Self {
        Self {
            config,
            engine,
            logger,
            output,
            expected_window,
            busy,
            on_event: None,
        }
    }

    pub fn with_event_callback<F>(mut self, cb: F) -> Self
    where
        F: FnMut(WorkerEvent) + Send + 'a,
    {
        self.on_event = Some(Box::new(cb));
        self
    }

    /// Drain jobs from `rx` until the channel closes.
    pub fn run(mut self, rx: Receiver<BatchJob>) -> WorkerSummary {
        let mut summary = WorkerSummary::default();
        while let Ok(job) = rx.recv() {
            self.process_job(job, &mut summary);
            self.busy.mark_done();
        }
        summary
    }

    fn emit_event(&mut self, event: WorkerEvent) {
        if let Some(cb) = self.on_event.as_mut() {
            cb(event);
        }
    }

    fn process_job(&mut self, job: BatchJob, summary: &mut WorkerSummary) {
        if self.config.chunking.silence_skip && !job.has_speech {
            let verified = self.logger.append_skipped_silence(
                job.batch_id,
                &job.wav_path,
                job.duration_s,
                job.peak_rms,
            );
            if verified {
                if !self.config.audio.keep_wav_on_success {
                    if let Err(e) = fs::remove_file(&job.wav_path) {
                        self.logger.emit(&format!(
                            "[Batch #{}]: Warning — could not delete silent WAV: {e}",
                            job.batch_id
                        ));
                    }
                }
                summary.skipped_count += 1;
                self.logger.emit(&format!(
                    "[Batch #{}]: Skipped (silence, rec {:.1}s)",
                    job.batch_id, job.duration_s
                ));
            } else {
                summary.preserved_count += 1;
                self.logger.emit(&format!(
                    "[Batch #{}]: Silence log verification failed — WAV preserved: {}",
                    job.batch_id,
                    job.wav_path.display()
                ));
            }
            self.emit_event(WorkerEvent::BatchSkipped {
                batch_id: job.batch_id,
                duration_s: job.duration_s,
                peak_rms: job.peak_rms,
            });
            return;
        }

        self.logger
            .emit(&format!("[Batch #{}]: Transcribing", job.batch_id));
        self.emit_event(WorkerEvent::BatchTranscribing {
            batch_id: job.batch_id,
        });

        let prompt = build_initial_prompt(
            &summary.texts,
            self.config.engine.prompt_context_words,
            self.config.engine.initial_prompt_prefix.as_deref(),
        );

        let t0 = Instant::now();
        let res = self.engine.transcribe(TranscribeInput {
            wav_path: &job.wav_path,
            samples_f32: if job.samples_f32.is_empty() {
                None
            } else {
                Some(&job.samples_f32)
            },
            initial_prompt: prompt.as_deref(),
        });

        let raw_text = match res {
            Ok(t) => t,
            Err(err) => {
                let err_msg = format!("{err:#}");
                summary.failed_count += 1;
                summary.preserved_count += 1;
                self.logger.append_failure(
                    job.batch_id,
                    &job.wav_path,
                    job.duration_s,
                    &err_msg,
                );
                self.logger.emit(&format!(
                    "[Batch #{}]: Transcription Failed: {err_msg} (WAV preserved: {})",
                    job.batch_id,
                    job.wav_path.display()
                ));
                self.emit_event(WorkerEvent::BatchFailed {
                    batch_id: job.batch_id,
                    error: err_msg,
                });
                return;
            }
        };

        let text = if self.config.output.trim_whitespace {
            raw_text.trim().to_string()
        } else {
            raw_text
        };

        let transcribe_s = t0.elapsed().as_secs_f64();
        summary.total_transcribe_s += transcribe_s;
        let rtf = if job.duration_s > 0.0 {
            transcribe_s / job.duration_s
        } else {
            0.0
        };

        let verified = self.logger.append_and_verify(
            job.batch_id,
            &job.wav_path,
            job.duration_s,
            &text,
            Some(transcribe_s),
            Some(rtf),
        );
        let timing = format!(
            "(rec {:.1}s, stt {:.2}s, {:.2}x)",
            job.duration_s, transcribe_s, rtf
        );
        let display = if text.is_empty() {
            "  (no speech)".to_string()
        } else {
            format!("  {text}")
        };
        if verified {
            if !self.config.audio.keep_wav_on_success {
                if let Err(e) = fs::remove_file(&job.wav_path) {
                    self.logger.emit(&format!(
                        "[Batch #{}]: Warning — could not delete WAV: {e}",
                        job.batch_id
                    ));
                }
            }
            summary.processed_count += 1;
            self.logger
                .emit(&format!("[Batch #{}]: Processed ✓ {timing}", job.batch_id));
            self.logger.emit(&display);
        } else {
            summary.preserved_count += 1;
            summary.processed_count += 1;
            self.logger.emit(&format!(
                "[Batch #{}]: Processed {timing} (log verification failed — WAV preserved: {})",
                job.batch_id,
                job.wav_path.display()
            ));
            self.logger.emit(&display);
        }

        if !text.is_empty() {
            let is_subsequent = !summary.texts.is_empty();
            summary.texts.push(text.clone());

            let focus_mode = self.config.hyprland.effective_focus_guard_mode();
            let latched_off = focus_mode == FocusGuardMode::Latch && summary.focus_lost;

            if self.config.output.type_text && !latched_off {
                match inject_with_focus_guard(
                    self.output.as_ref(),
                    &self.config.output,
                    &self.config.hyprland,
                    &text,
                    self.expected_window.as_deref(),
                    is_subsequent,
                ) {
                    InjectOutcome::Ok | InjectOutcome::Empty | InjectOutcome::Disabled => {}
                    InjectOutcome::FocusChanged => {
                        if focus_mode == FocusGuardMode::Latch {
                            summary.focus_lost = true;
                            self.logger.emit(
                                "Focus changed — pausing wtype for the rest of this turn; full text will copy to clipboard at turn end.",
                            );
                        } else {
                            self.logger.emit(&format!(
                                "[Batch #{}]: Focus changed — skipping wtype for this batch (per_batch mode).",
                                job.batch_id
                            ));
                        }
                    }
                    InjectOutcome::Failed(reason) => {
                        self.logger.emit(&format!(
                            "[Batch #{}]: typing failed ({reason}); text saved to log & clipboard at turn end.",
                            job.batch_id
                        ));
                    }
                }
            }

            if self.config.output.clipboard_copy_each_batch {
                let cumulative = summary.texts.join(" ");
                if let CopyOutcome::Failed(reason) = self
                    .output
                    .copy_clipboard(&self.config.output, &cumulative)
                {
                    self.logger.emit(&format!(
                        "[Batch #{}]: Warning — per-batch clipboard copy failed ({reason}).",
                        job.batch_id
                    ));
                }
            }
        }

        self.emit_event(WorkerEvent::BatchProcessed {
            batch_id: job.batch_id,
            text,
            transcribe_s,
            rtf,
        });
    }
}
