//! True low-latency live streaming transcription via the LocalAgreement-N policy.
//!
//! Instead of slicing words mid-syllable every few seconds, `stream` mode keeps the
//! active spoken utterance intact in a rolling `f32` buffer (while streaming crash-safe
//! 1 s `fsync`ed WAV frames to disk). Every `stream_step_ms`, the inference worker
//! re-transcribes the active utterance and commits only the stable prefix words that
//! consecutive passes agree on (LocalAgreement-2), emitting 1–4 words at a time via
//! `wtype` so text glides smoothly into the active field with zero mid-word cuts.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::config::{AudioConfig, Config, FocusGuardMode};
use crate::engine::{TranscribeInput, TranscriptionEngine, build_initial_prompt};
use crate::logger::SessionLogger;
use crate::output::{CopyOutcome, InjectOutcome, OutputBackend, inject_with_focus_guard};
use crate::pipeline::{PipelineEvent, TurnResult};
use crate::recorder::{
    CaptureController, RecorderEvent, ResolvedCaptureCmd, SplitReason, StreamingWavWriter,
    append_s16le_as_f32, compute_rms, resolve_and_check_audio_backend,
};
use crate::worker::WorkerEvent;

const EPS: f64 = 1e-9;

/// Normalize a word for agreement comparison (case-insensitive, ignoring edge punctuation).
pub fn normalize_word(word: &str) -> String {
    let trimmed = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
    if trimmed.is_empty() {
        word.to_ascii_lowercase()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

/// Deterministic LocalAgreement-N prefix stability tracker for one active utterance.
#[derive(Debug, Clone)]
pub struct LocalAgreementTracker {
    agreement_passes: usize,
    holdback_words: usize,
    committed: Vec<String>,
    history: VecDeque<Vec<String>>,
}

impl LocalAgreementTracker {
    pub fn new(agreement_passes: usize, holdback_words: usize) -> Self {
        Self {
            agreement_passes: agreement_passes.max(1),
            holdback_words,
            committed: Vec::new(),
            history: VecDeque::new(),
        }
    }

    /// Feed a new partial hypothesis for the active utterance.
    ///
    /// Returns any newly-agreed words that should be emitted immediately.
    pub fn push_hypothesis(&mut self, hypothesis: &str) -> Vec<String> {
        let words: Vec<String> = hypothesis.split_whitespace().map(ToOwned::to_owned).collect();
        if words.is_empty() {
            return Vec::new();
        }

        self.history.push_back(words);
        while self.history.len() > self.agreement_passes {
            self.history.pop_front();
        }
        if self.history.len() < self.agreement_passes {
            return Vec::new();
        }

        // Compute longest normalized common prefix across all hypotheses in the agreement window.
        let latest = self.history.back().unwrap();
        let mut common_len = latest.len();
        for prev in self.history.iter().take(self.history.len() - 1) {
            let mut matched = 0usize;
            let limit = common_len.min(prev.len());
            while matched < limit && normalize_word(&prev[matched]) == normalize_word(&latest[matched])
            {
                matched += 1;
            }
            common_len = matched;
        }

        let safe_len = common_len.saturating_sub(self.holdback_words);
        if safe_len <= self.committed.len() {
            return Vec::new();
        }

        // Ensure the latest hypothesis still agrees with already-committed prefix (best-effort alignment).
        let start = self.aligned_committed_len(latest);
        if safe_len <= start {
            return Vec::new();
        }

        let newly_committed: Vec<String> = latest[start..safe_len].to_vec();
        self.committed.extend(newly_committed.iter().cloned());
        newly_committed
    }

    /// Commit any remaining uncommitted tail words at utterance end (pause / max cap / turn stop).
    ///
    /// Returns `(newly_emitted_words, full_utterance_text)`.
    pub fn finalize(&mut self, final_hypothesis: &str) -> (Vec<String>, String) {
        let final_words: Vec<String> = final_hypothesis
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect();

        if final_words.is_empty() {
            let full = self.committed.join(" ");
            self.reset();
            return (Vec::new(), full);
        }

        let start = self.aligned_committed_len(&final_words);
        let tail: Vec<String> = if start < final_words.len() {
            final_words[start..].to_vec()
        } else {
            Vec::new()
        };

        self.committed.extend(tail.iter().cloned());
        let full = self.committed.join(" ");
        self.reset();
        (tail, full)
    }

    pub fn committed_words(&self) -> &[String] {
        &self.committed
    }

    /// Return trailing words in `latest_hypothesis` that have not yet been committed.
    pub fn uncommitted_tail(&self, latest_hypothesis: &str) -> Vec<String> {
        let words: Vec<String> = latest_hypothesis
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect();
        if words.is_empty() {
            return Vec::new();
        }
        let start = self.aligned_committed_len(&words);
        if start < words.len() {
            words[start..].to_vec()
        } else {
            Vec::new()
        }
    }

    pub fn reset(&mut self) {
        self.committed.clear();
        self.history.clear();
    }

    fn aligned_committed_len(&self, candidate: &[String]) -> usize {
        if self.committed.is_empty() {
            return 0;
        }
        // Standard prefix match first.
        let mut matched = 0usize;
        let limit = self.committed.len().min(candidate.len());
        while matched < limit
            && normalize_word(&self.committed[matched]) == normalize_word(&candidate[matched])
        {
            matched += 1;
        }
        if matched == self.committed.len() {
            return matched;
        }

        // If Whisper/ONNX slightly reworded an earlier word in the committed prefix, locate the
        // tail anchor (last 1–2 committed words) inside `candidate` so we never duplicate words.
        let anchor_len = self.committed.len().min(2);
        let anchor: Vec<String> = self.committed[self.committed.len() - anchor_len..]
            .iter()
            .map(|w| normalize_word(w))
            .collect();
        let search_start = self.committed.len().saturating_sub(anchor_len + 2);
        let search_end = candidate
            .len()
            .min(self.committed.len() + 3);
        if search_end >= anchor_len {
            for pos in (search_start..=search_end - anchor_len).rev() {
                let mut ok = true;
                for i in 0..anchor_len {
                    if normalize_word(&candidate[pos + i]) != anchor[i] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return pos + anchor_len;
                }
            }
        }

        self.committed.len().min(candidate.len())
    }
}

struct FinalizedUtterance {
    batch_id: usize,
    wav_path: PathBuf,
    samples_f32: Vec<f32>,
    duration_s: f64,
    peak_rms: f64,
    has_speech: bool,
    reason: SplitReason,
}

struct SharedStreamState {
    active_batch_id: usize,
    active_samples: Vec<f32>,
    active_has_speech: bool,
    active_wav_path: Option<PathBuf>,
    finalized_queue: VecDeque<FinalizedUtterance>,
    capture_finished: bool,
}

impl SharedStreamState {
    fn new() -> Self {
        Self {
            active_batch_id: 1,
            active_samples: Vec::new(),
            active_has_speech: false,
            active_wav_path: None,
            finalized_queue: VecDeque::new(),
            capture_finished: false,
        }
    }
}

/// Execute a full turn in `chunking.mode = "stream"` (LocalAgreement-2 live streaming).
#[allow(clippy::too_many_arguments)]
pub fn run_streaming_turn<R: Read + Send>(
    config: &Config,
    session_id: String,
    session_dir: PathBuf,
    logger: SessionLogger,
    engine: Arc<dyn TranscriptionEngine>,
    output: Arc<dyn OutputBackend>,
    controller: CaptureController,
    cached_capture_cmd: Option<ResolvedCaptureCmd>,
    capture_wav_copy: Option<PathBuf>,
    reader: Option<R>,
    on_event: Option<Arc<dyn Fn(PipelineEvent) + Send + Sync>>,
) -> Result<TurnResult> {
    let emit_ev = |ev: PipelineEvent| {
        if let Some(cb) = &on_event {
            cb(ev);
        }
    };

    logger.emit("Loading model ....");
    emit_ev(PipelineEvent::LoadingModel);
    engine.load()?;
    logger.emit("Model Loaded! Listening.....");
    emit_ev(PipelineEvent::Listening);

    let expected_window = if config.output.type_text
        && config.hyprland.effective_focus_guard_mode() != FocusGuardMode::Off
    {
        output.active_window_address(config.hyprland.hyprctl_timeout_secs)
    } else {
        None
    };

    let shared = Arc::new((Mutex::new(SharedStreamState::new()), Condvar::new()));

    // Spawn streaming transcription consumer thread.
    let w_cfg = config.clone();
    let w_engine = engine.clone();
    let w_logger = logger.clone();
    let w_output = output.clone();
    let w_shared = shared.clone();
    let w_on_event = on_event.clone();

    let worker_handle = thread::Builder::new()
        .name("voice-input-stream-worker".to_string())
        .spawn(move || {
            run_stream_worker(
                &w_cfg,
                w_engine,
                w_logger,
                w_output,
                expected_window,
                w_shared,
                w_on_event,
            )
        })?;

    // Run audio capture on the current thread (either live PipeWire or injected test reader).
    let capture_res = match reader {
        Some(r) => run_stream_capture_reader(
            config,
            &session_dir,
            &logger,
            &controller,
            capture_wav_copy,
            &shared,
            &on_event,
            r,
        ),
        None => run_stream_capture_live(
            config,
            &session_dir,
            &logger,
            &controller,
            cached_capture_cmd,
            capture_wav_copy,
            &shared,
            &on_event,
        ),
    };

    // Signal capture finished so worker drains any remaining finalized utterance cleanly.
    {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock().unwrap();
        st.capture_finished = true;
        cvar.notify_all();
    }

    let worker_stats = worker_handle.join().unwrap_or_default();
    let total_duration_s = capture_res?;

    let full_text = worker_stats.texts.join(" ").trim().to_string();
    let word_count = full_text.split_whitespace().count();
    let mut copied = false;
    if !full_text.is_empty() && config.output.copy_to_clipboard {
        match output.copy_clipboard(&config.output, &full_text) {
            CopyOutcome::Ok => copied = true,
            CopyOutcome::Failed(reason) => {
                logger.emit(&format!("Warning: clipboard copy failed ({reason})."));
            }
            CopyOutcome::Empty | CopyOutcome::Disabled => {}
        }
    }

    if config.storage.remove_empty_session_dir {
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
    let skip_note = if worker_stats.skipped_count > 0 {
        format!(" ({} silent)", worker_stats.skipped_count)
    } else {
        String::new()
    };
    logger.emit(&format!(
        "Turn complete: {} utterance(s){skip_note}, {word_count} words, rec {total_duration_s:.1}s, stt {:.1}s{clip_note}",
        worker_stats.processed_count, worker_stats.total_transcribe_s
    ));
    if worker_stats.preserved_count > 0 {
        logger.emit(&format!(
            "Preserved {} unverified/failed batch(es) in {}",
            worker_stats.preserved_count,
            session_dir.display()
        ));
    }

    let result = TurnResult {
        session_id,
        session_dir,
        text: full_text,
        word_count,
        duration_s: total_duration_s,
        batches_processed: worker_stats.processed_count,
        batches_skipped: worker_stats.skipped_count,
        batches_failed: worker_stats.failed_count,
        batches_preserved: worker_stats.preserved_count,
        transcribe_s: worker_stats.total_transcribe_s,
        copied_to_clipboard: copied,
    };
    emit_ev(PipelineEvent::TurnComplete(result.clone()));
    Ok(result)
}

#[derive(Default)]
struct StreamWorkerStats {
    texts: Vec<String>,
    processed_count: usize,
    skipped_count: usize,
    failed_count: usize,
    preserved_count: usize,
    total_transcribe_s: f64,
    focus_lost: bool,
    emitted_any_word: bool,
}

fn run_stream_worker(
    config: &Config,
    engine: Arc<dyn TranscriptionEngine>,
    logger: SessionLogger,
    output: Arc<dyn OutputBackend>,
    expected_window: Option<String>,
    shared: Arc<(Mutex<SharedStreamState>, Condvar)>,
    on_event: Option<Arc<dyn Fn(PipelineEvent) + Send + Sync>>,
) -> StreamWorkerStats {
    let mut stats = StreamWorkerStats::default();
    let mut tracker = LocalAgreementTracker::new(
        config.chunking.stream_agreement_passes,
        config.chunking.stream_holdback_words,
    );
    let mut tracked_batch_id: usize = 1;
    let mut last_partial_sample_count: usize = 0;
    let mut last_partial_at = Instant::now() - Duration::from_secs(60);

    let step_interval = Duration::from_millis(config.chunking.stream_step_ms);
    let min_samples =
        (config.audio.sample_rate as u64 * config.chunking.stream_min_audio_ms / 1000) as usize;
    let min_new_samples = (config.audio.sample_rate as u64 * 200 / 1000) as usize;

    loop {
        let maybe_final: Option<FinalizedUtterance>;
        let maybe_partial: Option<(usize, Vec<f32>, PathBuf)>;
        let done: bool;

        {
            let (lock, cvar) = &*shared;
            let mut st = lock.lock().unwrap();

            // Wait briefly if nothing is ready yet.
            let has_work = || {
                !st.finalized_queue.is_empty()
                    || st.capture_finished
                    || (st.active_has_speech
                        && st.active_samples.len() >= min_samples
                        && st.active_samples.len()
                            >= last_partial_sample_count.saturating_add(min_new_samples)
                        && last_partial_at.elapsed() >= step_interval)
            };

            if !has_work() {
                let wait_dur = step_interval
                    .saturating_sub(last_partial_at.elapsed())
                    .clamp(Duration::from_millis(50), Duration::from_millis(250));
                let (guard, _) = cvar.wait_timeout(st, wait_dur).unwrap();
                st = guard;
            }

            maybe_final = st.finalized_queue.pop_front();
            if maybe_final.is_none()
                && st.active_has_speech
                && st.active_samples.len() >= min_samples
                && st.active_samples.len()
                    >= last_partial_sample_count.saturating_add(min_new_samples)
                && last_partial_at.elapsed() >= step_interval
            {
                let wav = st
                    .active_wav_path
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("active.wav"));
                maybe_partial = Some((st.active_batch_id, st.active_samples.clone(), wav));
            } else {
                maybe_partial = None;
            }
            done = st.capture_finished && st.finalized_queue.is_empty();
        }

        // 1. Always prioritize finalized utterances so we commit & log cleanly in FIFO order.
        if let Some(utt) = maybe_final {
            if utt.batch_id != tracked_batch_id {
                tracker.reset();
                tracked_batch_id = utt.batch_id;
            }
            process_finalized_utterance(
                config,
                &engine,
                &logger,
                &output,
                expected_window.as_deref(),
                &on_event,
                &mut tracker,
                &mut stats,
                utt,
            );
            tracked_batch_id += 1;
            last_partial_sample_count = 0;
            last_partial_at = Instant::now();
            continue;
        }

        // 2. Otherwise run an incremental LocalAgreement-2 streaming pass on the active utterance.
        if let Some((batch_id, samples, wav_path)) = maybe_partial {
            if batch_id != tracked_batch_id {
                tracker.reset();
                tracked_batch_id = batch_id;
            }
            last_partial_sample_count = samples.len();
            last_partial_at = Instant::now();

            let prompt = build_initial_prompt(
                &stats.texts,
                config.engine.prompt_context_words,
                config.engine.initial_prompt_prefix.as_deref(),
            );
            let t0 = Instant::now();
            if let Ok(raw) = engine.transcribe(TranscribeInput {
                wav_path: &wav_path,
                samples_f32: Some(&samples),
                initial_prompt: prompt.as_deref(),
            }) {
                let elapsed = t0.elapsed();
                stats.total_transcribe_s += elapsed.as_secs_f64();
                let pass_ms = elapsed.as_millis() as u64;
                let cleaned = if config.output.trim_whitespace {
                    raw.trim()
                } else {
                    raw.as_str()
                };
                let newly_agreed = tracker.push_hypothesis(cleaned);
                let committed_delta = newly_agreed.join(" ");
                let draft_tail = tracker.uncommitted_tail(cleaned).join(" ");
                if !newly_agreed.is_empty() {
                    emit_streamed_words(
                        config,
                        &logger,
                        &output,
                        expected_window.as_deref(),
                        batch_id,
                        &committed_delta,
                        &mut stats,
                    );
                }
                if let Some(cb) = &on_event {
                    cb(PipelineEvent::Worker(WorkerEvent::StreamUpdate {
                        batch_id,
                        committed_delta,
                        draft_tail,
                        pass_ms,
                    }));
                }
            }
            continue;
        }

        if done {
            break;
        }
    }

    stats
}

#[allow(clippy::too_many_arguments)]
fn process_finalized_utterance(
    config: &Config,
    engine: &Arc<dyn TranscriptionEngine>,
    logger: &SessionLogger,
    output: &Arc<dyn OutputBackend>,
    expected_window: Option<&str>,
    on_event: &Option<Arc<dyn Fn(PipelineEvent) + Send + Sync>>,
    tracker: &mut LocalAgreementTracker,
    stats: &mut StreamWorkerStats,
    utt: FinalizedUtterance,
) {
    if config.chunking.silence_skip && !utt.has_speech {
        let verified = logger.append_skipped_silence(
            utt.batch_id,
            &utt.wav_path,
            utt.duration_s,
            utt.peak_rms,
        );
        if verified {
            if !config.audio.keep_wav_on_success {
                let _ = fs::remove_file(&utt.wav_path);
            }
            stats.skipped_count += 1;
            logger.emit(&format!(
                "[Batch #{}]: Skipped (silence, rec {:.1}s)",
                utt.batch_id, utt.duration_s
            ));
        } else {
            stats.preserved_count += 1;
        }
        tracker.reset();
        if let Some(cb) = on_event {
            cb(PipelineEvent::Worker(WorkerEvent::BatchSkipped {
                batch_id: utt.batch_id,
                duration_s: utt.duration_s,
                peak_rms: utt.peak_rms,
            }));
        }
        return;
    }

    let prompt = build_initial_prompt(
        &stats.texts,
        config.engine.prompt_context_words,
        config.engine.initial_prompt_prefix.as_deref(),
    );

    let t0 = Instant::now();
    let res = engine.transcribe(TranscribeInput {
        wav_path: &utt.wav_path,
        samples_f32: Some(&utt.samples_f32),
        initial_prompt: prompt.as_deref(),
    });

    let raw_text = match res {
        Ok(t) => t,
        Err(err) => {
            let err_msg = format!("{err:#}");
            stats.failed_count += 1;
            stats.preserved_count += 1;
            logger.append_failure(utt.batch_id, &utt.wav_path, utt.duration_s, &err_msg);
            logger.emit(&format!(
                "[Batch #{}]: Transcription Failed: {err_msg} (WAV preserved: {})",
                utt.batch_id,
                utt.wav_path.display()
            ));
            tracker.reset();
            if let Some(cb) = on_event {
                cb(PipelineEvent::Worker(WorkerEvent::BatchFailed {
                    batch_id: utt.batch_id,
                    error: err_msg,
                }));
            }
            return;
        }
    };

    let cleaned = if config.output.trim_whitespace {
        raw_text.trim().to_string()
    } else {
        raw_text
    };

    let transcribe_s = t0.elapsed().as_secs_f64();
    stats.total_transcribe_s += transcribe_s;
    let rtf = if utt.duration_s > 0.0 {
        transcribe_s / utt.duration_s
    } else {
        0.0
    };

    let (tail_words, full_utterance) = tracker.finalize(&cleaned);
    let tail_str = tail_words.join(" ");
    if !tail_words.is_empty() {
        emit_streamed_words(
            config,
            logger,
            output,
            expected_window,
            utt.batch_id,
            &tail_str,
            stats,
        );
    }
    if let Some(cb) = on_event {
        cb(PipelineEvent::Worker(WorkerEvent::StreamUpdate {
            batch_id: utt.batch_id,
            committed_delta: tail_str,
            draft_tail: String::new(),
            pass_ms: (transcribe_s * 1000.0) as u64,
        }));
    }

    let verified = logger.append_and_verify(
        utt.batch_id,
        &utt.wav_path,
        utt.duration_s,
        &full_utterance,
        Some(transcribe_s),
        Some(rtf),
    );
    let timing = format!(
        "(rec {:.1}s, stt {:.2}s, {:.2}x, {})",
        utt.duration_s,
        transcribe_s,
        rtf,
        utt.reason.as_str()
    );

    if verified {
        if !config.audio.keep_wav_on_success {
            let _ = fs::remove_file(&utt.wav_path);
        }
        stats.processed_count += 1;
        logger.emit(&format!("[Batch #{}]: Processed ✓ {timing}", utt.batch_id));
    } else {
        stats.preserved_count += 1;
        stats.processed_count += 1;
        logger.emit(&format!(
            "[Batch #{}]: Processed {timing} (log verification failed — WAV preserved: {})",
            utt.batch_id,
            utt.wav_path.display()
        ));
    }

    let display = if full_utterance.is_empty() {
        "  (no speech)".to_string()
    } else {
        format!("  {full_utterance}")
    };
    logger.emit(&display);

    if !full_utterance.is_empty() {
        stats.texts.push(full_utterance.clone());
        if config.output.clipboard_copy_each_batch {
            let cumulative = stats.texts.join(" ");
            let _ = output.copy_clipboard(&config.output, &cumulative);
        }
    }

    if let Some(cb) = on_event {
        cb(PipelineEvent::Worker(WorkerEvent::BatchProcessed {
            batch_id: utt.batch_id,
            text: full_utterance,
            transcribe_s,
            rtf,
        }));
    }
}

fn emit_streamed_words(
    config: &Config,
    logger: &SessionLogger,
    output: &Arc<dyn OutputBackend>,
    expected_window: Option<&str>,
    batch_id: usize,
    chunk_text: &str,
    stats: &mut StreamWorkerStats,
) {
    if chunk_text.is_empty() {
        return;
    }
    let is_subsequent = stats.emitted_any_word;
    stats.emitted_any_word = true;

    let focus_mode = config.hyprland.effective_focus_guard_mode();
    let latched_off = focus_mode == FocusGuardMode::Latch && stats.focus_lost;
    if !config.output.type_text || latched_off {
        return;
    }

    match inject_with_focus_guard(
        output.as_ref(),
        &config.output,
        &config.hyprland,
        chunk_text,
        expected_window,
        is_subsequent,
    ) {
        InjectOutcome::Ok | InjectOutcome::Empty | InjectOutcome::Disabled => {}
        InjectOutcome::FocusChanged => {
            if focus_mode == FocusGuardMode::Latch {
                stats.focus_lost = true;
                logger.emit(
                    "Focus changed — pausing wtype for the rest of this turn; full text will copy to clipboard at turn end.",
                );
            } else {
                logger.emit(&format!(
                    "[Batch #{batch_id}]: Focus changed — skipping wtype for this phrase (per_batch mode)."
                ));
            }
        }
        InjectOutcome::Failed(reason) => {
            logger.emit(&format!(
                "[Batch #{batch_id}]: typing failed ({reason}); text saved to log & clipboard at turn end."
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_stream_capture_live(
    config: &Config,
    session_dir: &Path,
    logger: &SessionLogger,
    controller: &CaptureController,
    cached_cmd: Option<ResolvedCaptureCmd>,
    capture_wav_copy: Option<PathBuf>,
    shared: &Arc<(Mutex<SharedStreamState>, Condvar)>,
    on_event: &Option<Arc<dyn Fn(PipelineEvent) + Send + Sync>>,
) -> Result<f64> {
    let cmd = match cached_cmd {
        Some(c) => c,
        None => resolve_and_check_audio_backend(&config.audio)?,
    };

    let mut child = Command::new(&cmd.program)
        .args(&cmd.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("Failed to spawn {}", cmd.program.display()))?;

    controller.set_child_pid(Some(child.id()));
    let stdout = child
        .stdout
        .take()
        .context("Capture process stdout pipe was not created")?;

    let res = run_stream_capture_reader(
        config,
        session_dir,
        logger,
        controller,
        capture_wav_copy,
        shared,
        on_event,
        stdout,
    );

    crate::recorder::terminate_child(&mut child);
    controller.set_child_pid(None);
    res
}

#[allow(clippy::too_many_arguments)]
fn run_stream_capture_reader<R: Read>(
    config: &Config,
    session_dir: &Path,
    logger: &SessionLogger,
    controller: &CaptureController,
    capture_wav_copy: Option<PathBuf>,
    shared: &Arc<(Mutex<SharedStreamState>, Condvar)>,
    on_event: &Option<Arc<dyn Fn(PipelineEvent) + Send + Sync>>,
    mut reader: R,
) -> Result<f64> {
    let mut total_duration_s = 0.0_f64;
    let mut batch_id: usize = 1;
    let mut writer: Option<StreamingWavWriter> = None;
    let mut copy_writer = capture_wav_copy.as_ref().and_then(|p| {
        StreamingWavWriter::create(
            p,
            config.audio.sample_rate,
            config.audio.channels,
            AudioConfig::SAMPLE_WIDTH as u16,
        )
        .ok()
    });
    let mut last_sync_at = Instant::now();
    let mut last_elapsed_shown: Option<u64> = None;
    let mut silence_ms = 0.0_f64;
    let mut speech_ms = 0.0_f64;
    let mut peak_rms = 0.0_f64;
    let mut has_speech = false;

    let bytes_per_read = config.audio.bytes_per_read();
    let bytes_per_sec = config.audio.bytes_per_second() as f64;
    let frame_bytes = config.audio.frame_bytes();
    let flush_interval = Duration::from_secs_f64(config.audio.flush_interval_s);
    let max_turn_s = config.daemon.max_turn_seconds;
    let c = &config.chunking;

    let mut read_buf = vec![0u8; bytes_per_read];
    let mut carryover: Vec<u8> = Vec::with_capacity(frame_bytes);
    let mut aligned: Vec<u8> = Vec::with_capacity(bytes_per_read + frame_bytes);

    let loop_res: Result<()> = (|| {
        while !controller.is_stopped() {
            let n = match reader.read(&mut read_buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("Error reading PCM stream"),
            };

            aligned.clear();
            if !carryover.is_empty() {
                aligned.extend_from_slice(&carryover);
                carryover.clear();
            }
            aligned.extend_from_slice(&read_buf[..n]);

            let rem = aligned.len() % frame_bytes;
            if rem != 0 {
                let split_at = aligned.len() - rem;
                carryover.extend_from_slice(&aligned[split_at..]);
                aligned.truncate(split_at);
            }
            if aligned.is_empty() {
                continue;
            }

            if let Some(cw) = copy_writer.as_mut() {
                let _ = cw.write(&aligned);
            }

            if writer.is_none() {
                let wav_path = session_dir.join(format!("batch_{batch_id:03}.wav"));
                writer = Some(StreamingWavWriter::create(
                    &wav_path,
                    config.audio.sample_rate,
                    config.audio.channels,
                    AudioConfig::SAMPLE_WIDTH as u16,
                )?);
                let (lock, _) = &**shared;
                let mut st = lock.lock().unwrap();
                st.active_batch_id = batch_id;
                st.active_samples.clear();
                st.active_has_speech = false;
                st.active_wav_path = Some(wav_path);

                last_sync_at = Instant::now();
                last_elapsed_shown = None;
                silence_ms = 0.0;
                speech_ms = 0.0;
                peak_rms = 0.0;
                has_speech = false;
            }

            let w = writer.as_mut().unwrap();
            w.write(&aligned)?;

            let elapsed = w.duration_s();
            let elapsed_int = elapsed.floor() as u64;
            if last_elapsed_shown != Some(elapsed_int) {
                logger.update_recording(batch_id, elapsed_int);
                last_elapsed_shown = Some(elapsed_int);
                if let Some(cb) = on_event {
                    cb(PipelineEvent::Recorder(RecorderEvent::RecordingTick {
                        batch_id,
                        batch_elapsed_s: elapsed_int,
                        total_elapsed_s: (total_duration_s + elapsed).floor() as u64,
                    }));
                }
            }

            if last_sync_at.elapsed() >= flush_interval {
                w.sync()?;
                last_sync_at = Instant::now();
            }

            let rms = compute_rms(&aligned);
            peak_rms = peak_rms.max(rms);
            let chunk_ms = (aligned.len() as f64 / bytes_per_sec) * 1000.0;
            let is_silent_frame = rms < c.silence_rms_threshold;

            if is_silent_frame {
                silence_ms += chunk_ms;
            } else {
                silence_ms = 0.0;
                speech_ms += chunk_ms;
                if speech_ms >= c.min_speech_ms as f64 - EPS {
                    has_speech = true;
                }
            }

            if let Some(cb) = on_event {
                cb(PipelineEvent::Recorder(RecorderEvent::AudioLevel {
                    rms,
                    peak_rms,
                    is_speech: has_speech,
                    silence_ms,
                    speech_ms,
                }));
            }

            // Append normalized f32 samples to shared rolling utterance buffer.
            {
                let (lock, cvar) = &**shared;
                let mut st = lock.lock().unwrap();
                append_s16le_as_f32(&aligned, &mut st.active_samples);
                st.active_has_speech = has_speech;
                cvar.notify_one();
            }

            if max_turn_s > 0 && (total_duration_s + elapsed) >= max_turn_s as f64 - EPS {
                logger.emit(&format!(
                    "Max turn limit ({max_turn_s}s) reached — stopping capture."
                ));
                break;
            }

            // Seal & rotate utterance cleanly on natural pause, max utterance cap, or pure silence ceiling.
            let split_reason = if has_speech && silence_ms >= c.stream_pause_commit_ms as f64 - EPS
            {
                Some(SplitReason::PauseSplit)
            } else if elapsed >= c.stream_max_utterance_secs - EPS {
                Some(if c.silence_skip && !has_speech {
                    SplitReason::Silence
                } else {
                    SplitReason::MaxLength
                })
            } else if c.silence_skip && !has_speech && elapsed >= c.soft_chunk_seconds - EPS {
                Some(SplitReason::Silence)
            } else {
                None
            };

            if let Some(reason) = split_reason {
                let mut w_owned = writer.take().unwrap();
                let dur = w_owned.duration_s();
                let data_bytes = w_owned.data_bytes;
                let wav_path = w_owned.path.clone();
                let _ = w_owned.close();

                if data_bytes > 0 {
                    total_duration_s += dur;
                    let (lock, cvar) = &**shared;
                    let mut st = lock.lock().unwrap();
                    let samples = std::mem::take(&mut st.active_samples);
                    st.active_has_speech = false;
                    st.finalized_queue.push_back(FinalizedUtterance {
                        batch_id,
                        wav_path,
                        samples_f32: samples,
                        duration_s: dur,
                        peak_rms,
                        has_speech,
                        reason,
                    });
                    cvar.notify_all();
                    batch_id += 1;
                } else {
                    let _ = fs::remove_file(&wav_path);
                }

                silence_ms = 0.0;
                speech_ms = 0.0;
                peak_rms = 0.0;
                has_speech = false;
            }
        }
        Ok(())
    })();

    if let Some(mut cw) = copy_writer.take() {
        let data_bytes = cw.data_bytes;
        let p = cw.path.clone();
        let _ = cw.close();
        if data_bytes == 0 {
            let _ = fs::remove_file(p);
        }
    }

    if let Some(mut w_owned) = writer.take() {
        let dur = w_owned.duration_s();
        let data_bytes = w_owned.data_bytes;
        let wav_path = w_owned.path.clone();
        let _ = w_owned.close();
        if data_bytes > 0 {
            total_duration_s += dur;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock().unwrap();
            let samples = std::mem::take(&mut st.active_samples);
            st.active_has_speech = false;
            st.finalized_queue.push_back(FinalizedUtterance {
                batch_id,
                wav_path,
                samples_f32: samples,
                duration_s: dur,
                peak_rms,
                has_speech,
                reason: SplitReason::Stopped,
            });
            cvar.notify_all();
        } else {
            let _ = fs::remove_file(&wav_path);
        }
    }

    loop_res?;
    Ok(total_duration_s)
}
