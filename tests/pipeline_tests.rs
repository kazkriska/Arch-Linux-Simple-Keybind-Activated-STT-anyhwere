use std::collections::VecDeque;
use std::fs;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, bail};
use tempfile::TempDir;
use voice_input::config::{ChunkingMode, Config, FocusGuardMode, OutputConfig};
use voice_input::engine::{TranscribeInput, TranscriptionEngine, build_initial_prompt};
use voice_input::logger::{BatchRecord, LogSink};
use voice_input::output::{CopyOutcome, InjectOutcome, OutputBackend};
use voice_input::pipeline::VoiceInputPipeline;

fn make_pcm(seconds: f64, amplitude: i16) -> Vec<u8> {
    let n = (seconds * 16_000.0) as usize;
    let mut buf = Vec::with_capacity(n * 2);
    for _ in 0..n {
        buf.extend_from_slice(&amplitude.to_le_bytes());
    }
    buf
}

struct SharedBuf(Arc<Mutex<Vec<u8>>>);
impl std::io::Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct SlowMockEngine {
    fail_batch: Option<usize>,
    delay: Duration,
    loaded: AtomicBool,
    calls: Mutex<Vec<String>>,
    prompts: Mutex<Vec<Option<String>>>,
    had_in_memory_samples: Mutex<Vec<bool>>,
}

impl SlowMockEngine {
    fn new(fail_batch: Option<usize>, delay_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            fail_batch,
            delay: Duration::from_millis(delay_ms),
            loaded: AtomicBool::new(false),
            calls: Mutex::new(Vec::new()),
            prompts: Mutex::new(Vec::new()),
            had_in_memory_samples: Mutex::new(Vec::new()),
        })
    }
}

impl TranscriptionEngine for SlowMockEngine {
    fn backend_name(&self) -> &'static str {
        "mock"
    }
    fn load(&self) -> Result<()> {
        self.loaded.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn unload(&self) {
        self.loaded.store(false, Ordering::SeqCst);
    }
    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }
    fn transcribe(&self, input: TranscribeInput<'_>) -> Result<String> {
        let name = input
            .wav_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        self.calls.lock().unwrap().push(name.clone());
        self.prompts
            .lock()
            .unwrap()
            .push(input.initial_prompt.map(ToOwned::to_owned));
        self.had_in_memory_samples
            .lock()
            .unwrap()
            .push(input.samples_f32.is_some());

        std::thread::sleep(self.delay);
        let num: usize = name
            .strip_prefix("batch_")
            .unwrap()
            .strip_suffix(".wav")
            .unwrap()
            .parse()
            .unwrap();
        if self.fail_batch == Some(num) {
            bail!("simulated whisper crash");
        }
        Ok(format!("chunk {num}"))
    }
}

struct MockOutput {
    windows: Mutex<VecDeque<Option<String>>>,
    window_calls: Mutex<usize>,
    typed: Mutex<Vec<String>>,
    clipboard: Mutex<Vec<String>>,
}

impl MockOutput {
    fn new(windows: Vec<Option<&str>>) -> Arc<Self> {
        Arc::new(Self {
            windows: Mutex::new(
                windows
                    .into_iter()
                    .map(|w| w.map(ToOwned::to_owned))
                    .collect(),
            ),
            window_calls: Mutex::new(0),
            typed: Mutex::new(Vec::new()),
            clipboard: Mutex::new(Vec::new()),
        })
    }
}

impl OutputBackend for MockOutput {
    fn active_window_address(&self, _timeout_secs: u64) -> Option<String> {
        *self.window_calls.lock().unwrap() += 1;
        let mut q = self.windows.lock().unwrap();
        if q.len() > 1 {
            q.pop_front().flatten()
        } else {
            q.front().cloned().flatten()
        }
    }
    fn type_payload(&self, _cfg: &OutputConfig, payload: &str) -> InjectOutcome {
        self.typed.lock().unwrap().push(payload.to_string());
        InjectOutcome::Ok
    }
    fn copy_clipboard(&self, _cfg: &OutputConfig, text: &str) -> CopyOutcome {
        self.clipboard.lock().unwrap().push(text.to_string());
        CopyOutcome::Ok
    }
}

#[test]
fn test_build_initial_prompt_tail_capping_and_prefix() {
    assert_eq!(build_initial_prompt(&[], 20, None), None);
    assert_eq!(build_initial_prompt(&["hello world".into()], 0, None), None);
    assert_eq!(
        build_initial_prompt(&["one two".into(), "three four five".into()], 3, None),
        Some("three four five".into())
    );
    assert_eq!(
        build_initial_prompt(
            &["one two".into(), "three four five".into()],
            2,
            Some("Hyprland PipeWire:")
        ),
        Some("Hyprland PipeWire: four five".into())
    );
}

#[test]
fn test_pipeline_queues_fifo_verifies_and_copies_full_turn() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.early_pause_seconds = 0.3;
    cfg.chunking.min_chunk_seconds = 0.4;
    cfg.chunking.grace_window_seconds = 0.0;
    cfg.chunking.soft_chunk_seconds = 0.4;
    cfg.chunking.hard_chunk_seconds = 0.5;
    cfg.audio.chunk_read_ms = 100;
    cfg.audio.flush_interval_s = 0.5;
    cfg.engine.prompt_context_words = 3;
    cfg.output.type_text = true;
    cfg.hyprland.focus_guard = true;

    let engine = SlowMockEngine::new(None, 60);
    let output = MockOutput::new(vec![Some("0x111")]);
    let log_buf = Arc::new(Mutex::new(Vec::new()));
    let sink: LogSink = Arc::new(Mutex::new(Box::new(SharedBuf(log_buf.clone()))));

    let pipeline = VoiceInputPipeline::new(cfg.clone(), engine.clone())
        .with_output_backend(output.clone())
        .with_log_sink(sink);
    let res = pipeline
        .run_with_reader(Cursor::new(make_pcm(1.3, 2500)))
        .unwrap();

    assert!(engine.is_loaded());
    assert_eq!(
        *engine.calls.lock().unwrap(),
        vec!["batch_001.wav", "batch_002.wav", "batch_003.wav"]
    );
    // Verify zero-disk-reread optimization supplied in-memory f32 slices for all 3 batches.
    assert_eq!(*engine.had_in_memory_samples.lock().unwrap(), vec![true, true, true]);
    assert_eq!(
        *engine.prompts.lock().unwrap(),
        vec![None, Some("chunk 1".into()), Some("1 chunk 2".into())]
    );
    assert_eq!(res.text, "chunk 1 chunk 2 chunk 3");
    assert_eq!(res.word_count, 6);
    assert_eq!(res.batches_processed, 3);
    assert_eq!(res.batches_skipped, 0);
    assert_eq!(res.batches_failed, 0);
    assert_eq!(res.batches_preserved, 0);
    assert!(res.transcribe_s > 0.0);
    assert!(res.copied_to_clipboard);

    // All WAVs deleted after verified JSONL persistence.
    let wavs: Vec<_> = fs::read_dir(&res.session_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    assert!(wavs.is_empty());

    let records: Vec<BatchRecord> = fs::read_to_string(res.session_dir.join("session.jsonl"))
        .unwrap()
        .lines()
        .map(|ln| serde_json::from_str(ln).unwrap())
        .collect();
    assert_eq!(records.len(), 3);
    assert!(records.iter().all(|r| r.transcribe_s.is_some() && r.rtf.is_some()));

    assert_eq!(
        *output.typed.lock().unwrap(),
        vec!["chunk 1", " chunk 2", " chunk 3"]
    );
    assert_eq!(
        *output.clipboard.lock().unwrap(),
        vec!["chunk 1 chunk 2 chunk 3"]
    );

    let log_str = String::from_utf8(log_buf.lock().unwrap().clone()).unwrap();
    assert!(log_str.contains("Loading model ...."));
    assert!(log_str.contains("Model Loaded! Listening....."));
    assert!(log_str.contains("Queued for processing"));
    assert!(log_str.contains("Processed ✓ (rec "));
}

#[test]
fn test_pipeline_preserves_wav_on_transcription_error() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.early_pause_seconds = 0.3;
    cfg.chunking.min_chunk_seconds = 0.4;
    cfg.chunking.grace_window_seconds = 0.0;
    cfg.chunking.soft_chunk_seconds = 0.4;
    cfg.chunking.hard_chunk_seconds = 0.5;
    cfg.output.type_text = false;

    let engine = SlowMockEngine::new(Some(2), 30);
    let output = MockOutput::new(vec![None]);
    let res = VoiceInputPipeline::new(cfg.clone(), engine)
        .with_output_backend(output.clone())
        .run_with_reader(Cursor::new(make_pcm(1.3, 2500)))
        .unwrap();

    assert_eq!(res.text, "chunk 1 chunk 3");
    assert_eq!(res.batches_processed, 2);
    assert_eq!(res.batches_failed, 1);
    assert_eq!(res.batches_preserved, 1);
    assert!(res.session_dir.join("batch_002.wav").exists());
    assert!(!res.session_dir.join("batch_001.wav").exists());
    assert!(!res.session_dir.join("batch_003.wav").exists());
    assert_eq!(*output.clipboard.lock().unwrap(), vec!["chunk 1 chunk 3"]);

    let history = fs::read_to_string(cfg.history_log_path()).unwrap();
    assert!(history.contains("[FAILED]: simulated whisper crash"));
}

#[test]
fn test_pipeline_skips_pure_silence_without_calling_engine() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.early_pause_seconds = 0.3;
    cfg.chunking.min_chunk_seconds = 0.5;
    cfg.chunking.soft_chunk_seconds = 2.0;
    cfg.chunking.hard_chunk_seconds = 5.0;
    cfg.chunking.silence_skip = true;
    cfg.output.type_text = false;

    let engine = SlowMockEngine::new(None, 5);
    let output = MockOutput::new(vec![None]);
    let res = VoiceInputPipeline::new(cfg.clone(), engine.clone())
        .with_output_backend(output)
        .run_with_reader(Cursor::new(make_pcm(1.0, 0)))
        .unwrap();

    assert!(engine.calls.lock().unwrap().is_empty());
    assert_eq!(res.batches_processed, 0);
    assert_eq!(res.batches_skipped, 1);
    assert_eq!(res.batches_preserved, 0);
    let history = fs::read_to_string(cfg.history_log_path()).unwrap();
    assert!(history.contains("[SKIPPED: silence]"));
}

#[test]
fn test_pipeline_focus_guard_latch_vs_per_batch() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.early_pause_seconds = 0.3;
    cfg.chunking.min_chunk_seconds = 0.4;
    cfg.chunking.grace_window_seconds = 0.0;
    cfg.chunking.soft_chunk_seconds = 0.4;
    cfg.chunking.hard_chunk_seconds = 0.5;
    cfg.output.type_text = true;
    cfg.hyprland.focus_guard = true;

    // 1) Latch mode: starts on 0x111, batch #1 sees 0x222 -> latches off even though batches #2/#3 return to 0x111.
    cfg.hyprland.focus_guard_mode = FocusGuardMode::Latch;
    let out_latch = MockOutput::new(vec![
        Some("0x111"), // initial window
        Some("0x222"), // batch 1 check -> drift!
        Some("0x111"), // never checked because latched
    ]);
    let res_latch = VoiceInputPipeline::new(cfg.clone(), SlowMockEngine::new(None, 20))
        .with_output_backend(out_latch.clone())
        .run_with_reader(Cursor::new(make_pcm(1.3, 2500)))
        .unwrap();
    assert_eq!(*out_latch.window_calls.lock().unwrap(), 2); // initial + batch 1 only
    assert!(out_latch.typed.lock().unwrap().is_empty());
    assert_eq!(res_latch.text, "chunk 1 chunk 2 chunk 3");

    // 2) Per-batch mode: batch #1 skipped (0x222), batches #2 and #3 resume typing when back on 0x111!
    cfg.hyprland.focus_guard_mode = FocusGuardMode::PerBatch;
    let out_pb = MockOutput::new(vec![
        Some("0x111"), // initial window
        Some("0x222"), // batch 1 skipped
        Some("0x111"), // batch 2 typed
        Some("0x111"), // batch 3 typed
    ]);
    let _ = VoiceInputPipeline::new(cfg.clone(), SlowMockEngine::new(None, 20))
        .with_output_backend(out_pb.clone())
        .run_with_reader(Cursor::new(make_pcm(1.3, 2500)))
        .unwrap();
    assert_eq!(*out_pb.typed.lock().unwrap(), vec![" chunk 2", " chunk 3"]);
}
