use std::fs;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use tempfile::TempDir;
use voice_input::config::{ChunkingMode, Config, OutputConfig};
use voice_input::engine::{TranscribeInput, TranscriptionEngine};
use voice_input::output::{CopyOutcome, InjectOutcome, OutputBackend};
use voice_input::pipeline::VoiceInputPipeline;
use voice_input::streaming::LocalAgreementTracker;

fn make_tone(seconds: f64, amplitude: i16) -> Vec<u8> {
    let n = (seconds * 16_000.0) as usize;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let s = (amplitude as f64
            * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16_000.0).sin())
            as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn make_silence(seconds: f64) -> Vec<u8> {
    vec![0u8; (seconds * 16_000.0) as usize * 2]
}

#[test]
fn test_local_agreement_incremental_commits_and_finalize() {
    // LocalAgreement-2 with 1-word holdback.
    let mut tracker = LocalAgreementTracker::new(2, 1);

    // Pass 1: needs 2 passes to agree -> emits nothing.
    assert!(tracker.push_hypothesis("First second thir").is_empty());

    // Pass 2: agrees on ["First", "second"] (2 words), minus holdback 1 -> emits ["First"].
    assert_eq!(
        tracker.push_hypothesis("First second third four"),
        vec!["First"]
    );

    // Pass 3: agrees on ["First", "second", "third"] (3 words), minus holdback 1 -> emits ["second"].
    // Also verifies punctuation normalization ("second," matches "second").
    assert_eq!(
        tracker.push_hypothesis("First, second, third, fourth, fif"),
        vec!["second,"]
    );

    // Pass 4: agrees through "fourth" (4 words), minus holdback 1 -> emits ["third,"].
    assert_eq!(
        tracker.push_hypothesis("First, second, third, fourth, fifth."),
        vec!["third,"]
    );

    // Finalize at pause: emits ONLY remaining uncommitted tail ["fourth,", "fifth."].
    let (tail, full) = tracker.finalize("First, second, third, fourth, fifth.");
    assert_eq!(tail, vec!["fourth,", "fifth."]);
    assert_eq!(full, "First second, third, fourth, fifth.");
    assert!(tracker.committed_words().is_empty());
}

#[test]
fn test_local_agreement_handles_slight_prefix_reword_without_duplicates() {
    let mut tracker = LocalAgreementTracker::new(2, 0);
    assert!(tracker.push_hypothesis("hello world testing").is_empty());
    assert_eq!(
        tracker.push_hypothesis("hello world testing one"),
        vec!["hello", "world", "testing"]
    );

    // Final pass slightly edits "hello" -> "Hello," and adds "two three".
    let (tail, _full) = tracker.finalize("Hello, world testing one two three");
    assert_eq!(tail, vec!["one", "two", "three"]);
}

/// Paced PCM stream simulating real-time microphone arrival for end-to-end streaming test.
struct PacedReader {
    data: Vec<u8>,
    pos: usize,
    delay_per_read: Duration,
}

impl Read for PacedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        std::thread::sleep(self.delay_per_read);
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

struct ProgressiveMockEngine {
    loaded: AtomicBool,
    calls: AtomicUsize,
}

impl ProgressiveMockEngine {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            loaded: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        })
    }
}

impl TranscriptionEngine for ProgressiveMockEngine {
    fn backend_name(&self) -> &'static str {
        "mock-stream"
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
        self.calls.fetch_add(1, Ordering::SeqCst);
        let secs = input.samples_f32.map(|s| s.len() as f64 / 16_000.0).unwrap_or(0.0);
        // Progressive words revealed as utterance grows (simulates real live speech).
        let text = if secs < 0.7 {
            "one two"
        } else if secs < 1.1 {
            "one two three four"
        } else {
            "one two three four five six"
        };
        Ok(text.to_string())
    }
}

struct CaptureOutput {
    typed: Mutex<Vec<String>>,
    clipboard: Mutex<Vec<String>>,
}

impl CaptureOutput {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            typed: Mutex::new(Vec::new()),
            clipboard: Mutex::new(Vec::new()),
        })
    }
}

impl OutputBackend for CaptureOutput {
    fn active_window_address(&self, _: u64) -> Option<String> {
        Some("0x111".to_string())
    }
    fn type_payload(&self, _: &OutputConfig, payload: &str) -> InjectOutcome {
        self.typed.lock().unwrap().push(payload.to_string());
        InjectOutcome::Ok
    }
    fn copy_clipboard(&self, _: &OutputConfig, text: &str) -> CopyOutcome {
        self.clipboard.lock().unwrap().push(text.to_string());
        CopyOutcome::Ok
    }
}

#[test]
fn test_stream_mode_emits_incrementally_and_commits_cleanly_on_pause() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Stream;
    cfg.chunking.stream_step_ms = 120;
    cfg.chunking.stream_min_audio_ms = 400;
    cfg.chunking.stream_pause_commit_ms = 500;
    cfg.chunking.min_speech_ms = 200;
    cfg.chunking.stream_agreement_passes = 2;
    cfg.chunking.stream_holdback_words = 1;
    cfg.audio.chunk_read_ms = 100;
    cfg.output.type_text = true;

    // 1.5s speech + 0.6s silence (triggers pause commit) -> clean complete utterance.
    let mut pcm = make_tone(1.5, 4000);
    pcm.extend_from_slice(&make_silence(0.6));

    let reader = PacedReader {
        data: pcm,
        pos: 0,
        delay_per_read: Duration::from_millis(30),
    };

    let engine = ProgressiveMockEngine::new();
    let output = CaptureOutput::new();

    let res = VoiceInputPipeline::new(cfg.clone(), engine.clone())
        .with_output_backend(output.clone())
        .run_with_reader(reader)
        .unwrap();

    assert_eq!(res.text, "one two three four five six");
    assert_eq!(res.batches_processed, 1);
    assert_eq!(res.batches_failed, 0);
    assert!(res.copied_to_clipboard);
    // Reconstructed typed stream must match the exact full transcript with zero duplicates/drops.
    let typed_joined = output.typed.lock().unwrap().join("");
    assert_eq!(typed_joined, "one two three four five six");
    // Must have emitted incrementally across multiple typing calls (not one single dump).
    assert!(
        output.typed.lock().unwrap().len() >= 2,
        "expected incremental streaming emissions, got {:?}",
        *output.typed.lock().unwrap()
    );
    // WAV deleted after verified JSONL log.
    let wavs: Vec<_> = fs::read_dir(&res.session_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    assert!(wavs.is_empty());
}

#[test]
fn test_uncommitted_tail_and_stream_telemetry_events() {
    use voice_input::pipeline::PipelineEvent;
    use voice_input::recorder::RecorderEvent;
    use voice_input::worker::WorkerEvent;

    let mut tracker = LocalAgreementTracker::new(2, 1);
    assert_eq!(
        tracker.uncommitted_tail("hello world testing"),
        vec!["hello", "world", "testing"]
    );
    assert!(tracker.push_hypothesis("hello world testing").is_empty());
    assert_eq!(
        tracker.push_hypothesis("hello world testing now"),
        vec!["hello", "world"]
    );
    assert_eq!(
        tracker.uncommitted_tail("hello world testing now"),
        vec!["testing", "now"]
    );

    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Stream;
    cfg.chunking.stream_step_ms = 120;
    cfg.chunking.stream_min_audio_ms = 400;
    cfg.chunking.stream_pause_commit_ms = 500;
    cfg.chunking.min_speech_ms = 200;
    cfg.audio.chunk_read_ms = 100;
    cfg.output.type_text = true;

    let mut pcm = make_tone(1.4, 4000);
    pcm.extend_from_slice(&make_silence(0.6));
    let reader = PacedReader {
        data: pcm,
        pos: 0,
        delay_per_read: Duration::from_millis(25),
    };

    let saw_audio_level = Arc::new(AtomicBool::new(false));
    let saw_stream_update = Arc::new(AtomicBool::new(false));
    let al = saw_audio_level.clone();
    let su = saw_stream_update.clone();

    let res = VoiceInputPipeline::new(cfg, ProgressiveMockEngine::new())
        .with_output_backend(CaptureOutput::new())
        .with_event_callback(move |ev| match ev {
            PipelineEvent::Recorder(RecorderEvent::AudioLevel { .. }) => {
                al.store(true, Ordering::SeqCst);
            }
            PipelineEvent::Worker(WorkerEvent::StreamUpdate { .. }) => {
                su.store(true, Ordering::SeqCst);
            }
            _ => {}
        })
        .run_with_reader(reader)
        .unwrap();

    assert_eq!(res.text, "one two three four five six");
    assert!(saw_audio_level.load(Ordering::SeqCst));
    assert!(saw_stream_update.load(Ordering::SeqCst));
}
