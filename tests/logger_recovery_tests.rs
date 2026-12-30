use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use tempfile::TempDir;
use voice_input::config::{Config, OutputConfig};
use voice_input::engine::{TranscribeInput, TranscriptionEngine, load_wav_pcm_f32};
use voice_input::logger::{BatchRecord, LogSink, SessionLogger};
use voice_input::output::{CopyOutcome, InjectOutcome, OutputBackend};
use voice_input::recorder::StreamingWavWriter;
use voice_input::recovery::{find_orphaned_batches, recover_orphaned_batches};

fn write_dummy_wav(path: &Path, seconds: f64, rate: u32, sample: i16) {
    let mut w = StreamingWavWriter::create(path, rate, 1, 2).unwrap();
    let n = (seconds * rate as f64) as usize;
    let mut bytes = Vec::with_capacity(n * 2);
    for _ in 0..n {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    w.write(&bytes).unwrap();
    w.close().unwrap();
}

struct NullSink;
impl std::io::Write for NullSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct StubEngine;
impl TranscriptionEngine for StubEngine {
    fn backend_name(&self) -> &'static str {
        "stub"
    }
    fn load(&self) -> Result<()> {
        Ok(())
    }
    fn unload(&self) {}
    fn is_loaded(&self) -> bool {
        true
    }
    fn transcribe(&self, input: TranscribeInput<'_>) -> Result<String> {
        if input.wav_path.file_name().and_then(|s| s.to_str()) == Some("batch_002.wav") {
            bail!("boom");
        }
        Ok("recovered text".to_string())
    }
}

struct ClipCapture {
    copied: Mutex<Vec<String>>,
}
impl OutputBackend for ClipCapture {
    fn active_window_address(&self, _: u64) -> Option<String> {
        None
    }
    fn type_payload(&self, _: &OutputConfig, _: &str) -> InjectOutcome {
        InjectOutcome::Ok
    }
    fn copy_clipboard(&self, _: &OutputConfig, text: &str) -> CopyOutcome {
        self.copied.lock().unwrap().push(text.to_string());
        CopyOutcome::Ok
    }
}

#[test]
fn test_append_and_verify_writes_jsonl_and_history() {
    let tmp = TempDir::new().unwrap();
    let session_dir = tmp.path().join("sessions/20261229-120000");
    let history = tmp.path().join("history.log");
    let wav_path = session_dir.join("batch_001.wav");
    write_dummy_wav(&wav_path, 0.2, 16_000, 1);

    let sink: LogSink = Arc::new(Mutex::new(Box::new(NullSink)));
    let logger = SessionLogger::with_sink("20261229-120000", &session_dir, &history, sink, false, true, true);
    assert!(logger.append_and_verify(1, &wav_path, 5.0, "hello world", Some(1.234), Some(0.247)));

    let content = fs::read_to_string(&logger.jsonl_path).unwrap();
    let rec: BatchRecord = serde_json::from_str(content.trim()).unwrap();
    assert_eq!(rec.batch_id, 1);
    assert_eq!(rec.text.as_deref(), Some("hello world"));
    assert_eq!(rec.status, "processed");
    assert_eq!(rec.transcribe_s, Some(1.234));
    assert_eq!(rec.rtf, Some(0.247));

    let hist = fs::read_to_string(&history).unwrap();
    assert!(hist.contains("hello world"));
    assert!(hist.contains("rec 5.0s, stt 1.23s, 0.25x"));
}

#[test]
fn test_append_skipped_silence_and_failure() {
    let tmp = TempDir::new().unwrap();
    let session_dir = tmp.path().join("sessions/s_sil");
    let history = tmp.path().join("history.log");
    let wav_path = session_dir.join("batch_001.wav");
    write_dummy_wav(&wav_path, 0.2, 16_000, 0);

    let sink: LogSink = Arc::new(Mutex::new(Box::new(NullSink)));
    let logger = SessionLogger::with_sink("s_sil", &session_dir, &history, sink, false, true, true);
    assert!(logger.append_skipped_silence(1, &wav_path, 30.0, 42.6));
    assert!(logger.append_failure(2, &wav_path, 0.5, "decoder exploded"));

    let hist = fs::read_to_string(&history).unwrap();
    assert!(hist.contains("[SKIPPED: silence]"));
    assert!(hist.contains("peak_rms=43"));
    assert!(hist.contains("[FAILED]: decoder exploded"));
}

#[test]
fn test_recovery_transcribes_verified_and_keeps_failed() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();

    let wav1 = cfg.sessions_dir().join("sess_a/batch_001.wav");
    let wav2 = cfg.sessions_dir().join("sess_a/batch_002.wav");
    write_dummy_wav(&wav1, 0.2, 16_000, 100);
    write_dummy_wav(&wav2, 0.2, 16_000, 100);

    assert_eq!(find_orphaned_batches(&cfg.sessions_dir()), vec![wav1.clone(), wav2.clone()]);

    let clip = Arc::new(ClipCapture {
        copied: Mutex::new(Vec::new()),
    });
    let texts = recover_orphaned_batches(&cfg, Arc::new(StubEngine), clip.clone(), None).unwrap();

    assert_eq!(texts, vec!["recovered text"]);
    assert!(!wav1.exists());
    assert!(wav2.exists());
    assert_eq!(*clip.copied.lock().unwrap(), vec!["recovered text"]);

    let records: Vec<BatchRecord> = fs::read_to_string(cfg.sessions_dir().join("sess_a/session.jsonl"))
        .unwrap()
        .lines()
        .map(|ln| serde_json::from_str(ln).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].status, "processed");
    assert_eq!(records[1].status, "failed");
    assert_eq!(records[1].error.as_deref(), Some("boom"));
}

#[test]
fn test_load_wav_pcm_f32_decode_and_rate_validation() {
    let tmp = TempDir::new().unwrap();
    let wav_48k = tmp.path().join("rate48k.wav");
    write_dummy_wav(&wav_48k, 0.01, 48_000, 16384);
    assert!(load_wav_pcm_f32(&wav_48k, 16_000).is_err());

    let wav_16k = tmp.path().join("rate16k.wav");
    write_dummy_wav(&wav_16k, 0.01, 16_000, 16384);
    let samples = load_wav_pcm_f32(&wav_16k, 16_000).unwrap();
    assert_eq!(samples.len(), 160);
    assert!((samples[0] - 0.5).abs() < 1e-6);
}
