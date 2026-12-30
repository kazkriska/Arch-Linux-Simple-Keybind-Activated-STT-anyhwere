use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::{Arc, Mutex};

use tempfile::TempDir;
use voice_input::config::{ChunkingMode, Config};
use voice_input::logger::{LogSink, SessionLogger};
use voice_input::recorder::{
    AudioChunker, BatchJob, BatchSink, CaptureController, SplitReason, StreamingWavWriter,
    compute_rms,
};

fn make_tone(seconds: f64, amplitude: i16, rate: u32) -> Vec<u8> {
    let n = (seconds * rate as f64) as usize;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let s = (amplitude as f64
            * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin())
            as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn make_silence(seconds: f64, rate: u32) -> Vec<u8> {
    vec![0u8; (seconds * rate as f64) as usize * 2]
}

fn read_wav_pcm(path: &Path) -> Vec<u8> {
    let mut f = File::open(path).unwrap();
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();
    assert_eq!(&buf[0..4], b"RIFF");
    assert_eq!(&buf[8..12], b"WAVE");
    let channels = u16::from_le_bytes([buf[22], buf[23]]);
    let rate = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
    let bits = u16::from_le_bytes([buf[34], buf[35]]);
    let data_len = u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]) as usize;
    assert_eq!(channels, 1);
    assert_eq!(rate, 16_000);
    assert_eq!(bits, 16);
    assert_eq!(buf.len() - 44, data_len);
    buf[44..].to_vec()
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

fn make_test_logger(dir: &Path, id: &str, cfg: &Config) -> (SessionLogger, Arc<Mutex<Vec<u8>>>) {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let sink: LogSink = Arc::new(Mutex::new(Box::new(SharedBuf(buf.clone()))));
    let logger = SessionLogger::with_sink(
        id,
        dir.join("sessions").join(id),
        cfg.history_log_path(),
        sink,
        false,
        true,
        true,
    );
    (logger, buf)
}

struct RecordingSink {
    busy: bool,
    jobs: Vec<BatchJob>,
}

impl RecordingSink {
    fn new(busy: bool) -> Self {
        Self {
            busy,
            jobs: Vec::new(),
        }
    }
}

impl BatchSink for RecordingSink {
    fn is_busy(&self) -> bool {
        self.busy
    }
    fn enqueue(&mut self, job: BatchJob) {
        self.jobs.push(job);
    }
    fn finish(&mut self) {}
}

#[test]
fn test_compute_rms_silence_and_loud() {
    assert_eq!(compute_rms(&[]), 0.0);
    assert_eq!(compute_rms(&make_silence(0.1, 16_000)), 0.0);
    let tone_rms = compute_rms(&make_tone(0.1, 2000, 16_000));
    assert!(tone_rms > 1300.0 && tone_rms < 1500.0, "rms={tone_rms}");

    let mut odd = make_tone(0.05, 2000, 16_000);
    odd.push(0x7f);
    assert!(compute_rms(&odd) > 1000.0);
}

#[test]
fn test_streaming_wav_writer_valid_after_sync_before_close() {
    let tmp = TempDir::new().unwrap();
    let wav_path = tmp.path().join("crash_test.wav");
    let pcm = make_tone(0.5, 3000, 16_000);

    let mut writer = StreamingWavWriter::create(&wav_path, 16_000, 1, 2).unwrap();
    writer.write(&pcm).unwrap();
    writer.sync().unwrap();

    // Simulate crash read-back while file handle is still open.
    assert_eq!(read_wav_pcm(&wav_path), pcm);

    writer.close().unwrap();
    assert_eq!(read_wav_pcm(&wav_path), pcm);
}

#[test]
fn test_chunker_soft_pause_split_zero_dropped_bytes() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.early_pause_seconds = 0.5;
    cfg.chunking.min_chunk_seconds = 1.0;
    cfg.chunking.soft_chunk_seconds = 1.0;
    cfg.chunking.hard_chunk_seconds = 3.0;
    cfg.chunking.silence_split_ms = 300;
    cfg.chunking.silence_rms_threshold = 150.0;
    cfg.audio.chunk_read_ms = 100;
    cfg.audio.flush_interval_s = 0.5;

    let mut pcm = make_tone(1.0, 4000, 16_000);
    pcm.extend_from_slice(&make_silence(0.3, 16_000));
    pcm.extend_from_slice(&make_tone(0.7, 4000, 16_000));

    let (logger, log_buf) = make_test_logger(tmp.path(), "s1", &cfg);
    let mut sink = RecordingSink::new(true);

    AudioChunker::new(&cfg, &logger.session_dir, logger.clone(), CaptureController::new())
        .run_with_reader(Cursor::new(pcm.clone()), &mut sink)
        .unwrap();

    assert_eq!(sink.jobs.len(), 2);
    assert_eq!(sink.jobs[0].split_reason, SplitReason::PauseSplit);
    assert_eq!(sink.jobs[1].split_reason, SplitReason::Stopped);
    assert_eq!(
        sink.jobs[0].samples_f32.len() + sink.jobs[1].samples_f32.len(),
        pcm.len() / 2
    );

    let reconstructed: Vec<u8> = sink
        .jobs
        .iter()
        .flat_map(|j| read_wav_pcm(&j.wav_path))
        .collect();
    assert_eq!(reconstructed, pcm);
    let out = String::from_utf8(log_buf.lock().unwrap().clone()).unwrap();
    assert!(out.contains("Pause Split"));
}

#[test]
fn test_chunker_hard_cap_continuous_speech_zero_dropped_bytes() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.early_pause_seconds = 0.3;
    cfg.chunking.min_chunk_seconds = 0.5;
    cfg.chunking.soft_chunk_seconds = 0.5;
    cfg.chunking.hard_chunk_seconds = 1.0;
    cfg.chunking.silence_split_ms = 300;
    cfg.audio.chunk_read_ms = 100;
    cfg.audio.flush_interval_s = 0.5;

    let pcm = make_tone(2.3, 5000, 16_000);
    let (logger, log_buf) = make_test_logger(tmp.path(), "s2", &cfg);
    let mut sink = RecordingSink::new(true);

    AudioChunker::new(&cfg, &logger.session_dir, logger.clone(), CaptureController::new())
        .run_with_reader(Cursor::new(pcm.clone()), &mut sink)
        .unwrap();

    assert_eq!(sink.jobs.len(), 3);
    assert_eq!(sink.jobs[0].split_reason, SplitReason::MaxLength);
    assert_eq!(sink.jobs[1].split_reason, SplitReason::MaxLength);
    assert_eq!(sink.jobs[2].split_reason, SplitReason::Stopped);

    let reconstructed: Vec<u8> = sink
        .jobs
        .iter()
        .flat_map(|j| read_wav_pcm(&j.wav_path))
        .collect();
    assert_eq!(reconstructed, pcm);
    let out = String::from_utf8(log_buf.lock().unwrap().clone()).unwrap();
    assert!(out.contains("Max Length Reached"));
}

#[test]
fn test_chunker_demand_driven_worker_ready_and_dip_split() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Adaptive;
    cfg.chunking.enable_dip_split = true;
    cfg.chunking.early_pause_seconds = 3.0;
    cfg.chunking.min_chunk_seconds = 5.0;
    cfg.chunking.grace_window_seconds = 1.5;
    cfg.chunking.short_pause_ms = 250;
    cfg.chunking.dip_rms_ratio = 0.30;
    cfg.chunking.soft_chunk_seconds = 30.0;
    cfg.chunking.hard_chunk_seconds = 60.0;
    cfg.chunking.silence_rms_threshold = 150.0;
    cfg.audio.chunk_read_ms = 100;
    cfg.audio.flush_interval_s = 5.0;

    // Case A: early pause split between 3s-5s when worker is idle.
    let mut pcm_early = make_tone(3.0, 4000, 16_000);
    pcm_early.extend_from_slice(&make_silence(0.3, 16_000));
    pcm_early.extend_from_slice(&make_tone(0.5, 4000, 16_000));
    let (log_early, _) = make_test_logger(tmp.path(), "s_early", &cfg);
    let mut sink_early = RecordingSink::new(false);
    AudioChunker::new(
        &cfg,
        &log_early.session_dir,
        log_early.clone(),
        CaptureController::new(),
    )
    .run_with_reader(Cursor::new(pcm_early.clone()), &mut sink_early)
    .unwrap();
    assert_eq!(sink_early.jobs.len(), 2);
    assert_eq!(sink_early.jobs[0].split_reason, SplitReason::PauseSplit);
    assert!((sink_early.jobs[0].duration_s - 3.3).abs() < 0.05);
    let rec_a: Vec<u8> = sink_early
        .jobs
        .iter()
        .flat_map(|j| read_wav_pcm(&j.wav_path))
        .collect();
    assert_eq!(rec_a, pcm_early);

    // Case B: non-silent amplitude dip during grace window triggers dip_split.
    let mut pcm_dip = make_tone(5.2, 5000, 16_000);
    pcm_dip.extend_from_slice(&make_tone(0.1, 400, 16_000));
    pcm_dip.extend_from_slice(&make_tone(0.5, 5000, 16_000));
    let (log_dip, out_dip) = make_test_logger(tmp.path(), "s_dip", &cfg);
    let mut sink_dip = RecordingSink::new(false);
    AudioChunker::new(
        &cfg,
        &log_dip.session_dir,
        log_dip.clone(),
        CaptureController::new(),
    )
    .run_with_reader(Cursor::new(pcm_dip.clone()), &mut sink_dip)
    .unwrap();
    assert_eq!(sink_dip.jobs.len(), 2);
    assert_eq!(sink_dip.jobs[0].split_reason, SplitReason::DipSplit);
    assert!((sink_dip.jobs[0].duration_s - 5.3).abs() < 0.05);
    assert!(String::from_utf8(out_dip.lock().unwrap().clone())
        .unwrap()
        .contains("Dip Split"));

    // Case C: nonstop speech with no dip forces worker_ready split after grace window (+1.5s).
    let pcm_grace = make_tone(7.0, 5000, 16_000);
    let (log_grace, out_grace) = make_test_logger(tmp.path(), "s_grace", &cfg);
    let mut sink_grace = RecordingSink::new(false);
    AudioChunker::new(
        &cfg,
        &log_grace.session_dir,
        log_grace.clone(),
        CaptureController::new(),
    )
    .run_with_reader(Cursor::new(pcm_grace.clone()), &mut sink_grace)
    .unwrap();
    assert_eq!(sink_grace.jobs.len(), 2);
    assert_eq!(sink_grace.jobs[0].split_reason, SplitReason::WorkerReady);
    assert!((sink_grace.jobs[0].duration_s - 6.5).abs() < 0.05);
    assert!(String::from_utf8(out_grace.lock().unwrap().clone())
        .unwrap()
        .contains("Worker Ready"));
}

#[test]
fn test_chunker_silence_does_not_spam_early_cuts() {
    let tmp = TempDir::new().unwrap();

    let mut cfg_short = Config::default();
    cfg_short.storage.state_dir = tmp.path().to_path_buf();
    cfg_short.chunking.early_pause_seconds = 1.0;
    cfg_short.chunking.min_chunk_seconds = 2.0;
    cfg_short.chunking.soft_chunk_seconds = 20.0;
    cfg_short.chunking.hard_chunk_seconds = 30.0;
    cfg_short.chunking.silence_skip = true;
    cfg_short.audio.flush_interval_s = 5.0;

    let (log1, _) = make_test_logger(tmp.path(), "sil1", &cfg_short);
    let mut sink1 = RecordingSink::new(false);
    AudioChunker::new(
        &cfg_short,
        &log1.session_dir,
        log1.clone(),
        CaptureController::new(),
    )
    .run_with_reader(Cursor::new(make_silence(10.0, 16_000)), &mut sink1)
    .unwrap();
    assert_eq!(sink1.jobs.len(), 1);
    assert_eq!(sink1.jobs[0].split_reason, SplitReason::Stopped);
    assert!(!sink1.jobs[0].has_speech);

    let mut cfg_ceil = cfg_short.clone();
    cfg_ceil.chunking.soft_chunk_seconds = 4.0;
    cfg_ceil.chunking.hard_chunk_seconds = 10.0;
    let pcm_long = make_silence(5.5, 16_000);
    let (log2, _) = make_test_logger(tmp.path(), "sil2", &cfg_ceil);
    let mut sink2 = RecordingSink::new(false);
    AudioChunker::new(
        &cfg_ceil,
        &log2.session_dir,
        log2.clone(),
        CaptureController::new(),
    )
    .run_with_reader(Cursor::new(pcm_long.clone()), &mut sink2)
    .unwrap();
    assert_eq!(sink2.jobs.len(), 2);
    assert_eq!(sink2.jobs[0].split_reason, SplitReason::Silence);
    assert!((sink2.jobs[0].duration_s - 4.0).abs() < 0.05);
    assert!(!sink2.jobs[0].has_speech);
    assert_eq!(sink2.jobs[1].split_reason, SplitReason::Stopped);
}

#[test]
fn test_chunker_batch_mode_never_cuts_early_at_5s() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Batch;
    cfg.chunking.early_pause_seconds = 3.0;
    cfg.chunking.min_chunk_seconds = 5.0;
    cfg.chunking.soft_chunk_seconds = 10.0;
    cfg.chunking.hard_chunk_seconds = 20.0;
    cfg.chunking.silence_split_ms = 400;
    cfg.audio.flush_interval_s = 5.0;

    // 7s speech with a 0.5s pause at 4s, worker completely idle -> MUST stay 1 single batch in Batch mode!
    let mut pcm = make_tone(4.0, 4000, 16_000);
    pcm.extend_from_slice(&make_silence(0.5, 16_000));
    pcm.extend_from_slice(&make_tone(3.0, 4000, 16_000));

    let (log, _) = make_test_logger(tmp.path(), "batch1", &cfg);
    let mut sink = RecordingSink::new(false);
    AudioChunker::new(&cfg, &log.session_dir, log.clone(), CaptureController::new())
        .run_with_reader(Cursor::new(pcm.clone()), &mut sink)
        .unwrap();

    assert_eq!(sink.jobs.len(), 1);
    assert_eq!(sink.jobs[0].split_reason, SplitReason::Stopped);
    assert_eq!(read_wav_pcm(&sink.jobs[0].wav_path), pcm);
}

#[test]
fn test_chunker_min_speech_ms_debounce_blocks_noise_spike() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = Config::default();
    cfg.storage.state_dir = tmp.path().to_path_buf();
    cfg.chunking.mode = ChunkingMode::Batch;
    cfg.chunking.min_speech_ms = 300;
    cfg.chunking.silence_rms_threshold = 150.0;
    cfg.chunking.silence_skip = true;
    cfg.audio.flush_interval_s = 5.0;

    // 1.5s silence + single 100ms loud click/breath + 1.5s silence -> still treated as silence (has_speech=false)!
    let mut pcm = make_silence(1.5, 16_000);
    pcm.extend_from_slice(&make_tone(0.1, 3000, 16_000));
    pcm.extend_from_slice(&make_silence(1.5, 16_000));

    let (log, _) = make_test_logger(tmp.path(), "debounce1", &cfg);
    let mut sink = RecordingSink::new(false);
    AudioChunker::new(&cfg, &log.session_dir, log.clone(), CaptureController::new())
        .run_with_reader(Cursor::new(pcm), &mut sink)
        .unwrap();

    assert_eq!(sink.jobs.len(), 1);
    assert!(
        !sink.jobs[0].has_speech,
        "100ms spike must not satisfy min_speech_ms=300"
    );
}
