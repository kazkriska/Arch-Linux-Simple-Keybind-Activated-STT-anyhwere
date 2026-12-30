//! Continuous PipeWire/PulseAudio raw PCM capture, crash-safe `StreamingWavWriter`,
//! in-memory `f32` sample buffering, and `v2.1` demand-driven adaptive chunking.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::config::{AudioBackendKind, AudioConfig, Config};
use crate::logger::SessionLogger;

const EPS: f64 = 1e-9;

/// Reason a rolling PCM batch was sealed and enqueued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitReason {
    MaxLength,
    PauseSplit,
    DipSplit,
    WorkerReady,
    Silence,
    Stopped,
}

impl SplitReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MaxLength => "max_length",
            Self::PauseSplit => "pause_split",
            Self::DipSplit => "dip_split",
            Self::WorkerReady => "worker_ready",
            Self::Silence => "silence",
            Self::Stopped => "stopped",
        }
    }

    pub fn display_label(&self) -> &'static str {
        match self {
            Self::MaxLength => "Max Length Reached",
            Self::PauseSplit => "Pause Split",
            Self::DipSplit => "Dip Split",
            Self::WorkerReady => "Worker Ready",
            Self::Silence => "Silence Window",
            Self::Stopped => "Recording Stopped",
        }
    }
}

/// Sealed batch ready for transcription.
///
/// Carries BOTH the crash-safe `wav_path` on disk AND the already-converted
/// in-memory `samples_f32` so the worker never re-reads the WAV file during
/// normal operation (zero disk read-back, zero temporary decoding copies).
#[derive(Debug, Clone)]
pub struct BatchJob {
    pub batch_id: usize,
    pub wav_path: PathBuf,
    pub samples_f32: Vec<f32>,
    pub duration_s: f64,
    pub split_reason: SplitReason,
    pub peak_rms: f64,
    pub has_speech: bool,
}

/// Compute RMS amplitude for little-endian signed 16-bit PCM bytes.
///
/// Zero heap allocations; safely ignores a trailing odd byte.
pub fn compute_rms(pcm_bytes: &[u8]) -> f64 {
    let chunks = pcm_bytes.chunks_exact(2);
    let count = chunks.len();
    if count == 0 {
        return 0.0;
    }
    let sum_sq: f64 = chunks
        .map(|pair| {
            let s = i16::from_le_bytes([pair[0], pair[1]]) as f64;
            s * s
        })
        .sum();
    (sum_sq / count as f64).sqrt()
}

/// Append little-endian signed 16-bit PCM bytes normalized to `[-1.0, 1.0]` `f32`.
pub fn append_s16le_as_f32(pcm_bytes: &[u8], out: &mut Vec<f32>) {
    let samples = pcm_bytes.chunks_exact(2);
    out.reserve(samples.len());
    for pair in samples {
        let s = i16::from_le_bytes([pair[0], pair[1]]);
        out.push(s as f32 / 32768.0);
    }
}

/// Writes s16 PCM frames to a WAV file with crash-safe periodic RIFF header sync.
pub struct StreamingWavWriter {
    pub path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_width: u16,
    pub data_bytes: u64,
    file: Option<File>,
}

impl StreamingWavWriter {
    pub fn create(
        path: impl Into<PathBuf>,
        sample_rate: u32,
        channels: u16,
        sample_width: u16,
    ) -> io::Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(&path)?;
        let header = build_wav_header(sample_rate, channels, sample_width, 0);
        file.write_all(&header)?;
        Ok(Self {
            path,
            sample_rate,
            channels,
            sample_width,
            data_bytes: 0,
            file: Some(file),
        })
    }

    pub fn bytes_per_second(&self) -> u64 {
        self.sample_rate as u64 * self.channels as u64 * self.sample_width as u64
    }

    pub fn duration_s(&self) -> f64 {
        let bps = self.bytes_per_second();
        if bps == 0 {
            0.0
        } else {
            self.data_bytes as f64 / bps as f64
        }
    }

    pub fn write(&mut self, pcm_bytes: &[u8]) -> io::Result<()> {
        if pcm_bytes.is_empty() {
            return Ok(());
        }
        if let Some(file) = self.file.as_mut() {
            file.write_all(pcm_bytes)?;
            self.data_bytes += pcm_bytes.len() as u64;
        }
        Ok(())
    }

    /// Patch RIFF/data chunk sizes in the header and `fsync` so partial files remain playable after `kill -9`.
    pub fn sync(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.as_mut() {
            let data_u32 = self.data_bytes.min(u32::MAX as u64 - 36) as u32;
            let riff_u32 = 36u32.saturating_add(data_u32);
            file.seek(SeekFrom::Start(4))?;
            file.write_all(&riff_u32.to_le_bytes())?;
            file.seek(SeekFrom::Start(40))?;
            file.write_all(&data_u32.to_le_bytes())?;
            file.seek(SeekFrom::End(0))?;
            file.flush()?;
            file.sync_all()?;
        }
        Ok(())
    }

    pub fn close(&mut self) -> io::Result<()> {
        let sync_res = self.sync();
        self.file = None;
        sync_res
    }
}

impl Drop for StreamingWavWriter {
    fn drop(&mut self) {
        if self.file.is_some() {
            let _ = self.close();
        }
    }
}

fn build_wav_header(sample_rate: u32, channels: u16, sample_width: u16, data_bytes: u32) -> [u8; 44] {
    let byte_rate = sample_rate * channels as u32 * sample_width as u32;
    let block_align = channels * sample_width;
    let bits_per_sample = sample_width * 8;
    let mut buf = [0u8; 44];
    buf[0..4].copy_from_slice(b"RIFF");
    buf[4..8].copy_from_slice(&36u32.saturating_add(data_bytes).to_le_bytes());
    buf[8..12].copy_from_slice(b"WAVE");
    buf[12..16].copy_from_slice(b"fmt ");
    buf[16..20].copy_from_slice(&16u32.to_le_bytes());
    buf[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    buf[22..24].copy_from_slice(&channels.to_le_bytes());
    buf[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    buf[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    buf[32..34].copy_from_slice(&block_align.to_le_bytes());
    buf[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    buf[36..40].copy_from_slice(b"data");
    buf[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    buf
}

/// Cached PipeWire / PulseAudio capture command verified once at startup.
#[derive(Debug, Clone)]
pub struct ResolvedCaptureCmd {
    pub program: PathBuf,
    pub args: Vec<String>,
}

fn which_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn pw_record_supports_raw(pw_path: &Path) -> bool {
    Command::new(pw_path)
        .arg("--help")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map(|out| {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            stdout.contains("--raw") || stderr.contains("--raw")
        })
        .unwrap_or(false)
}

fn build_pw_record_cmd(pw_path: PathBuf, audio: &AudioConfig) -> ResolvedCaptureCmd {
    let mut args = vec![
        "--raw".to_string(),
        "--rate".to_string(),
        audio.sample_rate.to_string(),
        "--channels".to_string(),
        audio.channels.to_string(),
        "--format".to_string(),
        "s16".to_string(),
    ];
    if let Some(target) = &audio.target_device {
        args.push("--target".to_string());
        args.push(target.clone());
    }
    args.push("-".to_string());
    ResolvedCaptureCmd {
        program: pw_path,
        args,
    }
}

fn build_parecord_cmd(pa_path: PathBuf, audio: &AudioConfig) -> ResolvedCaptureCmd {
    let mut args = vec![
        "--raw".to_string(),
        format!("--rate={}", audio.sample_rate),
        format!("--channels={}", audio.channels),
        "--format=s16le".to_string(),
        format!("--latency-msec={}", audio.parecord_latency_ms),
    ];
    if let Some(target) = &audio.target_device {
        args.push(format!("--device={target}"));
    }
    ResolvedCaptureCmd {
        program: pa_path,
        args,
    }
}

/// Detect and validate the configured audio capture backend (`pw-record --raw` or `parecord`).
///
/// In daemon mode this is called once and cached so keypresses incur zero probe latency.
pub fn resolve_and_check_audio_backend(audio: &AudioConfig) -> Result<ResolvedCaptureCmd> {
    let cmd = match audio.backend {
        AudioBackendKind::PwRecord => {
            let pw = which_in_path("pw-record")
                .context("pw-record not found in PATH (audio.backend = 'pw-record')")?;
            if !pw_record_supports_raw(&pw) {
                bail!("pw-record does not support --raw mode");
            }
            build_pw_record_cmd(pw, audio)
        }
        AudioBackendKind::Parecord => {
            let pa = which_in_path("parecord")
                .context("parecord not found in PATH (audio.backend = 'parecord')")?;
            build_parecord_cmd(pa, audio)
        }
        AudioBackendKind::Auto => {
            if let Some(pw) = which_in_path("pw-record")
                && pw_record_supports_raw(&pw)
            {
                build_pw_record_cmd(pw, audio)
            } else if let Some(pa) = which_in_path("parecord") {
                build_parecord_cmd(pa, audio)
            } else {
                bail!(
                    "No supported PipeWire capture tool found (need pw-record with --raw or parecord)."
                );
            }
        }
    };

    let output = Command::new(&cmd.program)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| {
            format!(
                "Audio backend health check failed for {}",
                cmd.program.display()
            )
        })?;
    if !output.status.success() {
        bail!(
            "{} --version failed (status={})",
            cmd.program.display(),
            output.status
        );
    }

    Ok(cmd)
}

/// Event emitted during recording for UI/D-Bus notifications or tests.
#[derive(Debug, Clone)]
pub enum RecorderEvent {
    RecordingTick {
        batch_id: usize,
        batch_elapsed_s: u64,
        total_elapsed_s: u64,
    },
    BatchSealed {
        batch_id: usize,
        duration_s: f64,
        reason: SplitReason,
        queued: bool,
        has_speech: bool,
        peak_rms: f64,
    },
    AudioLevel {
        rms: f64,
        peak_rms: f64,
        is_speech: bool,
        silence_ms: f64,
        speech_ms: f64,
    },
}

/// Handle allowing external threads (Ctrl+C, daemon `stop`, max-turn timer) to stop capture immediately.
#[derive(Clone, Default)]
pub struct CaptureController {
    stop_flag: Arc<AtomicBool>,
    child_pid: Arc<Mutex<Option<u32>>>,
}

impl CaptureController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_stopped(&self) -> bool {
        self.stop_flag.load(Ordering::SeqCst)
    }

    /// Signal capture loop to stop and send `SIGTERM` to the active capture process if any.
    pub fn request_stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let pid_opt = *self.child_pid.lock().unwrap();
        if let Some(pid) = pid_opt {
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
        }
    }

    pub(crate) fn set_child_pid(&self, pid: Option<u32>) {
        *self.child_pid.lock().unwrap() = pid;
    }
}

/// Summary returned after `AudioChunker::run` finishes.
#[derive(Debug, Clone, Default)]
pub struct ChunkerSummary {
    pub total_duration_s: f64,
    pub batches_created: usize,
}

/// Callback interface for checking worker queue state & submitting sealed batches.
pub trait BatchSink {
    fn is_busy(&self) -> bool;
    fn enqueue(&mut self, job: BatchJob);
    fn finish(&mut self);
}

/// Continuous PCM reader and `v2.1` demand-driven adaptive chunker.
pub struct AudioChunker<'a> {
    config: &'a Config,
    session_dir: PathBuf,
    logger: SessionLogger,
    controller: CaptureController,
    cached_cmd: Option<ResolvedCaptureCmd>,
    capture_wav_copy: Option<PathBuf>,
    on_event: Option<Box<dyn FnMut(RecorderEvent) + Send + 'a>>,
}

impl<'a> AudioChunker<'a> {
    pub fn new(
        config: &'a Config,
        session_dir: impl Into<PathBuf>,
        logger: SessionLogger,
        controller: CaptureController,
    ) -> Self {
        Self {
            config,
            session_dir: session_dir.into(),
            logger,
            controller,
            cached_cmd: None,
            capture_wav_copy: None,
            on_event: None,
        }
    }

    pub fn with_cached_cmd(mut self, cmd: Option<ResolvedCaptureCmd>) -> Self {
        self.cached_cmd = cmd;
        self
    }

    pub fn with_capture_wav_copy(mut self, path: Option<PathBuf>) -> Self {
        self.capture_wav_copy = path;
        self
    }

    pub fn with_event_callback<F>(mut self, cb: F) -> Self
    where
        F: FnMut(RecorderEvent) + Send + 'a,
    {
        self.on_event = Some(Box::new(cb));
        self
    }

    /// Run live capture from PipeWire / PulseAudio until stopped or EOF.
    pub fn run_live<S: BatchSink>(mut self, sink: &mut S) -> Result<ChunkerSummary> {
        let cmd = match self.cached_cmd.take() {
            Some(c) => c,
            None => resolve_and_check_audio_backend(&self.config.audio)?,
        };

        let mut child = Command::new(&cmd.program)
            .args(&cmd.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("Failed to spawn {}", cmd.program.display()))?;

        self.controller.set_child_pid(Some(child.id()));
        let stdout = child
            .stdout
            .take()
            .context("Capture process stdout pipe was not created")?;

        let result = self.run_with_reader(stdout, sink);

        // Ensure child terminates cleanly (SIGTERM already sent by controller if requested).
        terminate_child(&mut child);
        self.controller.set_child_pid(None);

        if let Some(mut stderr) = child.stderr.take() {
            let mut tail = String::new();
            let _ = stderr.read_to_string(&mut tail);
            let tail = tail.trim();
            if !tail.is_empty() && !self.controller.is_stopped() {
                if let Ok(ref summary) = result
                    && summary.batches_created == 0
                {
                    self.logger.emit(&format!("Audio capture notice: {tail}"));
                }
            }
        }

        result
    }

    /// Run the adaptive chunking loop over any `Read` stream of raw `s16le` PCM bytes.
    pub fn run_with_reader<R: Read, S: BatchSink>(
        &mut self,
        mut reader: R,
        sink: &mut S,
    ) -> Result<ChunkerSummary> {
        let mut summary = ChunkerSummary::default();
        let mut batch_id: usize = 1;
        let mut writer: Option<StreamingWavWriter> = None;
        let mut samples_f32: Vec<f32> = Vec::new();
        let mut last_sync_at = Instant::now();
        let mut last_elapsed_shown: Option<u64> = None;
        let mut silence_ms = 0.0_f64;
        let mut speech_ms = 0.0_f64;
        let mut peak_rms = 0.0_f64;
        let mut has_speech = false;
        let mut speech_rms_ema = 0.0_f64;
        let mut grace_started_at: Option<f64> = None;

        let bytes_per_read = self.config.audio.bytes_per_read();
        let bytes_per_sec = self.config.audio.bytes_per_second() as f64;
        let frame_bytes = self.config.audio.frame_bytes();
        let expected_cap_samples = (self.config.audio.sample_rate as f64
            * self.config.chunking.min_chunk_seconds.max(5.0)) as usize;
        let flush_interval = Duration::from_secs_f64(self.config.audio.flush_interval_s);
        let max_turn_s = self.config.daemon.max_turn_seconds;

        let mut read_buf = vec![0u8; bytes_per_read];
        let mut carryover: Vec<u8> = Vec::with_capacity(frame_bytes);
        let mut aligned: Vec<u8> = Vec::with_capacity(bytes_per_read + frame_bytes);

        let mut copy_writer = self.capture_wav_copy.as_ref().and_then(|p| {
            StreamingWavWriter::create(
                p,
                self.config.audio.sample_rate,
                self.config.audio.channels,
                AudioConfig::SAMPLE_WIDTH as u16,
            )
            .ok()
        });

        let loop_res: Result<()> = (|| {
            while !self.controller.is_stopped() {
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
                    let wav_path = self.session_dir.join(format!("batch_{batch_id:03}.wav"));
                    writer = Some(StreamingWavWriter::create(
                        wav_path,
                        self.config.audio.sample_rate,
                        self.config.audio.channels,
                        AudioConfig::SAMPLE_WIDTH as u16,
                    )?);
                    samples_f32 = Vec::with_capacity(expected_cap_samples);
                    last_sync_at = Instant::now();
                    last_elapsed_shown = None;
                    silence_ms = 0.0;
                    speech_ms = 0.0;
                    peak_rms = 0.0;
                    has_speech = false;
                    speech_rms_ema = 0.0;
                    grace_started_at = None;
                }

                let w = writer.as_mut().unwrap();
                w.write(&aligned)?;
                append_s16le_as_f32(&aligned, &mut samples_f32);

                let elapsed = w.duration_s();
                let elapsed_int = elapsed.floor() as u64;
                if last_elapsed_shown != Some(elapsed_int) {
                    self.logger.update_recording(batch_id, elapsed_int);
                    last_elapsed_shown = Some(elapsed_int);
                    if let Some(cb) = self.on_event.as_mut() {
                        cb(RecorderEvent::RecordingTick {
                            batch_id,
                            batch_elapsed_s: elapsed_int,
                            total_elapsed_s: (summary.total_duration_s + elapsed).floor() as u64,
                        });
                    }
                }

                if last_sync_at.elapsed() >= flush_interval {
                    w.sync()?;
                    last_sync_at = Instant::now();
                }

                let rms = compute_rms(&aligned);
                peak_rms = peak_rms.max(rms);
                let chunk_ms = (aligned.len() as f64 / bytes_per_sec) * 1000.0;
                let c = &self.config.chunking;
                let is_silent_frame = rms < c.silence_rms_threshold;

                if is_silent_frame {
                    silence_ms += chunk_ms;
                } else {
                    silence_ms = 0.0;
                    speech_ms += chunk_ms;
                    if speech_ms >= c.min_speech_ms as f64 - EPS {
                        has_speech = true;
                    }
                    speech_rms_ema = if speech_rms_ema == 0.0 {
                        rms
                    } else {
                        0.3 * rms + 0.7 * speech_rms_ema
                    };
                }

                if let Some(cb) = self.on_event.as_mut() {
                    cb(RecorderEvent::AudioLevel {
                        rms,
                        peak_rms,
                        is_speech: has_speech,
                        silence_ms,
                        speech_ms,
                    });
                }

                // Optional global max-turn safety cap.
                if max_turn_s > 0 && (summary.total_duration_s + elapsed) >= max_turn_s as f64 - EPS
                {
                    self.logger
                        .emit(&format!("Max turn limit ({max_turn_s}s) reached — stopping capture."));
                    break;
                }

                let worker_free = !sink.is_busy();
                let is_batch_mode = c.mode == crate::config::ChunkingMode::Batch;
                let mut split_reason: Option<SplitReason> = None;

                if elapsed >= c.hard_chunk_seconds - EPS {
                    split_reason = Some(if c.silence_skip && !has_speech {
                        SplitReason::Silence
                    } else {
                        SplitReason::MaxLength
                    });
                } else if c.silence_skip && !has_speech && elapsed >= c.soft_chunk_seconds - EPS {
                    split_reason = Some(SplitReason::Silence);
                } else if !is_batch_mode && worker_free && (has_speech || !c.silence_skip) {
                    if elapsed >= c.early_pause_seconds - EPS
                        && elapsed < c.min_chunk_seconds - EPS
                        && silence_ms >= c.short_pause_ms as f64 - EPS
                    {
                        split_reason = Some(SplitReason::PauseSplit);
                    } else if elapsed >= c.min_chunk_seconds - EPS {
                        let grace_start = *grace_started_at.get_or_insert(elapsed);
                        let is_dip = is_silent_frame
                            || (c.enable_dip_split
                                && speech_rms_ema > 0.0
                                && rms < c.dip_rms_ratio * speech_rms_ema);
                        if c.grace_window_seconds <= 0.0 {
                            split_reason = Some(SplitReason::WorkerReady);
                        } else if is_dip {
                            split_reason = Some(if is_silent_frame {
                                SplitReason::PauseSplit
                            } else {
                                SplitReason::DipSplit
                            });
                        } else if (elapsed - grace_start) >= c.grace_window_seconds - EPS {
                            split_reason = Some(SplitReason::WorkerReady);
                        }
                    }
                } else {
                    grace_started_at = None;
                    if elapsed >= c.soft_chunk_seconds - EPS
                        && silence_ms >= c.silence_split_ms as f64 - EPS
                    {
                        split_reason = Some(if c.silence_skip && !has_speech {
                            SplitReason::Silence
                        } else {
                            SplitReason::PauseSplit
                        });
                    }
                }

                if let Some(reason) = split_reason {
                    let w_owned = writer.take().unwrap();
                    let samples_owned = std::mem::take(&mut samples_f32);
                    self.seal_and_enqueue(
                        w_owned,
                        samples_owned,
                        batch_id,
                        reason,
                        peak_rms,
                        has_speech,
                        sink,
                        &mut summary,
                    );
                    batch_id += 1;
                    silence_ms = 0.0;
                    speech_ms = 0.0;
                    peak_rms = 0.0;
                    has_speech = false;
                    speech_rms_ema = 0.0;
                    grace_started_at = None;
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

        if let Some(w_owned) = writer.take() {
            let samples_owned = std::mem::take(&mut samples_f32);
            self.seal_and_enqueue(
                w_owned,
                samples_owned,
                batch_id,
                SplitReason::Stopped,
                peak_rms,
                has_speech,
                sink,
                &mut summary,
            );
        }

        sink.finish();
        loop_res?;
        Ok(summary)
    }

    #[allow(clippy::too_many_arguments)]
    fn seal_and_enqueue<S: BatchSink>(
        &mut self,
        mut writer: StreamingWavWriter,
        samples_f32: Vec<f32>,
        batch_id: usize,
        reason: SplitReason,
        peak_rms: f64,
        has_speech: bool,
        sink: &mut S,
        summary: &mut ChunkerSummary,
    ) {
        let duration = writer.duration_s();
        let data_bytes = writer.data_bytes;
        let wav_path = writer.path.clone();
        let _ = writer.close();

        if data_bytes == 0 {
            let _ = fs::remove_file(&wav_path);
            return;
        }

        summary.batches_created += 1;
        summary.total_duration_s += duration;
        let rounded_s = duration.round() as u64;

        self.logger.emit(&format!(
            "[Batch #{batch_id}]: {} ({rounded_s}s)",
            reason.display_label()
        ));

        let was_busy = sink.is_busy();
        let job = BatchJob {
            batch_id,
            wav_path,
            samples_f32,
            duration_s: duration,
            split_reason: reason,
            peak_rms,
            has_speech,
        };
        sink.enqueue(job);
        if was_busy {
            self.logger
                .emit(&format!("[Batch #{batch_id}]: Queued for processing"));
        }

        if let Some(cb) = self.on_event.as_mut() {
            cb(RecorderEvent::BatchSealed {
                batch_id,
                duration_s: duration,
                reason,
                queued: was_busy,
                has_speech,
                peak_rms,
            });
        }
    }
}

pub(crate) fn terminate_child(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Stream live microphone RMS levels without loading any STT model (used by GUI Mic Check).
pub fn stream_mic_levels(
    audio: &AudioConfig,
    silence_rms: f64,
    min_speech_ms: u64,
    controller: CaptureController,
    mut on_level: impl FnMut(RecorderEvent),
) -> Result<()> {
    let cmd = resolve_and_check_audio_backend(audio)?;
    let mut child = Command::new(&cmd.program)
        .args(&cmd.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Failed to spawn {}", cmd.program.display()))?;

    controller.set_child_pid(Some(child.id()));
    let mut stdout = child
        .stdout
        .take()
        .context("Capture process stdout pipe was not created")?;

    let bytes_per_read = audio.bytes_per_read();
    let bytes_per_sec = audio.bytes_per_second() as f64;
    let frame_bytes = audio.frame_bytes();
    let mut read_buf = vec![0u8; bytes_per_read];
    let mut carryover: Vec<u8> = Vec::with_capacity(frame_bytes);
    let mut aligned: Vec<u8> = Vec::with_capacity(bytes_per_read + frame_bytes);
    let mut peak_rms = 0.0_f64;
    let mut silence_ms = 0.0_f64;
    let mut speech_ms = 0.0_f64;
    let mut has_speech = false;

    let res: Result<()> = (|| {
        while !controller.is_stopped() {
            let n = match stdout.read(&mut read_buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("Error reading mic check PCM stream"),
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

            let rms = compute_rms(&aligned);
            peak_rms = peak_rms.max(rms);
            let chunk_ms = (aligned.len() as f64 / bytes_per_sec) * 1000.0;
            if rms < silence_rms {
                silence_ms += chunk_ms;
                if silence_ms >= 350.0 {
                    speech_ms = 0.0;
                    has_speech = false;
                }
            } else {
                silence_ms = 0.0;
                speech_ms += chunk_ms;
                if speech_ms >= min_speech_ms as f64 - EPS {
                    has_speech = true;
                }
            }

            on_level(RecorderEvent::AudioLevel {
                rms,
                peak_rms,
                is_speech: has_speech,
                silence_ms,
                speech_ms,
            });
        }
        Ok(())
    })();

    terminate_child(&mut child);
    controller.set_child_pid(None);
    res
}
