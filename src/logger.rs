//! Thread-safe status logger and fsync-verified durable JSONL + history.log persistence.

use std::fs::{self, File, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

/// Shared writer sink so CLI runs write to stdout and tests can capture output in-memory.
pub type LogSink = Arc<Mutex<Box<dyn Write + Send>>>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatchRecord {
    pub session_id: String,
    pub batch_id: usize,
    pub timestamp: String,
    pub wav_name: String,
    pub duration_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcribe_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_rms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub status: String,
}

#[derive(Default)]
struct OutputState {
    inline_active: bool,
    last_non_tty_batch: Option<usize>,
    last_non_tty_second: Option<u64>,
}

/// Thread-safe session logger emitting live CLI progress and fsync-verified JSONL logs.
#[derive(Clone)]
pub struct SessionLogger {
    pub session_id: String,
    pub session_dir: PathBuf,
    pub history_log_path: PathBuf,
    pub jsonl_path: PathBuf,
    pub verify_before_delete: bool,
    pub write_history_log: bool,
    sink: LogSink,
    is_tty: bool,
    output_state: Arc<Mutex<OutputState>>,
    file_lock: Arc<Mutex<()>>,
}

impl SessionLogger {
    /// Create a logger writing terminal status to stdout.
    pub fn new_stdout(
        session_id: impl Into<String>,
        session_dir: impl Into<PathBuf>,
        history_log_path: impl Into<PathBuf>,
        verify_before_delete: bool,
        write_history_log: bool,
    ) -> Self {
        let is_tty = io::stdout().is_terminal();
        let sink: LogSink = Arc::new(Mutex::new(Box::new(io::stdout())));
        Self::with_sink(
            session_id,
            session_dir,
            history_log_path,
            sink,
            is_tty,
            verify_before_delete,
            write_history_log,
        )
    }

    /// Create a logger writing status to a custom sink (e.g. `Vec<u8>` in unit tests or daemon log).
    pub fn with_sink(
        session_id: impl Into<String>,
        session_dir: impl Into<PathBuf>,
        history_log_path: impl Into<PathBuf>,
        sink: LogSink,
        is_tty: bool,
        verify_before_delete: bool,
        write_history_log: bool,
    ) -> Self {
        let session_dir = session_dir.into();
        let history_log_path = history_log_path.into();
        let jsonl_path = session_dir.join("session.jsonl");
        let _ = fs::create_dir_all(&session_dir);
        if let Some(parent) = history_log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        Self {
            session_id: session_id.into(),
            session_dir,
            history_log_path,
            jsonl_path,
            verify_before_delete,
            write_history_log,
            sink,
            is_tty,
            output_state: Arc::new(Mutex::new(OutputState::default())),
            file_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Emit a complete log line without corrupting an active inline TTY status line.
    pub fn emit(&self, message: &str) {
        let mut state = self.output_state.lock().unwrap();
        let mut out = self.sink.lock().unwrap();
        if state.inline_active {
            let _ = writeln!(out);
            state.inline_active = false;
        }
        let _ = writeln!(out, "{message}");
        let _ = out.flush();
    }

    /// Update the live elapsed recording counter for the active batch.
    pub fn update_recording(&self, batch_id: usize, elapsed_s: u64) {
        let mut state = self.output_state.lock().unwrap();
        let mut out = self.sink.lock().unwrap();
        if self.is_tty {
            let _ = write!(out, "\r\x1b[K[Batch #{batch_id}]: Recording ({elapsed_s}s)");
            let _ = out.flush();
            state.inline_active = true;
            return;
        }

        // Non-TTY: emit on batch start and every 5s to keep logs readable.
        let should_emit = state.last_non_tty_batch != Some(batch_id)
            || (state.last_non_tty_second != Some(elapsed_s)
                && elapsed_s > 0
                && elapsed_s % 5 == 0);
        if should_emit {
            state.last_non_tty_batch = Some(batch_id);
            state.last_non_tty_second = Some(elapsed_s);
            let _ = writeln!(out, "[Batch #{batch_id}]: Recording ({elapsed_s}s)");
            let _ = out.flush();
        }
    }

    /// Append a processed batch record, `fsync` it, and verify by tail read-back.
    pub fn append_and_verify(
        &self,
        batch_id: usize,
        wav_path: &Path,
        duration_s: f64,
        text: &str,
        transcribe_s: Option<f64>,
        rtf: Option<f64>,
    ) -> bool {
        let timestamp = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
        let dur_rounded = round_dp(duration_s, 2);
        let record = BatchRecord {
            session_id: self.session_id.clone(),
            batch_id,
            timestamp: timestamp.clone(),
            wav_name: wav_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            duration_s: dur_rounded,
            text: Some(text.to_string()),
            transcribe_s: transcribe_s.map(|v| round_dp(v, 3)),
            rtf: rtf.map(|v| round_dp(v, 3)),
            peak_rms: None,
            error: None,
            status: "processed".to_string(),
        };

        let timing = match transcribe_s {
            Some(ts) => {
                let rtf_val = rtf.unwrap_or(0.0);
                format!("rec {dur_rounded:.1}s, stt {ts:.2}s, {rtf_val:.2}x")
            }
            None => format!("{dur_rounded:.1}s"),
        };
        let display_text = if text.is_empty() { "(no speech)" } else { text };
        let history_line = format!(
            "[{timestamp}] [{}] [Batch #{batch_id}] ({timing}): {display_text}\n",
            self.session_id
        );

        self.write_and_verify(&record, &history_line)
    }

    /// Append a skipped-silence batch record, `fsync`, and verify before WAV deletion.
    pub fn append_skipped_silence(
        &self,
        batch_id: usize,
        wav_path: &Path,
        duration_s: f64,
        peak_rms: f64,
    ) -> bool {
        let timestamp = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
        let dur_rounded = round_dp(duration_s, 2);
        let peak_rounded = round_dp(peak_rms, 1);
        let record = BatchRecord {
            session_id: self.session_id.clone(),
            batch_id,
            timestamp: timestamp.clone(),
            wav_name: wav_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            duration_s: dur_rounded,
            text: Some(String::new()),
            transcribe_s: None,
            rtf: None,
            peak_rms: Some(peak_rounded),
            error: None,
            status: "skipped_silence".to_string(),
        };

        let history_line = format!(
            "[{timestamp}] [{}] [Batch #{batch_id}] (rec {dur_rounded:.1}s, peak_rms={peak_rounded:.0}) [SKIPPED: silence]\n",
            self.session_id
        );

        self.write_and_verify(&record, &history_line)
    }

    /// Append a failed transcription record to `session.jsonl` and `history.log`.
    pub fn append_failure(
        &self,
        batch_id: usize,
        wav_path: &Path,
        duration_s: f64,
        error: &str,
    ) -> bool {
        let timestamp = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
        let dur_rounded = round_dp(duration_s, 2);
        let record = BatchRecord {
            session_id: self.session_id.clone(),
            batch_id,
            timestamp: timestamp.clone(),
            wav_name: wav_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            duration_s: dur_rounded,
            text: None,
            transcribe_s: None,
            rtf: None,
            peak_rms: None,
            error: Some(error.to_string()),
            status: "failed".to_string(),
        };
        let Ok(mut jsonl_line) = serde_json::to_string(&record) else {
            return false;
        };
        jsonl_line.push('\n');

        let history_line = format!(
            "[{timestamp}] [{}] [Batch #{batch_id}] ({dur_rounded:.1}s) [FAILED]: {error} (WAV preserved: {})\n",
            self.session_id,
            wav_path.display()
        );

        let _guard = self.file_lock.lock().unwrap();
        let mut ok = append_fsync(&self.jsonl_path, jsonl_line.as_bytes()).is_ok();
        if self.write_history_log && append_fsync(&self.history_log_path, history_line.as_bytes()).is_err() {
            ok = false;
        }
        ok
    }

    fn write_and_verify(&self, record: &BatchRecord, history_line: &str) -> bool {
        let Ok(mut jsonl_line) = serde_json::to_string(record) else {
            return false;
        };
        jsonl_line.push('\n');

        let _guard = self.file_lock.lock().unwrap();
        if append_fsync(&self.jsonl_path, jsonl_line.as_bytes()).is_err() {
            return false;
        }

        if self.verify_before_delete && !self.verify_last_record(record) {
            return false;
        }

        if self.write_history_log
            && append_fsync(&self.history_log_path, history_line.as_bytes()).is_err()
        {
            return false;
        }

        true
    }

    /// Re-read the last non-empty line of `session.jsonl` to confirm durability.
    pub fn verify_last_record(&self, expected: &BatchRecord) -> bool {
        let Ok(contents) = fs::read_to_string(&self.jsonl_path) else {
            return false;
        };
        let Some(last_line) = contents.lines().rev().find(|l| !l.trim().is_empty()) else {
            return false;
        };
        let Ok(parsed) = serde_json::from_str::<BatchRecord>(last_line) else {
            return false;
        };
        parsed.session_id == expected.session_id
            && parsed.batch_id == expected.batch_id
            && parsed.text == expected.text
            && parsed.status == expected.status
    }
}

fn append_fsync(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file: File = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    Ok(())
}

fn round_dp(val: f64, places: u32) -> f64 {
    let factor = 10f64.powi(places as i32);
    (val * factor).round() / factor
}
