//! Discovery and recovery of orphaned WAV batches left behind by crashes (e.g. `kill -9`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;

use crate::config::Config;
use crate::engine::{TranscribeInput, TranscriptionEngine, wav_duration_seconds};
use crate::logger::SessionLogger;
use crate::output::{CopyOutcome, OutputBackend};

/// Return all unrecovered `sessions/*/batch_*.wav` files sorted chronologically by path.
pub fn find_orphaned_batches(sessions_dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir(sessions_dir) else {
        return found;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        for f in files.flatten() {
            let path = f.path();
            if path.is_file()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with("batch_")
                && name.ends_with(".wav")
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn batch_id_from_path(wav_path: &Path, fallback: usize) -> usize {
    wav_path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("batch_"))
        .and_then(|num| num.parse::<usize>().ok())
        .unwrap_or(fallback)
}

/// Transcribe all orphaned WAV batches, verify logs before deleting, and copy recovered text.
pub fn recover_orphaned_batches(
    config: &Config,
    engine: Arc<dyn TranscriptionEngine>,
    output: Arc<dyn OutputBackend>,
    printer: Option<&SessionLogger>,
) -> Result<Vec<String>> {
    let orphans = find_orphaned_batches(&config.sessions_dir());
    let emit = |msg: &str| {
        if let Some(p) = printer {
            p.emit(msg);
        } else {
            println!("{msg}");
        }
    };

    if orphans.is_empty() {
        emit("No orphaned recordings found.");
        return Ok(Vec::new());
    }

    emit(&format!(
        "Found {} orphaned batch(es). Loading model ....",
        orphans.len()
    ));
    engine.load()?;
    emit("Model Loaded! Recovering.....");

    let mut recovered_texts: Vec<String> = Vec::new();
    let mut session_loggers: HashMap<PathBuf, SessionLogger> = HashMap::new();

    for (idx, wav_path) in orphans.iter().enumerate() {
        let Some(session_dir) = wav_path.parent() else {
            continue;
        };
        let session_id = session_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".to_string());
        let batch_id = batch_id_from_path(wav_path, idx + 1);
        let duration_s = wav_duration_seconds(wav_path);

        let slogger = session_loggers
            .entry(session_dir.to_path_buf())
            .or_insert_with(|| {
                SessionLogger::new_stdout(
                    &session_id,
                    session_dir,
                    config.history_log_path(),
                    config.storage.verify_jsonl_before_delete,
                    config.storage.write_history_log,
                )
            });

        emit(&format!("[Recover {session_id} / Batch #{batch_id}]: Transcribing"));
        let text = match engine.transcribe(TranscribeInput {
            wav_path,
            samples_f32: None,
            initial_prompt: None,
        }) {
            Ok(t) => t.trim().to_string(),
            Err(err) => {
                let err_msg = format!("{err:#}");
                slogger.append_failure(batch_id, wav_path, duration_s, &err_msg);
                emit(&format!(
                    "[Recover {session_id} / Batch #{batch_id}]: Failed: {err_msg} (WAV preserved: {})",
                    wav_path.display()
                ));
                continue;
            }
        };

        let verified = slogger.append_and_verify(batch_id, wav_path, duration_s, &text, None, None);
        if verified {
            if !config.audio.keep_wav_on_success {
                let _ = fs::remove_file(wav_path);
            }
            emit(&format!("[Recover {session_id} / Batch #{batch_id}]: Processed ✓"));
            let display = if text.is_empty() {
                "  (no speech)".to_string()
            } else {
                format!("  {text}")
            };
            emit(&display);
        } else {
            emit(&format!(
                "[Recover {session_id} / Batch #{batch_id}]: Log verification failed (WAV preserved: {})",
                wav_path.display()
            ));
        }

        if !text.is_empty() {
            recovered_texts.push(text);
        }
    }

    if !recovered_texts.is_empty() {
        let combined = recovered_texts.join(" ");
        match output.copy_clipboard(&config.output, &combined) {
            CopyOutcome::Ok => emit(&format!(
                "Recovery complete: {} batch(es) copied to clipboard.",
                recovered_texts.len()
            )),
            CopyOutcome::Failed(reason) => emit(&format!(
                "Recovery complete, but clipboard copy failed ({reason})."
            )),
            CopyOutcome::Empty | CopyOutcome::Disabled => {}
        }
    }

    Ok(recovered_texts)
}
