//! External CLI command transcription engine (`engine.backend = "command"`).
//!
//! Allows plugging in any external STT executable or script (`whisper-cli`,
//! `faster-whisper`, remote API wrapper, etc.) without recompiling.

use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::config::EngineConfig;
use crate::engine::{TranscribeInput, TranscriptionEngine};

pub struct CommandEngine {
    config: EngineConfig,
    loaded: AtomicBool,
}

impl CommandEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self {
            config,
            loaded: AtomicBool::new(false),
        }
    }
}

impl TranscriptionEngine for CommandEngine {
    fn backend_name(&self) -> &'static str {
        "command"
    }

    fn load(&self) -> Result<()> {
        if self.config.command.program.trim().is_empty() {
            bail!("engine.command.program must not be empty when engine.backend = 'command'");
        }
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
        let wav_str = input.wav_path.to_string_lossy();
        let model_str = self.config.model_path.to_string_lossy();
        let lang_str = self.config.language.as_deref().unwrap_or("en");
        let prompt_str = input.initial_prompt.unwrap_or("");

        let args: Vec<String> = self
            .config
            .command
            .args
            .iter()
            .map(|a| {
                a.replace("{wav}", &wav_str)
                    .replace("{model}", &model_str)
                    .replace("{language}", lang_str)
                    .replace("{prompt}", prompt_str)
            })
            .collect();

        let mut child = Command::new(&self.config.command.program)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to spawn external STT command `{}`",
                    self.config.command.program
                )
            })?;

        let timeout = Duration::from_secs(self.config.command.timeout_secs.max(1));
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait()? {
                let output = child.wait_with_output()?;
                if !status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    bail!(
                        "External STT command `{}` failed ({status}): {}",
                        self.config.command.program,
                        stderr.trim()
                    );
                }
                let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
                return Ok(text);
            }
            if start.elapsed() >= timeout {
                let _ = child.kill();
                let _ = child.wait();
                bail!(
                    "External STT command `{}` timed out after {}s",
                    self.config.command.program,
                    timeout.as_secs()
                );
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
