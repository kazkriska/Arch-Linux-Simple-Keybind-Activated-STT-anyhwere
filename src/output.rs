//! Wayland/Linux text injection (`wtype`, `ydotool`, `dotool`), Hyprland focus guard
//! (`latch` / `per_batch` / `off`), clipboard output (`wl-copy`, `xclip`, `xsel`),
//! and Hyprland/HyDE keybind snippet generation.

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::config::{
    ClipboardBackend, FocusGuardMode, HyprlandConfig, KeybindMode, OutputConfig, TypingBackend,
};

/// Result of attempting to inject text into the focused window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InjectOutcome {
    Ok,
    Empty,
    Disabled,
    FocusChanged,
    Failed(String),
}

/// Result of attempting to copy text to the clipboard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CopyOutcome {
    Ok,
    Empty,
    Disabled,
    Failed(String),
}

/// Abstraction over OS/Wayland windowing, typing, and clipboard commands (mockable in tests).
pub trait OutputBackend: Send + Sync {
    fn active_window_address(&self, timeout_secs: u64) -> Option<String>;
    fn type_payload(&self, cfg: &OutputConfig, payload: &str) -> InjectOutcome;
    fn copy_clipboard(&self, cfg: &OutputConfig, text: &str) -> CopyOutcome;
}

/// Real Arch Linux / Hyprland / Wayland output backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemOutputBackend;

impl OutputBackend for SystemOutputBackend {
    fn active_window_address(&self, timeout_secs: u64) -> Option<String> {
        let child = Command::new("hyprctl")
            .args(["activewindow", "-j"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let output = wait_with_timeout(child, Duration::from_secs(timeout_secs.max(1)))?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let parsed: Value = serde_json::from_str(stdout.trim()).ok()?;
        parsed
            .get("address")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    }

    fn type_payload(&self, cfg: &OutputConfig, payload: &str) -> InjectOutcome {
        if payload.is_empty() {
            return InjectOutcome::Empty;
        }
        if !cfg.type_text || cfg.typing_backend == TypingBackend::None {
            return InjectOutcome::Disabled;
        }

        let timeout = Duration::from_secs(cfg.typing_timeout_secs.max(1));
        match cfg.typing_backend {
            TypingBackend::Wtype => {
                let mut cmd = Command::new("wtype");
                if cfg.wtype_delay_ms > 0 {
                    cmd.args(["-d", &cfg.wtype_delay_ms.to_string()]);
                }
                for extra in &cfg.wtype_extra_args {
                    cmd.arg(extra);
                }
                cmd.args(["--", payload]);
                run_typing_command(cmd, None, timeout)
            }
            TypingBackend::Ydotool => {
                let mut cmd = Command::new("ydotool");
                cmd.arg("type");
                if cfg.wtype_delay_ms > 0 {
                    cmd.args(["--key-delay", &cfg.wtype_delay_ms.to_string()]);
                }
                for extra in &cfg.wtype_extra_args {
                    cmd.arg(extra);
                }
                cmd.args(["--", payload]);
                run_typing_command(cmd, None, timeout)
            }
            TypingBackend::Dotool => {
                let mut cmd = Command::new("dotool");
                for extra in &cfg.wtype_extra_args {
                    cmd.arg(extra);
                }
                let stdin_data = format!("type {payload}\n");
                run_typing_command(cmd, Some(stdin_data.as_bytes()), timeout)
            }
            TypingBackend::None => InjectOutcome::Disabled,
        }
    }

    fn copy_clipboard(&self, cfg: &OutputConfig, text: &str) -> CopyOutcome {
        if text.is_empty() {
            return CopyOutcome::Empty;
        }
        if !cfg.copy_to_clipboard || cfg.clipboard_backend == ClipboardBackend::None {
            return CopyOutcome::Disabled;
        }

        let timeout = Duration::from_secs(cfg.clipboard_timeout_secs.max(1));
        let mut cmd = match cfg.clipboard_backend {
            ClipboardBackend::WlCopy => {
                let mut c = Command::new("wl-copy");
                c.arg("--");
                c
            }
            ClipboardBackend::Xclip => {
                let mut c = Command::new("xclip");
                c.args(["-selection", "clipboard"]);
                c
            }
            ClipboardBackend::Xsel => {
                let mut c = Command::new("xsel");
                c.args(["--clipboard", "--input"]);
                c
            }
            ClipboardBackend::None => return CopyOutcome::Disabled,
        };

        let mut child = match cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return CopyOutcome::Failed(e.to_string()),
        };

        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(text.as_bytes()) {
                let _ = child.kill();
                let _ = child.wait();
                return CopyOutcome::Failed(e.to_string());
            }
        }

        match wait_with_timeout(child, timeout) {
            Some(out) if out.status.success() => CopyOutcome::Ok,
            Some(out) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                CopyOutcome::Failed(if err.is_empty() {
                    format!("rc={}", out.status)
                } else {
                    err
                })
            }
            None => CopyOutcome::Failed(format!("timed out after {}s", timeout.as_secs())),
        }
    }
}

/// Format text payload respecting `prepend_space_between_chunks` and `trailing_space`.
pub fn format_typing_payload(cfg: &OutputConfig, text: &str, is_subsequent_chunk: bool) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    if is_subsequent_chunk && cfg.prepend_space_between_chunks {
        out.push(' ');
    }
    out.push_str(text);
    if cfg.trailing_space {
        out.push(' ');
    }
    out
}

/// Inject text with Hyprland focus guard semantics (`latch`, `per_batch`, or `off`).
pub fn inject_with_focus_guard(
    backend: &dyn OutputBackend,
    output_cfg: &OutputConfig,
    hypr_cfg: &HyprlandConfig,
    text: &str,
    expected_window: Option<&str>,
    is_subsequent_chunk: bool,
) -> InjectOutcome {
    if text.is_empty() {
        return InjectOutcome::Empty;
    }
    if !output_cfg.type_text || output_cfg.typing_backend == TypingBackend::None {
        return InjectOutcome::Disabled;
    }

    let mode = hypr_cfg.effective_focus_guard_mode();
    if mode != FocusGuardMode::Off
        && let Some(expected) = expected_window
    {
        if let Some(current) = backend.active_window_address(hypr_cfg.hyprctl_timeout_secs)
            && current != expected
        {
            return InjectOutcome::FocusChanged;
        }
    }

    let payload = format_typing_payload(output_cfg, text, is_subsequent_chunk);
    backend.type_payload(output_cfg, &payload)
}

/// Generate ready-to-paste HyDE `hyprland.lua` and standard `hyprland.conf` keybind snippets
/// based on the user's `[hyprland]` settings (`keybind` and `keybind_mode`).
pub fn generate_hyprland_snippets(hypr: &HyprlandConfig, binary_path: &str) -> (String, String) {
    let kb = &hypr.keybind;
    match hypr.keybind_mode {
        KeybindMode::Toggle => {
            let lua = format!(
                r#"-- HyDE ~/.config/hypr/hyprland.lua (toggle mode)
hl.bind(
	"{kb}",
	hl.dsp.exec_cmd("{binary_path} toggle"),
	{{ description = "[Audio] toggle local voice-input STT" }}
)"#
            );
            let conf = format!(
                "# Standard ~/.config/hypr/hyprland.conf (toggle mode)\nbind = {}, exec, {binary_path} toggle",
                to_hyprland_conf_bind(kb)
            );
            (lua, conf)
        }
        KeybindMode::Hold => {
            let lua = format!(
                r#"-- HyDE ~/.config/hypr/hyprland.lua (push-to-talk hold mode)
hl.bind(
	"{kb}",
	hl.dsp.exec_cmd("{binary_path} start"),
	{{ description = "[Audio] start local voice-input STT" }}
)
hl.bind(
	"{kb}",
	hl.dsp.exec_cmd("{binary_path} stop"),
	{{ release = true }}
)"#
            );
            let conf_bind = to_hyprland_conf_bind(kb);
            let conf = format!(
                "# Standard ~/.config/hypr/hyprland.conf (push-to-talk hold mode)\nbind = {conf_bind}, exec, {binary_path} start\nbindr = {conf_bind}, exec, {binary_path} stop"
            );
            (lua, conf)
        }
    }
}

fn to_hyprland_conf_bind(keybind: &str) -> String {
    let parts: Vec<&str> = keybind
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() <= 1 {
        return format!(", {}", keybind.trim());
    }
    let key = parts.last().unwrap();
    let mods = parts[..parts.len() - 1].join(" ");
    format!("{mods}, {key}")
}

fn run_typing_command(
    mut cmd: Command,
    stdin_payload: Option<&[u8]>,
    timeout: Duration,
) -> InjectOutcome {
    cmd.stdin(if stdin_payload.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return InjectOutcome::Failed(e.to_string()),
    };

    if let Some(bytes) = stdin_payload
        && let Some(mut stdin) = child.stdin.take()
    {
        if let Err(e) = stdin.write_all(bytes) {
            let _ = child.kill();
            let _ = child.wait();
            return InjectOutcome::Failed(e.to_string());
        }
    }

    match wait_with_timeout(child, timeout) {
        Some(out) if out.status.success() => InjectOutcome::Ok,
        Some(out) => {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            InjectOutcome::Failed(if err.is_empty() {
                format!("rc={}", out.status)
            } else {
                err
            })
        }
        None => InjectOutcome::Failed(format!("timed out after {}s", timeout.as_secs())),
    }
}

fn wait_with_timeout(mut child: Child, timeout: Duration) -> Option<std::process::Output> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}
