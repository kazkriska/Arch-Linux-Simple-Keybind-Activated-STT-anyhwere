//! Native D-Bus (`org.freedesktop.Notifications`) overlay notifier via `zbus`,
//! with optional `dunstify` fallback and non-fatal degradation in headless environments.

use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use zbus::Connection;
use zbus::zvariant::Value;

use crate::config::{NotificationBackend, NotificationConfig};

/// Notification urgency per FreeDesktop Notifications Specification.
#[derive(Debug, Clone, Copy)]
pub enum Urgency {
    Low = 0,
    Normal = 1,
    Critical = 2,
}

/// Stateful notification client that replaces its own notification in-place.
pub struct Notifier {
    cfg: NotificationConfig,
    replace_id: AtomicU32,
    dbus_conn: Mutex<Option<Connection>>,
    last_clock_emit: Mutex<Option<Instant>>,
}

impl Notifier {
    pub fn new(cfg: NotificationConfig) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            replace_id: AtomicU32::new(0),
            dbus_conn: Mutex::new(None),
            last_clock_emit: Mutex::new(None),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled && self.cfg.backend != NotificationBackend::None
    }

    /// Reset notification state when starting a fresh turn.
    pub async fn reset_clock(&self) {
        *self.last_clock_emit.lock().await = None;
    }

    /// Send a rate-limited live recording clock update.
    pub async fn send_clock_tick(&self, summary: &str, body: &str, progress: Option<i32>) {
        if !self.is_enabled() || !self.cfg.show_elapsed_clock {
            return;
        }
        let min_gap = Duration::from_millis(self.cfg.clock_interval_ms);
        let mut last = self.last_clock_emit.lock().await;
        if let Some(prev) = *last
            && prev.elapsed() < min_gap
        {
            return;
        }
        *last = Some(Instant::now());
        drop(last);

        self.send(summary, body, Urgency::Normal, 0, progress).await;
    }

    /// Send or update a persistent notification in-place.
    pub async fn send(
        &self,
        summary: &str,
        body: &str,
        urgency: Urgency,
        timeout_ms: i32,
        progress: Option<i32>,
    ) {
        if !self.is_enabled() {
            return;
        }

        match self.cfg.backend {
            NotificationBackend::None => {}
            NotificationBackend::Dbus => {
                if let Err(err) = self
                    .send_dbus(summary, body, urgency, timeout_ms, progress)
                    .await
                {
                    tracing::debug!("D-Bus notification skipped/failed: {err}");
                }
            }
            NotificationBackend::Dunstify => {
                let _ = self.send_dunstify(summary, body, urgency, timeout_ms, progress);
            }
        }
    }

    async fn send_dbus(
        &self,
        summary: &str,
        body: &str,
        urgency: Urgency,
        timeout_ms: i32,
        progress: Option<i32>,
    ) -> zbus::Result<()> {
        let mut guard = self.dbus_conn.lock().await;
        if guard.is_none() {
            let conn = Connection::session().await?;
            *guard = Some(conn);
        }
        let conn = guard.as_ref().unwrap().clone();
        drop(guard);

        let replaces_id = self.replace_id.load(Ordering::SeqCst);
        let actions: Vec<&str> = Vec::new();
        let mut hints: HashMap<&str, Value<'_>> = HashMap::new();
        hints.insert("urgency", Value::U8(urgency as u8));
        if !self.cfg.stack_tag.is_empty() {
            hints.insert(
                "x-dunst-stack-tag",
                Value::Str(self.cfg.stack_tag.as_str().into()),
            );
        }
        if let Some(val) = progress {
            hints.insert("value", Value::I32(val.clamp(0, 100)));
        }

        let reply = conn
            .call_method(
                Some("org.freedesktop.Notifications"),
                "/org/freedesktop/Notifications",
                Some("org.freedesktop.Notifications"),
                "Notify",
                &(
                    self.cfg.app_name.as_str(),
                    replaces_id,
                    self.cfg.icon.as_str(),
                    summary,
                    body,
                    actions,
                    hints,
                    timeout_ms,
                ),
            )
            .await?;

        if let Ok(new_id) = reply.body().deserialize::<u32>()
            && new_id > 0
        {
            self.replace_id.store(new_id, Ordering::SeqCst);
        }
        Ok(())
    }

    fn send_dunstify(
        &self,
        summary: &str,
        body: &str,
        urgency: Urgency,
        timeout_ms: i32,
        progress: Option<i32>,
    ) -> std::io::Result<()> {
        let urgency_str = match urgency {
            Urgency::Low => "low",
            Urgency::Normal => "normal",
            Urgency::Critical => "critical",
        };
        let mut cmd = Command::new("dunstify");
        cmd.args([
            "--app-name",
            &self.cfg.app_name,
            "-u",
            urgency_str,
            "-i",
            &self.cfg.icon,
            "-t",
            &timeout_ms.to_string(),
        ]);
        if !self.cfg.stack_tag.is_empty() {
            cmd.args(["-h", &format!("string:x-dunst-stack-tag:{}", self.cfg.stack_tag)]);
        }
        if let Some(val) = progress {
            cmd.args(["-h", &format!("int:value:{}", val.clamp(0, 100))]);
        }
        cmd.args([summary, body])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let _ = cmd.spawn()?.wait();
        Ok(())
    }
}

/// Truncate a transcript preview cleanly on UTF-8 character boundaries.
pub fn truncate_preview(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}
