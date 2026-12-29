"""Thread-safe stdout status logger and fsync-verified durable session log."""

from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


class SessionLogger:
    """Outputs real-time logs to stdout and persists verified JSONL records."""

    def __init__(
        self,
        session_id: str,
        session_dir: Path,
        history_log_path: Path,
        stream: TextIO | None = None,
    ) -> None:
        self.session_id = session_id
        self.session_dir = Path(session_dir)
        self.history_log_path = Path(history_log_path)
        self.jsonl_path = self.session_dir / "session.jsonl"
        self._stream: TextIO = stream if stream is not None else sys.stdout
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._lock = threading.Lock()
        self._inline_active = False
        self._last_non_tty_batch: int | None = None
        self._last_non_tty_second: int | None = None

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.history_log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, message: str) -> None:
        """Print a complete log line without corrupting an active inline status."""
        with self._lock:
            if self._inline_active:
                self._stream.write("\n")
                self._inline_active = False
            self._stream.write(f"{message}\n")
            self._stream.flush()

    def update_recording(self, batch_id: int, elapsed_s: int) -> None:
        """Update the elapsed recording counter for the active batch."""
        elapsed_int = max(0, int(elapsed_s))
        with self._lock:
            if self._is_tty:
                self._stream.write(f"\r\033[K[Batch #{batch_id}]: Recording ({elapsed_int}s)")
                self._stream.flush()
                self._inline_active = True
                return

            # Non-TTY: emit on batch start and every 5s to keep logs readable.
            should_emit = (
                self._last_non_tty_batch != batch_id
                or (
                    elapsed_int != self._last_non_tty_second
                    and elapsed_int > 0
                    and elapsed_int % 5 == 0
                )
            )
            if should_emit:
                self._last_non_tty_batch = batch_id
                self._last_non_tty_second = elapsed_int
                self._stream.write(f"[Batch #{batch_id}]: Recording ({elapsed_int}s)\n")
                self._stream.flush()

    def append_and_verify(
        self,
        batch_id: int,
        wav_path: Path,
        duration_s: float,
        text: str,
        transcribe_s: float | None = None,
        rtf: float | None = None,
    ) -> bool:
        """Append a processed batch record, fsync it, and verify by read-back."""
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record: dict = {
            "session_id": self.session_id,
            "batch_id": batch_id,
            "timestamp": timestamp,
            "wav_name": Path(wav_path).name,
            "duration_s": round(float(duration_s), 2),
            "text": text,
            "status": "processed",
        }
        if transcribe_s is not None:
            record["transcribe_s"] = round(float(transcribe_s), 3)
        if rtf is not None:
            record["rtf"] = round(float(rtf), 3)
        line = json.dumps(record, ensure_ascii=False) + "\n"

        if transcribe_s is not None:
            rtf_val = float(rtf) if rtf is not None else 0.0
            timing = f"rec {record['duration_s']:.1f}s, stt {float(transcribe_s):.2f}s, {rtf_val:.2f}x"
        else:
            timing = f"{record['duration_s']:.1f}s"

        display_text = text if text else "(no speech)"
        history_line = (
            f"[{timestamp}] [{self.session_id}] "
            f"[Batch #{batch_id}] ({timing}): {display_text}\n"
        )

        return self._write_and_verify(record, line, history_line)

    def append_skipped_silence(
        self,
        batch_id: int,
        wav_path: Path,
        duration_s: float,
        peak_rms: float,
    ) -> bool:
        """Append a skipped-silence record, fsync it, and verify by read-back."""
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record: dict = {
            "session_id": self.session_id,
            "batch_id": batch_id,
            "timestamp": timestamp,
            "wav_name": Path(wav_path).name,
            "duration_s": round(float(duration_s), 2),
            "text": "",
            "peak_rms": round(float(peak_rms), 1),
            "status": "skipped_silence",
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        history_line = (
            f"[{timestamp}] [{self.session_id}] "
            f"[Batch #{batch_id}] (rec {record['duration_s']:.1f}s, "
            f"peak_rms={record['peak_rms']:.0f}) [SKIPPED: silence]\n"
        )

        return self._write_and_verify(record, line, history_line)

    def _write_and_verify(self, record: dict, jsonl_line: str, history_line: str) -> bool:
        with self._lock:
            try:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                    fh.write(jsonl_line)
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError:
                return False

            if not self._verify_last_record(record):
                return False

            try:
                self.history_log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.history_log_path, "a", encoding="utf-8") as hf:
                    hf.write(history_line)
                    hf.flush()
                    os.fsync(hf.fileno())
            except OSError:
                # Keep WAV on disk if the human-readable history log fails to persist.
                return False

        return True

    def append_failure(
        self,
        batch_id: int,
        wav_path: Path,
        duration_s: float,
        error: str,
    ) -> bool:
        """Append a failed transcription record to session.jsonl and history.log."""
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = {
            "session_id": self.session_id,
            "batch_id": batch_id,
            "timestamp": timestamp,
            "wav_name": Path(wav_path).name,
            "duration_s": round(float(duration_s), 2),
            "error": error,
            "status": "failed",
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        history_line = (
            f"[{timestamp}] [{self.session_id}] "
            f"[Batch #{batch_id}] ({record['duration_s']:.1f}s) [FAILED]: "
            f"{error} (WAV preserved: {wav_path})\n"
        )

        ok = True
        with self._lock:
            try:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError:
                ok = False

            try:
                self.history_log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.history_log_path, "a", encoding="utf-8") as hf:
                    hf.write(history_line)
                    hf.flush()
                    os.fsync(hf.fileno())
            except OSError:
                ok = False

        return ok

    def _verify_last_record(self, expected: dict) -> bool:
        """Re-read session.jsonl tail and confirm the expected record persisted cleanly."""
        try:
            with open(self.jsonl_path, "r", encoding="utf-8") as fh:
                lines = [ln.strip() for ln in fh.readlines() if ln.strip()]
            if not lines:
                return False
            parsed = json.loads(lines[-1])
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return False

        return (
            parsed.get("session_id") == expected["session_id"]
            and parsed.get("batch_id") == expected["batch_id"]
            and parsed.get("text") == expected.get("text")
            and parsed.get("status") == expected["status"]
        )
