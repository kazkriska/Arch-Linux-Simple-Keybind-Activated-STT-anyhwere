"""Continuous PipeWire audio capture, streaming WAV writer, and adaptive chunker."""

from __future__ import annotations

import math
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

from voice_input.config import Config
from voice_input.logger import SessionLogger

_EPS = 1e-9


def compute_rms(pcm_bytes: bytes) -> float:
    """Compute RMS amplitude for little-endian signed 16-bit PCM bytes."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable == 0:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    total = sum(s * s for s in samples)
    return math.sqrt(total / len(samples))


class StreamingWavWriter:
    """Writes s16 PCM frames to a WAV file with crash-safe periodic header sync."""

    def __init__(
        self,
        path: Path,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> None:
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self.data_bytes = 0
        self._closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "wb")
        self._write_header(0)

    def _write_header(self, data_bytes: int) -> None:
        byte_rate = self.sample_rate * self.channels * self.sample_width
        block_align = self.channels * self.sample_width
        bits_per_sample = self.sample_width * 8
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_bytes,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            self.channels,
            self.sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b"data",
            data_bytes,
        )
        self._fh.seek(0)
        self._fh.write(header)

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width

    @property
    def duration_s(self) -> float:
        return self.data_bytes / self.bytes_per_second if self.bytes_per_second else 0.0

    def write(self, pcm_bytes: bytes) -> None:
        if self._closed or not pcm_bytes:
            return
        self._fh.write(pcm_bytes)
        self.data_bytes += len(pcm_bytes)

    def sync(self) -> None:
        """Patch RIFF/data sizes in header and fsync so partial files stay playable."""
        if self._closed:
            return
        self._fh.seek(4)
        self._fh.write(struct.pack("<I", 36 + self.data_bytes))
        self._fh.seek(40)
        self._fh.write(struct.pack("<I", self.data_bytes))
        self._fh.seek(0, os.SEEK_END)
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.sync()
        finally:
            self._fh.close()
            self._closed = True


@dataclass(frozen=True)
class BatchJob:
    """Sealed WAV chunk ready for transcription."""

    batch_id: int
    wav_path: Path
    duration_s: float
    split_reason: str  # "worker_ready" | "dip_split" | "pause_split" | "max_length" | "silence" | "stopped"
    peak_rms: float = 0.0
    has_speech: bool = True


def _pw_record_supports_raw(pw_path: str) -> bool:
    try:
        res = subprocess.run(
            [pw_path, "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        output = (res.stdout or "") + (res.stderr or "")
        return "--raw" in output
    except (OSError, subprocess.SubprocessError):
        return False


def build_capture_command(config: Config) -> list[str]:
    """Select PipeWire raw capture command using system default input device."""
    pw_path = shutil.which("pw-record")
    if pw_path and _pw_record_supports_raw(pw_path):
        return [
            pw_path,
            "--raw",
            "--rate",
            str(config.sample_rate),
            "--channels",
            str(config.channels),
            "--format",
            "s16",
            "-",
        ]

    pa_path = shutil.which("parecord")
    if pa_path:
        return [
            pa_path,
            "--raw",
            f"--rate={config.sample_rate}",
            f"--channels={config.channels}",
            "--format=s16le",
            "--latency-msec=40",
        ]

    raise RuntimeError(
        "No supported PipeWire capture tool found (need pw-record with --raw or parecord)."
    )


def check_audio_backend(config: Config) -> list[str]:
    """Validate audio backend exists and responds to --version before recording."""
    cmd = build_capture_command(config)
    try:
        res = subprocess.run(
            [cmd[0], "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"{cmd[0]} --version failed (rc={res.returncode})")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Audio backend health check failed for {cmd[0]}: {exc}") from exc
    return cmd


_SPLIT_LABELS = {
    "max_length": "Max Length Reached",
    "pause_split": "Pause Split",
    "dip_split": "Dip Split",
    "worker_ready": "Worker Ready",
    "silence": "Silence Window",
    "stopped": "Recording Stopped",
}


class AudioChunker:
    """Streams raw PCM into rolling WAV batches with demand-driven adaptive splitting."""

    def __init__(
        self,
        config: Config,
        session_dir: Path,
        batch_queue: queue.Queue[BatchJob | None],
        logger: SessionLogger,
        stop_event: threading.Event,
        is_worker_busy: Callable[[], bool] | None = None,
        on_enqueue: Callable[[], None] | None = None,
        pcm_stream: BinaryIO | None = None,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.config = config
        self.session_dir = Path(session_dir)
        self.batch_queue = batch_queue
        self.logger = logger
        self.stop_event = stop_event
        self.is_worker_busy = is_worker_busy or (lambda: False)
        self._on_enqueue = on_enqueue
        self._pcm_stream = pcm_stream
        self._on_event = on_event

        self._proc: subprocess.Popen[bytes] | None = None
        self._proc_lock = threading.Lock()
        self.total_duration_s: float = 0.0
        self.batches_created: int = 0

    def _emit_event(self, event: str, payload: dict) -> None:
        if self._on_event is not None:
            self._on_event(event, payload)

    def _open_writer(self, batch_id: int) -> StreamingWavWriter:
        path = self.session_dir / f"batch_{batch_id:03d}.wav"
        return StreamingWavWriter(
            path=path,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            sample_width=self.config.sample_width,
        )

    def _seal_and_enqueue(
        self,
        writer: StreamingWavWriter,
        batch_id: int,
        reason: str,
        peak_rms: float,
        has_speech: bool,
    ) -> None:
        duration = writer.duration_s
        writer.close()
        if writer.data_bytes == 0:
            writer.path.unlink(missing_ok=True)
            return

        self.batches_created += 1
        self.total_duration_s += duration
        rounded_s = round(duration)

        label = _SPLIT_LABELS.get(reason, "Recording Stopped")
        self.logger.emit(f"[Batch #{batch_id}]: {label} ({rounded_s}s)")

        job = BatchJob(
            batch_id=batch_id,
            wav_path=writer.path,
            duration_s=duration,
            split_reason=reason,
            peak_rms=peak_rms,
            has_speech=has_speech,
        )
        was_busy = self.is_worker_busy() or not self.batch_queue.empty()
        if self._on_enqueue is not None:
            self._on_enqueue()
        self.batch_queue.put(job)
        if was_busy:
            self.logger.emit(f"[Batch #{batch_id}]: Queued for processing")

        self._emit_event(
            "batch_sealed",
            {
                "batch_id": batch_id,
                "duration_s": duration,
                "reason": reason,
                "queued": was_busy,
                "has_speech": has_speech,
                "peak_rms": peak_rms,
            },
        )

    def terminate_capture(self) -> None:
        """Safely terminate the active capture subprocess (thread-safe)."""
        with self._proc_lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def run(self) -> None:
        """Run the capture loop until stop_event is set or PCM stream reaches EOF."""
        stream: BinaryIO
        owns_proc = False

        if self._pcm_stream is not None:
            stream = self._pcm_stream
        else:
            cmd = check_audio_backend(self.config)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            with self._proc_lock:
                self._proc = proc
            if proc.stdout is None:
                self.terminate_capture()
                raise RuntimeError("Capture process stdout pipe was not created.")
            stream = proc.stdout
            owns_proc = True

        batch_id = 1
        writer: StreamingWavWriter | None = None
        last_sync_at = time.monotonic()
        last_elapsed_shown = -1
        silence_ms = 0.0
        peak_rms = 0.0
        has_speech = False
        speech_rms_ema = 0.0
        grace_started_at: float | None = None

        bytes_per_read = self.config.bytes_per_read
        bytes_per_sec = self.config.bytes_per_second
        frame_bytes = self.config.channels * self.config.sample_width
        carryover = b""

        try:
            while not self.stop_event.is_set():
                chunk = stream.read(bytes_per_read)
                if not chunk:
                    break

                # Align reads to whole PCM frames so RMS and WAV stay consistent.
                if carryover:
                    chunk = carryover + chunk
                    carryover = b""
                rem = len(chunk) % frame_bytes
                if rem:
                    carryover = chunk[-rem:]
                    chunk = chunk[:-rem]
                if not chunk:
                    continue

                if writer is None:
                    writer = self._open_writer(batch_id)
                    last_sync_at = time.monotonic()
                    last_elapsed_shown = -1
                    silence_ms = 0.0
                    peak_rms = 0.0
                    has_speech = False
                    speech_rms_ema = 0.0
                    grace_started_at = None

                writer.write(chunk)
                elapsed = writer.duration_s
                elapsed_int = int(elapsed)
                if elapsed_int != last_elapsed_shown:
                    self.logger.update_recording(batch_id, elapsed_int)
                    last_elapsed_shown = elapsed_int

                now = time.monotonic()
                if now - last_sync_at >= self.config.flush_interval_s:
                    writer.sync()
                    last_sync_at = now

                rms = compute_rms(chunk)
                peak_rms = max(peak_rms, rms)
                chunk_ms = (len(chunk) / bytes_per_sec) * 1000.0
                is_silent_frame = rms < self.config.silence_rms_threshold
                if is_silent_frame:
                    silence_ms += chunk_ms
                else:
                    silence_ms = 0.0
                    has_speech = True
                    speech_rms_ema = (
                        rms if speech_rms_ema == 0.0 else (0.3 * rms + 0.7 * speech_rms_ema)
                    )

                worker_free = (not self.is_worker_busy()) and self.batch_queue.empty()
                split_reason: str | None = None

                if elapsed >= self.config.hard_chunk_seconds - _EPS:
                    split_reason = (
                        "silence"
                        if (self.config.silence_skip and not has_speech)
                        else "max_length"
                    )
                elif (
                    self.config.silence_skip
                    and not has_speech
                    and elapsed >= self.config.soft_chunk_seconds - _EPS
                ):
                    split_reason = "silence"
                elif worker_free and (has_speech or not self.config.silence_skip):
                    if (
                        self.config.early_pause_seconds - _EPS <= elapsed < self.config.min_chunk_seconds - _EPS
                        and silence_ms >= self.config.short_pause_ms - _EPS
                    ):
                        split_reason = "pause_split"
                    elif elapsed >= self.config.min_chunk_seconds - _EPS:
                        if grace_started_at is None:
                            grace_started_at = elapsed
                        is_dip = is_silent_frame or (
                            speech_rms_ema > 0.0
                            and rms < self.config.dip_rms_ratio * speech_rms_ema
                        )
                        if self.config.grace_window_seconds <= 0.0:
                            split_reason = "worker_ready"
                        elif is_dip:
                            split_reason = "pause_split" if is_silent_frame else "dip_split"
                        elif (elapsed - grace_started_at) >= self.config.grace_window_seconds - _EPS:
                            split_reason = "worker_ready"
                else:
                    grace_started_at = None
                    if (
                        elapsed >= self.config.soft_chunk_seconds - _EPS
                        and silence_ms >= self.config.silence_split_ms - _EPS
                    ):
                        split_reason = (
                            "silence"
                            if (self.config.silence_skip and not has_speech)
                            else "pause_split"
                        )

                if split_reason is not None:
                    self._seal_and_enqueue(writer, batch_id, split_reason, peak_rms, has_speech)
                    batch_id += 1
                    writer = None
                    silence_ms = 0.0
                    peak_rms = 0.0
                    has_speech = False
                    speech_rms_ema = 0.0
                    grace_started_at = None

        finally:
            if owns_proc:
                self.terminate_capture()
                with self._proc_lock:
                    proc = self._proc
                    self._proc = None
                if proc is not None and proc.stdout is not None:
                    proc.stdout.close()
                if proc is not None and proc.stderr is not None:
                    stderr_tail = proc.stderr.read().decode("utf-8", errors="replace").strip()
                    proc.stderr.close()
                    if stderr_tail and not self.stop_event.is_set() and writer is None:
                        self.logger.emit(f"Audio capture notice: {stderr_tail}")

            if writer is not None:
                self._seal_and_enqueue(writer, batch_id, "stopped", peak_rms, has_speech)

            # Always send sentinel so the transcription worker drains and exits cleanly.
            self.batch_queue.put(None)
