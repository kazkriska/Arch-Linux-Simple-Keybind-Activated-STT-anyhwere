"""Whisper model wrapper and FIFO background transcription worker."""

from __future__ import annotations

import queue
import threading
import wave
from pathlib import Path
from typing import Callable, Protocol

from voice_input.config import Config
from voice_input.logger import SessionLogger
from voice_input.output import inject_text
from voice_input.recorder import BatchJob


def load_wav_for_whisper(wav_path: Path, expected_rate: int = 16000):
    """Load mono 16-bit PCM WAV directly as float32 numpy array.

    Bypasses PyAV's av.open(..., metadata_errors=...) call in faster-whisper 1.2.1,
    which breaks with PyAV 19+. Falls back to passing the path string if the WAV
    header does not match the expected 16 kHz mono s16 PCM format.
    """
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if (
                wf.getnchannels() != 1
                or wf.getsampwidth() != 2
                or wf.getframerate() != expected_rate
            ):
                return str(wav_path)
            raw_pcm = wf.readframes(wf.getnframes())
    except (OSError, wave.Error):
        return str(wav_path)

    import numpy as np

    return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0


class TranscriptionEngine(Protocol):
    """Protocol for STT engines (real WhisperEngine or test doubles)."""

    def load(self) -> None: ...
    def transcribe(self, wav_path: Path) -> str: ...


class WhisperEngine:
    """Lazy-imported faster-whisper CPU engine."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            str(self.config.model_path),
            device=self.config.device,
            compute_type=self.config.compute_type,
        )

    def transcribe(self, wav_path: Path) -> str:
        if self._model is None:
            self.load()
        assert self._model is not None
        audio_input = load_wav_for_whisper(wav_path, expected_rate=self.config.sample_rate)
        segments, _ = self._model.transcribe(
            audio_input,
            language=self.config.language,
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
        )
        return " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text and segment.text.strip()
        ).strip()


class TranscriptionWorker:
    """Consumes BatchJob items in FIFO order with verified log-before-delete."""

    def __init__(
        self,
        config: Config,
        engine: TranscriptionEngine,
        batch_queue: queue.Queue[BatchJob | None],
        logger: SessionLogger,
        expected_window: str | None = None,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.batch_queue = batch_queue
        self.logger = logger
        self.expected_window = expected_window
        self._on_event = on_event

        self._busy_lock = threading.Lock()
        self._busy = False

        self.texts: list[str] = []
        self.processed_count = 0
        self.failed_count = 0
        self.preserved_count = 0
        self.focus_lost_warned = False

    def is_busy(self) -> bool:
        with self._busy_lock:
            return self._busy

    def _set_busy(self, value: bool) -> None:
        with self._busy_lock:
            self._busy = value

    def _emit_event(self, event: str, payload: dict) -> None:
        if self._on_event is not None:
            self._on_event(event, payload)

    def run(self) -> None:
        """Process jobs sequentially until receiving the None sentinel."""
        while True:
            job = self.batch_queue.get()
            if job is None:
                self.batch_queue.task_done()
                break

            self._set_busy(True)
            try:
                self._process_job(job)
            finally:
                self._set_busy(False)
                self.batch_queue.task_done()

    def _process_job(self, job: BatchJob) -> None:
        self.logger.emit(f"[Batch #{job.batch_id}]: Transcribing")
        self._emit_event("batch_transcribing", {"batch_id": job.batch_id})

        try:
            text = self.engine.transcribe(job.wav_path).strip()
        except Exception as exc:
            self.failed_count += 1
            self.preserved_count += 1
            self.logger.append_failure(
                batch_id=job.batch_id,
                wav_path=job.wav_path,
                duration_s=job.duration_s,
                error=str(exc),
            )
            self.logger.emit(
                f"[Batch #{job.batch_id}]: Transcription Failed: {exc} "
                f"(WAV preserved: {job.wav_path})"
            )
            self._emit_event("batch_failed", {"batch_id": job.batch_id, "error": str(exc)})
            return

        verified = self.logger.append_and_verify(
            batch_id=job.batch_id,
            wav_path=job.wav_path,
            duration_s=job.duration_s,
            text=text,
        )
        if verified:
            try:
                job.wav_path.unlink(missing_ok=True)
            except OSError as exc:
                self.logger.emit(
                    f"[Batch #{job.batch_id}]: Warning — could not delete WAV: {exc}"
                )
            self.processed_count += 1
            self.logger.emit(f"[Batch #{job.batch_id}]: Processed ✓")
            self.logger.emit(f"  {text}" if text else "  (no speech)")
        else:
            self.preserved_count += 1
            self.processed_count += 1
            self.logger.emit(
                f"[Batch #{job.batch_id}]: Processed (log verification failed — "
                f"WAV preserved: {job.wav_path})"
            )
            self.logger.emit(f"  {text}" if text else "  (no speech)")

        if text:
            prepend_space = len(self.texts) > 0
            self.texts.append(text)
            if self.config.type_text:
                ok, reason = inject_text(
                    text,
                    expected_window=self.expected_window,
                    focus_guard=self.config.focus_guard,
                    prepend_space=prepend_space,
                )
                if not ok:
                    if reason == "focus_changed":
                        if not self.focus_lost_warned:
                            self.focus_lost_warned = True
                            self.logger.emit(
                                "Focus changed — skipping wtype; full text will copy to clipboard at turn end."
                            )
                    else:
                        self.logger.emit(
                            f"[Batch #{job.batch_id}]: wtype failed ({reason}); "
                            "text saved to log & clipboard at turn end."
                        )

        self._emit_event("batch_processed", {"batch_id": job.batch_id, "text": text})
