"""Whisper model wrapper and FIFO background transcription worker."""

from __future__ import annotations

import queue
import threading
import time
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


def build_initial_prompt(texts: list[str], max_words: int) -> str | None:
    """Return the last max_words tokens from prior chunk transcripts for continuity."""
    if max_words <= 0 or not texts:
        return None
    words = " ".join(texts).split()
    if not words:
        return None
    return " ".join(words[-max_words:])


class TranscriptionEngine(Protocol):
    """Protocol for STT engines (real WhisperEngine or test doubles)."""

    def load(self) -> None: ...
    def transcribe(self, wav_path: Path, initial_prompt: str | None = None) -> str: ...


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

    def transcribe(self, wav_path: Path, initial_prompt: str | None = None) -> str:
        if self._model is None:
            self.load()
        assert self._model is not None
        audio_input = load_wav_for_whisper(wav_path, expected_rate=self.config.sample_rate)
        # Only disable internal conditioning when an explicit cross-chunk prompt is supplied.
        cond_prev = False if initial_prompt else self.config.condition_on_previous_text
        segments, _ = self._model.transcribe(
            audio_input,
            language=self.config.language,
            beam_size=self.config.beam_size,
            temperature=self.config.temperature,
            vad_filter=self.config.vad_filter,
            initial_prompt=initial_prompt,
            condition_on_previous_text=cond_prev,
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
        self._pending = 0

        self.texts: list[str] = []
        self.processed_count = 0
        self.skipped_count = 0
        self.failed_count = 0
        self.preserved_count = 0
        self.total_transcribe_s = 0.0
        self.focus_lost = False

    def mark_enqueued(self) -> None:
        """Atomically record a newly queued batch before placing it on batch_queue."""
        with self._busy_lock:
            self._pending += 1

    def is_busy(self) -> bool:
        with self._busy_lock:
            return self._pending > 0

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

            try:
                self._process_job(job)
            finally:
                with self._busy_lock:
                    self._pending = max(0, self._pending - 1)
                self.batch_queue.task_done()

    def _process_job(self, job: BatchJob) -> None:
        if self.config.silence_skip and not job.has_speech:
            verified = self.logger.append_skipped_silence(
                batch_id=job.batch_id,
                wav_path=job.wav_path,
                duration_s=job.duration_s,
                peak_rms=job.peak_rms,
            )
            if verified:
                try:
                    job.wav_path.unlink(missing_ok=True)
                except OSError as exc:
                    self.logger.emit(
                        f"[Batch #{job.batch_id}]: Warning — could not delete silent WAV: {exc}"
                    )
                self.skipped_count += 1
                self.logger.emit(
                    f"[Batch #{job.batch_id}]: Skipped (silence, rec {job.duration_s:.1f}s)"
                )
            else:
                self.preserved_count += 1
                self.logger.emit(
                    f"[Batch #{job.batch_id}]: Silence log verification failed — "
                    f"WAV preserved: {job.wav_path}"
                )
            self._emit_event(
                "batch_skipped",
                {
                    "batch_id": job.batch_id,
                    "duration_s": job.duration_s,
                    "peak_rms": job.peak_rms,
                },
            )
            return

        self.logger.emit(f"[Batch #{job.batch_id}]: Transcribing")
        self._emit_event("batch_transcribing", {"batch_id": job.batch_id})

        prompt = build_initial_prompt(self.texts, self.config.prompt_context_words)
        t0 = time.monotonic()
        try:
            text = self.engine.transcribe(job.wav_path, initial_prompt=prompt).strip()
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

        transcribe_s = time.monotonic() - t0
        self.total_transcribe_s += transcribe_s
        rtf = (transcribe_s / job.duration_s) if job.duration_s > 0 else 0.0

        verified = self.logger.append_and_verify(
            batch_id=job.batch_id,
            wav_path=job.wav_path,
            duration_s=job.duration_s,
            text=text,
            transcribe_s=transcribe_s,
            rtf=rtf,
        )
        timing = f"(rec {job.duration_s:.1f}s, stt {transcribe_s:.2f}s, {rtf:.2f}x)"
        if verified:
            try:
                job.wav_path.unlink(missing_ok=True)
            except OSError as exc:
                self.logger.emit(
                    f"[Batch #{job.batch_id}]: Warning — could not delete WAV: {exc}"
                )
            self.processed_count += 1
            self.logger.emit(f"[Batch #{job.batch_id}]: Processed ✓ {timing}")
            self.logger.emit(f"  {text}" if text else "  (no speech)")
        else:
            self.preserved_count += 1
            self.processed_count += 1
            self.logger.emit(
                f"[Batch #{job.batch_id}]: Processed {timing} (log verification failed — "
                f"WAV preserved: {job.wav_path})"
            )
            self.logger.emit(f"  {text}" if text else "  (no speech)")

        if text:
            prepend_space = len(self.texts) > 0
            self.texts.append(text)
            if self.config.type_text and not (self.config.focus_guard and self.focus_lost):
                ok, reason = inject_text(
                    text,
                    expected_window=self.expected_window,
                    focus_guard=self.config.focus_guard,
                    prepend_space=prepend_space,
                )
                if not ok:
                    if reason == "focus_changed":
                        self.focus_lost = True
                        self.logger.emit(
                            "Focus changed — pausing wtype for the rest of this turn; "
                            "full text will copy to clipboard at turn end."
                        )
                    else:
                        self.logger.emit(
                            f"[Batch #{job.batch_id}]: wtype failed ({reason}); "
                            "text saved to log & clipboard at turn end."
                        )

        self._emit_event(
            "batch_processed",
            {
                "batch_id": job.batch_id,
                "text": text,
                "transcribe_s": transcribe_s,
                "rtf": rtf,
            },
        )
