"""End-to-end single-turn pipeline wiring recorder, queue, worker, and clipboard."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Callable, TextIO

from voice_input.config import Config
from voice_input.logger import SessionLogger
from voice_input.output import copy_to_clipboard, get_active_window_address
from voice_input.recorder import AudioChunker, BatchJob
from voice_input.transcriber import TranscriptionEngine, TranscriptionWorker, WhisperEngine


@dataclass(frozen=True)
class TurnResult:
    """Summary of a completed voice-input recording turn."""

    session_id: str
    session_dir: Path
    text: str
    word_count: int
    duration_s: float
    batches_processed: int
    batches_failed: int
    batches_preserved: int
    copied_to_clipboard: bool
    batches_skipped: int = 0
    transcribe_s: float = 0.0


def _make_session_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:19]


class VoiceInputPipeline:
    """Runs one full recording turn: load model → capture → queue → drain → copy."""

    def __init__(
        self,
        config: Config,
        engine: TranscriptionEngine | None = None,
        stream: TextIO | None = None,
        pcm_stream: BinaryIO | None = None,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.config = config
        self.engine: TranscriptionEngine = engine if engine is not None else WhisperEngine(config)
        self._stream = stream
        self._pcm_stream = pcm_stream
        self._on_event = on_event

        self.stop_event = threading.Event()
        self._chunker: AudioChunker | None = None

    def request_stop(self) -> None:
        """Request graceful stop of audio capture; queued batches finish transcribing."""
        self.stop_event.set()
        if self._chunker is not None:
            self._chunker.terminate_capture()

    def run(self) -> TurnResult:
        session_id = _make_session_id()
        session_dir = self.config.sessions_dir / session_id
        logger = SessionLogger(
            session_id=session_id,
            session_dir=session_dir,
            history_log_path=self.config.history_log_path,
            stream=self._stream,
        )

        # Locked decision 1: load model BEFORE starting audio capture.
        logger.emit("Loading model ....")
        self.engine.load()
        logger.emit("Model Loaded! Listening.....")

        expected_window: str | None = None
        if self.config.type_text and self.config.focus_guard:
            expected_window = get_active_window_address()

        batch_queue: queue.Queue[BatchJob | None] = queue.Queue()
        worker = TranscriptionWorker(
            config=self.config,
            engine=self.engine,
            batch_queue=batch_queue,
            logger=logger,
            expected_window=expected_window,
            on_event=self._on_event,
        )
        worker_thread = threading.Thread(
            target=worker.run,
            name="voice-input-transcriber",
            daemon=False,
        )
        worker_thread.start()

        chunker = AudioChunker(
            config=self.config,
            session_dir=session_dir,
            batch_queue=batch_queue,
            logger=logger,
            stop_event=self.stop_event,
            is_worker_busy=worker.is_busy,
            on_enqueue=worker.mark_enqueued,
            pcm_stream=self._pcm_stream,
            on_event=self._on_event,
        )
        self._chunker = chunker

        try:
            chunker.run()
        finally:
            worker_thread.join()
            self._chunker = None

        full_text = " ".join(worker.texts).strip()
        word_count = len(full_text.split()) if full_text else 0
        copied = False
        if full_text:
            ok, reason = copy_to_clipboard(full_text)
            copied = ok
            if not ok:
                logger.emit(f"Warning: clipboard copy failed ({reason}).")

        # Remove empty session folder if no files remain (nothing preserved, no JSONL left).
        try:
            remaining = list(session_dir.iterdir())
            if not remaining:
                session_dir.rmdir()
        except OSError:
            pass

        clip_note = " — copied to clipboard" if copied else ""
        skip_note = f" ({worker.skipped_count} silent)" if worker.skipped_count > 0 else ""
        logger.emit(
            f"Turn complete: {worker.processed_count} batch(es){skip_note}, "
            f"{word_count} words, rec {chunker.total_duration_s:.1f}s, "
            f"stt {worker.total_transcribe_s:.1f}s{clip_note}"
        )
        if worker.preserved_count:
            logger.emit(
                f"Preserved {worker.preserved_count} unverified/failed batch(es) in {session_dir}"
            )

        return TurnResult(
            session_id=session_id,
            session_dir=session_dir,
            text=full_text,
            word_count=word_count,
            duration_s=chunker.total_duration_s,
            batches_processed=worker.processed_count,
            batches_failed=worker.failed_count,
            batches_preserved=worker.preserved_count,
            copied_to_clipboard=copied,
            batches_skipped=worker.skipped_count,
            transcribe_s=worker.total_transcribe_s,
        )
