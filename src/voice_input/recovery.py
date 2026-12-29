"""Discovery and recovery of orphaned WAV batches left after crashes."""

from __future__ import annotations

import re
import wave
from pathlib import Path

from voice_input.config import Config
from voice_input.logger import SessionLogger
from voice_input.output import copy_to_clipboard
from voice_input.transcriber import TranscriptionEngine

_BATCH_RE = re.compile(r"batch_(\d+)\.wav$")


def find_orphaned_batches(sessions_dir: Path) -> list[Path]:
    """Return all unrecovered batch_*.wav files sorted chronologically by path."""
    root = Path(sessions_dir)
    if not root.exists():
        return []
    return sorted(root.glob("*/batch_*.wav"))


def _wav_duration_seconds(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / rate if rate > 0 else 0.0
    except (OSError, wave.Error):
        return 0.0


def _batch_id_from_path(wav_path: Path, fallback: int) -> int:
    match = _BATCH_RE.search(wav_path.name)
    return int(match.group(1)) if match else fallback


def recover_orphaned_batches(
    config: Config,
    engine: TranscriptionEngine,
    printer: SessionLogger | None = None,
) -> list[str]:
    """Transcribe orphaned WAVs, verify logs before deleting, and copy recovered text."""
    orphans = find_orphaned_batches(config.sessions_dir)
    if not orphans:
        if printer is not None:
            printer.emit("No orphaned recordings found.")
        return []

    def _emit(msg: str) -> None:
        if printer is not None:
            printer.emit(msg)
        else:
            print(msg, flush=True)

    _emit(f"Found {len(orphans)} orphaned batch(es). Loading model ....")
    engine.load()
    _emit("Model Loaded! Recovering.....")

    recovered_texts: list[str] = []
    session_loggers: dict[Path, SessionLogger] = {}

    for idx, wav_path in enumerate(orphans, start=1):
        session_dir = wav_path.parent
        session_id = session_dir.name
        batch_id = _batch_id_from_path(wav_path, idx)
        duration_s = _wav_duration_seconds(wav_path)

        if session_dir not in session_loggers:
            session_loggers[session_dir] = SessionLogger(
                session_id=session_id,
                session_dir=session_dir,
                history_log_path=config.history_log_path,
            )
        slogger = session_loggers[session_dir]

        _emit(f"[Recover {session_id} / Batch #{batch_id}]: Transcribing")
        try:
            text = engine.transcribe(wav_path).strip()
        except Exception as exc:
            slogger.append_failure(
                batch_id=batch_id,
                wav_path=wav_path,
                duration_s=duration_s,
                error=str(exc),
            )
            _emit(
                f"[Recover {session_id} / Batch #{batch_id}]: Failed: {exc} "
                f"(WAV preserved: {wav_path})"
            )
            continue

        verified = slogger.append_and_verify(
            batch_id=batch_id,
            wav_path=wav_path,
            duration_s=duration_s,
            text=text,
        )
        if verified:
            wav_path.unlink(missing_ok=True)
            _emit(f"[Recover {session_id} / Batch #{batch_id}]: Processed ✓")
            _emit(f"  {text}" if text else "  (no speech)")
        else:
            _emit(
                f"[Recover {session_id} / Batch #{batch_id}]: Log verification failed "
                f"(WAV preserved: {wav_path})"
            )

        if text:
            recovered_texts.append(text)

    if recovered_texts:
        combined = " ".join(recovered_texts)
        ok, reason = copy_to_clipboard(combined)
        if ok:
            _emit(f"Recovery complete: {len(recovered_texts)} batch(es) copied to clipboard.")
        else:
            _emit(f"Recovery complete, but clipboard copy failed ({reason}).")

    return recovered_texts
