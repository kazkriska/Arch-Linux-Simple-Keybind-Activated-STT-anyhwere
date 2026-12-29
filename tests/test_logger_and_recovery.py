from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from unittest.mock import patch

from voice_input.config import Config
from voice_input.logger import SessionLogger
from voice_input.recovery import find_orphaned_batches, recover_orphaned_batches


def _write_dummy_wav(path: Path, seconds: float = 0.2, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x01\x00" * int(seconds * rate))


def test_append_and_verify_writes_jsonl_and_history(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "20261229-120000"
    history = tmp_path / "history.log"
    wav_path = session_dir / "batch_001.wav"
    _write_dummy_wav(wav_path)

    logger = SessionLogger("20261229-120000", session_dir, history, stream=io.StringIO())
    assert logger.append_and_verify(1, wav_path, 5.0, "hello world", transcribe_s=1.234, rtf=0.247) is True

    lines = logger.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["batch_id"] == 1
    assert record["text"] == "hello world"
    assert record["status"] == "processed"
    assert record["transcribe_s"] == 1.234
    assert record["rtf"] == 0.247
    history_text = history.read_text(encoding="utf-8")
    assert "hello world" in history_text
    assert "rec 5.0s, stt 1.23s, 0.25x" in history_text


def test_append_skipped_silence_verifies_and_logs(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "s_sil"
    history = tmp_path / "history.log"
    wav_path = session_dir / "batch_001.wav"
    _write_dummy_wav(wav_path)

    logger = SessionLogger("s_sil", session_dir, history, stream=io.StringIO())
    assert logger.append_skipped_silence(1, wav_path, 30.0, peak_rms=42.6) is True

    record = json.loads(logger.jsonl_path.read_text(encoding="utf-8").strip())
    assert record["batch_id"] == 1
    assert record["status"] == "skipped_silence"
    assert record["text"] == ""
    assert record["peak_rms"] == 42.6
    history_text = history.read_text(encoding="utf-8")
    assert "[SKIPPED: silence]" in history_text
    assert "peak_rms=43" in history_text


def test_append_and_verify_returns_false_when_verify_fails(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "s_bad"
    history = tmp_path / "history.log"
    wav_path = session_dir / "batch_001.wav"
    _write_dummy_wav(wav_path)

    logger = SessionLogger("s_bad", session_dir, history, stream=io.StringIO())
    with patch.object(logger, "_verify_last_record", return_value=False):
        assert logger.append_and_verify(1, wav_path, 0.2, "do not delete") is False


def test_recovery_transcribes_verified_and_keeps_failed(tmp_path: Path) -> None:
    config = Config(state_dir=tmp_path)
    wav1 = config.sessions_dir / "sess_a" / "batch_001.wav"
    wav2 = config.sessions_dir / "sess_a" / "batch_002.wav"
    _write_dummy_wav(wav1)
    _write_dummy_wav(wav2)

    assert find_orphaned_batches(config.sessions_dir) == [wav1, wav2]

    class StubEngine:
        def load(self) -> None:
            pass

        def transcribe(self, wav_path: Path, initial_prompt: str | None = None) -> str:
            if wav_path.name == "batch_002.wav":
                raise RuntimeError("boom")
            return "recovered text"

    out = io.StringIO()
    printer = SessionLogger("recover", tmp_path / "tmp_log", config.history_log_path, stream=out)

    with patch("voice_input.recovery.copy_to_clipboard", return_value=(True, "ok")) as mock_clip:
        texts = recover_orphaned_batches(config, StubEngine(), printer=printer)

    assert texts == ["recovered text"]
    assert not wav1.exists()  # Verified and deleted
    assert wav2.exists()  # Failed, preserved on disk
    mock_clip.assert_called_once_with("recovered text")

    jsonl_lines = [
        json.loads(ln)
        for ln in (config.sessions_dir / "sess_a" / "session.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(r["batch_id"], r["status"]) for r in jsonl_lines] == [(1, "processed"), (2, "failed")]
    assert jsonl_lines[1]["error"] == "boom"
    history_text = config.history_log_path.read_text(encoding="utf-8")
    assert "recovered text" in history_text
    assert "[FAILED]: boom" in history_text


def test_append_failure_writes_jsonl_and_history(tmp_path: Path) -> None:
    session_dir = tmp_path / "sessions" / "s_fail"
    history = tmp_path / "history.log"
    wav_path = session_dir / "batch_001.wav"
    _write_dummy_wav(wav_path)

    logger = SessionLogger("s_fail", session_dir, history, stream=io.StringIO())
    assert logger.append_failure(1, wav_path, 0.2, "decoder exploded") is True

    lines = logger.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["batch_id"] == 1
    assert record["status"] == "failed"
    assert record["error"] == "decoder exploded"
    history_text = history.read_text(encoding="utf-8")
    assert "[FAILED]: decoder exploded" in history_text
    assert wav_path.name in history_text


def test_load_wav_for_whisper_fallback_and_decode(tmp_path: Path) -> None:
    import sys
    import types

    from voice_input.transcriber import load_wav_for_whisper

    wav_48k = tmp_path / "rate48k.wav"
    _write_dummy_wav(wav_48k, seconds=0.1, rate=48000)
    assert load_wav_for_whisper(wav_48k, expected_rate=16000) == str(wav_48k)

    wav_16k = tmp_path / "rate16k.wav"
    _write_dummy_wav(wav_16k, seconds=0.1, rate=16000)

    class _FakeArray:
        def __init__(self, vals):
            self.vals = vals

        def astype(self, _dtype):
            return self

        def __truediv__(self, divisor):
            return [v / divisor for v in self.vals]

    fake_np = types.SimpleNamespace(
        int16="int16",
        float32="float32",
        frombuffer=lambda buf, dtype: _FakeArray([16384, -16384]),
    )
    with patch.dict(sys.modules, {"numpy": fake_np}):
        decoded = load_wav_for_whisper(wav_16k, expected_rate=16000)
    assert decoded == [0.5, -0.5]
