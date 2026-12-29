from __future__ import annotations

import io
import json
import struct
import time
from pathlib import Path
from unittest.mock import patch

from voice_input.config import Config
from voice_input.pipeline import VoiceInputPipeline


def _make_pcm(seconds: float, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *([2500] * n))


class SlowMockEngine:
    def __init__(self, fail_batch: int | None = None, delay_s: float = 0.08) -> None:
        self.fail_batch = fail_batch
        self.delay_s = delay_s
        self.loaded = False
        self.calls: list[str] = []

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, wav_path: Path) -> str:
        self.calls.append(wav_path.name)
        time.sleep(self.delay_s)
        if self.fail_batch is not None and wav_path.name == f"batch_{self.fail_batch:03d}.wav":
            raise RuntimeError("simulated whisper crash")
        num = int(wav_path.stem.split("_")[1])
        return f"chunk {num}"


def test_pipeline_queues_fifo_verifies_and_copies_full_turn(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        soft_chunk_seconds=0.4,
        hard_chunk_seconds=0.5,
        chunk_read_ms=100,
        flush_interval_s=0.5,
        type_text=True,
        focus_guard=True,
    )
    pcm = _make_pcm(1.3)  # 3 batches: 0.5s, 0.5s, 0.3s
    out = io.StringIO()
    engine = SlowMockEngine(delay_s=0.1)

    pipeline = VoiceInputPipeline(
        config=config,
        engine=engine,
        stream=out,
        pcm_stream=io.BytesIO(pcm),
    )

    typed_calls: list[tuple[str, bool]] = []

    def fake_inject(text, expected_window=None, focus_guard=True, prepend_space=False):
        typed_calls.append((text, prepend_space))
        return True, "ok"

    with patch("voice_input.pipeline.get_active_window_address", return_value="0x111"):
        with patch("voice_input.transcriber.inject_text", side_effect=fake_inject):
            with patch("voice_input.pipeline.copy_to_clipboard", return_value=(True, "ok")) as mock_clip:
                result = pipeline.run()

    assert engine.loaded is True
    assert engine.calls == ["batch_001.wav", "batch_002.wav", "batch_003.wav"]
    assert result.text == "chunk 1 chunk 2 chunk 3"
    assert result.word_count == 6
    assert result.batches_processed == 3
    assert result.batches_failed == 0
    assert result.batches_preserved == 0
    assert result.copied_to_clipboard is True

    # All WAVs deleted after verification.
    assert list(result.session_dir.glob("*.wav")) == []
    jsonl_lines = (result.session_dir / "session.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(ln)["batch_id"] for ln in jsonl_lines] == [1, 2, 3]

    # Spacing applied on batches #2+.
    assert typed_calls == [("chunk 1", False), ("chunk 2", True), ("chunk 3", True)]
    mock_clip.assert_called_once_with("chunk 1 chunk 2 chunk 3")

    log_text = out.getvalue()
    assert "Loading model ...." in log_text
    assert "Model Loaded! Listening....." in log_text
    assert "Queued for processing" in log_text
    assert "Processed ✓" in log_text


def test_pipeline_preserves_wav_on_transcription_error(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        soft_chunk_seconds=0.4,
        hard_chunk_seconds=0.5,
        chunk_read_ms=100,
        flush_interval_s=0.5,
        type_text=False,
    )
    pcm = _make_pcm(1.3)  # 3 batches
    out = io.StringIO()
    engine = SlowMockEngine(fail_batch=2, delay_s=0.05)

    pipeline = VoiceInputPipeline(
        config=config,
        engine=engine,
        stream=out,
        pcm_stream=io.BytesIO(pcm),
    )

    with patch("voice_input.pipeline.copy_to_clipboard", return_value=(True, "ok")) as mock_clip:
        result = pipeline.run()

    assert result.text == "chunk 1 chunk 3"
    assert result.batches_processed == 2
    assert result.batches_failed == 1
    assert result.batches_preserved == 1

    remaining_wavs = sorted(p.name for p in result.session_dir.glob("*.wav"))
    assert remaining_wavs == ["batch_002.wav"]
    mock_clip.assert_called_once_with("chunk 1 chunk 3")
    assert "Transcription Failed" in out.getvalue()

    jsonl_records = [
        json.loads(ln)
        for ln in (result.session_dir / "session.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(r["batch_id"], r["status"]) for r in jsonl_records] == [
        (1, "processed"),
        (2, "failed"),
        (3, "processed"),
    ]
    assert jsonl_records[1]["error"] == "simulated whisper crash"
    history_text = config.history_log_path.read_text(encoding="utf-8")
    assert "[FAILED]: simulated whisper crash" in history_text
