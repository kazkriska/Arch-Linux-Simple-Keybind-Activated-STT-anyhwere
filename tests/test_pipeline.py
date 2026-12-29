from __future__ import annotations

import io
import json
import struct
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from voice_input.config import Config
from voice_input.pipeline import VoiceInputPipeline
from voice_input.transcriber import WhisperEngine, build_initial_prompt


def _make_pcm(seconds: float, amplitude: int = 2500, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *([amplitude] * n))


class SlowMockEngine:
    def __init__(self, fail_batch: int | None = None, delay_s: float = 0.08) -> None:
        self.fail_batch = fail_batch
        self.delay_s = delay_s
        self.loaded = False
        self.calls: list[str] = []
        self.prompts: list[str | None] = []

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, wav_path: Path, initial_prompt: str | None = None) -> str:
        self.calls.append(wav_path.name)
        self.prompts.append(initial_prompt)
        time.sleep(self.delay_s)
        if self.fail_batch is not None and wav_path.name == f"batch_{self.fail_batch:03d}.wav":
            raise RuntimeError("simulated whisper crash")
        num = int(wav_path.stem.split("_")[1])
        return f"chunk {num}"


def test_build_initial_prompt_tail_capping() -> None:
    assert build_initial_prompt([], 20) is None
    assert build_initial_prompt(["hello world"], 0) is None
    assert build_initial_prompt(["one two", "three four five"], 3) == "three four five"
    assert build_initial_prompt(["one two", "three four five"], 20) == "one two three four five"


def test_pipeline_queues_fifo_verifies_and_copies_full_turn(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        early_pause_seconds=0.3,
        min_chunk_seconds=0.4,
        grace_window_seconds=0.0,
        soft_chunk_seconds=0.4,
        hard_chunk_seconds=0.5,
        chunk_read_ms=100,
        flush_interval_s=0.5,
        prompt_context_words=3,
        type_text=True,
        focus_guard=True,
    )
    pcm = _make_pcm(1.3)  # batch 1 (0.4s worker_ready), batch 2 (0.5s max_length), batch 3 (0.4s stopped)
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
    # prompt_context_words=3 caps the rolling tail passed to batch 3.
    assert engine.prompts == [None, "chunk 1", "1 chunk 2"]
    assert result.text == "chunk 1 chunk 2 chunk 3"
    assert result.word_count == 6
    assert result.batches_processed == 3
    assert result.batches_skipped == 0
    assert result.batches_failed == 0
    assert result.batches_preserved == 0
    assert result.transcribe_s > 0.0
    assert result.copied_to_clipboard is True

    # All WAVs deleted after verification, telemetry persisted in JSONL.
    assert list(result.session_dir.glob("*.wav")) == []
    jsonl_records = [
        json.loads(ln)
        for ln in (result.session_dir / "session.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["batch_id"] for r in jsonl_records] == [1, 2, 3]
    assert all("transcribe_s" in r and "rtf" in r for r in jsonl_records)

    # Spacing applied on batches #2+.
    assert typed_calls == [("chunk 1", False), ("chunk 2", True), ("chunk 3", True)]
    mock_clip.assert_called_once_with("chunk 1 chunk 2 chunk 3")

    log_text = out.getvalue()
    assert "Loading model ...." in log_text
    assert "Model Loaded! Listening....." in log_text
    assert "Queued for processing" in log_text
    assert "Processed ✓ (rec " in log_text
    assert "stt " in log_text


def test_pipeline_preserves_wav_on_transcription_error(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        early_pause_seconds=0.3,
        min_chunk_seconds=0.4,
        grace_window_seconds=0.0,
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


def test_pipeline_skips_pure_silence_without_calling_engine(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        early_pause_seconds=0.3,
        min_chunk_seconds=0.5,
        soft_chunk_seconds=2.0,
        hard_chunk_seconds=5.0,
        silence_skip=True,
        chunk_read_ms=100,
        flush_interval_s=0.5,
        type_text=False,
    )
    out = io.StringIO()
    engine = SlowMockEngine(delay_s=0.01)

    pipeline = VoiceInputPipeline(
        config=config,
        engine=engine,
        stream=out,
        pcm_stream=io.BytesIO(_make_pcm(1.0, amplitude=0)),
    )
    result = pipeline.run()

    assert engine.calls == []
    assert result.batches_processed == 0
    assert result.batches_skipped == 1
    assert result.batches_preserved == 0
    assert list(result.session_dir.glob("*.wav")) == []

    records = [
        json.loads(ln)
        for ln in (result.session_dir / "session.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["status"] == "skipped_silence"
    assert "[SKIPPED: silence]" in config.history_log_path.read_text(encoding="utf-8")
    assert "Skipped (silence" in out.getvalue()


def test_pipeline_latches_focus_guard_for_rest_of_turn(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        early_pause_seconds=0.3,
        min_chunk_seconds=0.4,
        grace_window_seconds=0.0,
        soft_chunk_seconds=0.4,
        hard_chunk_seconds=0.5,
        chunk_read_ms=100,
        flush_interval_s=0.5,
        type_text=True,
        focus_guard=True,
    )
    out = io.StringIO()
    engine = SlowMockEngine(delay_s=0.05)

    pipeline = VoiceInputPipeline(
        config=config,
        engine=engine,
        stream=out,
        pcm_stream=io.BytesIO(_make_pcm(1.3)),
    )

    with patch("voice_input.pipeline.get_active_window_address", return_value="0x111"):
        with patch(
            "voice_input.output.get_active_window_address",
            side_effect=["0x222", "0x111", "0x111"],
        ) as mock_active:
            with patch("voice_input.output.subprocess.run") as mock_wtype:
                with patch("voice_input.pipeline.copy_to_clipboard", return_value=(True, "ok")) as mock_clip:
                    result = pipeline.run()

    # Checked once on Batch #1, detected focus drift, latched off for Batches #2 and #3.
    assert mock_active.call_count == 1
    mock_wtype.assert_not_called()
    assert result.text == "chunk 1 chunk 2 chunk 3"
    mock_clip.assert_called_once_with("chunk 1 chunk 2 chunk 3")
    assert "pausing wtype for the rest of this turn" in out.getvalue()


def test_whisper_engine_conditioning_and_decoding_options(tmp_path: Path) -> None:
    config = Config(state_dir=tmp_path, beam_size=2, temperature=0.0)
    engine = WhisperEngine(config)
    captured_kwargs: list[dict] = []

    class _FakeModel:
        def transcribe(self, _audio, **kwargs):
            captured_kwargs.append(kwargs)
            return [SimpleNamespace(text="hello")], None

    engine._model = _FakeModel()
    dummy_wav = tmp_path / "dummy.wav"
    dummy_wav.write_bytes(b"")

    with patch("voice_input.transcriber.load_wav_for_whisper", return_value="audio-obj"):
        assert engine.transcribe(dummy_wav, initial_prompt=None) == "hello"
        assert engine.transcribe(dummy_wav, initial_prompt="prior context") == "hello"

    assert captured_kwargs[0]["beam_size"] == 2
    assert captured_kwargs[0]["temperature"] == 0.0
    assert captured_kwargs[0]["initial_prompt"] is None
    assert captured_kwargs[0]["condition_on_previous_text"] is True

    assert captured_kwargs[1]["beam_size"] == 2
    assert captured_kwargs[1]["temperature"] == 0.0
    assert captured_kwargs[1]["initial_prompt"] == "prior context"
    assert captured_kwargs[1]["condition_on_previous_text"] is False
