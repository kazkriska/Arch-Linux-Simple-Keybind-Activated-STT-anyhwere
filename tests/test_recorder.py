from __future__ import annotations

import io
import math
import queue
import struct
import threading
import wave
from pathlib import Path

from voice_input.config import Config
from voice_input.logger import SessionLogger
from voice_input.recorder import AudioChunker, BatchJob, StreamingWavWriter, compute_rms


def _make_tone(seconds: float, amplitude: int = 4000, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _make_silence(seconds: float, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(seconds * rate)


def _read_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        return wf.readframes(wf.getnframes())


def test_compute_rms_silence_and_loud() -> None:
    assert compute_rms(b"") == 0.0
    assert compute_rms(_make_silence(0.1)) == 0.0
    tone_rms = compute_rms(_make_tone(0.1, amplitude=2000))
    assert 1300 < tone_rms < 1500
    # Trailing odd byte should not crash.
    assert compute_rms(_make_tone(0.05, amplitude=2000) + b"\x7f") > 1000


def test_streaming_wav_writer_valid_after_sync_before_close(tmp_path: Path) -> None:
    wav_path = tmp_path / "crash_test.wav"
    pcm = _make_tone(0.5, amplitude=3000)
    writer = StreamingWavWriter(wav_path)
    writer.write(pcm)
    writer.sync()
    # Simulate crash read-back while writer is still open.
    recovered = _read_wav_pcm(wav_path)
    assert recovered == pcm
    writer.close()
    assert _read_wav_pcm(wav_path) == pcm


def test_chunker_soft_pause_split_zero_dropped_bytes(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        soft_chunk_seconds=1.0,
        hard_chunk_seconds=3.0,
        silence_split_ms=300,
        silence_rms_threshold=300.0,
        chunk_read_ms=100,
        flush_interval_s=0.5,
    )
    # 1.0s tone, 0.3s silence (triggers pause split at ~1.3s), 0.7s tone (stopped batch #2).
    pcm = _make_tone(1.0) + _make_silence(0.3) + _make_tone(0.7)
    stream = io.BytesIO(pcm)
    out = io.StringIO()
    logger = SessionLogger("s1", tmp_path / "sessions" / "s1", config.history_log_path, stream=out)
    q: queue.Queue[BatchJob | None] = queue.Queue()
    stop_event = threading.Event()

    chunker = AudioChunker(
        config=config,
        session_dir=logger.session_dir,
        batch_queue=q,
        logger=logger,
        stop_event=stop_event,
        pcm_stream=stream,
    )
    chunker.run()

    jobs: list[BatchJob] = []
    while True:
        item = q.get()
        if item is None:
            break
        jobs.append(item)

    assert len(jobs) == 2
    assert jobs[0].split_reason == "pause_split"
    assert jobs[1].split_reason == "stopped"
    reconstructed = b"".join(_read_wav_pcm(j.wav_path) for j in jobs)
    assert reconstructed == pcm
    assert "Pause Split" in out.getvalue()


def test_chunker_hard_cap_continuous_speech_zero_dropped_bytes(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        soft_chunk_seconds=0.5,
        hard_chunk_seconds=1.0,
        silence_split_ms=300,
        chunk_read_ms=100,
        flush_interval_s=0.5,
    )
    # Continuous speech for 2.3s → batch 1 (1.0s max), batch 2 (1.0s max), batch 3 (0.3s stopped).
    pcm = _make_tone(2.3, amplitude=5000)
    stream = io.BytesIO(pcm)
    out = io.StringIO()
    logger = SessionLogger("s2", tmp_path / "sessions" / "s2", config.history_log_path, stream=out)
    q: queue.Queue[BatchJob | None] = queue.Queue()
    stop_event = threading.Event()

    chunker = AudioChunker(
        config=config,
        session_dir=logger.session_dir,
        batch_queue=q,
        logger=logger,
        stop_event=stop_event,
        pcm_stream=stream,
    )
    chunker.run()

    jobs: list[BatchJob] = []
    while True:
        item = q.get()
        if item is None:
            break
        jobs.append(item)

    assert len(jobs) == 3
    assert jobs[0].split_reason == "max_length"
    assert jobs[1].split_reason == "max_length"
    assert jobs[2].split_reason == "stopped"
    reconstructed = b"".join(_read_wav_pcm(j.wav_path) for j in jobs)
    assert reconstructed == pcm
    assert "Max Length Reached" in out.getvalue()
