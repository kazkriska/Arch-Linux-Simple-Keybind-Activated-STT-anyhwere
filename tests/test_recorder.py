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


class _InstantIdleQueue:
    """Queue double that immediately accepts jobs while remaining empty()."""

    def __init__(self) -> None:
        self.items: list[BatchJob | None] = []

    def empty(self) -> bool:
        return True

    def put(self, item: BatchJob | None) -> None:
        self.items.append(item)

    def jobs(self) -> list[BatchJob]:
        return [item for item in self.items if item is not None]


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
        early_pause_seconds=0.5,
        min_chunk_seconds=1.0,
        soft_chunk_seconds=1.0,
        hard_chunk_seconds=3.0,
        silence_split_ms=300,
        silence_rms_threshold=150.0,
        chunk_read_ms=100,
        flush_interval_s=0.5,
    )
    # Busy worker mode: 1.0s tone + 0.3s silence (pause split at 1.3s) + 0.7s tone (stopped).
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
        is_worker_busy=lambda: True,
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
        early_pause_seconds=0.3,
        min_chunk_seconds=0.5,
        soft_chunk_seconds=0.5,
        hard_chunk_seconds=1.0,
        silence_split_ms=300,
        chunk_read_ms=100,
        flush_interval_s=0.5,
    )
    # Busy worker mode: 2.3s nonstop speech → 1.0s max, 1.0s max, 0.3s stopped.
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
        is_worker_busy=lambda: True,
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


def test_chunker_demand_driven_worker_ready_and_dip_split(tmp_path: Path) -> None:
    config = Config(
        state_dir=tmp_path,
        early_pause_seconds=3.0,
        min_chunk_seconds=5.0,
        grace_window_seconds=1.5,
        short_pause_ms=250,
        dip_rms_ratio=0.30,
        soft_chunk_seconds=30.0,
        hard_chunk_seconds=60.0,
        silence_rms_threshold=150.0,
        chunk_read_ms=100,
        flush_interval_s=5.0,
    )

    # Case A: early pause split between 3s–5s when worker is idle.
    pcm_early = _make_tone(3.0) + _make_silence(0.3) + _make_tone(0.5)
    q_early = _InstantIdleQueue()
    out_early = io.StringIO()
    log_early = SessionLogger("s_early", tmp_path / "sessions" / "s_early", config.history_log_path, stream=out_early)
    AudioChunker(
        config=config,
        session_dir=log_early.session_dir,
        batch_queue=q_early,  # type: ignore[arg-type]
        logger=log_early,
        stop_event=threading.Event(),
        is_worker_busy=lambda: False,
        pcm_stream=io.BytesIO(pcm_early),
    ).run()
    jobs_early = q_early.jobs()
    assert len(jobs_early) == 2
    assert jobs_early[0].split_reason == "pause_split"
    assert round(jobs_early[0].duration_s, 1) == 3.3
    assert b"".join(_read_wav_pcm(j.wav_path) for j in jobs_early) == pcm_early

    # Case B: non-silent amplitude dip during grace window triggers dip_split.
    pcm_dip = _make_tone(5.2, amplitude=5000) + _make_tone(0.1, amplitude=400) + _make_tone(0.5, amplitude=5000)
    q_dip = _InstantIdleQueue()
    out_dip = io.StringIO()
    log_dip = SessionLogger("s_dip", tmp_path / "sessions" / "s_dip", config.history_log_path, stream=out_dip)
    AudioChunker(
        config=config,
        session_dir=log_dip.session_dir,
        batch_queue=q_dip,  # type: ignore[arg-type]
        logger=log_dip,
        stop_event=threading.Event(),
        is_worker_busy=lambda: False,
        pcm_stream=io.BytesIO(pcm_dip),
    ).run()
    jobs_dip = q_dip.jobs()
    assert len(jobs_dip) == 2
    assert jobs_dip[0].split_reason == "dip_split"
    assert round(jobs_dip[0].duration_s, 1) == 5.3
    assert b"".join(_read_wav_pcm(j.wav_path) for j in jobs_dip) == pcm_dip
    assert "Dip Split" in out_dip.getvalue()

    # Case C: nonstop speech with no dip forces worker_ready split after grace window (+1.5s).
    pcm_grace = _make_tone(7.0, amplitude=5000)
    q_grace = _InstantIdleQueue()
    out_grace = io.StringIO()
    log_grace = SessionLogger("s_grace", tmp_path / "sessions" / "s_grace", config.history_log_path, stream=out_grace)
    AudioChunker(
        config=config,
        session_dir=log_grace.session_dir,
        batch_queue=q_grace,  # type: ignore[arg-type]
        logger=log_grace,
        stop_event=threading.Event(),
        is_worker_busy=lambda: False,
        pcm_stream=io.BytesIO(pcm_grace),
    ).run()
    jobs_grace = q_grace.jobs()
    assert len(jobs_grace) == 2
    assert jobs_grace[0].split_reason == "worker_ready"
    assert round(jobs_grace[0].duration_s, 1) == 6.5
    assert b"".join(_read_wav_pcm(j.wav_path) for j in jobs_grace) == pcm_grace
    assert "Worker Ready" in out_grace.getvalue()


def test_chunker_silence_does_not_spam_early_cuts(tmp_path: Path) -> None:
    # Part 1: 10s pure silence below soft_chunk_seconds stays as 1 batch on stop.
    config_short = Config(
        state_dir=tmp_path,
        early_pause_seconds=1.0,
        min_chunk_seconds=2.0,
        soft_chunk_seconds=20.0,
        hard_chunk_seconds=30.0,
        silence_skip=True,
        chunk_read_ms=100,
        flush_interval_s=5.0,
    )
    q1 = _InstantIdleQueue()
    log1 = SessionLogger("sil1", tmp_path / "sessions" / "sil1", config_short.history_log_path, stream=io.StringIO())
    AudioChunker(
        config=config_short,
        session_dir=log1.session_dir,
        batch_queue=q1,  # type: ignore[arg-type]
        logger=log1,
        stop_event=threading.Event(),
        is_worker_busy=lambda: False,
        pcm_stream=io.BytesIO(_make_silence(10.0)),
    ).run()
    jobs1 = q1.jobs()
    assert len(jobs1) == 1
    assert jobs1[0].split_reason == "stopped"
    assert jobs1[0].has_speech is False

    # Part 2: pure silence exceeding soft_chunk_seconds seals with split_reason="silence".
    config_ceil = Config(
        state_dir=tmp_path,
        early_pause_seconds=1.0,
        min_chunk_seconds=2.0,
        soft_chunk_seconds=4.0,
        hard_chunk_seconds=10.0,
        silence_skip=True,
        chunk_read_ms=100,
        flush_interval_s=5.0,
    )
    pcm_long_sil = _make_silence(5.5)
    q2 = _InstantIdleQueue()
    log2 = SessionLogger("sil2", tmp_path / "sessions" / "sil2", config_ceil.history_log_path, stream=io.StringIO())
    AudioChunker(
        config=config_ceil,
        session_dir=log2.session_dir,
        batch_queue=q2,  # type: ignore[arg-type]
        logger=log2,
        stop_event=threading.Event(),
        is_worker_busy=lambda: False,
        pcm_stream=io.BytesIO(pcm_long_sil),
    ).run()
    jobs2 = q2.jobs()
    assert len(jobs2) == 2
    assert jobs2[0].split_reason == "silence"
    assert round(jobs2[0].duration_s, 1) == 4.0
    assert jobs2[0].has_speech is False
    assert jobs2[1].split_reason == "stopped"
    assert jobs2[1].has_speech is False
    assert b"".join(_read_wav_pcm(j.wav_path) for j in jobs2) == pcm_long_sil
