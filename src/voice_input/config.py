"""Configuration defaults and validation for Voice Input v2."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_model_path() -> Path:
    env_val = os.environ.get("VOICE_INPUT_MODEL_PATH")
    if env_val:
        return Path(env_val).expanduser()
    return Path.home() / ".local" / "share" / "voice-input" / "models" / "small"


def _default_state_dir() -> Path:
    env_val = os.environ.get("VOICE_INPUT_STATE_DIR")
    if env_val:
        return Path(env_val).expanduser()
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    return base / "voice-input"


@dataclass
class Config:
    """Runtime configuration for the Phase 1 STT engine."""

    model_path: Path = field(default_factory=_default_model_path)
    state_dir: Path = field(default_factory=_default_state_dir)

    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2  # s16 = 2 bytes per sample

    chunk_read_ms: int = 100
    flush_interval_s: float = 1.0

    soft_chunk_seconds: float = 30.0
    hard_chunk_seconds: float = 60.0
    silence_rms_threshold: float = 300.0
    silence_split_ms: int = 400

    language: str = "en"
    beam_size: int = 5
    vad_filter: bool = False
    device: str = "cpu"
    compute_type: str = "int8"

    type_text: bool = True
    focus_guard: bool = True

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path).expanduser()
        self.state_dir = Path(self.state_dir).expanduser()
        if not (0 < self.soft_chunk_seconds <= self.hard_chunk_seconds):
            raise ValueError(
                f"Invalid chunk limits: soft_chunk_seconds ({self.soft_chunk_seconds}) "
                f"must be > 0 and <= hard_chunk_seconds ({self.hard_chunk_seconds})"
            )
        if self.sample_rate <= 0 or self.channels <= 0 or self.sample_width <= 0:
            raise ValueError("Audio format parameters must be positive integers")
        if self.chunk_read_ms <= 0:
            raise ValueError("chunk_read_ms must be > 0")

    @property
    def sessions_dir(self) -> Path:
        return self.state_dir / "sessions"

    @property
    def history_log_path(self) -> Path:
        return self.state_dir / "history.log"

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width

    @property
    def bytes_per_read(self) -> int:
        raw = int(self.bytes_per_second * self.chunk_read_ms / 1000)
        frame_bytes = self.channels * self.sample_width
        return max(frame_bytes, (raw // frame_bytes) * frame_bytes)
