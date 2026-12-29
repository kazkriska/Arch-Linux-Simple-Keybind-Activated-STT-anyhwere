"""Standalone Phase 1 CLI entrypoint for Voice Input v2."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from voice_input.config import Config
from voice_input.pipeline import VoiceInputPipeline
from voice_input.recovery import find_orphaned_batches, recover_orphaned_batches
from voice_input.transcriber import WhisperEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-input",
        description="Local Whisper STT engine with demand-driven streaming and crash recovery.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to local faster-whisper model directory.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Directory for session WAV chunks and logs (default: ~/.local/state/voice-input).",
    )
    parser.add_argument(
        "--early-pause",
        type=float,
        default=3.0,
        help="Seconds before allowing early pause cuts while STT worker is idle (default: 3).",
    )
    parser.add_argument(
        "--min-chunk",
        type=float,
        default=5.0,
        help="Minimum seconds before cutting and feeding the idle STT worker (default: 5).",
    )
    parser.add_argument(
        "--grace-window",
        type=float,
        default=1.5,
        help="Extra seconds to wait for a pause/energy dip before forcing a worker-ready cut (default: 1.5).",
    )
    parser.add_argument(
        "--soft-limit",
        type=float,
        default=30.0,
        help="Seconds before pause split when worker is busy or pure-silence ceiling (default: 30).",
    )
    parser.add_argument(
        "--hard-limit",
        type=float,
        default=60.0,
        help="Maximum seconds per batch before forced split (default: 60).",
    )
    parser.add_argument(
        "--silence-rms",
        type=float,
        default=150.0,
        help="RMS threshold for silence detection and quiet-chunk skipping (default: 150).",
    )
    parser.add_argument(
        "--no-silence-skip",
        action="store_true",
        help="Send silent chunks to Whisper instead of skipping them.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=2,
        help="Whisper beam size (default: 2; lower is faster on CPU).",
    )
    parser.add_argument(
        "--no-type",
        action="store_true",
        help="Disable wtype injection (useful for terminal debugging; still copies to clipboard).",
    )
    parser.add_argument(
        "--no-focus-guard",
        action="store_true",
        help="Allow wtype even if the active Hyprland window changes mid-turn.",
    )
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Recover orphaned WAV batches from crashed runs and exit.",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    kwargs: dict = {
        "early_pause_seconds": args.early_pause,
        "min_chunk_seconds": args.min_chunk,
        "grace_window_seconds": args.grace_window,
        "soft_chunk_seconds": args.soft_limit,
        "hard_chunk_seconds": args.hard_limit,
        "silence_rms_threshold": args.silence_rms,
        "silence_skip": not args.no_silence_skip,
        "beam_size": args.beam_size,
        "type_text": not args.no_type,
        "focus_guard": not args.no_focus_guard,
    }
    if args.model_path is not None:
        kwargs["model_path"] = args.model_path
    if args.state_dir is not None:
        kwargs["state_dir"] = args.state_dir
    return Config(**kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _config_from_args(args)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.recover:
        engine = WhisperEngine(config)
        recover_orphaned_batches(config, engine)
        return 0

    orphans = find_orphaned_batches(config.sessions_dir)
    if orphans:
        print(
            f"Notice: {len(orphans)} unrecovered batch(es) found in {config.sessions_dir}. "
            "Run `voice-input --recover` to transcribe them.",
            flush=True,
        )

    pipeline = VoiceInputPipeline(config)
    stop_count = 0

    def _handle_signal(signum, _frame) -> None:
        nonlocal stop_count
        stop_count += 1
        if stop_count == 1:
            print(
                f"\nReceived signal {signum} — stopping capture and draining queue "
                "(press Ctrl+C again to force abort)...",
                flush=True,
            )
            pipeline.request_stop()
        else:
            print(
                "\nForced abort — unprocessed WAV files preserved on disk.",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(130)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        pipeline.run()
    except KeyboardInterrupt:
        return 130
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
