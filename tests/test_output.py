from __future__ import annotations

import subprocess
from unittest.mock import patch

from voice_input.output import copy_to_clipboard, inject_text


def test_copy_to_clipboard_uses_stdin_and_separator() -> None:
    payload = "-flag-like first line\nsecond line"
    completed = subprocess.CompletedProcess(args=["wl-copy", "--"], returncode=0, stdout="", stderr="")
    with patch("voice_input.output.subprocess.run", return_value=completed) as mock_run:
        ok, reason = copy_to_clipboard(payload)

    assert (ok, reason) == (True, "ok")
    mock_run.assert_called_once()
    call_args, call_kwargs = mock_run.call_args
    assert call_args[0] == ["wl-copy", "--"]
    assert call_kwargs["input"] == payload


def test_inject_text_prepends_space_when_requested() -> None:
    completed = subprocess.CompletedProcess(args=["wtype"], returncode=0, stdout="", stderr="")
    with patch("voice_input.output.get_active_window_address", return_value="0xabc"):
        with patch("voice_input.output.subprocess.run", return_value=completed) as mock_run:
            ok, reason = inject_text(
                "world",
                expected_window="0xabc",
                focus_guard=True,
                prepend_space=True,
            )

    assert (ok, reason) == (True, "ok")
    assert mock_run.call_args[0][0] == ["wtype", "--", " world"]


def test_inject_text_skips_when_hyprland_focus_changed() -> None:
    with patch("voice_input.output.get_active_window_address", return_value="0xother"):
        with patch("voice_input.output.subprocess.run") as mock_run:
            ok, reason = inject_text(
                "should not type",
                expected_window="0xoriginal",
                focus_guard=True,
            )

    assert (ok, reason) == (False, "focus_changed")
    mock_run.assert_not_called()


def test_inject_text_types_when_focus_guard_disabled() -> None:
    completed = subprocess.CompletedProcess(args=["wtype"], returncode=0, stdout="", stderr="")
    with patch("voice_input.output.subprocess.run", return_value=completed) as mock_run:
        ok, reason = inject_text(
            "hello",
            expected_window="0xoriginal",
            focus_guard=False,
        )

    assert (ok, reason) == (True, "ok")
    assert mock_run.call_args[0][0] == ["wtype", "--", "hello"]
