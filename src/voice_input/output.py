"""Wayland text injection (wtype with Hyprland focus guard) and clipboard output."""

from __future__ import annotations

import json
import subprocess


def get_active_window_address() -> str | None:
    """Return the active Hyprland window address, or None if unavailable."""
    try:
        res = subprocess.run(
            ["hyprctl", "activewindow", "-j"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        data = json.loads(res.stdout)
        address = data.get("address")
        return str(address) if address else None
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def inject_text(
    text: str,
    expected_window: str | None = None,
    focus_guard: bool = True,
    prepend_space: bool = False,
) -> tuple[bool, str]:
    """Type text into the focused Wayland window via wtype --.

    If focus_guard is enabled and expected_window is set, skips typing when
    Hyprland reports that focus moved to a different window.
    """
    if not text:
        return True, "empty"

    if focus_guard and expected_window:
        current = get_active_window_address()
        if current is not None and current != expected_window:
            return False, "focus_changed"

    payload = f" {text}" if prepend_space else text
    try:
        res = subprocess.run(
            ["wtype", "--", payload],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            return True, "ok"
        stderr = (res.stderr or "").strip()
        return False, stderr if stderr else f"rc={res.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy text to the Wayland clipboard safely via stdin (handles leading '-')."""
    if not text:
        return True, "empty"
    try:
        res = subprocess.run(
            ["wl-copy", "--"],
            input=text,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return True, "ok"
        stderr = (res.stderr or "").strip()
        return False, stderr if stderr else f"rc={res.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
