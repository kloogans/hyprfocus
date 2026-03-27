"""Hyprland IPC via hyprctl."""

import json
import subprocess
import sys


def get_monitors():
    """Get Hyprland monitors sorted left-to-right by x position."""
    try:
        result = subprocess.run(
            ["hyprctl", "monitors", "-j"],
            capture_output=True, text=True, check=True,
        )
    except FileNotFoundError:
        print("Error: hyprctl not found. Is Hyprland running?")
        sys.exit(1)

    monitors = json.loads(result.stdout)
    monitors.sort(key=lambda m: m["x"])
    return monitors


def get_focused_monitor():
    """Get the name of the currently focused monitor."""
    monitors = get_monitors()
    for m in monitors:
        if m.get("focused"):
            return m["name"]
    return None


def focus_monitor(name):
    """Focus a monitor by name. Hyprland warps the cursor by default."""
    subprocess.run(
        ["hyprctl", "dispatch", "focusmonitor", name],
        capture_output=True, check=True,
    )
