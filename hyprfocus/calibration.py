"""Monitor calibration — maps head yaw angles to Hyprland monitors."""

import json
import sys
import time
from pathlib import Path

import cv2

from hyprfocus.hyprland import get_monitors
from hyprfocus.tracker import HeadTracker

CONFIG_DIR = Path.home() / ".local" / "share" / "hyprfocus"
DEFAULT_CALIBRATION_FILE = CONFIG_DIR / "calibration.json"


def load(path: Path = DEFAULT_CALIBRATION_FILE):
    """Load saved calibration, or return None if it doesn't exist."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save(calibration: dict, path: Path = DEFAULT_CALIBRATION_FILE):
    """Persist calibration to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2) + "\n")


def run(camera_index: int = 0, calibration_path: Path = DEFAULT_CALIBRATION_FILE):
    """Interactive calibration flow — sample yaw for each monitor."""
    monitors = get_monitors()

    if len(monitors) < 2:
        print("Error: need at least 2 monitors.")
        sys.exit(1)

    print(f"Found {len(monitors)} monitors (left → right):")
    for i, m in enumerate(monitors, 1):
        print(f"  {i}. {m['name']}  {m['width']}x{m['height']} @ ({m['x']},{m['y']})")
    print()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: could not open camera {camera_index}")
        sys.exit(1)

    calibration = {"monitors": []}

    with HeadTracker() as tracker:
        for monitor in monitors:
            input(f"Look at '{monitor['name']}' and press Enter… ")
            print("  Sampling for 2 seconds…")

            samples = []
            start = time.time()
            while time.time() - start < 2.0:
                ret, frame = cap.read()
                if not ret:
                    continue
                yaw = tracker.get_yaw(frame)
                if yaw is not None:
                    samples.append(yaw)

            if not samples:
                print("  Error: no face detected. Make sure your face is visible.")
                sys.exit(1)

            avg = sum(samples) / len(samples)
            print(f"  Recorded yaw: {avg:+.1f}°  ({len(samples)} samples)")
            calibration["monitors"].append({"name": monitor["name"], "yaw": avg})

    cap.release()

    # Pre-compute midpoint thresholds between adjacent monitors.
    thresholds = []
    for i in range(len(calibration["monitors"]) - 1):
        y1 = calibration["monitors"][i]["yaw"]
        y2 = calibration["monitors"][i + 1]["yaw"]
        thresholds.append((y1 + y2) / 2)
    calibration["thresholds"] = thresholds

    # Store midpoint and gap for each threshold.
    thresholds = []
    for i in range(len(calibration["monitors"]) - 1):
        y1 = calibration["monitors"][i]["yaw"]
        y2 = calibration["monitors"][i + 1]["yaw"]
        thresholds.append({"mid": (y1 + y2) / 2, "gap": abs(y2 - y1)})
    calibration["thresholds"] = thresholds

    save(calibration, calibration_path)
    print(f"\nCalibration saved to {calibration_path}")

    total_range = abs(calibration["monitors"][-1]["yaw"] - calibration["monitors"][0]["yaw"])
    print(f"Total yaw range: {total_range:.1f}°")
    for i, t in enumerate(thresholds):
        m1 = calibration["monitors"][i]["name"]
        m2 = calibration["monitors"][i + 1]["name"]
        print(f"  {m1} | {m2}  midpoint={t['mid']:+.1f}°  gap={t['gap']:.1f}°")

    return calibration


def determine_monitor(
    yaw: float, calibration: dict, current_monitor: str, hysteresis: float = 0.15
):
    """Decide which monitor to focus using hysteresis.

    Always returns a monitor name (never None). Stays on current_monitor
    unless yaw crosses past a midpoint by hysteresis * gap — this prevents
    jitter without creating dead zones.
    """
    monitors = calibration["monitors"]
    thresholds = calibration["thresholds"]
    ascending = monitors[0]["yaw"] < monitors[-1]["yaw"]

    # Find current monitor index.
    current_idx = next(
        (i for i, m in enumerate(monitors) if m["name"] == current_monitor), 0
    )

    # Check left neighbor.
    if current_idx > 0:
        t = thresholds[current_idx - 1]
        margin = t["gap"] * hysteresis
        crossed = (yaw < t["mid"] - margin) if ascending else (yaw > t["mid"] + margin)
        if crossed:
            return monitors[current_idx - 1]["name"]

    # Check right neighbor.
    if current_idx < len(monitors) - 1:
        t = thresholds[current_idx]
        margin = t["gap"] * hysteresis
        crossed = (yaw > t["mid"] + margin) if ascending else (yaw < t["mid"] - margin)
        if crossed:
            return monitors[current_idx + 1]["name"]

    return current_monitor
