"""Gaze calibration — maps iris ratios to screen coordinates."""

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hyprfocus.hyprland import get_monitors
from hyprfocus.tracker import FaceTracker

CONFIG_DIR = Path.home() / ".local" / "share" / "hyprfocus"
DEFAULT_GAZE_FILE = CONFIG_DIR / "gaze_calibration.json"


def load(path: Path = DEFAULT_GAZE_FILE):
    """Load gaze calibration, or return None."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save(calibration: dict, path: Path = DEFAULT_GAZE_FILE):
    """Persist gaze calibration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2) + "\n")


def _calibration_points(monitors):
    """Generate calibration points — 3 per monitor in a grid.

    Returns (x, y) tuples covering top-center, center, and bottom-center
    of each monitor.
    """
    margin = 80
    positions = [(0.5, 0.15), (0.5, 0.5), (0.5, 0.85)]

    points = []
    for m in monitors:
        for fx, fy in positions:
            x = int(m["x"] + margin + (m["width"] - 2 * margin) * fx)
            y = int(m["y"] + margin + (m["height"] - 2 * margin) * fy)
            points.append((x, y))

    return points


def run(camera_index: int = 0, gaze_path: Path = DEFAULT_GAZE_FILE):
    """Interactive gaze calibration with a visual crosshair target.

    Spawns a bright crosshair window that jumps to each calibration point.
    User just looks at the crosshair and presses Enter.
    """
    from hyprfocus.target import CalibrationTarget

    monitors = get_monitors()
    points = _calibration_points(monitors)

    print(f"Gaze calibration — {len(points)} points across {len(monitors)} monitors.")
    print("A crosshair will appear on your screens.")
    print("Look at it with your EYES (keep head still), then press Enter.\n")

    # Spawn the visual target.
    target = CalibrationTarget()
    target.run_detached()

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print(f"Error: could not open camera {camera_index}")
        target.destroy()
        sys.exit(1)

    # Warmup camera.
    for _ in range(30):
        cap.read()

    samples = []  # [(h, v, screen_x, screen_y), ...]

    try:
        with FaceTracker() as tracker:
            for i, (px, py) in enumerate(points):
                target.move_to(px, py)
                time.sleep(0.3)  # Let eyes settle on the new position.

                input(f"  [{i + 1}/{len(points)}]  Look at the crosshair → Enter ")
                print("    Sampling…")

                point_h, point_v = [], []
                start = time.time()
                while time.time() - start < 2.0:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    result = tracker.detect(frame)
                    g = tracker.get_gaze(result)
                    if g is not None:
                        point_h.append(g[0])
                        point_v.append(g[1])

                if len(point_h) < 3:
                    print("    Warning: few samples — try better lighting.")
                    continue

                h_avg = sum(point_h) / len(point_h)
                v_avg = sum(point_v) / len(point_v)
                samples.append((h_avg, v_avg, px, py))
                print(f"    h={h_avg:.3f}  v={v_avg:.3f}  ({len(point_h)} samples)")
    finally:
        target.destroy()
        cap.release()

    if len(samples) < 6:
        print("\nError: not enough valid calibration points.")
        sys.exit(1)

    coeffs_x, coeffs_y = _fit_mapping(samples)

    cal = {
        "coeffs_x": coeffs_x.tolist(),
        "coeffs_y": coeffs_y.tolist(),
        "n_points": len(samples),
    }

    save(cal, gaze_path)
    print(f"\nGaze calibration saved to {gaze_path}")

    errors = []
    for h, v, sx, sy in samples:
        ex, ey = predict(cal, h, v)
        err = np.sqrt((ex - sx) ** 2 + (ey - sy) ** 2)
        errors.append(err)
    print(f"Mean error: {np.mean(errors):.0f}px  Max: {np.max(errors):.0f}px")

    return cal


def _fit_mapping(samples):
    """Fit quadratic polynomial from (h, v) → (screen_x, screen_y)."""
    data = np.array(samples)
    h, v = data[:, 0], data[:, 1]

    # Feature matrix: [1, h, v, h*v, h^2, v^2]
    A = np.column_stack([np.ones_like(h), h, v, h * v, h**2, v**2])

    # Least squares fit for x and y independently.
    coeffs_x, _, _, _ = np.linalg.lstsq(A, data[:, 2], rcond=None)
    coeffs_y, _, _, _ = np.linalg.lstsq(A, data[:, 3], rcond=None)

    return coeffs_x, coeffs_y


def predict(calibration: dict, h: float, v: float):
    """Map gaze ratios to screen coordinates."""
    cx = np.array(calibration["coeffs_x"])
    cy = np.array(calibration["coeffs_y"])

    features = np.array([1.0, h, v, h * v, h**2, v**2])
    screen_x = float(features @ cx)
    screen_y = float(features @ cy)
    return screen_x, screen_y


def get_window_at(x, y):
    """Find the Hyprland window at screen coordinates (x, y)."""
    result = subprocess.run(
        ["hyprctl", "clients", "-j"],
        capture_output=True, text=True, check=True,
    )
    clients = json.loads(result.stdout)

    # Find the smallest window containing the point (handles overlapping).
    best = None
    best_area = float("inf")

    for c in clients:
        if c.get("hidden") or not c.get("mapped"):
            continue
        cx, cy = c["at"]
        cw, ch = c["size"]
        if cx <= x <= cx + cw and cy <= y <= cy + ch:
            area = cw * ch
            if area < best_area:
                best = c
                best_area = area

    return best


def focus_window(window: dict):
    """Focus a Hyprland window by address."""
    addr = window["address"]
    subprocess.run(
        ["hyprctl", "dispatch", "focuswindow", f"address:{addr}"],
        capture_output=True, check=True,
    )
