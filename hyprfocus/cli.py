"""CLI entry point for hyprfocus."""

import argparse
import sys
import time
from pathlib import Path

import cv2

from hyprfocus import __version__
from hyprfocus import calibration, gaze
from hyprfocus.calibration import DEFAULT_CALIBRATION_FILE
from hyprfocus.gaze import DEFAULT_GAZE_FILE
from hyprfocus.hyprland import focus_monitor, get_focused_monitor
from hyprfocus.tracker import FaceTracker, YawSmoother


class GazeSmoother:
    """Smooths (h, v) gaze ratios with a moving average."""

    def __init__(self, window: int = 8):
        self._window = window
        self._h: list[float] = []
        self._v: list[float] = []

    def update(self, h: float, v: float):
        self._h.append(h)
        self._v.append(v)
        if len(self._h) > self._window:
            self._h.pop(0)
            self._v.pop(0)
        return sum(self._h) / len(self._h), sum(self._v) / len(self._v)


def track_monitors(
    cal: dict, camera_index: int, fps: int, hysteresis: float, verbose: bool
):
    """Head-tracking loop — switch monitors based on yaw."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: could not open camera {camera_index}")
        sys.exit(1)

    smoother = YawSmoother(window=5)
    current = get_focused_monitor()
    interval = 1.0 / fps

    print(f"Tracking monitors  fps={fps}  hysteresis={hysteresis}")
    print(f"Monitors: {[m['name'] for m in cal['monitors']]}")
    for t in cal["thresholds"]:
        margin = t["gap"] * hysteresis
        print(f"  Threshold: {t['mid']:+.1f}° ± {margin:.1f}° margin")
    print("Press Ctrl+C to stop.\n")

    with FaceTracker() as tracker:
        try:
            while True:
                t0 = time.time()

                ret, frame = cap.read()
                if not ret:
                    continue

                raw = tracker.get_yaw(frame)
                if raw is not None:
                    yaw = smoother.update(raw)
                    target = calibration.determine_monitor(
                        yaw, cal, current, hysteresis
                    )

                    if verbose:
                        print(
                            f"  yaw={yaw:+6.1f}°  → {target:20s}  current={current}"
                        )

                    if target != current:
                        focus_monitor(target)
                        current = target
                        if not verbose:
                            print(f"  → {current}")

                elapsed = time.time() - t0
                remaining = interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)

        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            cap.release()


def track_gaze(
    gaze_cal: dict, camera_index: int, fps: int, verbose: bool
):
    """Gaze-tracking loop — focus windows based on eye position."""
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print(f"Error: could not open camera {camera_index}")
        sys.exit(1)

    smoother = GazeSmoother(window=8)
    current_addr = None
    interval = 1.0 / fps

    print(f"Tracking gaze  fps={fps}")
    print("Press Ctrl+C to stop.\n")

    with FaceTracker() as tracker:
        try:
            while True:
                t0 = time.time()

                ret, frame = cap.read()
                if not ret:
                    continue

                result = tracker.detect(frame)
                gaze_raw = tracker.get_gaze(result)

                if gaze_raw is not None:
                    h, v = smoother.update(*gaze_raw)
                    sx, sy = gaze.predict(gaze_cal, h, v)

                    window = gaze.get_window_at(sx, sy)

                    if verbose:
                        wname = window["title"][:30] if window else "(none)"
                        print(
                            f"  gaze=({h:.3f},{v:.3f})  screen=({sx:5.0f},{sy:5.0f})  → {wname}"
                        )

                    if window and window["address"] != current_addr:
                        gaze.focus_window(window)
                        current_addr = window["address"]
                        if not verbose:
                            print(f"  → {window['title'][:50]}")

                elapsed = time.time() - t0
                remaining = interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)

        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            cap.release()


def main():
    parser = argparse.ArgumentParser(
        prog="hyprfocus",
        description="Head & gaze tracking focus switcher for Hyprland",
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}"
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--monitors",
        action="store_true",
        help="Track monitors only (head yaw)",
    )
    mode.add_argument(
        "--windows",
        action="store_true",
        help="Track windows only (eye gaze)",
    )

    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Recalibrate monitor head tracking",
    )
    parser.add_argument(
        "--calibrate-gaze",
        action="store_true",
        help="Recalibrate gaze-to-screen mapping",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Tracking frame rate (default: 15)",
    )
    parser.add_argument(
        "--hysteresis",
        type=float,
        default=0.15,
        help="Monitor hysteresis fraction (default: 0.15)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print continuous tracking readings",
    )

    args = parser.parse_args()

    # --- Calibration ---
    if args.calibrate:
        calibration.run(args.camera)
    if args.calibrate_gaze:
        gaze.run(args.camera)
    if args.calibrate or args.calibrate_gaze:
        if not args.monitors and not args.windows:
            return

    # --- Determine mode ---
    if args.windows:
        gaze_cal = gaze.load()
        if gaze_cal is None:
            print("No gaze calibration found. Running setup…\n")
            gaze_cal = gaze.run(args.camera)
        print()
        track_gaze(gaze_cal, args.camera, args.fps, args.verbose)

    else:
        # Default: monitor tracking
        cal = calibration.load()
        if cal is None:
            print("No calibration found. Running first-time setup…\n")
            cal = calibration.run(args.camera)
        print()
        track_monitors(cal, args.camera, args.fps, args.hysteresis, args.verbose)
