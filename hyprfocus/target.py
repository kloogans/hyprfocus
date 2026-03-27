"""Visual calibration target — a crosshair window positioned via Hyprland."""

import subprocess
import signal
import sys
import time

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, Gdk, GLib  # noqa: E402

TARGET_SIZE = 80
APP_ID = "com.hyprfocus.calibration-target"
WIN_CLASS = "calibration-target"


def _draw_crosshair(area, cr, width, height):
    """Draw a bright crosshair on a dark background."""
    # Dark semi-transparent background.
    cr.set_source_rgba(0.1, 0.1, 0.1, 0.85)
    cr.paint()

    cx, cy = width / 2, height / 2

    # Outer ring.
    cr.set_source_rgb(0.0, 1.0, 0.4)
    cr.set_line_width(3)
    cr.arc(cx, cy, 25, 0, 6.2832)
    cr.stroke()

    # Crosshair lines.
    cr.set_line_width(2)
    cr.move_to(cx, 0)
    cr.line_to(cx, height)
    cr.stroke()
    cr.move_to(0, cy)
    cr.line_to(width, cy)
    cr.stroke()

    # Center dot.
    cr.set_source_rgb(1.0, 1.0, 1.0)
    cr.arc(cx, cy, 4, 0, 6.2832)
    cr.fill()


class CalibrationTarget:
    """Manages a crosshair window that can be moved to arbitrary positions."""

    def __init__(self):
        self._app = Gtk.Application(application_id=APP_ID)
        self._app.connect("activate", self._on_activate)
        self._window = None
        self._ready = False

    def _on_activate(self, app):
        self._window = Gtk.Window(application=app)
        self._window.set_title(WIN_CLASS)
        self._window.set_default_size(TARGET_SIZE, TARGET_SIZE)
        self._window.set_decorated(False)
        self._window.set_resizable(False)

        area = Gtk.DrawingArea()
        area.set_draw_func(_draw_crosshair)
        self._window.set_child(area)
        self._window.present()
        self._ready = True

    def run_detached(self):
        """Run GTK in a background thread so the caller isn't blocked."""
        import threading

        t = threading.Thread(target=self._app.run, daemon=True)
        t.start()
        # Wait for window to be ready.
        for _ in range(50):
            if self._ready:
                break
            time.sleep(0.05)
        time.sleep(0.3)  # Let Hyprland register the window.
        self._setup_rules()

    def _setup_rules(self):
        """Apply Hyprland windowrules to make the target float/pinned/on-top."""
        rules = [
            f"float,class:({WIN_CLASS})",
            f"pin,class:({WIN_CLASS})",
            f"noborder,class:({WIN_CLASS})",
            f"nofocus,class:({WIN_CLASS})",
            f"size {TARGET_SIZE} {TARGET_SIZE},class:({WIN_CLASS})",
        ]
        for rule in rules:
            subprocess.run(
                ["hyprctl", "keyword", "windowrulev2", rule],
                capture_output=True,
            )

    def move_to(self, x, y):
        """Move the target so its center is at global pixel (x, y)."""
        # Offset so the center of the window lands on the point.
        wx = int(x - TARGET_SIZE / 2)
        wy = int(y - TARGET_SIZE / 2)
        subprocess.run(
            [
                "hyprctl",
                "dispatch",
                "movewindowpixel",
                f"exact {wx} {wy}",
                f"class:({WIN_CLASS})",
            ],
            capture_output=True,
        )

    def destroy(self):
        """Close the target window and clean up rules."""
        if self._window:
            GLib.idle_add(self._app.quit)
        # Remove window rules.
        subprocess.run(
            ["hyprctl", "keyword", "windowrulev2", f"unset,class:({WIN_CLASS})"],
            capture_output=True,
        )


# Allow running standalone for testing: python -m hyprfocus.target 1920 540
if __name__ == "__main__":
    x = int(sys.argv[1]) if len(sys.argv) > 1 else 960
    y = int(sys.argv[2]) if len(sys.argv) > 2 else 540

    target = CalibrationTarget()
    target.run_detached()
    target.move_to(x, y)
    print(f"Target at ({x}, {y}). Press Ctrl+C to close.")

    try:
        signal.pause()
    except KeyboardInterrupt:
        pass
    finally:
        target.destroy()
