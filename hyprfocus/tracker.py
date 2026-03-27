"""Head pose estimation via MediaPipe FaceLandmarker."""

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_DIR = Path.home() / ".local" / "share" / "hyprfocus"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models"
    "/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)


def _ensure_model():
    """Download the face landmarker model if it doesn't exist."""
    if MODEL_PATH.exists():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading face landmarker model…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Saved to {MODEL_PATH}")


# Iris and eye landmark indices for gaze estimation.
_LEFT_IRIS = 468
_RIGHT_IRIS = 473
_LEFT_EYE = {"inner": 133, "outer": 33, "top": 159, "bottom": 145}
_RIGHT_EYE = {"inner": 362, "outer": 263, "top": 386, "bottom": 374}


class FaceTracker:
    """Wraps MediaPipe FaceLandmarker. Extracts head yaw and gaze ratios."""

    def __init__(self):
        _ensure_model()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            num_faces=1,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_result = None

    def detect(self, frame):
        """Run detection on a frame. Call this once, then read yaw/gaze."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._last_result = self._landmarker.detect(mp_image)
        return self._last_result

    def get_yaw(self, frame):
        """Return head yaw in degrees, or None."""
        result = self.detect(frame)

        if not result.facial_transformation_matrixes:
            return None

        mat = np.array(result.facial_transformation_matrixes[0])
        rmat = mat[:3, :3]
        return float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))

    def get_gaze(self, result=None):
        """Return (h, v) normalized gaze ratios from the last detection.

        h: 0=looking right, 1=looking left (relative to face)
        v: 0=looking up, 1=looking down
        Returns None if no iris landmarks available.
        """
        result = result or self._last_result
        if not result or not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]
        if len(lm) < 478:
            return None

        h_l, v_l = _iris_ratio(lm, _LEFT_IRIS, _LEFT_EYE)
        h_r, v_r = _iris_ratio(lm, _RIGHT_IRIS, _RIGHT_EYE)

        return ((h_l + h_r) / 2, (v_l + v_r) / 2)

    def get_yaw_and_gaze(self, frame):
        """Return (yaw, gaze) in one detection pass. Either may be None."""
        result = self.detect(frame)

        yaw = None
        if result.facial_transformation_matrixes:
            mat = np.array(result.facial_transformation_matrixes[0])
            rmat = mat[:3, :3]
            yaw = float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))

        gaze = self.get_gaze(result)
        return yaw, gaze

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# Keep old name as alias for backward compat with monitor calibration.
HeadTracker = FaceTracker


def _iris_ratio(lm, iris_idx, eye_indices):
    """Compute normalized iris position within the eye."""
    iris = lm[iris_idx]
    inner = lm[eye_indices["inner"]]
    outer = lm[eye_indices["outer"]]
    top = lm[eye_indices["top"]]
    bottom = lm[eye_indices["bottom"]]

    h = (iris.x - outer.x) / (inner.x - outer.x + 1e-6)
    v = (iris.y - top.y) / (bottom.y - top.y + 1e-6)
    return h, v


class YawSmoother:
    """Moving-average filter to reduce jitter in yaw readings."""

    def __init__(self, window: int = 5):
        self._window = window
        self._values: list[float] = []

    def update(self, value: float) -> float:
        self._values.append(value)
        if len(self._values) > self._window:
            self._values.pop(0)
        return sum(self._values) / len(self._values)

    def reset(self):
        self._values.clear()
