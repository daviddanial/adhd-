"""
Face and eye measurements from MediaPipe landmarks.

Builds on compute_metrics() in attention_tracker.py and adds:
  * vertical iris position (the old code was horizontal only)
  * iris position measured along the eye's own axis, so tilting the head
    sideways (roll) does not look like an eye movement
  * eye openness per eye, head roll, face size and head position
  * a blink detector that logs every blink as an event instead of hiding it
    behind a hold delay

The FaceTracker class hides the difference between the old MediaPipe API
(mp.solutions.face_mesh, mediapipe <= 0.10.14) and the new Tasks API
(FaceLandmarker, all newer versions). Both return the same 478 points.
"""
import atexit
import math
import urllib.request
from pathlib import Path

import numpy as np

# Landmark indices (same in both MediaPipe APIs)
R_EYE = [33, 160, 158, 133, 153, 144]     # 6 points for eye openness
L_EYE = [362, 385, 387, 263, 373, 380]
R_IRIS, L_IRIS = 468, 473                 # iris centres (need refined model)
EYES = ((33, 133, R_IRIS), (362, 263, L_IRIS))   # corner, corner, iris
NOSE, FOREHEAD, CHIN, CHEEK_L, CHEEK_R = 1, 10, 152, 234, 454
OUTER_R, OUTER_L = 33, 263

# The only landmarks compute_measurements() uses. A mobile app only needs to
# send these 19 points from the native MediaPipe code to Dart.
REQUIRED_LANDMARKS = sorted(set(R_EYE + L_EYE + [R_IRIS, L_IRIS, NOSE, FOREHEAD,
                                                 CHIN, CHEEK_L, CHEEK_R]))

MEASURE_KEYS = ["h", "v", "h_l", "h_r", "v_l", "v_r", "ear", "ear_l", "ear_r",
                "yaw", "pitch", "roll", "face_w", "head_x", "head_y"]


# =============================================================================
#  Measurements
# =============================================================================
def _xy(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h], dtype=float)


def eye_aspect_ratio(p):
    """Eye height / width from 6 points. Drops sharply when the eye closes."""
    a = np.linalg.norm(p[1] - p[5])
    b = np.linalg.norm(p[2] - p[4])
    c = np.linalg.norm(p[0] - p[3])
    return float((a + b) / (2.0 * c + 1e-6))


def iris_in_eye(iris, a, b):
    """Iris position in the eye's own coordinate frame.

    h: 0 at the left corner, 1 at the right corner (image left/right).
    v: distance below the corner-to-corner line, in eye widths
       (positive = looking down). Measuring against the corners, not the
       eyelids, keeps v stable when the eye narrows.
    """
    if a[0] > b[0]:
        a, b = b, a
    axis = b - a
    l2 = float(axis @ axis) + 1e-9
    d = iris - a
    h = float(d @ axis) / l2
    v = float(axis[0] * d[1] - axis[1] * d[0]) / l2
    return h, v


def compute_measurements(lm, w, h):
    """Return a dict of measurements, or None if iris points are missing."""
    if lm is None or len(lm) <= L_IRIS:
        return None
    P = lambda i: _xy(lm, i, w, h)  # noqa: E731

    cheek_l, cheek_r = P(CHEEK_L), P(CHEEK_R)
    nose, top, chin = P(NOSE), P(FOREHEAD), P(CHIN)
    fw = float(np.linalg.norm(cheek_r - cheek_l)) + 1e-6
    fh = float(np.linalg.norm(chin - top)) + 1e-6

    out = {}
    hv = []
    for (a, b, iris), side in zip(EYES, ("r", "l")):
        hh, vv = iris_in_eye(P(iris), P(a), P(b))
        out[f"h_{side}"], out[f"v_{side}"] = hh, vv
        hv.append((hh, vv))
    out["h"] = float(np.mean([x[0] for x in hv]))
    out["v"] = float(np.mean([x[1] for x in hv]))

    out["ear_r"] = eye_aspect_ratio([P(i) for i in R_EYE])
    out["ear_l"] = eye_aspect_ratio([P(i) for i in L_EYE])
    out["ear"] = (out["ear_r"] + out["ear_l"]) / 2

    # head pose proxies (same definitions as attention_tracker.py) + roll
    out["yaw"] = float((nose[0] - (cheek_l[0] + cheek_r[0]) / 2) / fw)
    out["pitch"] = float((nose[1] - top[1]) / fh)
    eo = P(OUTER_L) - P(OUTER_R)
    out["roll"] = float(math.degrees(math.atan2(eo[1], eo[0])))
    if abs(out["roll"]) > 90:          # corners swapped by mirroring
        out["roll"] -= math.copysign(180, out["roll"])
    out["face_w"] = fw / w             # bigger = closer to the screen
    out["head_x"] = float(nose[0] / w)
    out["head_y"] = float(nose[1] / h)
    return out


class Smoother:
    """Exponential moving average, like ema() in attention_tracker.py."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def update(self, m):
        if m is None:
            self.value = None
        elif self.value is None:
            self.value = dict(m)
        else:
            a = self.alpha
            self.value = {k: self.value[k] * (1 - a) + m[k] * a for k in m}
        return self.value


# =============================================================================
#  Blink detection
# =============================================================================
class BlinkDetector:
    """Detects blinks from the raw (unsmoothed) eye aspect ratio.

    Uses two thresholds (hysteresis) relative to the participant's own eye
    openness from calibration, so it works for people with narrower or wider
    eyes. Returns an event dict when a blink or long closure ends.
    """

    def __init__(self, close_ratio, open_ratio, min_s, max_s):
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.min_s = min_s
        self.max_s = max_s
        self.baseline = None
        self.closed = False
        self.start = None

    def set_baseline(self, ear):
        self.baseline = float(ear) if ear and ear > 0 else None
        self.closed, self.start = False, None

    def update(self, ear, t):
        if self.baseline is None:
            return False, None
        if ear is None:                       # face lost: abandon the episode
            self.closed, self.start = False, None
            return False, None
        r = ear / self.baseline
        event = None
        if not self.closed and r < self.close_ratio:
            self.closed, self.start = True, t
        elif self.closed and r > self.open_ratio:
            dur = t - self.start
            if dur >= self.min_s:
                kind = "blink" if dur <= self.max_s else "long_closure"
                event = dict(kind=kind, start=self.start, end=t, duration=dur)
            self.closed, self.start = False, None
        return self.closed, event


# =============================================================================
#  Face tracker (old or new MediaPipe API)
# =============================================================================
def _legacy_available(mp):
    return hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")


def ensure_model(path, url):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the MediaPipe face model to {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:  # pragma: no cover - depends on network
        raise RuntimeError(
            f"Could not download the face model ({exc}).\n"
            f"Download it manually from\n  {url}\nand save it as {path}") from exc
    return path


class FaceTracker:
    """process(frame_bgr, t_seconds) -> list of 478 landmarks or None."""

    def __init__(self, backend="auto", model_path=None, model_url=None):
        import mediapipe as mp
        self.mp = mp
        if backend == "auto":
            backend = "legacy" if _legacy_available(mp) else "tasks"
        self.backend = backend
        self._last_ms = -1

        if backend == "legacy":
            self.impl = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.6, min_tracking_confidence=0.6)
        elif backend == "tasks":
            from mediapipe.tasks.python import BaseOptions, vision
            model = ensure_model(model_path, model_url)
            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.6,
                min_face_presence_confidence=0.6,
                min_tracking_confidence=0.6)
            self.impl = vision.FaceLandmarker.create_from_options(opts)
        else:
            raise ValueError(f"unknown tracker backend {backend!r}")
        atexit.register(self.close)     # MediaPipe complains if left open

    def process(self, frame_bgr, t):
        rgb = frame_bgr[:, :, ::-1].copy()
        if self.backend == "legacy":
            res = self.impl.process(rgb)
            if not res.multi_face_landmarks:
                return None
            return res.multi_face_landmarks[0].landmark
        ms = max(int(t * 1000), self._last_ms + 1)   # must strictly increase
        self._last_ms = ms
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.impl.detect_for_video(image, ms)
        return res.face_landmarks[0] if res.face_landmarks else None

    def close(self):
        impl, self.impl = getattr(self, "impl", None), None
        if impl is not None:
            try:
                impl.close()
            except Exception:
                pass
