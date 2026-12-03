"""Checks the real MediaPipe face tracker on a photo.

Skipped unless both files exist:
    models/face_landmarker.task      (downloaded on the first study run)
    a face photo given in the environment variable MW_TEST_IMAGE
"""
import os
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mediapipe")

from mw_study.config import Settings  # noqa: E402
from mw_study.face import FaceTracker, compute_measurements  # noqa: E402

IMAGE = os.environ.get("MW_TEST_IMAGE")
MODEL = Path(Settings().face_model_path)


@pytest.mark.skipif(not IMAGE or not MODEL.exists(), reason="needs model + photo")
def test_real_face_measurements():
    cfg = Settings()
    tracker = FaceTracker("tasks", cfg.face_model_path, cfg.face_model_url)
    img = cv2.resize(cv2.imread(IMAGE), (640, 480))
    lm = None
    for i in range(3):
        lm = tracker.process(img, i / 30)
    tracker.close()
    assert lm is not None and len(lm) == 478
    m = compute_measurements(lm, 640, 480)
    assert 0.3 < m["h"] < 0.7            # iris roughly centred between corners
    assert abs(m["v"]) < 0.2
    assert 0.1 < m["ear"] < 0.6
    assert 0.1 < m["face_w"] < 0.9
