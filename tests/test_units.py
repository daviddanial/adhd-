import random

import numpy as np
import pytest

from mw_study.config import Settings
from mw_study.face import (BlinkDetector, compute_measurements, eye_aspect_ratio,
                           iris_in_eye)
from mw_study.features import (FEATURE_NAMES, RunningNorm, count_return_sweeps,
                               window_features)
from mw_study.gaze_mapping import GazeMapper, validation_summary
from mw_study.layout import line_at, load_font, paginate, wrap_text
from mw_study.probes import ProbeScheduler
from tests.sim import SimFace


def test_iris_in_eye_axis_and_roll():
    a, b = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert iris_in_eye(np.array([5.0, 0.0]), a, b) == pytest.approx((0.5, 0.0))
    h, v = iris_in_eye(np.array([5.0, 2.0]), a, b)
    assert v > 0                                  # below the line = positive
    # rotate everything 30 degrees: result must not change
    th = np.radians(30)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    h2, v2 = iris_in_eye(R @ np.array([5.0, 2.0]), R @ a, R @ b)
    assert (h2, v2) == pytest.approx((h, v))
    # corner order must not matter
    assert iris_in_eye(np.array([5.0, 2.0]), b, a) == pytest.approx((h, v))


def test_measurements_follow_gaze_and_blinks():
    face = SimFace(random.Random(0), noise_h=0, noise_v=0)
    face.gaze = (0.2, 0.2)
    m1 = compute_measurements(face.landmarks(), 640, 480)
    face.gaze = (0.8, 0.8)
    m2 = compute_measurements(face.landmarks(), 640, 480)
    assert m2["h"] > m1["h"] and m2["v"] > m1["v"]
    face.open = 0.15
    m3 = compute_measurements(face.landmarks(), 640, 480)
    assert m3["ear"] < 0.5 * m2["ear"]
    assert compute_measurements(None, 640, 480) is None


def test_ear_value():
    p = [np.array(x, float) for x in
         [(0, 0), (3, -3), (7, -3), (10, 0), (7, 3), (3, 3)]]
    assert eye_aspect_ratio(p) == pytest.approx(0.6, abs=1e-3)


def test_blink_detector():
    bd = BlinkDetector(0.7, 0.8, 0.05, 0.5)
    assert bd.update(0.1, 0.0) == (False, None)    # no baseline yet
    bd.set_baseline(0.3)
    events = []
    seq = [0.3] * 5 + [0.1] * 4 + [0.3] * 5 + [0.1] * 30 + [0.3] * 3
    for i, ear in enumerate(seq):
        _, e = bd.update(ear, i / 30)
        if e:
            events.append(e)
    assert [e["kind"] for e in events] == ["blink", "long_closure"]
    assert events[0]["duration"] == pytest.approx(4 / 30)


def test_gaze_mapper_recovers_mapping():
    rng = np.random.default_rng(0)
    F = rng.uniform([0.4, -0.05, -0.05, 0.4], [0.6, 0.05, 0.05, 0.6], (300, 4))
    T = np.column_stack([1280 * (F[:, 0] - 0.4) / 0.2, 800 * (F[:, 1] + 0.05) / 0.1])
    g = GazeMapper(lam=0.01).fit(F, T)
    assert np.abs(g.predict(F) - T).max() < 5
    g2 = GazeMapper.from_dict(g.to_dict())
    assert np.allclose(g2.predict(F[:3]), g.predict(F[:3]))
    s = validation_summary(T[:10] + [30, 40], T[:10], [0] * 5 + [1] * 5, 64)
    assert s["mean_err_px"] == pytest.approx(50)
    assert s["mean_err_lines"] == pytest.approx(40 / 64)


def test_wrap_and_paginate():
    cfg = Settings()
    font = load_font(cfg.font_size)
    lines = wrap_text("word " * 200 + "\n\nsecond paragraph", font, cfg.text_width)
    assert "" in lines and lines[-1] == "second paragraph"
    pages = paginate({"id": "x", "text": "word " * 400}, font, cfg)
    assert len(pages) > 1
    assert all(len(p.lines) <= cfg.lines_per_page for p in pages)
    ln = pages[0].lines[2]
    assert line_at(pages[0], ln.x0 + 10, (ln.y0 + ln.y1) / 2, cfg) == 2
    assert line_at(pages[0], 5, (ln.y0 + ln.y1) / 2, cfg) == -1
    assert line_at(pages[0], np.nan, 300, cfg) == -1


def test_return_sweeps():
    t = np.arange(0, 6, 1 / 30)
    x = (t % 2.0) / 2.0 * 1000          # three left-to-right passes
    assert count_return_sweeps(x, t, 350, 0.35) == 2
    assert count_return_sweeps(np.full_like(t, 500.0), t, 350, 0.35) == 0


def test_window_features_shape_and_empty():
    cfg = Settings()
    assert set(window_features({k: np.array([]) for k in
                                ["t", "face", "in_blink"]}, cfg)) == set(FEATURE_NAMES)
    n = 90
    t = np.arange(n) / 15
    w = dict(t=t, face=np.ones(n), in_blink=np.zeros(n), h=np.full(n, .5),
             v=np.zeros(n), h_s=np.full(n, .5), v_s=np.zeros(n),
             gaze_x=np.linspace(200, 900, n), gaze_y=np.full(n, 300.0),
             ear=np.full(n, .3), yaw=np.zeros(n), pitch=np.full(n, .5),
             head_x=np.full(n, .5), head_y=np.full(n, .5))
    f = window_features(w, cfg)
    assert f["offtext_frac"] == 0 and f["rightward_frac"] == 1.0
    assert f["blink_rate"] == 0


def test_running_norm():
    rn = RunningNorm(["a"])
    for v in [1, 2, 3, 4, 5]:
        rn.update({"a": v})
    assert rn.mean[0] == pytest.approx(3)
    assert rn.z({"a": 3})["a"] == pytest.approx(0)


def test_probe_scheduler():
    cfg = Settings(probes_per_session=2, probe_min_gap_s=10, probe_max_gap_s=10)
    ps = ProbeScheduler(cfg, random.Random(1))
    ps.tick(9)
    assert not ps.due(100, 100)
    ps.tick(2)
    assert ps.due(100, 100)
    assert not ps.due(1, 100)          # too soon after a page turn
    assert not ps.due(100, 1)          # too soon after a self-report
    ps.mark_fired()
    ps.tick(11)
    ps.mark_fired()
    ps.tick(100)
    assert not ps.due(100, 100)        # session maximum reached
