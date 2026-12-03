"""
Write packaging/mobile/parity_fixtures.json: inputs and the exact outputs of
the Python reference code, for every calculation the mobile app must port.

A port (Dart/Kotlin/Swift) is correct when its unit tests reproduce these
outputs (tolerance 1e-6 relative, NaN where Python gives NaN).

    python tools/make_parity_fixtures.py
"""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from mw_study.config import Settings  # noqa: E402
from mw_study.export_model import export_bundle, predict_proba_json  # noqa: E402
from mw_study.face import (REQUIRED_LANDMARKS, BlinkDetector, Smoother,  # noqa: E402
                           compute_measurements)
from mw_study.features import (FEATURE_NAMES, RunningNorm,  # noqa: E402
                               count_return_sweeps, window_features)
from mw_study.gaze_mapping import GazeMapper  # noqa: E402
from tests.sim import SimFace  # noqa: E402

OUT = ROOT / "packaging" / "mobile" / "parity_fixtures.json"


def clean(v):
    """JSON has no NaN: write NaN as null."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def landmark_cases():
    face = SimFace(random.Random(1))
    cases = []
    for gaze, opn in [((0.5, 0.5), 1.0), ((0.1, 0.2), 1.0), ((0.9, 0.85), 1.0),
                      ((0.4, 0.6), 0.15)]:
        face.gaze, face.open = gaze, opn
        lm = face.landmarks()
        pts = {str(i): [lm[i].x, lm[i].y] for i in REQUIRED_LANDMARKS}
        cases.append(dict(frame_w=640, frame_h=480, landmarks=pts,
                          expected=compute_measurements(lm, 640, 480)))
    return cases


def smoother_case():
    sm = Smoother(0.4)
    seq = [{"h": 0.5, "v": 0.0}, {"h": 0.6, "v": 0.02}, {"h": 0.55, "v": -0.01}]
    return dict(alpha=0.4, inputs=seq, expected=[dict(sm.update(m)) for m in seq])


def blink_case():
    bd = BlinkDetector(0.7, 0.8, 0.05, 0.5)
    bd.set_baseline(0.3)
    ears = [0.3] * 5 + [0.1] * 4 + [0.3] * 5 + [0.1] * 30 + [0.3] * 3 + [None] + [0.3]
    times = [i / 30 for i in range(len(ears))]
    in_blink, events = [], []
    for e, t in zip(ears, times):
        closed, ev = bd.update(e, t)
        in_blink.append(closed)
        if ev:
            events.append(ev)
    return dict(baseline=0.3, close_ratio=0.7, open_ratio=0.8, min_s=0.05,
                max_s=0.5, ears=ears, times=times, expected_in_blink=in_blink,
                expected_events=events)


def gaze_case():
    rng = np.random.default_rng(3)
    F = rng.uniform([0.4, -0.05, -0.05, 0.45], [0.6, 0.05, 0.05, 0.55], (60, 4))
    T = np.column_stack([6400 * (F[:, 0] - 0.4) + 50 * F[:, 2],
                         8000 * (F[:, 1] + 0.05) + 30 * F[:, 3]])
    g = GazeMapper(5.0).fit(F, T)
    Q = F[:5] + 0.001
    return dict(lam=5.0, features=F.tolist(), targets=T.tolist(),
                expected_mapper=g.to_dict(), query=Q.tolist(),
                expected_predictions=g.predict(Q).tolist())


def features_case(cfg):
    rng = np.random.default_rng(4)
    n = 90
    t = np.arange(n) / 15.0
    x = 120 + (t % 2.0) / 2.0 * 1000 + rng.normal(0, 5, n)
    y = 120 + np.floor(t / 2.0) * 64 + rng.normal(0, 4, n)
    blink = np.zeros(n)
    blink[30:33] = 1
    blink[70:72] = 1
    face = np.ones(n)
    face[50:53] = 0
    w = dict(t=t, face=face, in_blink=blink,
             h=0.5 + rng.normal(0, .01, n), v=rng.normal(0, .005, n),
             h_s=0.5 + rng.normal(0, .01, n), v_s=rng.normal(0, .005, n),
             gaze_x=x, gaze_y=y, ear=0.3 + rng.normal(0, .01, n),
             yaw=rng.normal(0, .01, n), pitch=0.5 + rng.normal(0, .01, n),
             head_x=0.5 + rng.normal(0, .002, n), head_y=0.5 + rng.normal(0, .002, n))
    for k in ("gaze_x", "gaze_y"):
        w[k][(face == 0) | (blink == 1)] = np.nan
    cfg_used = dict(text_box=list(cfg.text_box), text_margin_px=cfg.text_margin_px,
                    sweep_px=cfg.sweep_px, sweep_max_s=cfg.sweep_max_s,
                    move_px=cfg.move_px)
    return dict(settings=cfg_used, window={k: v.tolist() for k, v in w.items()},
                expected=window_features(w, cfg),
                sweeps=dict(x=x.tolist(), t=t.tolist(), min_jump=cfg.sweep_px,
                            max_s=cfg.sweep_max_s,
                            expected=count_return_sweeps(x, t, cfg.sweep_px,
                                                         cfg.sweep_max_s)))


def running_norm_case():
    rng = np.random.default_rng(5)
    rn = RunningNorm(["a", "b"])
    seq = [dict(a=float(rng.normal()), b=float("nan") if i % 4 == 0 else float(rng.normal()))
           for i in range(12)]
    for f in seq:
        rn.update(f)
    q = dict(a=0.3, b=-0.2)
    return dict(updates=seq, query=q, expected=rn.z(q))


def model_cases():
    rng = np.random.default_rng(6)
    n, d = 120, len(FEATURE_NAMES)
    X = rng.normal(size=(n, d))
    y = (X[:, 2] - X[:, 13] + 0.5 * rng.normal(size=n) > 0).astype(int)
    X[rng.random((n, d)) < 0.05] = np.nan
    Q = rng.normal(size=(6, d))
    Q[0, 3] = np.nan
    cases = []
    for kind, clf in [
        ("logreg", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ("svm", CalibratedClassifierCV(SVC(kernel="rbf", gamma="scale",
                                           class_weight="balanced"),
                                       method="sigmoid", cv=3, ensemble=False))]:
        pipe = Pipeline([("impute", SimpleImputer(strategy="median",
                                                  keep_empty_features=True)),
                         ("scale", StandardScaler()), ("clf", clf)]).fit(X, y)
        m = export_bundle(dict(pipeline=pipe, feature_names=FEATURE_NAMES,
                               model_type=kind, threshold=0.5, normalise=True,
                               window_s=6.0))
        expected = pipe.predict_proba(Q)[:, 1]
        ref = [predict_proba_json(m, list(q)) for q in Q]
        assert np.allclose(expected, ref, atol=1e-9)
        cases.append(dict(model=m, inputs=Q.tolist(), expected=expected.tolist()))
    return cases


def main():
    cfg = Settings()
    fixtures = dict(
        description="Reference inputs/outputs from the Python implementation. "
                    "null means NaN. Landmarks are normalised (0-1) MediaPipe "
                    "coordinates keyed by landmark index.",
        required_landmarks=REQUIRED_LANDMARKS,
        feature_names=FEATURE_NAMES,
        measurements=landmark_cases(),
        smoother=smoother_case(),
        blink=blink_case(),
        gaze_mapper=gaze_case(),
        features=features_case(cfg),
        running_norm=running_norm_case(),
        models=model_cases())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(clean(fixtures), indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
