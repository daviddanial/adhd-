"""Packaging helpers: frozen-app paths, entry point, launcher, model export."""
import json
import math
import os
import sys

import numpy as np
import pytest

from mw_study import paths
from mw_study.config import Settings
from mw_study.export_model import export_bundle, predict_proba_json
from mw_study.features import FEATURE_NAMES
from mw_study.train import make_pipeline


def test_paths_when_frozen(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "app"), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    (tmp_path / "app" / "models").mkdir(parents=True)
    (tmp_path / "app" / "models" / "face_landmarker.task").write_bytes(b"x")
    cfg = paths.apply(Settings())
    assert cfg.data_dir == str(tmp_path / "local" / "MWStudy" / "data")
    assert cfg.face_model_path == str(tmp_path / "app" / "models" / "face_landmarker.task")
    assert cfg.passages_file.startswith(str(tmp_path / "app"))
    assert paths.default_model_path() == tmp_path / "local" / "MWStudy" / "models" / "mw_model.joblib"


def test_paths_from_source_unchanged():
    cfg = paths.apply(Settings())
    assert cfg.data_dir == "data" and cfg.passages_file == "passages/sample_passages.json"


def test_entry_point_dispatch():
    from mw_study.__main__ import main
    for cmd in ("study", "train", "export-model"):
        with pytest.raises(SystemExit) as e:
            main([cmd, "--help"])
        assert e.value.code == 0


@pytest.mark.parametrize("kind", ["logreg", "svm"])
def test_export_matches_sklearn(kind):
    rng = np.random.default_rng(0)
    n, d = 90, len(FEATURE_NAMES)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + X[:, 5] + 0.4 * rng.normal(size=n) > 0).astype(int)
    X[rng.random((n, d)) < 0.05] = np.nan
    pipe = make_pipeline(kind).fit(X, y)
    m = export_bundle(dict(pipeline=pipe, feature_names=FEATURE_NAMES,
                           model_type=kind, threshold=0.4, normalise=True,
                           window_s=6.0))
    m = json.loads(json.dumps(m))                # survives a JSON round trip
    Q = rng.normal(size=(8, d))
    Q[0, 2] = np.nan
    ref = [predict_proba_json(m, list(q)) for q in Q]
    assert np.allclose(ref, pipe.predict_proba(Q)[:, 1], atol=1e-9)
    assert m["format"] == "mw-model-json/1" and (kind in m)


def test_parity_fixtures(tmp_path, monkeypatch):
    sys.path.insert(0, "tools")
    import make_parity_fixtures as mpf
    monkeypatch.setattr(mpf, "OUT", tmp_path / "parity.json")
    mpf.main()
    data = json.loads((tmp_path / "parity.json").read_text())
    assert len(data["required_landmarks"]) == 19
    assert data["blink"]["expected_events"][0]["kind"] == "blink"
    assert set(data["features"]["expected"]) == set(FEATURE_NAMES)
    assert all(not (isinstance(v, float) and math.isnan(v))
               for v in data["features"]["expected"].values())


def _tk_available():
    try:
        import tkinter
        r = tkinter.Tk()
        r.destroy()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _tk_available(), reason="needs tkinter and a display")
def test_launcher_builds_arguments(tmp_path, monkeypatch):
    import tkinter as tk
    from mw_study.launcher import Launcher
    monkeypatch.chdir(tmp_path)
    root = tk.Tk()
    try:
        ui = Launcher(root)
        ui.pid.set("Jane Smith")
        with pytest.raises(ValueError):
            ui.build_study_args()
        ui.pid.set("P001")
        ui.windowed.set(True)
        args = ui.build_study_args()
        assert args[:4] == ["--participant", "P001", "--condition", "collect"]
        assert "--windowed" in args
        ui.condition.set("alert")
        ui.model.set(str(tmp_path / "missing.joblib"))
        with pytest.raises(ValueError):
            ui.build_study_args()
    finally:
        root.destroy()
