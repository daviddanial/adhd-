"""End-to-end: simulated participants -> session files -> trained model ->
alert and control sessions using that model."""
import json

import pandas as pd
import pytest

from mw_study import train
from mw_study.alerts import OnlineModel
from mw_study.config import Settings
from mw_study.layout import load_passages
from mw_study.logging_io import FRAME_COLUMNS, SessionLogger
from mw_study.study import StudyApp
from tests.sim import SimReader, run

PASSAGES = load_passages("passages/sample_passages.json")


def sim_cfg(tmp_path):
    return Settings(data_dir=str(tmp_path / "data"), probes_per_session=30,
                    probe_min_gap_s=10, probe_max_gap_s=20,
                    probe_page_grace_s=3, alert_warmup_windows=15,
                    alert_page_grace_s=3)


def session(cfg, pid, condition="collect", seed=0, model=None):
    reader = SimReader(seed)
    log = SessionLogger(cfg.data_dir, pid, condition)
    app = StudyApp(cfg, pid, condition, PASSAGES, reader.tracker, log,
                   model=model, seed=seed)
    return run(app, reader)


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("study")
    cfg = sim_cfg(tmp)
    apps = [session(cfg, f"P{i:03d}", seed=i) for i in range(6)]
    return tmp, cfg, apps


def test_session_files(collected):
    tmp, cfg, apps = collected
    app = apps[0]
    assert app.end_reason == "completed"
    folder = app.log.folder
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["events.csv", "frames.csv", "layout.json",
                     "session.json", "summary.json"]
    # never any image files anywhere in the data folder
    assert not [p for p in (tmp / "data").rglob("*")
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".avi", ".mp4"}]

    frames = pd.read_csv(folder / "frames.csv")
    assert list(frames.columns) == FRAME_COLUMNS
    assert frames["t"].is_monotonic_increasing
    assert {"calibration", "reading", "probe", "question"} <= set(frames["phase"])

    events = pd.read_csv(folder / "events.csv")
    kinds = set(events["event"])
    assert {"session_start", "calibration_done", "passage_start", "page_start",
            "probe_onset", "probe_response", "blink", "question_response",
            "session_end"} <= kinds

    meta = json.loads((folder / "session.json").read_text())
    assert meta["gaze_mapper"] is not None and meta["blink_baseline_ear"] > 0
    summary = json.loads((folder / "summary.json").read_text())
    # simulated eyes are clean, so calibration should be well within one line
    assert summary["validation_error_lines"] < 1.0
    assert summary["probes"] >= 4 and summary["blinks"] > 10


def test_gaze_lands_on_lines(collected):
    _, _, apps = collected
    frames = pd.read_csv(apps[0].log.folder / "frames.csv")
    reading = frames[frames["phase"] == "reading"]
    assert (reading["line"] >= 0).mean() > 0.5


def test_training_and_live_model(collected):
    tmp, cfg, _ = collected
    out = tmp / "models" / "mw_model.joblib"
    report = train.main(["--data", cfg.data_dir, "--out", str(out)])
    assert out.exists() and (tmp / "models" / "probe_features.csv").exists()
    best = max(r["auroc"] for r in report["results"].values())
    # simulated mind wandering is very distinct, so this should be easy
    assert best > 0.75, report

    model = OnlineModel(out, cfg)
    alert_app = session(cfg, "P900", "alert", seed=42, model=model)
    ev = pd.read_csv(alert_app.log.folder / "events.csv")
    assert (ev["event"] == "mw_prob").sum() > 20
    assert (ev["event"] == "alert").sum() >= 1

    model = OnlineModel(out, cfg)
    ctrl_app = session(cfg, "P901", "control", seed=42, model=model)
    ev = pd.read_csv(ctrl_app.log.folder / "events.csv")
    assert (ev["event"] == "alert").sum() == 0
    assert (ev["event"] == "alert_shadow").sum() >= 1


def test_bad_participant_id(tmp_path):
    with pytest.raises(ValueError):
        SessionLogger(tmp_path, "Jane Smith", "collect")
