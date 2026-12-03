"""
Phase 2: train the mind wandering classifier from collected sessions.

    python -m mw_study.train --data data --out models/mw_model.joblib

What it does
  1. Finds every session folder under --data.
  2. For every thought probe, takes the reading frames in the 6 s before the
     probe appeared and turns them into one feature row (features.py).
     Label = 1 if the answer was a mind wandering option, else 0.
  3. Expresses each row relative to that participant's own typical values
     (z-scores against all their reading windows), so the model learns
     momentary changes rather than how a person reads in general.
  4. Tests the model with leave-one-participant-out cross-validation
     (the model is always tested on people it has never seen), and reports
     AUROC, Cohen's kappa and F1. The blueprint suggests a kappa of about
     0.15-0.20 is a realistic proof of concept for webcam data.
  5. Trains the final model on all data and saves it, plus a CSV of all
     probe features (one row per probe) that you can analyse in R.
"""
import argparse
import json
import sys
import warnings
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import paths
from .config import Settings
from .features import (FEATURE_NAMES, frames_to_arrays, slice_window,
                       window_features, zscore_table)


# =============================================================================
#  Loading sessions and building the feature table
# =============================================================================
def settings_from_session(meta):
    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in meta.get("settings", {}).items() if k in known})


def find_sessions(root):
    return sorted(p.parent for p in Path(root).glob("*/*/session.json"))


def session_rows(folder, window_s, step_s, include_self_reports=False):
    """Return (probe_rows, reference_rows) for one session folder."""
    meta = json.loads((folder / "session.json").read_text())
    cfg = settings_from_session(meta)
    frames = pd.read_csv(folder / "frames.csv", low_memory=False)
    events = pd.read_csv(folder / "events.csv")
    reading = frames[frames["phase"] == "reading"]
    if len(reading) < 10:
        return [], []
    arrays = frames_to_arrays(reading)

    # reference windows: every step_s across all reading
    ref = []
    t = arrays["t"]
    for t_end in np.arange(t.min() + window_s, t.max() + 1e-9, step_s):
        w = slice_window(arrays, t_end, window_s)
        if len(w["t"]) >= 5:
            ref.append(window_features(w, cfg))

    def make_row(t_end, label, kind, extra):
        w = slice_window(arrays, t_end, window_s)
        f = window_features(w, cfg)
        return dict(participant=meta["participant"], session=folder.name,
                    condition=meta.get("condition"), kind=kind, t=t_end,
                    label=label, n_frames=len(w["t"]), **extra, **f)

    rows = []
    mw_set = set(cfg.mw_responses)
    for _, ev in events[events["event"] == "probe_response"].iterrows():
        d = json.loads(ev["detail"]) if isinstance(ev["detail"], str) else {}
        onset = float(d.get("onset_t", ev["t"]))
        ans = int(ev["value"])
        rows.append(make_row(onset, int(ans in mw_set), "probe",
                             dict(probe=d.get("probe"), answer=ans)))
    if include_self_reports:
        for _, ev in events[events["event"] == "self_report"].iterrows():
            rows.append(make_row(float(ev["t"]), 1, "self_report",
                                 dict(probe=None, answer=None)))
    return rows, ref


def build_table(data_dir, window_s, step_s, include_self_reports=False):
    by_participant = {}
    for folder in find_sessions(data_dir):
        rows, ref = session_rows(folder, window_s, step_s, include_self_reports)
        meta = json.loads((folder / "session.json").read_text())
        slot = by_participant.setdefault(meta["participant"], dict(rows=[], ref=[]))
        slot["rows"] += rows
        slot["ref"] += ref

    table = []
    for pid, slot in by_participant.items():
        if not slot["rows"]:
            continue
        z = zscore_table(slot["rows"], slot["ref"] or slot["rows"], FEATURE_NAMES)
        for r, zr in zip(slot["rows"], z):
            r = dict(r)
            r.update({f"z_{k}": v for k, v in zr.items()})
            table.append(r)
    return pd.DataFrame(table)


# =============================================================================
#  Models and evaluation
# =============================================================================
def make_pipeline(kind):
    if kind == "svm":
        # Platt-scaled probabilities. CalibratedClassifierCV replaces the
        # deprecated SVC(probability=True) and gives a simple formula that
        # export_model.py can hand to the mobile app:
        #   P = 1 / (1 + exp(a * decision + b))
        clf = CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
            method="sigmoid", cv=3, ensemble=False)
    elif kind == "logreg":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    else:
        raise ValueError(kind)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", clf)])


def out_of_fold(kind, X, y, groups):
    """Predicted probabilities for every row, from models that never saw it."""
    n_groups = len(set(groups))
    if n_groups >= 3:
        splits = LeaveOneGroupOut().split(X, y, groups)
        scheme = f"leave-one-participant-out ({n_groups} participants)"
    else:
        k = int(max(2, min(5, np.bincount(y).min())))
        splits = StratifiedKFold(k, shuffle=True, random_state=0).split(X, y)
        scheme = (f"{k}-fold within participants (fewer than 3 participants: "
                  "results will be optimistic)")
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(set(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        model = make_pipeline(kind)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return oof, scheme


def best_threshold(y, p):
    """Threshold that maximises Cohen's kappa on out-of-fold predictions."""
    best_t, best_k = 0.5, -1.0
    for t in np.unique(np.round(p, 3)):
        k = cohen_kappa_score(y, (p >= t).astype(int))
        if k > best_k:
            best_t, best_k = float(t), float(k)
    return best_t


def evaluate(y, p, threshold):
    pred = (p >= threshold).astype(int)
    out = dict(threshold=round(threshold, 4),
               kappa=round(float(cohen_kappa_score(y, pred)), 3),
               f1=round(float(f1_score(y, pred, zero_division=0)), 3),
               balanced_accuracy=round(float(balanced_accuracy_score(y, pred)), 3))
    out["auroc"] = round(float(roc_auc_score(y, p)), 3) if len(set(y)) == 2 else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the mind wandering classifier")
    ap.add_argument("--data", default=paths.apply(Settings()).data_dir)
    ap.add_argument("--out", default=str(paths.default_model_path()))
    ap.add_argument("--model", choices=["svm", "logreg"], default="svm")
    ap.add_argument("--window", type=float, default=Settings().window_s,
                    help="seconds before each probe (default 6)")
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--min-valid", type=float, default=0.5,
                    help="drop probe windows with less valid tracking than this")
    ap.add_argument("--include-self-reports", action="store_true",
                    help="also use windows before self-reports as positive examples")
    ap.add_argument("--no-normalise", action="store_true",
                    help="use raw features instead of per-participant z-scores")
    args = ap.parse_args(argv)

    table = build_table(args.data, args.window, args.step, args.include_self_reports)
    if table.empty:
        sys.exit(f"No probe data found under {args.data}/")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table_path = out.with_name("probe_features.csv")
    table.to_csv(table_path, index=False)

    before = len(table)
    table = table[table["valid_frac"].fillna(0) >= args.min_valid].reset_index(drop=True)
    y = table["label"].to_numpy(int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    print(f"Probe windows: {before} found, {len(table)} with enough tracking "
          f"({n_pos} mind wandering, {n_neg} on task), "
          f"{table['participant'].nunique()} participant(s).")
    if len(table) < 10 or min(n_pos, n_neg) < 3:
        sys.exit("Not enough labelled windows to train yet (need at least 10, "
                 "with 3+ of each answer type). Collect more sessions.")

    normalise = not args.no_normalise
    cols = [f"z_{k}" for k in FEATURE_NAMES] if normalise else FEATURE_NAMES
    X = table[cols].to_numpy(float)
    groups = table["participant"].to_numpy()

    kind = args.model
    if kind == "svm" and (len(table) < 30 or min(n_pos, n_neg) < 5):
        print("Small dataset: using logistic regression instead of an SVM.")
        kind = "logreg"

    report = dict(created=datetime.now().isoformat(timespec="seconds"),
                  n_windows=len(table), n_mind_wandering=n_pos, n_on_task=n_neg,
                  n_participants=int(table["participant"].nunique()),
                  window_s=args.window, normalise=normalise, results={})
    for k in sorted({kind, "logreg"}):
        oof, scheme = out_of_fold(k, X, y, groups)
        thr = best_threshold(y, oof)
        report["results"][k] = dict(scheme=scheme, **evaluate(y, oof, thr))
        report["cv_scheme"] = scheme
    chosen = report["results"][kind]

    print(f"\nCross-validation: {report['cv_scheme']}")
    print(f"{'model':8s} {'AUROC':>6s} {'kappa':>6s} {'F1':>6s} {'bal.acc':>8s} {'thr':>6s}")
    for k, r in report["results"].items():
        print(f"{k:8s} {str(r['auroc']):>6s} {r['kappa']:>6.3f} {r['f1']:>6.3f} "
              f"{r['balanced_accuracy']:>8.3f} {r['threshold']:>6.3f}")
    print("Note: the threshold is tuned on the same out-of-fold predictions, "
          "so kappa/F1 are slightly optimistic. Use nested CV for publication.")

    final = make_pipeline(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final.fit(X, y)
    bundle = dict(pipeline=final, feature_names=FEATURE_NAMES, model_type=kind,
                  threshold=chosen["threshold"], normalise=normalise,
                  window_s=args.window, metrics=chosen,
                  trained_on=dict(windows=len(table), mind_wandering=n_pos,
                                  participants=report["n_participants"]),
                  created=report["created"], sklearn_version=sklearn.__version__)
    joblib.dump(bundle, out)
    report["model_file"] = str(out)
    report["features_csv"] = str(table_path)
    out.with_name("training_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved model    -> {out}")
    print(f"Saved features -> {table_path}  (one row per probe, for R)")
    return report


if __name__ == "__main__":
    main()
