"""
Export a trained model (models/mw_model.joblib) to plain JSON, so apps that
cannot run Python (the Flutter mobile app) can use exactly the same model.

    python -m mw_study export-model --model models/mw_model.joblib --out models/mw_model.json

predict_proba_json() below is the REFERENCE implementation. Any port
(Dart, Kotlin, Swift) must reproduce it; tests check it matches scikit-learn
to 1e-9. The steps are:

  1. x[i] = NaN  ->  impute_median[i]
  2. z[i] = (x[i] - scale_mean[i]) / scale_sd[i]
  3a. logreg:  P = 1 / (1 + exp(-(coef . z + intercept)))
  3b. svm:     f = sum_j dual_coef[j] * exp(-gamma * |sv_j - z|^2) + intercept
               P = 1 / (1 + exp(platt_a * f + platt_b))

The input x must already be normalised per participant (z-scores from the
running mean/SD, see features.RunningNorm) when "normalise" is true.
"""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np

FORMAT = "mw-model-json/1"


def export_bundle(bundle):
    pipe = bundle["pipeline"]
    imp, sc, clf = (pipe.named_steps[k] for k in ("impute", "scale", "clf"))
    out = dict(format=FORMAT,
               model_type=bundle["model_type"],
               feature_names=list(bundle["feature_names"]),
               threshold=float(bundle["threshold"]),
               normalise=bool(bundle.get("normalise", True)),
               window_s=float(bundle.get("window_s", 6.0)),
               impute_median=[float(v) for v in imp.statistics_],
               scale_mean=[float(v) for v in sc.mean_],
               scale_sd=[float(v) for v in sc.scale_],
               metrics=bundle.get("metrics"), created=bundle.get("created"))
    kind = type(clf).__name__
    if kind == "LogisticRegression":
        out["logreg"] = dict(coef=[float(v) for v in clf.coef_[0]],
                             intercept=float(clf.intercept_[0]))
    elif kind == "CalibratedClassifierCV":
        if len(clf.calibrated_classifiers_) != 1:
            raise ValueError("export needs CalibratedClassifierCV(ensemble=False)")
        cc = clf.calibrated_classifiers_[0]
        svc, cal = cc.estimator, cc.calibrators[0]
        out["svm"] = dict(gamma=float(svc._gamma),
                          support_vectors=svc.support_vectors_.tolist(),
                          dual_coef=[float(v) for v in svc.dual_coef_[0]],
                          intercept=float(svc.intercept_[0]),
                          platt_a=float(np.ravel(cal.a_)[0]),
                          platt_b=float(np.ravel(cal.b_)[0]))
    else:
        raise ValueError(f"cannot export classifier type {kind}")
    if list(getattr(clf, "classes_", [0, 1])) != [0, 1]:
        raise ValueError("expected classes [0, 1]")
    return out


def predict_proba_json(m, x):
    """Reference implementation: x is a list of feature values in
    m['feature_names'] order (NaN allowed). Returns P(mind wandering)."""
    z = []
    for v, med, mu, sd in zip(x, m["impute_median"], m["scale_mean"], m["scale_sd"]):
        v = med if (v is None or (isinstance(v, float) and math.isnan(v))) else v
        z.append((v - mu) / sd)
    if "logreg" in m:
        s = sum(c * zi for c, zi in zip(m["logreg"]["coef"], z)) + m["logreg"]["intercept"]
        return 1.0 / (1.0 + math.exp(-s))
    svm = m["svm"]
    f = svm["intercept"]
    for sv, a in zip(svm["support_vectors"], svm["dual_coef"]):
        d2 = sum((s_i - z_i) ** 2 for s_i, z_i in zip(sv, z))
        f += a * math.exp(-svm["gamma"] * d2)
    return 1.0 / (1.0 + math.exp(svm["platt_a"] * f + svm["platt_b"]))


def main(argv=None):
    from . import paths
    ap = argparse.ArgumentParser(description="Export the model to JSON")
    ap.add_argument("--model", default=str(paths.default_model_path()))
    ap.add_argument("--out", help="default: same name with .json")
    args = ap.parse_args(argv)
    out = Path(args.out or Path(args.model).with_suffix(".json"))
    data = export_bundle(joblib.load(args.model))
    out.write_text(json.dumps(data))
    print(f"Saved {out} ({data['model_type']}, {len(data['feature_names'])} features)")
    return data


if __name__ == "__main__":
    main()
