"""
Phase 3: live mind wandering probability and the alert decision.

OnlineModel  - loads the model saved by train.py and scores each window,
               normalising features against this session's own history
               (exactly how train.py normalised them per participant).
AlertPolicy  - decides whether a high probability should actually produce a
               cue: it must persist, respect a cooldown and a per-passage
               limit, and never fire during probes or right after a page turn.

The cue itself (a soft highlight on the line the reader was last on) is drawn
by study.py. In the "control" condition the same decision is logged as
"alert_shadow" but nothing is shown, so the two groups can be compared.
"""
import joblib
import numpy as np

from .features import FEATURE_NAMES, RunningNorm


class OnlineModel:
    def __init__(self, path, cfg):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.names = bundle["feature_names"]
        self.threshold = float(bundle["threshold"])
        self.normalise = bundle.get("normalise", True)
        self.window_s = bundle.get("window_s", cfg.window_s)
        self.meta = {k: v for k, v in bundle.items() if k != "pipeline"}
        self.norm = RunningNorm(FEATURE_NAMES)
        self.cfg = cfg

    def score(self, feats):
        """Return P(mind wandering) or None while still warming up."""
        self.norm.update(feats)
        if self.normalise:
            if not self.norm.ready(self.cfg.alert_warmup_windows):
                return None
            feats = self.norm.z(feats)
        x = np.array([[feats[k] for k in self.names]], float)
        return float(self.pipeline.predict_proba(x)[0, 1])


class AlertPolicy:
    def __init__(self, cfg, threshold):
        self.cfg = cfg
        self.threshold = threshold
        self.streak = 0
        self.last_alert_t = -1e9
        self.per_passage = {}

    def update(self, t, prob, passage_id, time_on_page, probe_active=False):
        c = self.cfg
        if prob is None or probe_active:
            self.streak = 0
            return False
        self.streak = self.streak + 1 if prob >= self.threshold else 0
        if (self.streak >= c.alert_consecutive
                and t - self.last_alert_t >= c.alert_cooldown_s
                and time_on_page >= c.alert_page_grace_s
                and self.per_passage.get(passage_id, 0) < c.alert_max_per_passage):
            self.last_alert_t = t
            self.per_passage[passage_id] = self.per_passage.get(passage_id, 0) + 1
            self.streak = 0
            return True
        return False
