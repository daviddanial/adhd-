"""
Map eye measurements to a point on the screen.

During calibration the participant looks at 9 dots. For each video frame we
know where they were looking (the dot) and what the eyes measured (iris h/v
and head yaw/pitch). A small ridge regression learns the mapping, separately
for screen x and screen y:

    screen = b0 + b1*h + b2*v + b3*h*v + b4*h^2 + b5*v^2 + b6*yaw + b7*pitch

Validation then shows 5 new dots and measures the error in pixels. Expect
errors of roughly 80-250 px on a laptop webcam: usually enough to tell the
top, middle and bottom of a page apart, but not always neighbouring lines.
"""
import numpy as np

FEATURES = ["h", "v", "yaw", "pitch"]


def _design(F):
    F = np.asarray(F, dtype=float)
    h, v, yaw, pitch = F.T
    return np.column_stack([h, v, h * v, h * h, v * v, yaw, pitch])


class GazeMapper:
    def __init__(self, lam=5.0):
        self.lam = lam
        self.mu = self.sd = self.coef = None

    @property
    def fitted(self):
        return self.coef is not None

    def fit(self, F, targets):
        X = _design(F)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        reg = self.lam * np.eye(Z.shape[1])
        reg[0, 0] = 0.0                     # do not shrink the intercept
        self.coef = np.linalg.solve(Z.T @ Z + reg,
                                    Z.T @ np.asarray(targets, dtype=float))
        return self

    def predict(self, F):
        X = _design(np.atleast_2d(F))
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        return Z @ self.coef

    def predict_one(self, m):
        """m: a measurement dict with h, v, yaw, pitch."""
        return self.predict([[m[k] for k in FEATURES]])[0]

    def to_dict(self):
        return dict(lam=self.lam, mu=self.mu.tolist(), sd=self.sd.tolist(),
                    coef=self.coef.tolist(), features=FEATURES)

    @classmethod
    def from_dict(cls, d):
        g = cls(d["lam"])
        g.mu, g.sd, g.coef = (np.array(d[k]) for k in ("mu", "sd", "coef"))
        return g


def validation_summary(pred, target, point_id, line_pitch):
    """Median error per validation dot, then averaged over dots."""
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    point_id = np.asarray(point_id)
    rows = []
    for pid in np.unique(point_id):
        sel = point_id == pid
        err = pred[sel] - target[sel]
        rows.append(dict(point=int(pid),
                         n=int(sel.sum()),
                         err_px=float(np.median(np.hypot(err[:, 0], err[:, 1]))),
                         err_x_px=float(np.median(np.abs(err[:, 0]))),
                         err_y_px=float(np.median(np.abs(err[:, 1])))))
    if not rows:
        return dict(points=[], mean_err_px=float("nan"),
                    mean_err_y_px=float("nan"), mean_err_lines=float("nan"))
    mean_err = float(np.mean([r["err_px"] for r in rows]))
    mean_y = float(np.mean([r["err_y_px"] for r in rows]))
    return dict(points=rows, mean_err_px=mean_err, mean_err_y_px=mean_y,
                mean_err_lines=mean_y / line_pitch)
