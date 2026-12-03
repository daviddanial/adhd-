"""
Turn a short window of frames (default: 6 s) into one row of features.

The same function is used offline (train.py, on frames.csv) and live
(alerts during reading), so the model always sees identical features.

All features are coarse, line-level or window-level measures, chosen to
survive webcam precision (see the blueprint, "Technical Foundations"):
blinks, return sweeps, vertical progress, time off the text, gaze spread,
and head movement. Fixation-level measures are deliberately left out.
"""
import warnings

import numpy as np

FEATURE_NAMES = [
    "valid_frac",          # share of frames with a face and open eyes
    "face_lost_frac",
    "blink_rate",          # blinks per minute
    "blink_time_frac",     # share of time with eyes closed
    "ear_mean", "ear_sd",
    "h_sd", "v_sd",        # spread of eye-in-head position (no calibration needed)
    "h_speed", "v_speed",  # mean absolute change per second
    "gaze_x_sd", "gaze_y_sd",
    "offtext_frac",        # share of gaze samples outside the text area
    "sweep_rate",          # return sweeps per minute
    "rightward_frac",      # share of horizontal moves that go rightwards
    "vertical_slope",      # px/s, positive = moving down the page
    "head_motion",         # head movement per second (face-width units)
    "yaw_sd", "pitch_sd",
]

COLUMNS = ["t", "face", "in_blink", "h", "v", "h_s", "v_s", "gaze_x",
           "gaze_y", "ear", "yaw", "pitch", "head_x", "head_y"]


def _nan():
    return float("nan")


def _sd(x):
    x = x[np.isfinite(x)]
    return float(np.std(x)) if len(x) >= 3 else _nan()


def _mean(x):
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else _nan()


def _speed(x, t):
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return _nan()
    x, t = x[ok], t[ok]
    dt = np.diff(t)
    dt[dt <= 0] = np.nan
    return float(np.nanmean(np.abs(np.diff(x)) / dt))


def count_return_sweeps(x, t, min_jump, max_s, refractory=0.3):
    """Count large leftward jumps (end of one line -> start of the next)."""
    ok = np.isfinite(x)
    x, t = x[ok], t[ok]
    n, i, count = len(x), 0, 0
    while i < n:
        j = i + 1
        found = -1
        while j < n and t[j] - t[i] <= max_s:
            if x[i] - x[j] >= min_jump:
                found = j
                break
            j += 1
        if found >= 0:
            count += 1
            t_end = t[found] + refractory
            i = found
            while i < n and t[i] < t_end:
                i += 1
        else:
            i += 1
    return count


def _median3(x):
    """Remove single-frame spikes before looking for sweeps."""
    if len(x) < 3:
        return x
    y = x.copy()
    stacked = np.vstack([x[:-2], x[1:-1], x[2:]])
    with warnings.catch_warnings():          # all-NaN columns stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        y[1:-1] = np.nanmedian(stacked, axis=0)
    return y


def window_features(w, cfg):
    """w: dict of equal-length numpy arrays with the keys in COLUMNS."""
    t = np.asarray(w["t"], float)
    n = len(t)
    feats = {k: _nan() for k in FEATURE_NAMES}
    if n < 5:
        return feats
    dur = max(t[-1] - t[0], 1e-3)
    face = np.asarray(w["face"], float) > 0.5
    blink = np.asarray(w["in_blink"], float) > 0.5
    valid = face & ~blink

    feats["valid_frac"] = float(valid.mean())
    feats["face_lost_frac"] = float(1 - face.mean())

    # blinks: count closures that start inside the window
    starts = np.flatnonzero(blink[1:] & ~blink[:-1])
    feats["blink_rate"] = len(starts) / dur * 60.0
    feats["blink_time_frac"] = float(blink[face].mean()) if face.any() else _nan()

    def col(name, mask=valid):
        x = np.asarray(w[name], float).copy()
        x[~mask] = np.nan
        return x

    ear = col("ear", face)
    feats["ear_mean"], feats["ear_sd"] = _mean(ear), _sd(ear)
    h, v = col("h_s"), col("v_s")
    feats["h_sd"], feats["v_sd"] = _sd(h), _sd(v)
    feats["h_speed"], feats["v_speed"] = _speed(h, t), _speed(v, t)

    gx, gy = col("gaze_x"), col("gaze_y")
    has_gaze = np.isfinite(gx) & np.isfinite(gy)
    if has_gaze.sum() >= 5:
        feats["gaze_x_sd"], feats["gaze_y_sd"] = _sd(gx), _sd(gy)
        x0, y0, x1, y1 = cfg.text_box
        m = cfg.text_margin_px
        inside = ((gx >= x0 - m) & (gx <= x1 + m) &
                  (gy >= y0 - m) & (gy <= y1 + m))
        feats["offtext_frac"] = float(1 - inside[has_gaze].mean())

        gxm = _median3(gx)
        feats["sweep_rate"] = count_return_sweeps(
            gxm, t, cfg.sweep_px, cfg.sweep_max_s) / dur * 60.0

        dx = np.diff(gxm)
        moving = np.isfinite(dx) & (np.abs(dx) >= cfg.move_px)
        if moving.sum() >= 3:
            feats["rightward_frac"] = float((dx[moving] > 0).mean())

        tt, yy = t[has_gaze], gy[has_gaze]
        if np.ptp(tt) > 0.5:
            feats["vertical_slope"] = float(np.polyfit(tt - tt[0], yy, 1)[0])

    hx, hy = col("head_x", face), col("head_y", face)
    if np.isfinite(hx).sum() >= 3:
        feats["head_motion"] = _speed(hx, t) + _speed(hy, t)
    feats["yaw_sd"] = _sd(col("yaw", face))
    feats["pitch_sd"] = _sd(col("pitch", face))
    return feats


def frames_to_arrays(df):
    """pandas DataFrame (frames.csv rows) -> dict of numpy arrays."""
    return {c: df[c].to_numpy(dtype=float) for c in COLUMNS}


def slice_window(arrays, t_end, window_s):
    t = arrays["t"]
    sel = (t >= t_end - window_s) & (t < t_end)
    return {k: v[sel] for k, v in arrays.items()}


class RunningNorm:
    """Running mean / SD per feature (Welford), used to express each window
    relative to the participant's own typical values. This separates a
    momentary change (state) from how a person reads in general (trait),
    which matters because ADHD readers can differ at baseline."""

    def __init__(self, names):
        self.names = list(names)
        self.n = np.zeros(len(self.names))
        self.mean = np.zeros(len(self.names))
        self.m2 = np.zeros(len(self.names))

    def update(self, feats):
        x = np.array([feats[k] for k in self.names], float)
        ok = np.isfinite(x)
        self.n[ok] += 1
        d = x[ok] - self.mean[ok]
        self.mean[ok] += d / self.n[ok]
        self.m2[ok] += d * (x[ok] - self.mean[ok])

    def z(self, feats):
        x = np.array([feats[k] for k in self.names], float)
        sd = np.sqrt(self.m2 / np.maximum(self.n - 1, 1))
        with np.errstate(all="ignore"):
            z = (x - self.mean) / np.where(sd > 1e-9, sd, np.nan)
        z[self.n < 2] = np.nan
        return dict(zip(self.names, z))

    def ready(self, min_windows):
        return bool(np.median(self.n) >= min_windows)


def zscore_table(rows, ref_rows, names):
    """Normalise rows by the mean/SD of ref_rows (both lists of dicts)."""
    ref = np.array([[r[k] for k in names] for r in ref_rows], float)
    with np.errstate(all="ignore"):
        mu = np.nanmean(ref, axis=0)
        sd = np.nanstd(ref, axis=0, ddof=1)
    out = []
    for r in rows:
        x = np.array([r[k] for k in names], float)
        with np.errstate(all="ignore"):
            z = (x - mu) / np.where(sd > 1e-9, sd, np.nan)
        out.append(dict(zip(names, z)))
    return out
