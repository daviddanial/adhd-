"""
Writing the session files. Nothing here ever stores an image.

Each session gets its own folder:

    data/<participant>/<YYYYmmdd_HHMMSS>_<condition>/
        frames.csv    one row per camera frame (derived numbers only)
        events.csv    probes, answers, blinks, pages, alerts, ...
        layout.json   where every line of text was on screen
        session.json  settings, calibration, software versions
        summary.json  written at the end
"""
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

FRAME_COLUMNS = [
    "t", "phase", "passage_id", "page", "face",
    "h", "v", "h_l", "h_r", "v_l", "v_r", "ear", "ear_l", "ear_r",
    "yaw", "pitch", "roll", "face_w", "head_x", "head_y",
    "h_s", "v_s", "yaw_s", "pitch_s",
    "in_blink", "gaze_x", "gaze_y", "line",
]
EVENT_COLUMNS = ["t", "unix_time", "event", "passage_id", "page", "line",
                 "value", "rt", "detail"]

PARTICIPANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def check_participant_id(pid):
    if not PARTICIPANT_RE.match(pid or ""):
        raise ValueError(
            "Participant ID must be 1-32 letters, digits, '-' or '_' "
            "(use a code such as P001, never a name).")
    return pid


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return "" if v != v else f"{v:.6g}"   # NaN -> empty cell
    return v


class SessionLogger:
    def __init__(self, root, participant, condition, flush_every=30):
        check_participant_id(participant)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = Path(root) / participant / f"{stamp}_{condition}"
        n = 1
        while self.folder.exists():                 # two sessions in 1 second
            n += 1
            self.folder = Path(root) / participant / f"{stamp}_{condition}_{n}"
        self.folder.mkdir(parents=True)
        self.t0_unix = time.time()
        self._ff = open(self.folder / "frames.csv", "w", newline="")
        self._ef = open(self.folder / "events.csv", "w", newline="")
        self._fw = csv.DictWriter(self._ff, FRAME_COLUMNS, extrasaction="ignore")
        self._ew = csv.DictWriter(self._ef, EVENT_COLUMNS, extrasaction="ignore")
        self._fw.writeheader()
        self._ew.writeheader()
        self._n = 0
        self.flush_every = flush_every
        self.closed = False

    def frame(self, row):
        self._fw.writerow({k: _fmt(row.get(k)) for k in FRAME_COLUMNS})
        self._n += 1
        if self._n % self.flush_every == 0:
            self._ff.flush()

    def event(self, t, event, passage_id=None, page=None, line=None,
              value=None, rt=None, **detail):
        self._ew.writerow(dict(
            t=_fmt(float(t)), unix_time=f"{self.t0_unix + t:.3f}", event=event,
            passage_id=_fmt(passage_id), page=_fmt(page), line=_fmt(line),
            value=_fmt(value), rt=_fmt(rt),
            detail=json.dumps(detail, default=str) if detail else ""))
        self._ef.flush()

    def write_json(self, name, obj):
        (self.folder / name).write_text(json.dumps(obj, indent=2, default=str))

    def close(self):
        if not self.closed:
            self._ff.close()
            self._ef.close()
            self.closed = True
