"""
ATTENTION TRACKER  //  real-time focus monitor (Python computer vision)

Watches you through the webcam and logs how long you actually look at the
screen. Great for study sessions: it builds a live FOCUS TIMELINE graph, a
focus score, streaks, distraction counts, and saves a CSV + PNG report.
(The PNG report blanks out the camera picture: no image of your face is saved.)

How it decides what "focused" means (MediaPipe Face Mesh + iris tracking):
    - head yaw   (turned left / right)
    - head pitch (looking down at a phone / up)
    - eye gaze   (iris position inside the eye)
    - eye openness (eyes closed = DROWSY)
    - no face    (AWAY)
A short grace period stops quick glances and blinks from counting.

Install (same stack as your other CV projects):
    pip install opencv-python numpy mediapipe==0.10.11 protobuf==4.25.3
(This tool uses the legacy mp.solutions API, so it needs mediapipe <= 0.10.14,
which means Python 3.12 or older. The mw_study package works with any version.)

Run:
    python attention_tracker.py

Keys:
    C  re-calibrate (look at the screen normally for ~2 seconds)
    P  pause / resume          S  save CSV + PNG report now
    R  reset the session       A  alert sound on / off
    + / -  tolerance (more / less forgiving)
    [ / ]  window size         Q or ESC  quit (auto-saves)
"""
import csv
import math
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

# =============================================================================
#  SETTINGS  (tweak these)
# =============================================================================
CAM_INDEX = 0
CAM_W, CAM_H = 640, 480
MIRROR = True                # selfie view
DISPLAY_SCALE = 0.9          # window size, also changes live with [ and ]

# Tolerances: how far you may turn before it counts as "looking away".
# Bigger number = more forgiving. (Also adjustable live with + / -)
YAW_TOL = 0.12               # left / right head turn
PITCH_TOL = 0.09             # up / down head tilt
GAZE_TOL = 0.15              # eyes drifting sideways
EAR_RATIO = 0.62             # eyes are "closed" below baseline * this

# Grace periods in seconds (condition must last this long to change state)
HOLD_FOCUSED = 0.35
HOLD_DISTRACTED = 1.2
HOLD_DROWSY = 1.5
HOLD_AWAY = 1.5

BUCKET_SEC = 5               # one point on the graph = this many seconds
MIN_GRAPH_SPAN = 300         # graph always shows at least 5 minutes of width
MAX_GRAPH_POINTS = 240       # long sessions get compressed to this many points
GOAL = 0.80                  # focus goal line (80 %)

ALERT_AFTER = 12.0           # seconds unfocused before the alert fires
ALERT_COOLDOWN = 20.0
CALIB_FRAMES = 45            # frames used for calibration

# =============================================================================
#  LAYOUT / THEME
# =============================================================================
W, H = 1200, 784
CAM_X, CAM_Y = 20, 80
RIGHT_PANEL = (680, 74, 1186, 566)
CAM_PANEL = (14, 74, 666, 566)
GRAPH_PANEL = (14, 580, 1186, 770)

GX0, GX1, GY0, GY1 = 70, 1166, 618, 708        # graph plot area
SY0, SY1 = 716, 730                            # state strip

GAUGE_C, GAUGE_R = (775, 186), 64
CHIP = (890, 112, 1170, 164)
CARD_W, CARD_H = 156, 72
CARD_XS = [692, 856, 1020]
CARD_YS = [300, 380]
BAR_POS = [(700, 500), (940, 500), (700, 540), (940, 540)]
BAR_W, BAR_H = 120, 8

# BGR colours
BG = (26, 17, 13)
GRID = (33, 24, 19)
PANEL = (38, 27, 21)
CARD = (50, 38, 29)
EDGE = (96, 74, 52)
TRACK = (66, 52, 42)
TEXT = (240, 235, 230)
DIM = (150, 138, 125)
CYAN = (255, 229, 0)
PINK = (150, 45, 255)
GREEN = (140, 255, 57)
AMBER = (0, 184, 255)
VIOLET = (255, 110, 170)
RED = (80, 60, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX
BIG = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA

FOCUSED, DISTRACTED, DROWSY, AWAY = 0, 1, 2, 3
STATE_NAME = ["FOCUSED", "DISTRACTED", "DROWSY", "AWAY"]
STATE_COL = [GREEN, AMBER, VIOLET, RED]
HOLD = {FOCUSED: HOLD_FOCUSED, DISTRACTED: HOLD_DISTRACTED,
        DROWSY: HOLD_DROWSY, AWAY: HOLD_AWAY}

# Face mesh landmark indices
R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
R_IRIS, L_IRIS = 468, 473

LOG_DIR = Path("attention_logs")


# =============================================================================
#  SMALL HELPERS
# =============================================================================
def ip(p):
    return int(p[0]), int(p[1])


def lerp(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def shade(c, k):
    return tuple(int(v * k) for v in c)


def score_color(v):
    v = max(0.0, min(1.0, v))
    if v < 0.5:
        return lerp(PINK, AMBER, v / 0.5)
    return lerp(AMBER, GREEN, (v - 0.5) / 0.5)


def fmt(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_hms(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def text(img, s, org, scale=0.5, color=TEXT, thick=1, font=FONT, align="l"):
    (tw, _), _ = cv2.getTextSize(s, font, scale, thick)
    x, y = org
    if align == "c":
        x -= tw // 2
    elif align == "r":
        x -= tw
    cv2.putText(img, s, (int(x), int(y)), font, scale, color, thick, AA)
    return tw


def rrect(img, p1, p2, color, r=12, t=1):
    """Rounded rectangle. t=-1 fills it."""
    x1, y1 = p1
    x2, y2 = p2
    if t < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                       (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, t, AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, t, AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, t, AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, t, AA)


def dashed_h(img, x1, x2, y, color, dash=8, gap=6):
    x = x1
    while x < x2:
        cv2.line(img, (x, y), (min(x + dash, x2), y), color, 1, AA)
        x += dash + gap


# vertical gradient used to fill under the focus curve
_ph = GY1 - GY0
_t = np.linspace(0, 1, _ph, dtype=np.float32)[:, None, None]
_grad = (np.array(CYAN, np.float32) * 0.85)[None, None, :] * (1 - _t) \
    + np.array(PANEL, np.float32)[None, None, :] * _t
GRAD = np.repeat(_grad, GX1 - GX0, axis=1).astype(np.float32)


# =============================================================================
#  FACE METRICS
# =============================================================================
def _ear(p):
    a = np.linalg.norm(p[1] - p[5])
    b = np.linalg.norm(p[2] - p[4])
    c = np.linalg.norm(p[0] - p[3])
    return float((a + b) / (2.0 * c + 1e-6))


def compute_metrics(lm, w, h):
    def P(i):
        return np.array([lm[i].x * w, lm[i].y * h], dtype=np.float32)

    cheek_l, cheek_r = P(234), P(454)
    nose, top, chin = P(1), P(10), P(152)
    fw = float(np.linalg.norm(cheek_r - cheek_l)) + 1e-6
    fh = float(np.linalg.norm(chin - top)) + 1e-6

    yaw = float((nose[0] - (cheek_l[0] + cheek_r[0]) / 2) / fw)
    pitch = float((nose[1] - top[1]) / fh)
    ear = (_ear([P(i) for i in R_EYE]) + _ear([P(i) for i in L_EYE])) / 2

    gaze = 0.5
    if len(lm) > L_IRIS:
        vals = []
        for iris, a, b in ((R_IRIS, 33, 133), (L_IRIS, 362, 263)):
            ix, xa, xb = lm[iris].x * w, lm[a].x * w, lm[b].x * w
            lo, hi = min(xa, xb), max(xa, xb)
            vals.append((ix - lo) / (hi - lo + 1e-6))
        gaze = float(np.mean(vals))

    return dict(yaw=yaw, pitch=pitch, ear=ear, gaze=gaze, fw=fw, fh=fh)


def ema(prev, cur, a=0.4):
    if prev is None:
        return cur
    return {k: prev[k] * (1 - a) + cur[k] * a for k in cur}


def signal_levels(m, base, sens):
    """Returns (yaw, pitch, gaze) as fraction of tolerance used, and eye openness."""
    if not m or not base:
        return None
    return (abs(m["yaw"] - base["yaw"]) / (YAW_TOL * sens),
            abs(m["pitch"] - base["pitch"]) / (PITCH_TOL * sens),
            abs(m["gaze"] - base["gaze"]) / (GAZE_TOL * sens),
            min(1.0, m["ear"] / max(base["ear"], 1e-6)))


def classify(m, base, sens):
    if m is None:
        return AWAY
    dy, dp, dg, openness = signal_levels(m, base, sens)
    if max(dy, dp, dg) > 1.0:
        return DISTRACTED
    if openness < EAR_RATIO:
        return DROWSY
    return FOCUSED


# =============================================================================
#  CALIBRATION + SESSION
# =============================================================================
class Calibration:
    def __init__(self):
        self.restart()

    def restart(self):
        self.active = True
        self.samples = []
        self.result = None

    @property
    def progress(self):
        return min(1.0, len(self.samples) / CALIB_FRAMES)

    def add(self, m):
        self.samples.append([m["yaw"], m["pitch"], m["gaze"], m["ear"]])
        if len(self.samples) >= CALIB_FRAMES:
            med = np.median(np.array(self.samples), axis=0)
            self.result = dict(yaw=float(med[0]), pitch=float(med[1]),
                               gaze=float(med[2]), ear=float(med[3]))
            self.active = False


class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.totals = [0.0] * 4
        self.tracked = 0.0
        self.state = FOCUSED
        self.cand, self.cand_time = FOCUSED, 0.0
        self.buckets = [[0.0] * 4]
        self.bucket_t = 0.0
        self.streak = 0.0
        self.best = 0.0
        self.nonfocus = 0.0
        self.distractions = 0
        self.recent = deque()
        self.r_tot = 0.0
        self.r_foc = 0.0

    @property
    def pct(self):
        return self.totals[FOCUSED] / self.tracked if self.tracked > 1e-6 else 0.0

    @property
    def recent_pct(self):
        return self.r_foc / self.r_tot if self.r_tot > 1 else self.pct

    def update(self, raw, dt):
        if raw == self.cand:
            self.cand_time += dt
        else:
            self.cand, self.cand_time = raw, 0.0

        if self.cand != self.state and self.cand_time >= HOLD[self.cand]:
            if self.state == FOCUSED:
                self.distractions += 1
                self.streak = 0.0
            self.state = self.cand

        s = self.state
        self.totals[s] += dt
        self.tracked += dt
        self.buckets[-1][s] += dt
        self.bucket_t += dt
        if self.bucket_t >= BUCKET_SEC:
            self.buckets.append([0.0] * 4)
            self.bucket_t -= BUCKET_SEC

        if s == FOCUSED:
            self.streak += dt
            self.best = max(self.best, self.streak)
            self.nonfocus = 0.0
        else:
            self.nonfocus += dt

        self.recent.append((dt, s == FOCUSED))
        self.r_tot += dt
        self.r_foc += dt if s == FOCUSED else 0.0
        while self.r_tot > 60 and self.recent:
            d, f = self.recent.popleft()
            self.r_tot -= d
            self.r_foc -= d if f else 0.0

    def series(self):
        arr = np.array(self.buckets, dtype=np.float32)
        k = max(1, math.ceil(len(arr) / MAX_GRAPH_POINTS))
        groups = [arr[i:i + k].sum(0) for i in range(0, len(arr), k)]
        return groups, k * BUCKET_SEC


# =============================================================================
#  STATIC BACKGROUND  (drawn once)
# =============================================================================
def build_background():
    bg = np.full((H, W, 3), BG, np.uint8)
    for x in range(0, W, 48):
        cv2.line(bg, (x, 0), (x, H), GRID, 1)
    for y in range(0, H, 48):
        cv2.line(bg, (0, y), (W, y), GRID, 1)

    panels = [(CAM_PANEL, CYAN), (RIGHT_PANEL, PINK), (GRAPH_PANEL, CYAN)]

    # neon glow
    glow = np.zeros_like(bg)
    for (x1, y1, x2, y2), c in panels:
        rrect(glow, (x1, y1), (x2, y2), c, 14, 4)
    cv2.line(glow, (14, 64), (1186, 64), CYAN, 3, AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 7)
    bg = cv2.addWeighted(bg, 1.0, glow, 0.75, 0)

    for (x1, y1, x2, y2), c in panels:
        rrect(bg, (x1, y1), (x2, y2), PANEL, 14, -1)
        rrect(bg, (x1, y1), (x2, y2), shade(c, 0.8), 14, 1)
    cv2.line(bg, (14, 64), (1186, 64), shade(CYAN, 0.8), 1, AA)

    # ---- header
    tw = text(bg, "ATTENTION ", (24, 38), 0.95, TEXT, 2, BIG)
    text(bg, "TRACKER", (24 + tw, 38), 0.95, PINK, 2, BIG)
    text(bg, "// REAL-TIME FOCUS MONITOR", (26, 56), 0.4, CYAN, 1)
    text(bg, "C CALIBRATE    P PAUSE    S SAVE    R RESET    Q QUIT",
         (690, 26), 0.42, DIM, 1, align="c")
    text(bg, "+/- TOLERANCE    A ALERT SOUND    [ ] WINDOW SIZE",
         (690, 48), 0.42, DIM, 1, align="c")
    text(bg, "SESSION", (1180, 24), 0.4, DIM, 1, align="r")

    # ---- stat cards
    labels = ["FOCUSED", "DISTRACTED", "AWAY / DROWSY",
              "LONGEST STREAK", "DISTRACTIONS", "VS GOAL"]
    for i, lab in enumerate(labels):
        x = CARD_XS[i % 3]
        y = CARD_YS[i // 3]
        rrect(bg, (x, y), (x + CARD_W, y + CARD_H), CARD, 9, -1)
        rrect(bg, (x, y), (x + CARD_W, y + CARD_H), EDGE, 9, 1)
        text(bg, lab, (x + 12, y + 22), 0.4, DIM, 1)

    # ---- live signal bars
    text(bg, "LIVE SIGNALS", (692, 474), 0.5, CYAN, 1)
    text(bg, "bars fill toward your tolerance limit", (812, 474), 0.38, DIM, 1)
    for name, (bx, by) in zip(["YAW", "PITCH", "GAZE", "EYES"], BAR_POS):
        text(bg, name, (bx, by), 0.42, DIM, 1)
        cv2.rectangle(bg, (bx + 58, by - BAR_H), (bx + 58 + BAR_W, by), TRACK, -1)

    # ---- graph frame
    text(bg, "FOCUS TIMELINE", (30, 604), 0.55, CYAN, 1)
    text(bg, f"focus % per {BUCKET_SEC}s window", (190, 604), 0.4, DIM, 1)
    lx = 770
    for name, col, step in (("FOCUSED", GREEN, 100), ("DISTRACTED", AMBER, 125),
                            ("DROWSY", VIOLET, 100), ("AWAY", RED, 90)):
        cv2.rectangle(bg, (lx, 596), (lx + 10, 606), col, -1)
        text(bg, name, (lx + 16, 606), 0.4, DIM, 1)
        lx += step + 0
    ph = GY1 - GY0
    for frac, lab in ((1.0, "100"), (0.5, "50"), (0.0, "0")):
        y = int(GY1 - frac * ph)
        cv2.line(bg, (GX0, y), (GX1, y), EDGE if frac == 0 else (58, 45, 36), 1)
        text(bg, lab, (GX0 - 10, y + 4), 0.38, DIM, 1, align="r")
    gy = int(GY1 - GOAL * ph)
    dashed_h(bg, GX0, GX1, gy, shade(PINK, 0.9))
    text(bg, f"GOAL {int(GOAL * 100)}%", (GX1 - 4, gy - 5), 0.38, PINK, 1, align="r")
    return bg


# =============================================================================
#  CAMERA OVERLAY
# =============================================================================
def brackets(img, x1, y1, x2, y2, col, L=26, t=2):
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                         (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * L, y), col, t, AA)
        cv2.line(img, (x, y), (x, y + dy * L), col, t, AA)


def draw_cam(frame, lm, m, base, col, label, fps, t, calib, paused, alert, toast):
    h, w = frame.shape[:2]

    if lm is not None:
        pts = np.array([(p.x * w, p.y * h) for p in lm[:468]], np.float32)
        x1, y1 = (pts.min(0) - 20).astype(int)
        x2, y2 = (pts.max(0) + 20).astype(int)
        x1, y1 = max(4, int(x1)), max(34, int(y1))
        x2, y2 = min(w - 5, int(x2)), min(h - 5, int(y2))

        dim = shade(col, 0.75)
        for a, b in mp.solutions.face_mesh.FACEMESH_FACE_OVAL:
            cv2.line(frame, ip(pts[a]), ip(pts[b]), dim, 1, AA)
        for eye in (R_EYE, L_EYE):
            cv2.polylines(frame, [pts[eye].astype(np.int32)], True, CYAN, 1, AA)
        if len(lm) > L_IRIS:
            for c_i, e_i in ((R_IRIS, 469), (L_IRIS, 474)):
                c = np.array([lm[c_i].x * w, lm[c_i].y * h])
                e = np.array([lm[e_i].x * w, lm[e_i].y * h])
                cv2.circle(frame, ip(c), max(2, int(np.linalg.norm(c - e))),
                           PINK, 1, AA)

        if m and base and not calib.active:
            n = pts[1]
            dx = (m["yaw"] - base["yaw"]) * m["fw"] * 2.5
            dy = (m["pitch"] - base["pitch"]) * m["fh"] * 2.5
            if math.hypot(dx, dy) > 8:
                cv2.arrowedLine(frame, ip(n), ip(n + np.array([dx, dy])),
                                col, 2, AA, tipLength=0.3)
        cv2.circle(frame, ip(pts[1]), 3, col, -1, AA)

        brackets(frame, x1, y1, x2, y2, col)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ty = y1 - 8 if y1 - 8 > 44 else y1 + 24
        cv2.rectangle(frame, (x1, ty - th - 7), (x1 + tw + 14, ty + 5), col, -1)
        cv2.putText(frame, label, (x1 + 7, ty), FONT, 0.5, (15, 12, 10), 1, AA)

    # top HUD
    if int(t * 2) % 2 == 0:
        cv2.circle(frame, (22, 22), 5, RED, -1, AA)
    text(frame, "LIVE", (34, 27), 0.5, TEXT, 1)
    text(frame, f"{fps:.0f} FPS", (w - 12, 27), 0.5, TEXT, 1, align="r")

    # overlays
    if calib.active or paused:
        frame[:] = (frame * 0.5).astype(np.uint8)
    if calib.active:
        cv2.ellipse(frame, (w // 2, h // 2 - 20), (115, 150), 0, 0, 360, CYAN, 2, AA)
        text(frame, "CALIBRATING", (w // 2, h - 112), 0.95, CYAN, 2, BIG, "c")
        text(frame, "Look at the screen the way you normally do",
             (w // 2, h - 82), 0.5, TEXT, 1, align="c")
        cv2.rectangle(frame, (120, h - 58), (w - 120, h - 46), TRACK, -1)
        cv2.rectangle(frame, (120, h - 58),
                      (120 + int((w - 240) * calib.progress), h - 46), CYAN, -1)
        if lm is None:
            text(frame, "NO FACE DETECTED", (w // 2, h // 2), 0.8, RED, 2, BIG, "c")
    elif paused:
        text(frame, "PAUSED", (w // 2, h // 2 + 12), 1.6, TEXT, 3, BIG, "c")
        text(frame, "press P to resume", (w // 2, h // 2 + 48), 0.55, DIM, 1, align="c")
    elif lm is None:
        text(frame, "NO FACE DETECTED", (w // 2, h // 2), 0.9, RED, 2, BIG, "c")
        text(frame, "move back into the frame", (w // 2, h // 2 + 32),
             0.5, DIM, 1, align="c")

    if alert and not paused and not calib.active:
        pulse = 0.5 + 0.5 * math.sin(t * 10)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), shade(RED, 0.5 + 0.5 * pulse), 6)
        cv2.rectangle(frame, (0, h - 48), (w, h), (30, 20, 110), -1)
        text(frame, "EYES ON THE SCREEN", (w // 2, h - 16), 0.85, TEXT, 2, BIG, "c")
    elif toast:
        cv2.rectangle(frame, (0, h - 40), (w, h), (50, 38, 29), -1)
        text(frame, toast, (w // 2, h - 14), 0.5, GREEN, 1, align="c")


# =============================================================================
#  DYNAMIC PANELS
# =============================================================================
def draw_gauge(img, pct, has_data):
    cx, cy = GAUGE_C
    r = GAUGE_R
    cv2.ellipse(img, (cx, cy), (r, r), 0, 135, 405, TRACK, 12, AA)
    if pct > 0.003:
        col = score_color(pct)
        end = 135 + 270 * pct
        cv2.ellipse(img, (cx, cy), (r, r), 0, 135, end, shade(col, 0.32), 22, AA)
        cv2.ellipse(img, (cx, cy), (r, r), 0, 135, end, col, 10, AA)
    # goal tick
    a = math.radians(135 + 270 * GOAL)
    p1 = (int(cx + (r - 14) * math.cos(a)), int(cy + (r - 14) * math.sin(a)))
    p2 = (int(cx + (r + 12) * math.cos(a)), int(cy + (r + 12) * math.sin(a)))
    cv2.line(img, p1, p2, PINK, 2, AA)
    val = f"{int(round(pct * 100))}" if has_data else "--"
    text(img, val, (cx, cy + 16), 1.6, TEXT, 2, BIG, "c")
    text(img, "FOCUS %", (cx, cy + 44), 0.42, DIM, 1, align="c")


def draw_graph(img, sess, t):
    groups, gdur = sess.series()
    n = len(groups)
    span = max(MIN_GRAPH_SPAN, n * gdur)
    pw, ph = GX1 - GX0, GY1 - GY0

    for i in range(5):
        x = GX0 + int(pw * i / 4)
        al = "l" if i == 0 else ("r" if i == 4 else "c")
        text(img, fmt(span * i / 4), (x, 752), 0.38, DIM, 1, align=al)

    xs, fr = [], []
    for i, g in enumerate(groups):
        tot = float(g.sum())
        if tot <= 0.01:
            continue
        xa = GX0 + i * gdur / span * pw
        xb = GX0 + (i + 1) * gdur / span * pw
        cv2.rectangle(img, (int(xa), SY0), (max(int(xb), int(xa) + 1), SY1),
                      shade(STATE_COL[int(np.argmax(g))], 0.85), -1)
        xs.append(GX0 + (i + 0.5) * gdur / span * pw)
        fr.append(float(g[FOCUSED]) / tot)

    cv2.rectangle(img, (GX0, SY0), (GX1, SY1), EDGE, 1)

    if not fr:
        text(img, "AWAITING DATA...", ((GX0 + GX1) // 2, (GY0 + GY1) // 2 + 4),
             0.5, DIM, 1, align="c")
        return

    if len(fr) >= 3:
        fr = list(np.convolve(np.pad(fr, (1, 1), mode="edge"),
                              np.ones(3) / 3, "valid"))
    ys = [GY1 - v * ph for v in fr]
    pts = [(int(x), int(y)) for x, y in zip(xs, ys)]

    if len(pts) >= 2:
        poly = [(x - GX0, y - GY0) for x, y in pts]
        poly = [(poly[0][0], ph)] + poly + [(poly[-1][0], ph)]
        mask = np.zeros((ph, pw), np.uint8)
        cv2.fillPoly(mask, [np.array(poly, np.int32)], 255)
        mk = (mask.astype(np.float32) / 255.0 * 0.40)[..., None]
        roi = img[GY0:GY1, GX0:GX1]
        roi[:] = (roi * (1 - mk) + GRAD * mk).astype(np.uint8)
        for i in range(len(pts) - 1):
            c = score_color((fr[i] + fr[i + 1]) / 2)
            cv2.line(img, pts[i], pts[i + 1], shade(c, 0.3), 6, AA)
        for i in range(len(pts) - 1):
            c = score_color((fr[i] + fr[i + 1]) / 2)
            cv2.line(img, pts[i], pts[i + 1], c, 2, AA)

    last = pts[-1]
    c = score_color(fr[-1])
    cv2.circle(img, last, int(7 + 2 * math.sin(t * 5)), shade(c, 0.4), -1, AA)
    cv2.circle(img, last, 4, c, -1, AA)


def draw_panel(img, sess, base, m, calib, paused, alert_on, sens, col, label, t):
    has_data = sess.tracked > 1.0
    draw_gauge(img, sess.pct, has_data)
    cx, cy = GAUGE_C
    last60 = f"LAST 60s  {int(round(sess.recent_pct * 100))}%" if has_data else "LAST 60s  --"
    text(img, last60, (cx, cy + GAUGE_R + 36), 0.42, TEXT, 1, align="c")

    # state chip
    x1, y1, x2, y2 = CHIP
    rrect(img, (x1, y1), (x2, y2), shade(col, 0.22), 12, -1)
    rrect(img, (x1, y1), (x2, y2), col, 12, 2)
    text(img, label, ((x1 + x2) // 2, y1 + 35), 0.9, col, 2, BIG, "c")

    text(img, "CURRENT STREAK", (890, 198), 0.42, DIM, 1)
    text(img, fmt(sess.streak), (890, 238), 1.1, TEXT, 1, BIG)
    text(img, f"TOLERANCE {sens:.1f}x    ALERT {'ON' if alert_on else 'OFF'}",
         (890, 270), 0.42, DIM, 1)

    # clock
    text(img, fmt_hms(sess.tracked), (1180, 54), 0.9, TEXT, 2, BIG, "r")

    # cards
    tr = max(sess.tracked, 1e-6)
    pct_of = lambda s: f"{int(round(100 * s / tr))}%" if has_data else "--"
    away_drowsy = sess.totals[AWAY] + sess.totals[DROWSY]
    delta = (sess.pct - GOAL) * 100
    rate = (f"{sess.distractions / (sess.tracked / 3600):.0f}/hr"
            if sess.tracked > 120 else "")
    cards = [
        (fmt(sess.totals[FOCUSED]), GREEN, pct_of(sess.totals[FOCUSED])),
        (fmt(sess.totals[DISTRACTED]), AMBER, pct_of(sess.totals[DISTRACTED])),
        (fmt(away_drowsy), RED, pct_of(away_drowsy)),
        (fmt(sess.best), CYAN, ""),
        (str(sess.distractions), PINK, rate),
        (f"{delta:+.0f}%" if has_data else "--",
         GREEN if delta >= 0 else PINK, ""),
    ]
    for i, (val, c, sub) in enumerate(cards):
        x = CARD_XS[i % 3]
        y = CARD_YS[i // 3]
        text(img, val, (x + 12, y + 56), 0.95, c, 1, BIG)
        if sub:
            text(img, sub, (x + CARD_W - 10, y + 56), 0.42, DIM, 1, align="r")

    # signal bars
    lv = signal_levels(m, base, sens) if not calib.active else None
    for i, (bx, by) in enumerate(BAR_POS):
        if lv is None:
            text(img, "--", (bx + 58 + BAR_W + 10, by), 0.42, DIM, 1)
            continue
        if i < 3:
            dev = lv[i]
            frac = min(1.0, dev)
            c = GREEN if dev < 0.6 else (AMBER if dev < 1.0 else PINK)
            val = f"{int(min(dev, 9.99) * 100)}%"
        else:
            op = lv[3]
            frac = op
            c = PINK if op < EAR_RATIO else (AMBER if op < EAR_RATIO + 0.15 else GREEN)
            val = f"{int(op * 100)}%"
        if frac > 0.01:
            cv2.rectangle(img, (bx + 58, by - BAR_H),
                          (bx + 58 + int(BAR_W * frac), by), c, -1)
        text(img, val, (bx + 58 + BAR_W + 10, by), 0.42, TEXT, 1)


def render(bg, frame, lm, m, sess, calib, base, fps, paused, alert_on,
           alert_active, sens, toast, t):
    if calib.active:
        label, col = "CALIBRATING", CYAN
    elif paused:
        label, col = "PAUSED", DIM
    else:
        label, col = STATE_NAME[sess.state], STATE_COL[sess.state]

    canvas = bg.copy()
    draw_cam(frame, lm, m, base, col, label, fps, t, calib, paused,
             alert_active, toast)
    canvas[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = frame
    draw_panel(canvas, sess, base, m, calib, paused, alert_on, sens, col, label, t)
    draw_graph(canvas, sess, t)
    return canvas


# =============================================================================
#  SAVING + ALERT
# =============================================================================
def save_session(sess, canvas):
    LOG_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = LOG_DIR / f"session_{stamp}.csv"
    png_path = LOG_DIR / f"report_{stamp}.png"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "start_sec", "end_sec", "focused_s",
                     "distracted_s", "drowsy_s", "away_s", "focus_pct"])
        for i, b in enumerate(sess.buckets):
            tot = sum(b)
            if tot <= 0.01:
                continue
            wr.writerow([i + 1, i * BUCKET_SEC, i * BUCKET_SEC + round(tot, 1),
                         *[round(v, 1) for v in b], round(100 * b[0] / tot, 1)])
    cv2.imwrite(str(png_path), privacy_safe(canvas))
    return csv_path, png_path


def privacy_safe(canvas):
    """Copy of the dashboard with the camera picture blanked out, so the saved
    report never contains an image of the person's face."""
    report = canvas.copy()
    report[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = PANEL
    cx, cy = CAM_X + CAM_W // 2, CAM_Y + CAM_H // 2
    text(report, "CAMERA IMAGE NOT SAVED", (cx, cy), 0.8, DIM, 2, BIG, "c")
    text(report, "(privacy: only the numbers are kept)", (cx, cy + 30),
         0.5, DIM, 1, align="c")
    return report


def beep():
    try:
        import winsound
        winsound.Beep(880, 150)
        winsound.Beep(660, 220)
    except Exception:
        print("\a", end="", flush=True)


def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" \
        else cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    return cap


# =============================================================================
#  MAIN
# =============================================================================
def main():
    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Check CAM_INDEX at the top of the file.")
        return

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.6, min_tracking_confidence=0.6)

    bg = build_background()
    sess = Session()
    calib = Calibration()
    base = None
    smooth = None
    paused = False
    alert_on = True
    sens = 1.0
    scale = DISPLAY_SCALE
    fps = 30.0
    last_t = time.time()
    last_alert = 0.0
    alert_until = 0.0
    toast, toast_until = "", 0.0
    canvas = bg

    win = "Attention Tracker"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    print(__doc__)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if MIRROR:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (CAM_W, CAM_H))

        now = time.time()
        dt = min(now - last_t, 0.25)
        last_t = now
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3))

        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lm = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
        if lm is not None:
            smooth = ema(smooth, compute_metrics(lm, CAM_W, CAM_H))
        else:
            smooth = None
        m = smooth

        if calib.active:
            if m:
                calib.add(m)
                if not calib.active:
                    base = calib.result
        elif not paused and base:
            sess.update(classify(m, base, sens), dt)
            if (alert_on and sess.nonfocus >= ALERT_AFTER
                    and now - last_alert > ALERT_COOLDOWN):
                last_alert = now
                alert_until = now + 2.5
                threading.Thread(target=beep, daemon=True).start()

        if now > toast_until:
            toast = ""
        canvas = render(bg, frame, lm, m, sess, calib, base, fps, paused,
                        alert_on, now < alert_until, sens, toast, now)

        disp = canvas if abs(scale - 1.0) < 1e-3 else cv2.resize(
            canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(win, disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord("c"):
            calib.restart()
        elif key == ord("r"):
            sess.reset()
        elif key == ord("a"):
            alert_on = not alert_on
        elif key in (ord("+"), ord("=")):
            sens = min(2.0, round(sens + 0.1, 1))
        elif key in (ord("-"), ord("_")):
            sens = max(0.5, round(sens - 0.1, 1))
        elif key == ord("]"):
            scale = min(1.6, round(scale + 0.05, 2))
        elif key == ord("["):
            scale = max(0.5, round(scale - 0.05, 2))
        elif key == ord("s"):
            csv_path, _ = save_session(sess, canvas)
            toast, toast_until = f"SAVED  ->  {csv_path.parent}/{csv_path.stem}", now + 2.5

        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()

    if sess.tracked > 10:
        csv_path, png_path = save_session(sess, canvas)
        print("\n=== SESSION SUMMARY ===")
        print(f"Tracked time : {fmt(sess.tracked)}")
        print(f"Focus score  : {sess.pct * 100:.0f}%")
        print(f"Focused      : {fmt(sess.totals[FOCUSED])}")
        print(f"Distracted   : {fmt(sess.totals[DISTRACTED])}")
        print(f"Drowsy/Away  : {fmt(sess.totals[DROWSY] + sess.totals[AWAY])}")
        print(f"Best streak  : {fmt(sess.best)}   Distractions: {sess.distractions}")
        print(f"Saved        : {csv_path}  +  {png_path}")


if __name__ == "__main__":
    main()
