"""
A simulated participant, so the whole study can be tested without a webcam.

SimFace produces 478 MediaPipe-style landmarks. The iris position follows a
"true" gaze point on screen and the eyelids close during blinks.
SimReader decides where that gaze point is and which keys get pressed:
it follows calibration dots, reads lines left to right with return sweeps,
and has mind wandering episodes (gaze drifts, no sweeps, more blinks) that it
reports honestly at probes.
"""
import math
import random

import numpy as np

N_LANDMARKS = 478


class P:
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y


class SimFace:
    W, H = 640, 480

    def __init__(self, rng, h_gain=0.10, v_gain=0.05, noise_h=0.004, noise_v=0.002):
        self.rng = rng
        self.gaze = (0.5, 0.5)      # fraction of the canvas
        self.open = 1.0              # 1 = open, ~0.2 = closed
        self.visible = True
        self.head = np.zeros(2)
        self.h_gain, self.v_gain = h_gain, v_gain
        self.noise_h, self.noise_v = noise_h, noise_v

    def landmarks(self):
        if not self.visible:
            return None
        g = self.rng.gauss
        self.head += np.array([g(0, 0.15), g(0, 0.15)])
        self.head *= 0.98
        ox, oy = self.head
        pts = [P(0.5, 0.5) for _ in range(N_LANDMARKS)]

        def put(i, x, y):
            pts[i] = P((x + ox) / self.W, (y + oy) / self.H)

        put(234, 240, 250)
        put(454, 400, 250)
        put(1, 320, 260)
        put(10, 320, 140)
        put(152, 320, 360)
        lid = 6 * self.open
        h = 0.5 + self.h_gain * (self.gaze[0] - 0.5) + g(0, self.noise_h)
        v = self.v_gain * (self.gaze[1] - 0.5) + g(0, self.noise_v)
        for (c0, c1, up1, up2, lo2, lo1, iris), x0 in (
                ((33, 133, 160, 158, 153, 144, 468), 265),
                ((362, 263, 385, 387, 373, 380, 473), 335)):
            put(c0, x0, 215)
            put(c1, x0 + 40, 215)
            put(up1, x0 + 13, 215 - lid)
            put(up2, x0 + 27, 215 - lid)
            put(lo2, x0 + 27, 215 + lid)
            put(lo1, x0 + 13, 215 + lid)
            put(iris, x0 + 40 * h, 215 + 40 * v)
        return pts


class FakeTracker:
    backend = "simulated"

    def __init__(self, face):
        self.face = face

    def process(self, frame, t):
        return self.face.landmarks()

    def close(self):
        pass


class SimReader:
    def __init__(self, seed, line_s=2.2, mw_hazard=0.035, mw_len=(8, 18),
                 blink_rate_focus=10, blink_rate_mw=28, self_report_p=0.3):
        self.rng = random.Random(seed)
        self.face = SimFace(self.rng)
        self.line_s = line_s
        self.mw_hazard = mw_hazard
        self.mw_len = mw_len
        self.br_focus, self.br_mw = blink_rate_focus, blink_rate_mw
        self.self_report_p = self_report_p
        self.mw_until = -1.0
        self.blink_until = -1.0
        self.phase_seen = None
        self.phase_t = 0.0
        self.line = 0
        self.progress = 0.0
        self.page_key = None
        self.drift = None
        self.pending_key = None

    @property
    def tracker(self):
        return FakeTracker(self.face)

    def mind_wandering(self, t):
        return t < self.mw_until

    def update(self, app, t, dt):
        """Set the true gaze/eyes for this frame; return the key pressed."""
        if app.phase != self.phase_seen:
            self.phase_seen, self.phase_t = app.phase, t
        in_phase = t - self.phase_t
        mw = self.mind_wandering(t)

        # blinks
        rate = (self.br_mw if mw else self.br_focus) / 60.0
        if t >= self.blink_until and self.rng.random() < rate * dt:
            self.blink_until = t + self.rng.uniform(0.12, 0.25)
        self.face.open = 0.15 if t < self.blink_until else 1.0

        ph = app.phase
        if ph == "calibration":
            tgt = app.current_target()
            if tgt is not None:
                self.face.gaze = tgt
            return None
        if ph == "reading":
            return self._read(app, t, dt)
        if ph == "probe":
            if in_phase > 0.8:
                return ord("3") if mw else ord(self.rng.choice("1112"))
            return None
        if ph == "awareness":
            return ord(self.rng.choice("12")) if in_phase > 0.5 else None
        if ph == "question":
            if in_phase > 1.0:
                q = app.passage["questions"][app.question_i]
                ok = self.rng.random() < 0.8
                return ord(str(q["answer"] if ok else 1))
            return None
        self.face.gaze = (0.5, 0.5)
        return 32 if in_phase > 0.5 else None    # SPACE

    def _read(self, app, t, dt):
        page = app.page
        key = (page.passage_id, page.page)
        if key != self.page_key:
            self.page_key, self.line, self.progress = key, 0, 0.0
        lines = [ln for ln in page.lines if ln.text]
        W, H = app.cfg.canvas_w, app.cfg.canvas_h

        was_mw = self.mind_wandering(t - dt)
        if not self.mind_wandering(t) and self.rng.random() < self.mw_hazard * dt:
            self.mw_until = t + self.rng.uniform(*self.mw_len)
            self.drift = None
        mw = self.mind_wandering(t)

        if was_mw and not mw and self.rng.random() < self.self_report_p:
            return 32                                   # self-caught report

        if mw:
            if self.drift is None:
                self.drift = list(self.face.gaze)
            self.drift[0] += self.rng.gauss(0, 0.004)
            self.drift[1] += self.rng.gauss(0.0015, 0.004)
            self.drift = [min(max(self.drift[0], 0.05), 0.95),
                          min(max(self.drift[1], 0.05), 0.98)]
            self.face.gaze = tuple(self.drift)
            return None

        if self.line >= len(lines):
            self.face.gaze = (0.5, 0.9)
            return 13 if app.time_on_page >= app.cfg.min_page_s else None
        ln = lines[self.line]
        self.progress += dt / self.line_s
        if self.progress >= 1.0:
            self.line += 1
            self.progress = 0.0
        x = ln.x0 + min(self.progress, 1.0) * (ln.x1 - ln.x0)
        # reading moves in small rightward steps (fixation-saccade-like)
        x = ln.x0 + math.floor((x - ln.x0) / 60) * 60
        y = (ln.y0 + ln.y1) / 2
        self.face.gaze = (x / W, y / H)
        return None


def run(app, reader, fps=15, max_s=1200):
    frame = np.zeros((480, 640, 3), np.uint8)
    t, dt = 0.0, 1.0 / fps
    key = None
    while not app.finished and t < max_s:
        app.step(frame, key, t)
        t += dt
        key = reader.update(app, t, dt)
    if app.end_reason is None:
        app.finish("simulation time limit")
    app.log.close()
    return app
