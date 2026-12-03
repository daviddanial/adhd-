"""
The reading study: camera check -> gaze calibration -> reading with thought
probes -> comprehension questions -> end.

Run (from the project folder):

    python -m mw_study.study --participant P001                 # Phase 2 data
    python -m mw_study.study --participant P001 --condition alert   --model models/mw_model.joblib
    python -m mw_study.study --participant P001 --condition control --model models/mw_model.joblib

Keys for the participant:
    SPACE   (camera check / messages) continue
    ENTER   next page
    SPACE   (while reading) "I just noticed my mind wandered"
    1-4     answer probes and questions
Keys for the researcher:
    P       pause / resume          ESC twice   end the session early
    R       (on the calibration result screen) calibrate again

The StudyApp class does all the work in step(frame, key, t); main() only
handles the camera and the window. That split lets tests drive the whole
study with simulated frames and key presses.
"""
import argparse
import random
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import __version__, paths
from .config import Settings
from .face import BlinkDetector, FaceTracker, Smoother, compute_measurements
from .features import COLUMNS, window_features
from .gaze_mapping import FEATURES as GAZE_FEATURES
from .gaze_mapping import GazeMapper, validation_summary
from .layout import Renderer, line_at, load_passages, nearest_line, paginate
from .logging_io import SessionLogger, check_participant_id
from .probes import ProbeScheduler

KEY_SPACE, KEY_ESC, KEYS_ENTER = 32, 27, (10, 13)
CONDITIONS = ("collect", "alert", "control")

READING_HINT = "ENTER  next page        SPACE  I noticed my mind wandered"


class StudyApp:
    def __init__(self, cfg, participant, condition, passages, tracker,
                 logger, model=None, seed=None, debug=False):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if condition in ("alert", "control") and model is None:
            raise ValueError(f"condition '{condition}' needs a trained model")
        self.cfg = cfg
        self.participant = participant
        self.condition = condition
        self.tracker = tracker
        self.log = logger
        self.model = model
        self.debug = debug
        self.rng = random.Random(seed)

        self.renderer = Renderer(cfg)
        self.passages = passages
        self.pages = [paginate(p, self.renderer.font, cfg) for p in passages]
        self.smoother = Smoother(cfg.smooth_alpha)
        self.blinks = BlinkDetector(cfg.blink_close_ratio, cfg.blink_open_ratio,
                                    cfg.blink_min_s, cfg.blink_max_s)
        self.mapper = None
        self.probes = ProbeScheduler(cfg, self.rng)
        self.policy = None
        if model is not None:
            from .alerts import AlertPolicy
            self.policy = AlertPolicy(cfg, model.threshold)

        # state
        self.phase = "camera_check"
        self.finished = False
        self.end_reason = None
        self.paused = False
        self.quit_armed_until = -1.0
        self.t = 0.0
        self.last_t = None
        self.m = self.sm = None
        self.in_blink = False
        self.gaze = (np.nan, np.nan)
        self.cur_line = -1
        self.last_line = -1
        self.toast, self.toast_until = "", 0.0

        self.passage_i = 0
        self.page_i = 0
        self.page_start = 0.0
        self.time_on_page = 0.0
        self.last_self_report = -1e9
        self.question_i = 0
        self.phase_start = 0.0
        self.probe_info = {}

        self.buffer = deque()          # recent reading frames for live features
        self.next_eval = None
        self.highlight = None          # (line index, until t)

        self.counts = dict(probes=0, probe_mw=0, self_reports=0, blinks=0,
                           long_closures=0, alerts=0, alert_shadows=0,
                           questions=0, correct=0, frames=0, face_frames=0)
        self.validation = None
        self._calib_reset()

        self.log.write_json("layout.json", dict(
            canvas=[cfg.canvas_w, cfg.canvas_h], text_box=cfg.text_box,
            passages=[[pg.to_dict() for pg in pages] for pages in self.pages]))
        self._write_session_json()

    # ------------------------------------------------------------ helpers
    @property
    def passage(self):
        return self.passages[self.passage_i]

    @property
    def page(self):
        if self.phase in ("reading", "probe", "awareness") \
                and self.passage_i < len(self.pages):
            return self.pages[self.passage_i][self.page_i]
        return None

    def _ev(self, event, **kw):
        page = self.page
        kw.setdefault("passage_id", page.passage_id if page else None)
        kw.setdefault("page", page.page if page else None)
        self.log.event(self.t, event, **kw)

    def _set_phase(self, phase):
        self.phase = phase
        self.phase_start = self.t

    def _write_session_json(self):
        self.log.write_json("session.json", dict(
            participant=self.participant, condition=self.condition,
            software_version=__version__,
            tracker_backend=getattr(self.tracker, "backend", "unknown"),
            started_unix=self.log.t0_unix,
            settings=self.cfg.as_dict(),
            gaze_mapper=self.mapper.to_dict() if self.mapper else None,
            blink_baseline_ear=self.blinks.baseline,
            validation=self.validation,
            model=(self.model.meta if self.model else None)))

    # ------------------------------------------------------------ main step
    def step(self, frame, key, t):
        """Process one camera frame and one key press; return the canvas."""
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.25)
        self.last_t, self.t = t, t

        self._measure(frame, t)
        self._log_frame()

        if key == KEY_ESC:
            if t < self.quit_armed_until:
                self.finish("ended early by researcher")
            else:
                self.quit_armed_until = t + 3.0
                self.toast, self.toast_until = "Press ESC again to end the session", t + 3.0
            key = None
        elif key in (ord("p"), ord("P")) and self.phase not in ("camera_check", "end"):
            self.paused = not self.paused
            self._ev("pause" if self.paused else "resume")
            key = None

        if not self.paused and not self.finished:
            handler = getattr(self, f"_on_{self.phase}")
            handler(key, dt, frame)

        return self._render(frame)

    # ------------------------------------------------------------ measuring
    def _measure(self, frame, t):
        lm = self.tracker.process(frame, t)
        h, w = frame.shape[:2]
        self.m = compute_measurements(lm, w, h)
        self.sm = self.smoother.update(self.m)
        self.in_blink, evt = self.blinks.update(self.m["ear"] if self.m else None, t)
        if evt:
            key = "blinks" if evt["kind"] == "blink" else "long_closures"
            self.counts[key] += 1
            self.log.event(t, evt["kind"], value=round(evt["duration"], 3),
                           start=round(evt["start"], 4))
        self.gaze = (np.nan, np.nan)
        if self.mapper is not None and self.sm is not None and not self.in_blink:
            gx, gy = self.mapper.predict_one(self.sm)
            W, H = self.cfg.canvas_w, self.cfg.canvas_h
            self.gaze = (float(np.clip(gx, -0.25 * W, 1.25 * W)),
                         float(np.clip(gy, -0.25 * H, 1.25 * H)))
        self.cur_line = line_at(self.page, *self.gaze, self.cfg)
        if self.cur_line >= 0:
            self.last_line = self.cur_line
        self.counts["frames"] += 1
        self.counts["face_frames"] += int(self.m is not None)

    def _log_frame(self):
        page = self.page
        row = dict(t=self.t, phase="paused" if self.paused else self.phase,
                   passage_id=page.passage_id if page else "",
                   page=page.page if page else "",
                   face=int(self.m is not None), in_blink=int(self.in_blink),
                   gaze_x=self.gaze[0], gaze_y=self.gaze[1], line=self.cur_line)
        if self.m:
            row.update(self.m)
        if self.sm:
            for k in ("h", "v", "yaw", "pitch"):
                row[f"{k}_s"] = self.sm[k]
        self.log.frame(row)
        self._last_row = row

    # ------------------------------------------------------------ phases
    def _on_camera_check(self, key, dt, frame):
        if key == KEY_SPACE and self.m is not None:
            self._ev("session_start", condition=self.condition)
            self._calib_reset()
            self._set_phase("calibration")

    # -- calibration ---------------------------------------------------------
    def _calib_reset(self):
        pts = list(self.cfg.calib_points)
        self.rng.shuffle(pts)
        self.calib_plan = [("calib", p) for p in pts] + \
                          [("valid", p) for p in self.cfg.validation_points]
        self.calib_i = 0
        self.calib_point_t = None
        self.calib_samples = []       # (stage, point_i, h, v, yaw, pitch, tx, ty)
        self.calib_ears = []
        self.mapper_candidate = None

    def current_target(self):
        """(fx, fy) of the calibration dot on screen, or None."""
        if self.phase != "calibration" or self.calib_i >= len(self.calib_plan):
            return None
        return self.calib_plan[self.calib_i][1]

    def _on_calibration(self, key, dt, frame):
        if self.calib_point_t is None:
            self.calib_point_t = self.t
        stage, (fx, fy) = self.calib_plan[self.calib_i]
        elapsed = self.t - self.calib_point_t
        tx, ty = fx * self.cfg.canvas_w, fy * self.cfg.canvas_h
        if elapsed >= self.cfg.calib_settle_s and self.sm is not None \
                and self.m is not None:
            self.calib_ears.append(self.m["ear"])
            if not self._eyes_closed_raw():
                self.calib_samples.append(
                    (stage, self.calib_i, *[self.sm[k] for k in GAZE_FEATURES], tx, ty))
        n_here = sum(1 for s in self.calib_samples if s[1] == self.calib_i)
        done = elapsed >= self.cfg.calib_point_s and n_here >= self.cfg.calib_min_samples
        if done or elapsed >= self.cfg.calib_point_timeout_s:
            self._ev("calibration_point", stage=stage, point=self.calib_i,
                     x=tx, y=ty, samples=n_here)
            self.calib_i += 1
            self.calib_point_t = None
            n_calib = sum(1 for s, _ in self.calib_plan if s == "calib")
            if self.calib_i == n_calib:
                if not self._fit_mapper():
                    return
            if self.calib_i >= len(self.calib_plan):
                self._finish_calibration()

    def _eyes_closed_raw(self):
        # before the blink baseline exists, use the median so far
        if len(self.calib_ears) < 10 or self.m is None:
            return False
        return self.m["ear"] < 0.7 * float(np.median(self.calib_ears))

    def _fit_mapper(self):
        rows = [s for s in self.calib_samples if s[0] == "calib"]
        points_ok = len({s[1] for s in rows})
        if points_ok < self.cfg.calib_min_points:
            self._ev("calibration_failed", value=points_ok)
            self.toast, self.toast_until = "Calibration failed - let's try again", self.t + 3
            self._calib_reset()
            return False
        F = np.array([s[2:6] for s in rows])
        T = np.array([s[6:8] for s in rows])
        self.mapper_candidate = GazeMapper(self.cfg.ridge_lambda).fit(F, T)
        return True

    def _finish_calibration(self):
        rows = [s for s in self.calib_samples if s[0] == "valid"]
        if rows and self.mapper_candidate is not None:
            F = np.array([s[2:6] for s in rows])
            pred = self.mapper_candidate.predict(F)
            self.validation = validation_summary(
                pred, np.array([s[6:8] for s in rows]), [s[1] for s in rows],
                self.cfg.line_pitch)
        else:
            self.validation = validation_summary([], [], [], self.cfg.line_pitch)
        self.mapper = self.mapper_candidate
        if self.calib_ears:
            self.blinks.set_baseline(float(np.median(self.calib_ears)))
        self._ev("calibration_done", value=round(self.validation["mean_err_px"], 1),
                 err_lines=round(self.validation["mean_err_lines"], 2),
                 blink_baseline=self.blinks.baseline)
        self._write_session_json()
        self._set_phase("calib_result")

    def _on_calib_result(self, key, dt, frame):
        if key in (ord("r"), ord("R")):
            self.mapper = None
            self._calib_reset()
            self._set_phase("calibration")
        elif key == KEY_SPACE:
            self._set_phase("instructions")

    def _on_instructions(self, key, dt, frame):
        if key == KEY_SPACE:
            self._start_passage(0)

    # -- reading --------------------------------------------------------------
    def _start_passage(self, i):
        self.passage_i = i
        self.page_i = 0
        self._set_phase("reading")
        self._ev("passage_start", title=self.passage["title"])
        self._start_page()

    def _start_page(self):
        self.page_start = self.t
        self.time_on_page = 0.0
        self.last_line = -1
        self.highlight = None
        self._ev("page_start", lines=len(self.page.lines))

    def _on_reading(self, key, dt, frame):
        self.time_on_page += dt
        self.probes.tick(dt)

        if key == KEY_SPACE:
            self.counts["self_reports"] += 1
            self.last_self_report = self.t
            self._ev("self_report", line=self.last_line)
            self.toast, self.toast_until = "noted", self.t + 1.0
        elif key in KEYS_ENTER and self.time_on_page >= self.cfg.min_page_s:
            self._ev("page_end", value=round(self.time_on_page, 2))
            if self.page_i + 1 < len(self.pages[self.passage_i]):
                self.page_i += 1
                self._start_page()
            else:
                self._ev("passage_end")
                self.question_i = 0
                self.buffer.clear()
                if self.passage.get("questions"):
                    self._set_phase("question")
                else:
                    self._set_phase("passage_done")
            return

        self._live_model()

        if self.probes.due(self.time_on_page, self.t - self.last_self_report):
            self.probes.mark_fired()
            self.counts["probes"] += 1
            self.probe_info = dict(probe=self.counts["probes"], onset_t=self.t,
                                   line=self.last_line)
            self._ev("probe_onset", value=self.counts["probes"], line=self.last_line)
            self._set_phase("probe")

    def _live_model(self):
        if self.model is None:
            return
        self.buffer.append({k: self._last_row.get(k, np.nan) for k in COLUMNS})
        while self.buffer and self.buffer[0]["t"] < self.t - self.model.window_s:
            self.buffer.popleft()
        if self.next_eval is None:
            self.next_eval = self.t + self.cfg.step_s
        if self.t < self.next_eval:
            return
        self.next_eval = self.t + self.cfg.step_s
        arrays = {k: np.array([r[k] for r in self.buffer], float) for k in COLUMNS}
        prob = self.model.score(window_features(arrays, self.cfg))
        if prob is None:
            return
        self._ev("mw_prob", value=round(prob, 4))
        if self.policy.update(self.t, prob, self.passage["id"], self.time_on_page):
            line = self.last_line if self.last_line >= 0 else \
                nearest_line(self.page, self.gaze[1])
            if self.condition == "alert":
                self.counts["alerts"] += 1
                self.highlight = (line, self.t + self.cfg.alert_highlight_s)
                self._ev("alert", value=round(prob, 4), line=line, cue="highlight")
            else:
                self.counts["alert_shadows"] += 1
                self._ev("alert_shadow", value=round(prob, 4), line=line)

    # -- probes ---------------------------------------------------------------
    def _answer(self, key, n_options):
        if key is not None and ord("1") <= key < ord("1") + n_options:
            return key - ord("0")
        return None

    def _on_probe(self, key, dt, frame):
        ans = self._answer(key, len(self.cfg.probe_options))
        if ans is None:
            return
        is_mw = ans in self.cfg.mw_responses
        self.counts["probe_mw"] += int(is_mw)
        self._ev("probe_response", value=ans, rt=round(self.t - self.phase_start, 3),
                 line=self.probe_info["line"], probe=self.probe_info["probe"],
                 onset_t=round(self.probe_info["onset_t"], 4), mind_wandering=is_mw)
        if is_mw and self.cfg.ask_awareness:
            self._set_phase("awareness")
        else:
            self._resume_reading()

    def _on_awareness(self, key, dt, frame):
        ans = self._answer(key, len(self.cfg.awareness_options))
        if ans is not None:
            self._ev("probe_awareness", value=ans,
                     rt=round(self.t - self.phase_start, 3),
                     probe=self.probe_info["probe"])
            self._resume_reading()

    def _resume_reading(self):
        self.phase = "reading"
        self.buffer.clear()           # never mix probe-screen frames into a window
        self.next_eval = None
        self._ev("probe_end", probe=self.probe_info["probe"])

    # -- comprehension questions ---------------------------------------------
    def _on_question(self, key, dt, frame):
        q = self.passage["questions"][self.question_i]
        ans = self._answer(key, len(q["options"]))
        if ans is None:
            return
        correct = int(ans == q.get("answer"))
        self.counts["questions"] += 1
        self.counts["correct"] += correct
        self.log.event(self.t, "question_response", passage_id=self.passage["id"],
                       value=ans, rt=round(self.t - self.phase_start, 3),
                       question=self.question_i, correct=correct)
        self.question_i += 1
        self.phase_start = self.t
        if self.question_i >= len(self.passage["questions"]):
            self._set_phase("passage_done")

    def _on_passage_done(self, key, dt, frame):
        if key == KEY_SPACE:
            if self.passage_i + 1 < len(self.passages):
                self._start_passage(self.passage_i + 1)
            else:
                self.finish("completed")

    def _on_end(self, key, dt, frame):
        if key in (KEY_SPACE, KEY_ESC) or self.t - self.phase_start > 5:
            self.finished = True

    # ------------------------------------------------------------ ending
    def finish(self, reason):
        if self.end_reason is not None:
            return
        self.end_reason = reason
        self._ev("session_end", reason=reason)
        summary = self.summary()
        self.log.write_json("summary.json", summary)
        self._write_session_json()
        if reason == "completed":
            self._set_phase("end")
        else:
            self.finished = True

    def summary(self):
        c = self.counts
        return dict(
            participant=self.participant, condition=self.condition,
            end_reason=self.end_reason, duration_s=round(self.t, 1),
            mean_fps=round(c["frames"] / self.t, 1) if self.t > 0 else None,
            face_found_pct=round(100 * c["face_frames"] / max(c["frames"], 1), 1),
            validation_error_px=(round(self.validation["mean_err_px"], 1)
                                 if self.validation else None),
            validation_error_lines=(round(self.validation["mean_err_lines"], 2)
                                    if self.validation else None),
            probes=c["probes"], probes_mind_wandering=c["probe_mw"],
            self_reports=c["self_reports"], blinks=c["blinks"],
            long_closures=c["long_closures"], alerts=c["alerts"],
            alert_shadows=c["alert_shadows"],
            comprehension=f'{c["correct"]}/{c["questions"]}',
            folder=str(self.log.folder))

    # ------------------------------------------------------------ drawing
    def _render(self, frame):
        r, cfg = self.renderer, self.cfg
        ph = self.phase
        if ph == "camera_check":
            canvas = r.camera_check(frame, self.m is not None,
                                    self.m["face_w"] if self.m else None,
                                    "Press SPACE to start")
        elif ph == "calibration":
            tgt = self.current_target()
            if tgt is None:
                canvas = r.message("", ["..."])
            else:
                prog = 0.0 if self.calib_point_t is None else \
                    (self.t - self.calib_point_t) / cfg.calib_point_s
                canvas = r.target(*tgt, prog)
        elif ph == "calib_result":
            v = self.validation or {}
            err, lines = v.get("mean_err_px", float("nan")), v.get("mean_err_lines", float("nan"))
            body = ["Thank you. Calibration is finished."]
            if np.isfinite(err):
                body.append(f"Average error {err:.0f} px "
                            f"(vertical about {lines:.1f} lines).")
            body.append("Researcher: press R to calibrate again if the error is large.")
            canvas = r.message("Calibration", body, "Press SPACE to continue")
        elif ph == "instructions":
            canvas = r.message("Reading", [
                "Read each page at your normal pace. Press ENTER for the next page.",
                "Now and then a question will ask where your attention was. "
                "Please answer honestly - mind wandering is normal.",
                "If you notice your mind has wandered, press SPACE "
                "and carry on reading.",
                "Afterwards there are a few questions about each text."],
                "Press SPACE to begin")
        elif ph == "reading":
            page = self.page
            title = self.passage["title"] if self.page_i == 0 else None
            canvas = r.page(page, title, READING_HINT)
            if self.highlight and self.t < self.highlight[1]:
                fade = min(1.0, (self.highlight[1] - self.t) / 1.0)
                r.highlight_line(canvas, page, self.highlight[0], fade)
        elif ph == "probe":
            canvas = r.choice(cfg.probe_question, cfg.probe_options)
        elif ph == "awareness":
            canvas = r.choice(cfg.awareness_question, cfg.awareness_options)
        elif ph == "question":
            q = self.passage["questions"][self.question_i]
            canvas = r.choice(q["question"], q["options"])
        elif ph == "passage_done":
            last = self.passage_i + 1 >= len(self.passages)
            canvas = r.message("Well done", [
                "That is the end of this text." if not last else
                "That was the last text."], "Press SPACE to continue")
        else:  # end
            canvas = r.message("Thank you", ["The session is complete."])

        if self.debug and np.isfinite(self.gaze[0]):
            cv2.circle(canvas, (int(self.gaze[0]), int(self.gaze[1])), 12,
                       (0, 0, 255), 2, cv2.LINE_AA)
        if self.paused:
            canvas = (canvas * 0.4).astype(np.uint8)
            cv2.putText(canvas, "PAUSED - press P to resume",
                        (cfg.canvas_w // 2 - 230, cfg.canvas_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        if self.toast and self.t < self.toast_until:
            cv2.putText(canvas, self.toast, (24, cfg.canvas_h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        return canvas


# =============================================================================
#  Camera + window
# =============================================================================
class ImageSource:
    """Testing only: replays a still image or a video file as if it were a camera."""

    def __init__(self, path):
        self.img = cv2.imread(str(path))
        self.cap = None if self.img is not None else cv2.VideoCapture(str(path))

    def isOpened(self):
        return self.img is not None or (self.cap is not None and self.cap.isOpened())

    def read(self):
        if self.img is not None:
            return True, self.img.copy()
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()


def open_camera(cfg):
    cap = cv2.VideoCapture(cfg.cam_index, cv2.CAP_DSHOW) if sys.platform == "win32" \
        else cv2.VideoCapture(cfg.cam_index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cfg.cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.cam_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.cam_h)
    return cap


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Mind wandering reading study")
    ap.add_argument("--participant", required=True,
                    help="pseudonymous code such as P001 (never a name)")
    ap.add_argument("--condition", choices=CONDITIONS, default="collect",
                    help="collect = no alerts (Phase 2 data collection); "
                         "alert = live cues; control = model runs, cues hidden")
    ap.add_argument("--model", help="model file from mw_study.train")
    ap.add_argument("--passages", help="passages JSON (default from config)")
    ap.add_argument("--camera", type=int, help="camera index")
    ap.add_argument("--windowed", action="store_true", help="not full screen")
    ap.add_argument("--seed", type=int, help="random seed for probe timing")
    ap.add_argument("--debug", action="store_true",
                    help="show the estimated gaze point (testing only)")
    ap.add_argument("--video-source", help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--exit-after", type=float, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = paths.apply(Settings())
    if args.camera is not None:
        cfg.cam_index = args.camera
    if args.windowed:
        cfg.fullscreen = False
    try:
        check_participant_id(args.participant)
    except ValueError as exc:
        sys.exit(str(exc))
    if args.condition != "collect" and not args.model:
        sys.exit(f"--condition {args.condition} needs --model (train one first "
                 "with: python -m mw_study.train)")

    passages = load_passages(args.passages or cfg.passages_file)
    model = None
    if args.model:
        from .alerts import OnlineModel
        model = OnlineModel(args.model, cfg)

    cam = ImageSource(args.video_source) if args.video_source else open_camera(cfg)
    if not cam.isOpened():
        sys.exit("Could not open the webcam. Try --camera 1.")
    tracker = FaceTracker(cfg.tracker_backend, cfg.face_model_path, cfg.face_model_url)
    logger = SessionLogger(cfg.data_dir, args.participant, args.condition)
    app = StudyApp(cfg, args.participant, args.condition, passages, tracker,
                   logger, model=model, seed=args.seed, debug=args.debug)

    win = "Reading study"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if cfg.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(win, cfg.canvas_w, cfg.canvas_h)

    t0 = time.perf_counter()
    key = None
    try:
        while not app.finished:
            ok, frame = cam.read()
            if not ok:
                app.finish("camera stopped")
                break
            if cfg.mirror:
                frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (cfg.cam_w, cfg.cam_h))
            t = time.perf_counter() - t0
            canvas = app.step(frame, key, t)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(1) & 0xFF
            key = None if k == 255 else k
            if args.exit_after and t > args.exit_after:
                app.finish("exit-after (test)")
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                app.finish("window closed")
    except KeyboardInterrupt:
        app.finish("interrupted")
    finally:
        if app.end_reason is None:
            app.finish("crashed")
        logger.close()
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()

    summary = app.summary()
    print("\n=== SESSION SUMMARY ===")
    for k, v in summary.items():
        print(f"{k:24s}: {v}")
    return summary


if __name__ == "__main__":
    main()
