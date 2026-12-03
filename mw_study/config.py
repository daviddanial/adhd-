"""
All study settings in one place.

Change values here (or pass overrides to Settings(...) in code) rather than
editing the other modules. Every value is saved into each session's
session.json, so you can always tell which settings produced a data file.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Settings:
    # ------------------------------------------------------------------ camera
    cam_index: int = 0
    cam_w: int = 640
    cam_h: int = 480
    mirror: bool = True              # selfie view (also flips the eye images)

    # ------------------------------------------------------------ face tracker
    # "auto": legacy MediaPipe Face Mesh if installed (mediapipe <= 0.10.14),
    # otherwise the newer FaceLandmarker task, which needs the model file below
    # (downloaded automatically on first run).
    tracker_backend: str = "auto"
    face_model_path: str = "models/face_landmarker.task"
    face_model_url: str = ("https://storage.googleapis.com/mediapipe-models/"
                           "face_landmarker/face_landmarker/float16/latest/"
                           "face_landmarker.task")

    # ---------------------------------------------------------------- display
    # Everything is drawn on a canvas of this size and then shown full screen.
    # Match the aspect ratio of the study laptop's screen (16:10 here).
    canvas_w: int = 1280
    canvas_h: int = 800
    fullscreen: bool = True
    show_key_hints: bool = True      # small grey reminder of keys under the text

    # --------------------------------------------------------- reading layout
    # Large font and generous line spacing: webcam gaze is coarse, so the
    # further apart the lines, the better the chance of telling them apart.
    font_size: int = 30
    line_pitch: int = 64             # pixels from one line to the next
    text_left: int = 120
    text_top: int = 120
    text_width: int = 1040
    lines_per_page: int = 9
    min_page_s: float = 1.5          # ignore ENTER presses faster than this

    # -------------------------------------------------------------- smoothing
    smooth_alpha: float = 0.4        # same EMA weight as attention_tracker.py

    # ------------------------------------------------------- blink detection
    # Relative to the eye openness measured during calibration.
    blink_close_ratio: float = 0.70  # eye counts as closing below 70 %
    blink_open_ratio: float = 0.80   # ...and open again above 80 %
    blink_min_s: float = 0.05        # shorter = noise
    blink_max_s: float = 0.50        # longer = "long_closure", not a blink

    # ------------------------------------------------------ gaze calibration
    calib_points: list = field(default_factory=lambda: [
        (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
        (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
        (0.1, 0.9), (0.5, 0.9), (0.9, 0.9)])
    validation_points: list = field(default_factory=lambda: [
        (0.3, 0.3), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.7, 0.7)])
    calib_point_s: float = 1.6       # time each dot is shown
    calib_settle_s: float = 0.6      # ignore the first part (eyes still moving)
    calib_min_samples: int = 8       # per dot; fewer = dot is skipped
    calib_point_timeout_s: float = 5.0
    calib_min_points: int = 6        # fewer usable dots = calibrate again
    ridge_lambda: float = 5.0        # regularisation of the gaze mapping

    # --------------------------------------------------------- thought probes
    probes_per_session: int = 8      # blueprint: ~8 probes give stable rates
    probe_min_gap_s: float = 30.0    # reading time between probes is drawn
    probe_max_gap_s: float = 75.0    # at random from this range
    probe_page_grace_s: float = 8.0  # no probe in the first seconds of a page
    probe_self_report_grace_s: float = 10.0
    probe_question: str = "Just before this screen, where was your attention?"
    probe_options: list = field(default_factory=lambda: [
        "On the text",
        "Thinking about how well I am doing",
        "Something unrelated to the text",
        "Nothing at all (mind blank)"])
    mw_responses: list = field(default_factory=lambda: [3, 4])  # count as MW
    ask_awareness: bool = True
    awareness_question: str = ("Were you aware your mind had drifted "
                               "before this question appeared?")
    awareness_options: list = field(default_factory=lambda: ["Yes", "No"])

    # ------------------------------------------------- features / classifier
    window_s: float = 6.0            # blueprint: the 6 s before each probe
    step_s: float = 1.0              # how often the live model is evaluated
    text_margin_px: int = 60         # gaze this far outside the text = off text
    sweep_frac: float = 0.35         # return sweep: leftward jump of 35 % of
    sweep_max_s: float = 0.35        # the text width within 0.35 s
    move_px: float = 6.0             # smaller frame-to-frame moves are noise

    # ---------------------------------------------------------------- alerts
    alert_consecutive: int = 2       # model must agree this many steps in a row
    alert_cooldown_s: float = 20.0
    alert_max_per_passage: int = 3
    alert_page_grace_s: float = 10.0
    alert_warmup_windows: int = 30   # windows needed before normalising
    alert_highlight_s: float = 3.0

    # ------------------------------------------------------------------ files
    data_dir: str = "data"
    passages_file: str = "passages/sample_passages.json"

    def as_dict(self):
        return asdict(self)

    @property
    def text_box(self):
        """(x0, y0, x1, y1) of the area where text can appear."""
        return (self.text_left, self.text_top - self.line_pitch // 2,
                self.text_left + self.text_width,
                self.text_top + self.lines_per_page * self.line_pitch)

    @property
    def sweep_px(self):
        return self.sweep_frac * self.text_width


DEFAULT = Settings()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
