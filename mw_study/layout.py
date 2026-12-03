"""
Reading material: loading passages, wrapping them into lines and pages, and
drawing every screen the participant sees.

Text is drawn with Pillow (proper fonts) and the result is converted to an
OpenCV image. Every line's position on screen is stored, so later analysis can
ask "which line was the gaze on?".
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (250, 248, 244)        # RGB, warm off-white: calmer than pure white
INK = (30, 30, 30)
GREY = (150, 150, 150)
ACCENT = (40, 90, 160)
HIGHLIGHT_BGR = (120, 230, 255)   # soft yellow, used for the alert cue

FONT_CANDIDATES = [
    "DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf",
]


def load_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1
    except TypeError:                              # pragma: no cover
        return ImageFont.load_default()


def text_width(font, s):
    return font.getlength(s) if s else 0.0


# =============================================================================
#  Passages, lines and pages
# =============================================================================
def load_passages(path):
    """JSON list of {id, title, text, questions:[{question, options, answer}]}.

    Paragraphs in "text" are separated by a blank line ("\\n\\n").
    "answer" is the 1-based number of the correct option.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for p in data:
        for key in ("id", "title", "text"):
            if key not in p:
                raise ValueError(f"passage is missing '{key}': {p}")
        p.setdefault("questions", [])
    return data


@dataclass
class Line:
    index: int
    text: str
    x0: int
    y0: int
    x1: int
    y1: int


@dataclass
class Page:
    passage_id: str
    page: int
    lines: list = field(default_factory=list)

    def to_dict(self):
        return dict(passage_id=self.passage_id, page=self.page,
                    lines=[asdict(ln) for ln in self.lines])


def wrap_paragraph(words, font, max_w):
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}" if cur else w
        if text_width(font, trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def wrap_text(text, font, max_w):
    """Wrap text into lines; a blank line is kept between paragraphs."""
    out = []
    paragraphs = [p.split() for p in text.replace("\r", "").split("\n\n")]
    for i, words in enumerate(p for p in paragraphs if p):
        if i:
            out.append("")
        out.extend(wrap_paragraph(words, font, max_w))
    return out


def paginate(passage, font, cfg):
    """Split a passage into pages with known line boxes."""
    raw = wrap_text(passage["text"], font, cfg.text_width)
    pages, chunk = [], []
    for ln in raw:
        if not chunk and ln == "":
            continue                      # never start a page with a blank
        chunk.append(ln)
        if len(chunk) == cfg.lines_per_page:
            pages.append(chunk)
            chunk = []
    if any(chunk):
        pages.append(chunk)

    result = []
    for pi, chunk in enumerate(pages):
        page = Page(passage["id"], pi)
        for li, s in enumerate(chunk):
            y_mid = cfg.text_top + li * cfg.line_pitch
            page.lines.append(Line(
                index=li, text=s,
                x0=cfg.text_left, x1=int(cfg.text_left + text_width(font, s)),
                y0=y_mid - cfg.line_pitch // 2, y1=y_mid + cfg.line_pitch // 2))
        result.append(page)
    return result


def line_at(page, x, y, cfg):
    """Index of the text line at screen point (x, y), or -1."""
    if page is None or not np.isfinite(x) or not np.isfinite(y):
        return -1
    x0, _, x1, _ = cfg.text_box
    m = cfg.text_margin_px
    if not (x0 - m <= x <= x1 + m):
        return -1
    for ln in page.lines:
        if ln.text and ln.y0 <= y < ln.y1:
            return ln.index
    return -1


def nearest_line(page, y):
    """Closest non-empty line to a vertical position (for the alert cue)."""
    if page is None or not np.isfinite(y):
        return -1
    best, dist = -1, 1e9
    for ln in page.lines:
        if ln.text:
            d = abs((ln.y0 + ln.y1) / 2 - y)
            if d < dist:
                best, dist = ln.index, d
    return best


# =============================================================================
#  Drawing
# =============================================================================
class Renderer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.font = load_font(cfg.font_size)
        self.small = load_font(max(14, cfg.font_size // 2))
        self.title = load_font(int(cfg.font_size * 1.1))
        self.big = load_font(int(cfg.font_size * 1.4))
        self._page_cache = {}

    # -- helpers ------------------------------------------------------------
    def _blank(self):
        return Image.new("RGB", (self.cfg.canvas_w, self.cfg.canvas_h), BG)

    @staticmethod
    def _to_bgr(img):
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def _footer(self, draw, s):
        if s and self.cfg.show_key_hints:
            w = text_width(self.small, s)
            draw.text(((self.cfg.canvas_w - w) / 2, self.cfg.canvas_h - 40),
                      s, font=self.small, fill=GREY)

    # -- reading pages ------------------------------------------------------
    def page(self, page, title=None, footer=""):
        key = (page.passage_id, page.page, title, footer)
        if key not in self._page_cache:
            img = self._blank()
            d = ImageDraw.Draw(img)
            if title:
                d.text((self.cfg.text_left, 36), title, font=self.title,
                       fill=ACCENT)
            for ln in page.lines:
                if ln.text:
                    # anchor "lm": x at left, y at the middle of the line box
                    d.text((ln.x0, (ln.y0 + ln.y1) / 2), ln.text,
                           font=self.font, fill=INK, anchor="lm")
            self._footer(d, footer)
            self._page_cache[key] = self._to_bgr(img)
        return self._page_cache[key].copy()

    @staticmethod
    def highlight_line(canvas, page, index, strength=1.0):
        """Gentle alert cue: tint the line yellow (text stays readable)."""
        if index < 0 or index >= len(page.lines):
            return
        ln = page.lines[index]
        x0, x1 = max(0, ln.x0 - 14), min(canvas.shape[1], ln.x1 + 14)
        roi = canvas[ln.y0 + 6:ln.y1 - 6, x0:x1]
        original = roi.copy()
        a = 0.45 * max(0.0, min(1.0, strength))
        tint = np.array(HIGHLIGHT_BGR, np.float32)
        blended = (original * (1 - a) + tint * a).astype(np.uint8)
        # taking the darker value keeps the text itself dark and crisp
        roi[:] = np.minimum(blended, original)

    # -- message / question screens ------------------------------------------
    def message(self, title, body_lines, footer=""):
        img = self._blank()
        d = ImageDraw.Draw(img)
        y = 140
        if title:
            w = text_width(self.big, title)
            d.text(((self.cfg.canvas_w - w) / 2, y), title, font=self.big,
                   fill=ACCENT)
            y += 90
        for s in body_lines:
            for part in wrap_paragraph(s.split(), self.font, 1000) or [""]:
                w = text_width(self.font, part)
                d.text(((self.cfg.canvas_w - w) / 2, y), part, font=self.font,
                       fill=INK)
                y += 46
            y += 10
        self._footer(d, footer)
        return self._to_bgr(img)

    def choice(self, question, options, footer="Press the number of your answer"):
        img = self._blank()
        d = ImageDraw.Draw(img)
        y = 150
        for part in wrap_paragraph(question.split(), self.title, 1000):
            d.text((140, y), part, font=self.title, fill=INK)
            y += 54
        y += 40
        for i, opt in enumerate(options, 1):
            d.text((180, y), f"{i}", font=self.title, fill=ACCENT)
            for j, part in enumerate(wrap_paragraph(opt.split(), self.font, 900)):
                d.text((240, y + j * 42), part, font=self.font, fill=INK)
            y += 42 * max(1, len(wrap_paragraph(opt.split(), self.font, 900))) + 26
        self._footer(d, footer)
        return self._to_bgr(img)

    # -- calibration ----------------------------------------------------------
    def target(self, fx, fy, progress):
        img = np.full((self.cfg.canvas_h, self.cfg.canvas_w, 3), BG[::-1],
                      np.uint8)
        c = (int(fx * self.cfg.canvas_w), int(fy * self.cfg.canvas_h))
        r = int(8 + 26 * (1 - min(1.0, progress)))
        cv2.circle(img, c, r, (160, 90, 40), 2, cv2.LINE_AA)
        cv2.circle(img, c, 6, (40, 40, 200), -1, cv2.LINE_AA)
        return img

    def camera_check(self, frame, face_ok, face_w, footer):
        img = self.message(
            "Camera check",
            ["Sit at your normal reading distance with your face in the middle "
             "of the picture and good light on your face.",
             "The picture is only shown here. It is never saved."],
            footer)
        h, w = frame.shape[:2]
        tw = 360
        th = int(h * tw / w)
        thumb = cv2.resize(frame, (tw, th))
        x, y = (self.cfg.canvas_w - tw) // 2, 430
        img[y:y + th, x:x + tw] = thumb
        col = (60, 170, 60) if face_ok else (40, 40, 200)
        cv2.rectangle(img, (x - 3, y - 3), (x + tw + 3, y + th + 3), col, 3)
        msg = "Face found" if face_ok else "No face found"
        if face_ok and face_w is not None:
            if face_w < 0.18:
                msg += "  -  a little closer, please"
            elif face_w > 0.45:
                msg += "  -  a little further away, please"
        cv2.putText(img, msg, (x, y + th + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    col, 2, cv2.LINE_AA)
        return img
