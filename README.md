# Webcam mind wandering detection during reading (ADHD research prototype)

Two tools that run entirely on a standard laptop with its built-in webcam.
No video or images are ever saved, only numbers derived from each frame.

| Tool | What it is for |
|---|---|
| `attention_tracker.py` | The original focus monitor: detects looking away, head turns, eyes closing and leaving the frame, with a live dashboard. |
| `mw_study/` | The research instrument built on it: gaze calibration, a reading task with thought probes and comprehension questions, per-frame logging, a classifier for mind wandering, and an optional gentle alert. |

The design follows *A Practical Blueprint for Detecting Mind Wandering in ADHD
Readers Using Low-Precision Webcams and Integrated Thought Probes*.
`IMPLEMENTATION_GUIDE.md` explains the whole system in detail. It is written so
another AI assistant (or a developer) can maintain, extend or rebuild it.

## Install

Python 3.10 or newer. In a terminal, from this folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first study run downloads MediaPipe's face model (about 4 MB) to
`models/face_landmarker.task`.

## The study, step by step

**1. Collect data (Phase 2: alerts off)**

```bash
python -m mw_study.study --participant P001
```

The participant sees:
1. a camera check
2. 9 calibration dots, then 5 check dots
3. the reading passages, with up to 8 thought probes at random moments
4. comprehension questions after each passage

Keys:

| Key | Who | Effect |
|---|---|---|
| ENTER | participant | next page |
| SPACE | participant | "I noticed my mind wandered" (while reading); continue (on message screens) |
| 1-4 | participant | answer a probe or question |
| P | researcher | pause or resume |
| R | researcher | calibrate again (on the calibration result screen) |
| ESC twice | researcher | end the session early |

Use `--windowed` to test without full screen, and `--debug` to see the
estimated gaze point (testing only, never with participants).

Each session is saved in `data/<participant>/<date_time>_<condition>/`:
- `frames.csv`: one row per camera frame
- `events.csv`: probes, answers, blinks, pages and alerts
- `layout.json`: where each line of text was on screen
- `session.json`: settings and calibration
- `summary.json`: a short summary of the session

**2. Train the classifier**

```bash
python -m mw_study.train --data data --out models/mw_model.joblib
```

This prints cross-validated AUROC, Cohen's kappa and F1, tested on participants
the model has never seen. It also writes `models/probe_features.csv`, one row
per probe, ready for analysis in R.

**3. Test the alert (Phase 3, randomised)**

```bash
python -m mw_study.study --participant P101 --condition alert   --model models/mw_model.joblib
python -m mw_study.study --participant P102 --condition control --model models/mw_model.joblib
```

`alert` gently highlights the line the reader was on when the model detects
mind wandering. `control` runs the same model but shows nothing; it logs when
it *would* have alerted (`alert_shadow`), so the two groups can be compared.

## Launcher window, Windows app and mobile app

- **Launcher:** `python -m mw_study` opens a small window with a participant
  code box, a condition choice, and *Start session*, *Train model* and *Open
  data folder* buttons. Researchers don't need the command line.
- **Windows `.exe` + installer:** run
  `packaging\windows\build_windows.ps1` on a Windows PC. On a Linux server, use
  the `build-windows` GitHub Actions workflow instead, because a Windows
  `.exe` can only be built on Windows. The result is `MWStudy-Setup.exe`, a
  per-user install with no admin rights needed. Data goes to
  `%LOCALAPPDATA%\MWStudy\`. See `IMPLEMENTATION_GUIDE.md` Part G.
- **Android / iPhone (Flutter):** not built yet. `IMPLEMENTATION_GUIDE.md`
  Part H contains the full specification, including what can run in the
  background. In short, iPhones cannot use the camera in the background, and
  Android can only through a visible foreground service. `python -m mw_study
  export-model` and `packaging/mobile/parity_fixtures.json` are ready for that
  port.

## Settings

All settings are in `mw_study/config.py`, including:
- probe count and timing
- font size and line spacing
- blink thresholds
- the 6-second analysis window
- alert limits

Each session's `session.json` stores the settings it used.

## Your own reading material

Replace `passages/sample_passages.json` (three short placeholder texts) with
your validated passages, in the same format, or pass `--passages my_texts.json`.
For 8 probes at the default 30-75 s spacing, plan about 10-15 minutes of reading.

## Tests (no webcam needed)

```bash
python -m pytest -q
```

The tests drive the full study with simulated participants, then train a model
and run alert and control sessions with it.

## Privacy

- **Nothing leaves the laptop.** Everything is processed locally.
- **No pictures of faces are saved.** The camera picture appears only on the
  camera check screen and is never written to disk. `attention_tracker.py`'s
  PNG report now blanks out the camera panel.
- **Use codes, not names.** Participant IDs must be codes such as `P001`.
  Names are rejected.
- **`data/` is excluded from git.** Keep it on an encrypted drive and follow
  your ethics approval and DPIA.
