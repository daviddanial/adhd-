# Implementation Guide: Webcam Mind Wandering Detection for ADHD Readers

**Audience:** an AI coding assistant (or developer) asked to maintain, extend or
re-implement this project. Read all of it before changing code. Parts A–C are a
complete specification: following them reproduces the current code. Part D says
what is built and what is not. Part E lists the next tasks with acceptance
criteria. Part F covers running and testing. **Part G** builds the Windows
`.exe` and installer. **Part H** specifies the Flutter mobile app (Android
`.apk` and iPhone), including what can and cannot run in the background.

**If you have your own build server (VPS):** check its operating system first,
because each output has to be built on a particular system:

| Output | Must be built on | Linux VPS? |
|---|---|---|
| Windows `.exe` / `MWStudy-Setup.exe` | Windows | No. Use `.github/workflows/build-windows.yml` or a Windows VM (G3) |
| Android `.apk` / `.aab` | Linux, Windows or macOS | Yes (H8) |
| iPhone app (`.ipa`, TestFlight) | macOS with Xcode | No. Use a Mac, a cloud Mac or a macOS CI runner (H8) |

**About the project owner:** a researcher with introductory Python and R skills,
not a software engineer. Explain changes in plain language, keep code readable
with short comments, keep every tunable number in `mw_study/config.py`, and
never add a dependency or service without saying why.

---

## Part A: Context and fixed decisions

### A1. Research question
Can webcam-based gaze and blink measures detect **mind wandering during reading**
(zoning out while the eyes stay on the text) in adolescents and adults with
ADHD, and can it serve as a digital marker alongside smartphone and wearable
remote monitoring? Secondary question: do gentle real-time cues improve reading
comprehension?

### A2. Fixed constraints. Do not change these without the owner's explicit agreement.
1. **Edge-only processing.** Everything runs on the participant's laptop. No
   network calls during a session. The only download is the MediaPipe model on
   first run.
2. **No images, ever.** Never write video, frames, screenshots containing the
   camera picture, or full landmark sets (face geometry can be biometric data).
   Only derived numbers are stored. This is special-category health data under
   UK GDPR.
3. **Pseudonymous IDs only.** Participant IDs must match `^[A-Za-z0-9_-]{1,32}$`
   (e.g. `P001`). Names are rejected.
4. **Standard hardware.** A built-in webcam at roughly 15–30 frames per second
   (not fixed). Webcam gaze is coarse. Design for **line- or region-level**
   precision, never word-level.
5. **Phase order.** Data is collected with alerts **off** (`collect`). Alerts
   (`alert`) and the matched `control` condition exist only once a model has
   been trained on collected data.
6. **Same features online and offline.** The live alert and the training script
   must call the same `window_features()` function.

### A3. Source document
The design follows *A Practical Blueprint for Detecting Mind Wandering in ADHD
Readers Using Low-Precision Webcams and Integrated Thought Probes* (an
AI-generated literature synthesis supplied by the owner). Its key parameters,
all in `config.py`:

| Decision | Value | Blueprint rationale |
|---|---|---|
| Probes per session | 8 | about 8 probes give stable individual mind-wandering rates |
| Probe type | probe-caught + self-caught (SPACE) | hybrid captures aware and unaware episodes |
| Classifier input window | 6 s before probe onset | features from the 6 s before a probe predict the report |
| Markers kept | blinks, return sweeps, vertical progress, off-text time, gaze spread, head movement | survive about 30 Hz and line-level precision |
| Markers excluded | fixation duration/variance, word-level regressions or skips, pupil size | need 60–120 Hz and word-level accuracy |
| Model | SVM (RBF), logistic regression as baseline | most common and effective for small gaze datasets |
| Metrics | AUROC, Cohen's kappa (+F1) | comparable to the literature: kappa about 0.15–0.20 and AUROC about 0.60 are realistic for webcams |
| ADHD baselines | per-participant normalisation | separates a momentary state from a person's typical reading (trait) |
| Sample size | pilot 10–15, target about 50 participants | power considerations |
| Alert | probabilistic trigger, silent visual cue, cooldown, per-passage cap, randomised control | non-disruptive, ADHD-inclusive design |

The blueprint's citations were not all verified. Before using a specific
number in a publication, check the source. Its legal section (lawful basis
under the Data (Use and Access) Act 2025, DPIA content) must be confirmed with
the owner's university Data Protection Officer. It is not legal advice.

### A4. Starting point: `attention_tracker.py`
The original single-file focus monitor (OpenCV dashboard). Keep it working.
What it does:
- MediaPipe Face Mesh (legacy `mp.solutions` API) with iris landmarks.
- Measures head yaw and pitch, horizontal iris ratio, and eye aspect ratio
  (EAR), smoothed with an exponential moving average (α=0.4).
- Compares each measure with a 45-frame median calibration and assigns
  FOCUSED / DISTRACTED / DROWSY / AWAY using tolerances and hold times.
- Beeps after 12 s unfocused, with a 20 s cooldown.
- Saves a CSV of 5-second state totals and a PNG report.

Two fixes have been applied:
1. The PNG now blanks the camera panel (`privacy_safe()`).
2. The module docstring is back in the file, so `print(__doc__)` works.

It cannot detect mind wandering with the eyes on the text. That is the reason
`mw_study/` exists.

---

## Part B: Architecture

```
webcam frame (BGR, 640x480, mirrored)
  │
  ├─ FaceTracker.process()      MediaPipe: legacy Face Mesh OR Tasks FaceLandmarker
  │     └─ 478 normalised landmarks (468 face + 10 iris) or None
  ├─ compute_measurements()     h, v (iris in eye frame), EAR, yaw, pitch, roll,
  │                             face_w, head_x, head_y
  ├─ Smoother (EMA α=0.4)       h_s, v_s, yaw_s, pitch_s
  ├─ BlinkDetector              raw EAR vs calibrated baseline → in_blink, blink events
  ├─ GazeMapper.predict_one()   smoothed (h, v, yaw, pitch) → (gaze_x, gaze_y) on canvas
  ├─ line_at()                  gaze → line index on the current page (or -1)
  ├─ SessionLogger.frame()      one CSV row per frame (ALWAYS, every phase)
  └─ StudyApp phase handler     calibration / reading / probe / question ...
        ├─ ProbeScheduler       decides when a probe appears
        ├─ window_features()    last 6 s of reading frames → feature dict   (alert/control only)
        ├─ OnlineModel.score()  running z-score → model → P(mind wandering)
        └─ AlertPolicy.update() persistence + cooldown + caps → alert / alert_shadow

offline:  data/**/frames.csv + events.csv → train.py → models/mw_model.joblib
                                                   └→ models/probe_features.csv (for R)
```

### B1. File map
| File | Responsibility |
|---|---|
| `mw_study/config.py` | `Settings` dataclass: every tunable value. `text_box`, `sweep_px` are derived properties. |
| `mw_study/face.py` | Landmark indices, `compute_measurements`, `Smoother`, `BlinkDetector`, `FaceTracker` (works with either MediaPipe API), model download. |
| `mw_study/gaze_mapping.py` | `GazeMapper` (ridge regression), `validation_summary`. |
| `mw_study/layout.py` | Passage JSON loading, word wrap, pagination with line boxes, `line_at`, `nearest_line`, `Renderer` (all screens, drawn with Pillow). |
| `mw_study/probes.py` | `ProbeScheduler`. |
| `mw_study/logging_io.py` | `SessionLogger` (frames.csv, events.csv, JSON files), column lists, participant ID check. |
| `mw_study/features.py` | `FEATURE_NAMES`, `window_features`, return-sweep counter, `RunningNorm`, `zscore_table`, helpers. |
| `mw_study/alerts.py` | `OnlineModel` (loads model bundle, running normalisation), `AlertPolicy`. |
| `mw_study/study.py` | `StudyApp` (state machine, `step(frame, key, t)` → canvas) and `main()` (camera, window, keys, command line). |
| `mw_study/train.py` | Builds the feature table, cross-validates, saves the model and reports. |
| `passages/sample_passages.json` | Three short original placeholder texts with 3 multiple-choice questions each. |
| `tests/sim.py` | Simulated face and reader (`SimFace`, `FakeTracker`, `SimReader`, `run`). |
| `tests/test_units.py` | Unit tests. |
| `tests/test_simulated_study.py` | End to end: 6 simulated participants → files → training → alert and control sessions. |
| `tests/test_mediapipe_real.py` | Real MediaPipe on a photo (skipped unless the model file and `MW_TEST_IMAGE` exist). |
| `mw_study/paths.py` | Where files live: unchanged relative paths from source; bundled resources + `%LOCALAPPDATA%\MWStudy` when frozen (G1). |
| `mw_study/launcher.py` | Tkinter window: participant code, condition, model, passages, Start / Train / Open data folder. |
| `mw_study/__main__.py` | One entry point: no argument → launcher; `study`, `train`, `export-model` subcommands. |
| `mw_study/export_model.py` | Model bundle → `mw-model-json/1` JSON + `predict_proba_json` reference implementation (for mobile). |
| `tools/make_parity_fixtures.py` | Writes `packaging/mobile/parity_fixtures.json`: reference inputs/outputs for every calculation the mobile app ports. |
| `packaging/windows/` | `mwstudy_entry.py`, `MWStudy.spec` (PyInstaller), `build_windows.ps1`, `installer.iss` (Inno Setup). |
| `.github/workflows/build-windows.yml` | Builds the Windows app on GitHub's Windows runners (manual trigger). |
| `tests/test_packaging.py` | Frozen paths, entry-point dispatch, launcher arguments, export parity with scikit-learn, fixtures. |

### B2. Key design rule: `StudyApp.step()` does no I/O apart from logging
`main()` owns the camera, the window and `cv2.waitKey`. `StudyApp.step(frame,
key, t)` receives a frame, the last key code (or None) and the time in seconds,
and returns the canvas to display. That is what lets the tests drive whole
sessions with simulated input. Keep this separation.

---

## Part C: Detailed specification

### C1. Measurements (`face.py`)
Landmark indices (identical in both MediaPipe APIs):
- right-eye EAR points `[33,160,158,133,153,144]`
- left-eye EAR points `[362,385,387,263,373,380]`
- iris centres `468` (right) and `473` (left)
- eye corners `(33,133)` and `(362,263)`
- nose `1`, forehead `10`, chin `152`, cheeks `234`/`454`

Pixel coordinates are landmark × frame size. `fw` = distance between the cheeks
and `fh` = forehead-to-chin distance.

- **EAR** = (|p1−p5| + |p2−p4|) / (2·|p0−p3|), per eye. `ear` is the mean of
  both eyes.
- **Iris in eye frame:** order the corners so `a` is left of `b` in the image.
  Then, with `axis = b−a` and `d = iris−a`:
  - `h = (d·axis)/|axis|²`: 0 at the left corner, 1 at the right
  - `v = (axis × d)/|axis|²`, where `axis × d = axis.x·d.y − axis.y·d.x`: positive when the iris is below the corner line, in eye-width units

  `h` and `v` are each the mean of both eyes. This is invariant to head roll
  and to the eyelids closing.
- `yaw = (nose.x − cheek_mid.x)/fw`
- `pitch = (nose.y − forehead.y)/fh`
- `roll` = angle of the outer-corner line in degrees, folded into ±90
- `face_w = fw/frame_w` (distance proxy)
- `head_x, head_y` = nose position / frame size
- Returns `None` if there is no face or fewer than 474 landmarks.

**Smoother:** EMA with α = `smooth_alpha` (0.4) applied to every key. It resets
to None when the face is lost.

**BlinkDetector:** runs on the **raw** EAR and needs a baseline (the median EAR
during calibration). Let r = EAR/baseline:
- A closure starts when r < 0.70 and ends when r > 0.80.
- Duration ≥ 0.05 s and ≤ 0.5 s: `blink` event. Longer: `long_closure`.
  Shorter: ignored.
- Losing the face abandons the current episode.
- `in_blink` is true while the eye is closed. Gaze is not estimated during
  blink frames.

**FaceTracker:**
- `backend="auto"`: `legacy` if `mediapipe.solutions.face_mesh` exists (mediapipe ≤0.10.14), otherwise `tasks`.
- The Tasks backend uses `FaceLandmarker` in VIDEO mode, with strictly increasing millisecond timestamps.
- It downloads `face_landmarker.task` from Google's model storage to `models/` if missing.
- Confidence thresholds are 0.6.
- `close()` is registered with `atexit`.
- On Linux, MediaPipe Tasks needs `libEGL.so.1` (`apt install libegl1 libgles2`).

### C2. Gaze calibration (`gaze_mapping.py`, `StudyApp._on_calibration`)
- **Dots:** 9 calibration dots on a 3×3 grid at 10/50/90 % of the canvas, in
  random order, then 5 validation dots at (0.3,0.3), (0.7,0.3), (0.5,0.5),
  (0.3,0.7), (0.7,0.7).
- **Per dot:** the dot is shown with a shrinking ring. Samples are collected
  after 0.6 s of settling, as long as a face is present and the eye is not
  closed (raw EAR ≥ 0.7 × the median of the calibration EARs so far, once 10
  samples exist).
- **Moving on:** the next dot appears after 1.6 s once there are ≥ 8 samples.
  A dot with fewer than 8 samples after 5 s is skipped.
- **Failure:** if fewer than 6 calibration dots have samples, calibration
  restarts with a message.
- **Model:** separate fits for x and y on the design matrix
  `[h, v, h·v, h², v², yaw, pitch]`, using the smoothed values. Columns are
  standardised, an intercept is added, and ridge regression is used
  (λ = 5, intercept not penalised): `coef = (ZᵀZ + λI)⁻¹ ZᵀT`.
- **Validation:** median Euclidean error per dot, then the mean over dots.
  Also reported: the mean vertical error, and that error divided by
  `line_pitch` ("error in lines").
- **Blink baseline:** the median EAR of all calibration samples.
- **Result screen:** shows the error. R recalibrates, SPACE continues.
- **Clipping:** gaze predictions are clipped to [−25 %, 125 %] of the canvas.

Realistic expectations on a real webcam are about 80–250 px error. Pilot
testing must check whether the vertical error is below one line pitch. If not,
increase `line_pitch` and `font_size`, or treat lines as top/middle/bottom
regions.

### C3. Reading layout (`layout.py`)
- **Canvas:** 1280×800, shown full screen (`cv2.WINDOW_NORMAL` +
  `WND_PROP_FULLSCREEN`). All coordinates are canvas pixels, so the gaze
  mapping is learned in canvas space.
- **Text:**
  - font 30 px, line pitch 64 px
  - text starts at left = 120 and top = 120, width 1040, 9 lines per page
  - line `i`'s box is centred at `text_top + i·line_pitch`
  - each box spans one pitch vertically and runs from `text_left` to the end of its text
- **Passage JSON format:**
  `[{id, title, text, questions:[{question, options[], answer(1-based)}]}]`.
  Paragraphs are separated by `\n\n`. A blank line is kept between paragraphs,
  and a page never starts with a blank line.
- **`line_at(page, x, y)`:** returns -1 if x is outside the text box ±
  `text_margin_px` (60). Otherwise returns the non-empty line whose box
  contains y.
- **`text_box`** = (left, top − pitch/2, left + width, top + lines × pitch).
- **Pages** are rendered with Pillow and cached. The title appears on the
  first page of each passage. A key hint is shown as grey footer text.
- **Alert cue:** `highlight_line` blends soft yellow (BGR 120,230,255,
  α 0.45 × fade) over the line box ±14 px and keeps the darker pixel, so the
  text stays crisp. It is shown for 3 s, fading out over the last 1 s.
- **Fonts:** DejaVuSans, Arial or Liberation, falling back to Pillow's default
  scalable font.

### C4. Study flow (`StudyApp`)
Phases and transitions (keys: SPACE=32, ENTER=10/13, ESC=27):

```
camera_check ──SPACE (face present)──▶ calibration ──auto──▶ calib_result
calib_result ──R──▶ calibration          calib_result ──SPACE──▶ instructions
instructions ──SPACE──▶ reading (passage 0, page 0)
reading ──ENTER (≥1.5 s on page)──▶ next page | (last page) question | passage_done
reading ──probe due──▶ probe ──answer in mw_responses & ask_awareness──▶ awareness ──▶ reading
                             └─otherwise──▶ reading
question ──answer (per question)──▶ ... ──▶ passage_done ──SPACE──▶ next passage reading | end
end ──SPACE/ESC or 5 s──▶ finished
any phase: P toggles pause (logged phase "paused"); ESC twice within 3 s ends early
```

- **Every frame is logged**, in every phase, before the phase handler runs. The
  `phase` column says what was on screen.
- **Self-report:** SPACE while reading logs `self_report` with the last valid
  gaze line and shows a 1 s "noted" message.
- **Probe timing:** `ProbeScheduler` counts reading time only. A probe is due
  when all of these hold:
  - fewer than 8 probes have fired
  - reading time since the last probe ≥ a gap drawn uniformly from [30, 75] s
  - time on the current page ≥ 8 s
  - time since the last self-report ≥ 10 s

  The probe onset time is stored. The 6-second window before it contains only
  `reading` frames.
- **Probe options** (in config):
  1. On the text
  2. Thinking about how well I am doing
  3. Something unrelated to the text
  4. Nothing at all (mind blank)

  `mw_responses = [3, 4]` defines label 1. The awareness follow-up (1 Yes,
  2 No) distinguishes "tuned out" from "zoned out".
- **Ending:** `finish(reason)` logs `session_end` and writes `summary.json`.
  It also rewrites `session.json` with the calibration. `main()` always calls
  `finish` in a `finally` block (`crashed` if nothing else ended the session).

### C5. Data files (`logging_io.py`)
Folder: `data/<participant>/<YYYYmmdd_HHMMSS>_<condition>[_n]/`.

**frames.csv**: one row per camera frame. NaN is written as an empty cell.

| Column | Meaning |
|---|---|
| `t` | seconds since the session started (`time.perf_counter`) |
| `phase` | camera_check, calibration, calib_result, instructions, reading, probe, awareness, question, passage_done, end, paused |
| `passage_id`, `page` | current page, only during reading, probe and awareness |
| `face` | 1 if a face was found |
| `h, v, h_l, h_r, v_l, v_r` | raw iris-in-eye position (C1) |
| `ear, ear_l, ear_r` | raw eye openness |
| `yaw, pitch, roll, face_w, head_x, head_y` | raw head measures |
| `h_s, v_s, yaw_s, pitch_s` | smoothed values (the input to gaze mapping) |
| `in_blink` | 1 while the eye is closed |
| `gaze_x, gaze_y` | estimated gaze on the canvas in px (empty if no calibration, no face or blinking) |
| `line` | line index under the gaze on the current page, -1 if none |

**events.csv** columns: `t, unix_time, event, passage_id, page, line, value,
rt, detail(JSON)`.

| Event | value / rt / detail |
|---|---|
| `session_start` | detail: condition |
| `calibration_point` | detail: stage (calib/valid), point, x, y, samples |
| `calibration_failed` | value: number of usable points |
| `calibration_done` | value: mean error px. detail: err_lines, blink_baseline |
| `passage_start` / `passage_end` | detail: title (on start) |
| `page_start` / `page_end` | detail: lines (on start). value: time on page (on end) |
| `self_report` | line: last valid gaze line |
| `probe_onset` | value: probe number. line |
| `probe_response` | value: answer 1–4. rt. line. detail: probe, onset_t, mind_wandering |
| `probe_awareness` | value: 1 yes / 2 no. rt. detail: probe |
| `probe_end` | detail: probe |
| `question_response` | passage_id, value: answer. rt. detail: question index, correct 0/1 |
| `blink` / `long_closure` | value: duration s. detail: start |
| `pause` / `resume` | – |
| `mw_prob` | value: model probability (alert/control only, every 1 s after warm-up) |
| `alert` | value: probability. line: highlighted line. detail: cue |
| `alert_shadow` | value: probability, line (control condition: would have alerted) |
| `session_end` | detail: reason |

**layout.json:** canvas size, text_box, and for every passage and page the
lines with `index, text, x0, y0, x1, y1`.

**session.json:**
- participant, condition, software_version, tracker_backend, started_unix
- all settings
- gaze_mapper (lam, mu, sd, coef, features), blink_baseline_ear, validation
- model metadata

**summary.json:**
- duration, mean fps, face-found %
- validation error in px and in lines
- counts of probes, mind wandering answers, self-reports, blinks, long
  closures, alerts and alert shadows
- comprehension score, folder

### C6. Window features (`features.py`)
Input: arrays `t, face, in_blink, h, v, h_s, v_s, gaze_x, gaze_y, ear, yaw,
pitch, head_x, head_y` for the frames in the window. Offline these are
`reading` frames with t in [t_end − 6, t_end). Online they are the reading-frame
buffer. "Valid" means a face is present and the eye is not in a blink. If there
are fewer than 5 frames, every feature is NaN.

| Feature | Definition |
|---|---|
| `valid_frac` | mean(valid) |
| `face_lost_frac` | 1 − mean(face) |
| `blink_rate` | blink onsets (rising edges of in_blink) / duration × 60 |
| `blink_time_frac` | mean(in_blink) over face frames |
| `ear_mean`, `ear_sd` | over face frames |
| `h_sd`, `v_sd` | SD of smoothed h, v over valid frames |
| `h_speed`, `v_speed` | mean \|Δx\|/Δt over consecutive valid frames |
| `gaze_x_sd`, `gaze_y_sd` | needs ≥ 5 valid gaze samples |
| `offtext_frac` | share of gaze samples outside text_box ± 60 px |
| `sweep_rate` | return sweeps per minute: after a 3-frame median filter on gaze_x, a leftward drop ≥ 0.35 × text width within ≤ 0.35 s, with a 0.3 s refractory period |
| `rightward_frac` | among frame-to-frame x moves ≥ 6 px, the share that go right |
| `vertical_slope` | linear slope of gaze_y over time, px/s (positive = moving down the page) |
| `head_motion` | speed(head_x) + speed(head_y) |
| `yaw_sd`, `pitch_sd` | over face frames |

**Normalisation:** each feature is converted to a z-score relative to the
participant's own distribution.
- **Offline:** mean and SD come from all 6-second reading windows of that
  participant, sliding every 1 s, pooled across their sessions.
- **Online:** `RunningNorm` (Welford's method) is updated with every window of
  the current session. Scoring starts once the median count is ≥
  `alert_warmup_windows` (30), which is about 30 s of reading.

### C7. Training (`train.py`)
1. Find `data/*/*/session.json`, and rebuild `Settings` for each session from
   its own stored settings.
2. Make one row per `probe_response`: label = answer in `mw_responses`; the
   window ends at `onset_t`. Optional `--include-self-reports` adds windows
   before self-reports as positives.
3. Apply per-participant z-scores (C6). Write `probe_features.csv` (raw and
   `z_` columns, plus participant, session, condition, kind, t, label,
   n_frames, probe, answer) **before** filtering.
4. Drop windows with `valid_frac < --min-valid` (0.5). Require ≥ 10 rows and
   ≥ 3 of each class.
5. Build the pipeline: `SimpleImputer(median, keep_empty_features=True)` →
   `StandardScaler` → classifier.
   - `svm`: `CalibratedClassifierCV(SVC(rbf, C=1, gamma=scale,
     class_weight=balanced), method="sigmoid", cv=3, ensemble=False)`.
     Do **not** use `SVC(probability=True)`: it is deprecated in
     scikit-learn 1.9 and will be removed in 1.11. The calibrated form also
     gives an exportable formula, P = 1/(1+exp(a·f+b)), where f is the SVM
     decision value (see `export_model.py`).
   - `logreg`: LogisticRegression(balanced).
   - SVM falls back to logreg if there are fewer than 30 rows or fewer than 5
     of the minority class.
6. Cross-validate:
   - **Leave-one-participant-out** if there are ≥ 3 participants.
   - Otherwise stratified k-fold, with a warning that results are optimistic.
   - A fold whose training data has one class predicts the base rate.
7. Choose the threshold that maximises kappa on the out-of-fold predictions
   (slightly optimistic; see Part E).
8. Report AUROC, kappa, F1 and balanced accuracy for the chosen model and the
   logreg baseline.
9. Fit the final model on all rows. Save the joblib bundle:
   `{pipeline, feature_names, model_type, threshold, normalise, window_s,
   metrics, trained_on, created, sklearn_version}`. Also write
   `training_report.json`.

### C8. Live model and alerts (`alerts.py`, `StudyApp._live_model`)
- **Conditions:** `alert` and `control` require `--model`. Probes still run in
  both, so labels keep being collected.
- **Scoring:** during reading, each frame's logged row is appended to a buffer
  that is trimmed to the model's `window_s`. The buffer is cleared after each
  probe and at the end of a passage. Every `step_s` (1 s): `window_features`
  → `OnlineModel.score` (None during warm-up) → log `mw_prob`.
- **`AlertPolicy`:** fires when all of these hold:
  - the probability is ≥ the model's threshold for `alert_consecutive` (2)
    evaluations in a row
  - ≥ 20 s since the last alert
  - time on the current page ≥ 10 s
  - fewer than 3 alerts so far in this passage

  It never fires while a probe is showing. The streak resets after it fires.
- **Effect:**
  - In `alert`: highlight the last valid gaze line (or the line nearest the
    current gaze y) for 3 s, and log `alert`.
  - In `control`: log `alert_shadow` only.

### C9. Tests
- **Simulator** (`tests/sim.py`):
  - `SimFace` builds the landmarks that C1 uses, with iris offsets
    proportional to the true gaze plus noise and eyelids that close during
    blinks.
  - `SimReader` follows calibration dots and reads each line in about 2.2 s in
    60 px rightward steps, then sweeps to the next line and presses ENTER at
    the end of a page.
  - It has mind wandering episodes (hazard 0.035/s, 8–18 s): gaze drifts, there
    are no sweeps and blinks are more frequent. It answers probes honestly and
    self-reports 30 % of episodes.
- **The end-to-end test asserts:**
  - the file set is exactly right
  - no image files exist anywhere under `data/`
  - frames are monotonic and all phases are present
  - the required events are present
  - validation error is < 1 line
  - most reading gaze lands on a line
  - the best LOPO AUROC is > 0.75
  - the alert session logs `mw_prob` and ≥ 1 `alert`
  - the control session logs 0 `alert` and ≥ 1 `alert_shadow`
- **Real MediaPipe:** `MW_TEST_IMAGE=/path/face.jpg python -m pytest
  tests/test_mediapipe_real.py`.

---

## Part D: Status against the blueprint

| Blueprint item | Status |
|---|---|
| Phase 1: privacy fix (no face in PNG) | Done (`attention_tracker.privacy_safe`). `mw_study` never writes images. |
| Phase 1: vertical iris tracking | Done (`v`, roll-invariant) |
| Phase 1: per-frame logging with timestamps, raw + smoothed | Done |
| Phase 1: screen calibration (9-point + validation) | Done |
| Phase 1: individual blink detection | Done (blink / long_closure events) |
| Phase 1: thought probes in the event loop, self-caught key, awareness, comprehension questions | Done |
| Phase 2: feature extraction, SVM, LOPO CV, kappa/AUROC, data for R | Done (`train.py`) |
| Phase 3: probabilistic trigger, silent highlight cue, cooldown, caps, alert/control conditions | Done |
| Phase 3: TTS / re-read prompt / question cues | **Not built** (see E6) |
| Phase 3/4: randomised assignment of participants to conditions | **Not built** (see E7). The researcher chooses `--condition` by hand. |
| Data security: encryption at rest | **Not built** (see E2). Rely on full-disk encryption meanwhile. |
| Consent / privacy notice screen | **Not built** (see E8) |
| DPIA, LIA, ethics | Not software. The owner does these with their institution. |
| Validation on real participants | **Not done.** The tests use simulated data and one still photo only. |
| Windows app: launcher, PyInstaller spec, installer, build script, CI workflow | **Built**. The spec was verified by building and running the frozen app **on Linux** (session with real MediaPipe, training, export, launcher). A Windows build has **not** been run yet (G3). |
| Model export to JSON + parity fixtures for mobile | Done (`export_model.py`, `tools/make_parity_fixtures.py`) |
| Flutter mobile app (Android/iPhone) | **Not built.** It is fully specified in Part H. |

**Known limitations to tell the owner about:**
- Line-level vertical precision is not guaranteed on real webcams. Check
  `validation_error_lines` in each `summary.json`.
- Glasses, poor light and head movement after calibration all degrade gaze.
  Consider recalibrating between passages (E5).
- The frame rate depends on the laptop and is not fixed.
- The tuned threshold makes kappa and F1 slightly optimistic.
- `face_w` hints (0.18–0.45), `sweep_frac`, `move_px` and the blink ratios
  are starting values that need tuning during piloting.
- The simulated AUROC shows the pipeline works. It says nothing about whether
  real mind wandering is detectable.

---

## Part E: Next tasks (in priority order)

Each task: keep all tests passing, add tests for new behaviour, put tunables
in `config.py`, and never store images.

**E1. Pilot check on a real laptop.**
- Run `python -m mw_study.study --participant PILOT1 --windowed --debug` and
  read `summary.json`.
- Done when:
  - mean fps ≥ 15
  - face found ≥ 95 % of the time
  - vertical validation error is reported in lines
- If the error is > 1 line, propose `font_size` / `line_pitch` /
  `lines_per_page` changes to the owner.

**E2. Encryption at rest.**
- Add optional encryption (e.g. the `cryptography` package, Fernet) for
  session files, with the key held by the researcher, not in the repository.
- Add `python -m mw_study.decrypt` for analysis.
- Done when: no plaintext CSV remains on disk after a session with
  encryption enabled, and training works after decryption.

**E3. Honest evaluation.**
- Nested cross-validation in `train.py` (threshold chosen inside each
  training fold).
- Permutation feature importance.
- A per-participant AUROC table.
- Done when: the report shows nested-CV metrics alongside the current ones.

**E4. R analysis script.**
- Write `analysis/mw_analysis.R`: read `probe_features.csv` and fit
  `lme4::glmer(label ~ z_blink_rate + z_sweep_rate + z_offtext_frac + ... + (1|participant), family = binomial)`.
- Report odds ratios and a link between mind wandering rate and comprehension
  (use `question_response` from events.csv).
- Write it for a beginner in R, with comments.

**E5. Recalibration between passages.**
- Add an optional quick 5-point recalibration (or drift check) on the
  `passage_done` screen, controlled by a config flag.
- Log a new `calibration_done` and update the mapper. Old frames keep their
  original gaze.

**E6. More cue types (Phase 3).**
- Add a `cue` setting: `highlight` (current), `reread` (a small prompt "Re-read
  the last paragraph?" that the participant can dismiss), and `question`
  (one short optional question). Text-to-speech pacing is a larger task, so
  discuss it with the owner first.
- Log the cue type and the participant's reaction.

**E7. Randomisation helper.**
- `python -m mw_study.assign --participant P101`: assigns `alert` or
  `control` by blocked randomisation, stored in a local CSV.
- `study.py --condition auto` uses it.

**E8. Consent and privacy notice screen.**
- A configurable text screen before the camera check, with "I agree"
  (logged) and "Exit".

**E9. Optional MediaPipe blendshapes.**
- With the Tasks backend, set `output_face_blendshapes=True` and log
  `eyeLookUp/Down/In/Out` and `eyeBlink` scores as extra frame columns.
- Add them as features only after showing that they improve LOPO AUROC.

---

## Part F: Running

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                   # about 45 s, no webcam needed
python -m mw_study                                    # launcher window
python -m mw_study study --participant P001 --windowed --debug   # try it yourself
python -m mw_study train --data data --out models/mw_model.joblib
python -m mw_study export-model --model models/mw_model.joblib   # JSON for mobile
python tools/make_parity_fixtures.py                 # regenerate after changing any maths
```

The launcher test needs `tkinter` and a display. It is skipped otherwise. On
Debian/Ubuntu, install `python3.12-tk` (some self-built Pythons have no
tkinter at all).

**Headless Linux (CI):**
- Install `xvfb`, `libegl1` and `libgles2`.
- Run with `xvfb-run -a`.
- `--video-source <image or video>` and `--exit-after <seconds>` are hidden
  testing flags that replace the webcam. They are for testing only, so never
  use them to process recordings of participants.

**Rebuilding from scratch:** implement the modules in this order:
1. `config`
2. `face`
3. `gaze_mapping`
4. `layout`
5. `probes`
6. `logging_io`
7. `features`
8. `study`
9. `train`
10. `alerts`
11. the simulator and tests

Write each module's unit tests before moving on. Finish with the end-to-end
simulation test. It is the main guard that the online and offline paths agree.

---

## Part G: Windows app (`.exe` and installer)

### G1. What the packaged app does
- **Opening it:** `MWStudy.exe` opens the **launcher** (`mw_study/launcher.py`).
  The researcher types a participant code, chooses `collect` / `alert` /
  `control`, optionally picks a model or passages file, and presses
  **Start session**. The launcher hides itself during the session and shows
  the session summary afterwards.
- **Other buttons:** **Train model** runs `train.main` on the app's data
  folder and saves `models\mw_model.joblib`. **Open data folder** opens the
  data folder in Explorer.
- **Command-line use:** `MWStudy.exe study ...`, `MWStudy.exe train ...` and
  `MWStudy.exe export-model ...` work like the Python commands.
- **File locations when frozen** (`mw_study/paths.py`):
  - read-only bundled files come from `_internal\`: `passages\sample_passages.json` and `models\face_landmarker.task`
  - **everything written** goes to `%LOCALAPPDATA%\MWStudy\`: `data\`, `models\` and `logs\app.log`

  The installed program folder is never written to.
- **No internet:** the face model is bundled at build time, so the app never
  downloads anything at run time.
- **Output:** the windowed `.exe` has no console. `packaging/windows/mwstudy_entry.py`
  sends stdout/stderr to `logs\app.log`. Read that log first when diagnosing
  problems.

### G2. Build files
| File | Purpose |
|---|---|
| `packaging/windows/mwstudy_entry.py` | Frozen entry: `freeze_support()`, log redirect, then `mw_study.__main__.main()` |
| `packaging/windows/MWStudy.spec` | PyInstaller "one-folder" build. Bundles MediaPipe data and libraries, passages and the face model, plus hidden imports for the MediaPipe Tasks, scikit-learn and tkinter modules. **Do not exclude `matplotlib`**: MediaPipe imports it at start-up (excluding it crashed the frozen app during testing). |
| `packaging/windows/build_windows.ps1` | Makes a venv, installs dependencies, downloads the face model, runs the tests, runs PyInstaller, smoke-tests the `.exe`, and builds the installer if Inno Setup 6 is present |
| `packaging/windows/installer.iss` | Inno Setup: per-user install (no admin rights), Start menu entry, optional desktop icon. Study data is **not** deleted on uninstall. |
| `.github/workflows/build-windows.yml` | Same build on `windows-latest`, uploads `MWStudy-Setup.exe` and the app folder as an artifact |

### G3. How to build
PyInstaller cannot cross-compile, so the Windows `.exe` must be built on
Windows. Pick one:
1. **Windows machine or Windows VPS:** install Python 3.12 from python.org
   (with the `py` launcher) and optionally Inno Setup 6. Then run
   `powershell -ExecutionPolicy Bypass -File packaging\windows\build_windows.ps1`.
   The result is `dist\MWStudy\MWStudy.exe` and `dist\MWStudy-Setup.exe`.
2. **Linux VPS:** push the repository to GitHub and run the `build-windows`
   workflow (Actions tab → Run workflow). Download the artifact.
3. **Not recommended:** Wine on Linux. MediaPipe's native libraries make it
   unreliable.

**Verified so far:** the same spec was built with PyInstaller 6 on Linux
(Python 3.12). The frozen app then:
- ran a session with real MediaPipe at about 52 fps
- wrote data to the app-data folder
- trained and exported a model
- opened the launcher

**Not yet verified:** a Windows build. Acceptance for G3: on a clean Windows 10/11 PC without Python:
1. Installing `MWStudy-Setup.exe` needs no admin rights.
2. The launcher opens from the Start menu.
3. A `collect` session with the real webcam completes.
4. `%LOCALAPPDATA%\MWStudy\data\<code>\...` contains the five files and no images.
5. **Train model** works once there is enough data.

**Size:** the Linux build is about 650 MB, mostly OpenCV (contrib build),
MediaPipe and SciPy. Expect a smaller but still large Windows folder. The
installer compresses it. Install only `opencv-contrib-python` (the variant
MediaPipe depends on). Installing `opencv-python` as well puts two
conflicting copies of `cv2` into the bundle.

**Antivirus/SmartScreen:** unsigned PyInstaller apps can trigger SmartScreen
("unknown publisher") and occasionally antivirus false positives. For
participant laptops, sign `MWStudy.exe` and the installer with a
code-signing certificate (the university may have one) using `signtool`.

---

## Part H: Mobile app (Flutter: Android `.apk` and iPhone)

Not built yet. This part is the specification. Build it in a new folder
`mobile/` in this repository, so it shares the data format, model export and
parity fixtures with the Python code.

### H1. Background operation: what is actually possible
Read this with the owner before building. It decides the design.

| Capability | Android | iPhone |
|---|---|---|
| Camera gaze/blink tracking **while the study app is on screen** | Yes | Yes |
| Camera tracking **while the person uses another app** | Only via a **foreground service** of type `camera`. It must be started while the app is visible (Android 11+ blocks camera access for services started from the background). It shows a permanent notification, and the system camera indicator stays on. Google Play requires a foreground-service declaration. Behaviour with the screen off varies by manufacturer, so test on the target phones. | **No.** iOS interrupts the camera session when an app goes to the background (`videoDeviceNotAvailableInBackground`). There is no App Store-acceptable workaround. |
| Mind wandering detection inside **other** apps | Partly. The app doesn't know the other app's text layout, so line-based features (`sweep_rate` against a known text box, `offtext_frac`, `line`) are meaningless there. Only eye-in-head and blink/head features work (`h_sd`, `v_sd`, `h_speed`, blinks, head motion), and that needs a separately trained model. | Not possible (no background camera) |
| Random experience-sampling prompts during daily life (notifications asking "where was your attention?") | Yes: scheduled local notifications. Use inexact timing, since exact alarms need a special permission on Android 12+. | Yes: scheduled local notifications. At most 64 can be pending, so reschedule daily. |
| Passive data from phone or wearable (steps, heart rate, sleep) | Health Connect | HealthKit. Background delivery is limited and timed by iOS. |
| Periodic background work (e.g. preparing an export) | WorkManager (minimum interval about 15 min) | BGTaskScheduler (iOS decides when it runs) |

**Recommended design:**
- **Camera reading sessions run in the foreground** on both platforms. This
  matches the study protocol: the text is shown inside the app, so line
  positions are known.
- **"Background" means** experience-sampling notifications and passive
  Health Connect/HealthKit data. That serves the owner's remote-monitoring
  aim and works on both platforms.
- **A background camera mode** is an optional, experimental Android-only add-on
  (M9). It needs its own ethics approval, because the camera runs while
  participants use other apps.

### H2. Architecture
```
Flutter / Dart (shared by Android and iOS)
  screens: consent, camera check, calibration, reading, probe, question, end
  core (ported 1:1 from Python, verified by parity fixtures):
    measurements.dart  smoother.dart  blink_detector.dart  gaze_mapper.dart
    layout.dart        probes.dart    logger.dart          features.dart
    running_norm.dart  model.dart     alert_policy.dart    study_app.dart (state machine)
        ▲ EventChannel "mw_face/landmarks":
        │ {t_ms, w, h, face: bool, pts: [x,y, ...] for the 19 REQUIRED_LANDMARKS}
Native plugin "mw_face"
  Android (Kotlin): CameraX ImageAnalysis (front, 640x480, KEEP_ONLY_LATEST)
                    → MediaPipe Tasks FaceLandmarker (LIVE_STREAM, detectAsync)
  iOS (Swift):      AVCaptureSession (front, 640x480)
                    → MediaPipeTasksVision FaceLandmarker (.liveStream, detectAsync)
  preview: a Flutter Texture, used only on the camera-check screen
```

**Rules:**
- **Do not send camera frames to Dart.** Only the 19 landmarks listed in
  `mw_study.face.REQUIRED_LANDMARKS` (and in `parity_fixtures.json`) go over
  the channel. That keeps the channel fast and the data minimal. Never store
  frames.
- **Why native MediaPipe and not an ML Kit package:**
  `google_mlkit_face_mesh_detection` is Android-only and has no iris points,
  and ML Kit face detection has no iris either. Iris landmarks (468, 473) are
  essential.
- **Orientation and mirroring must match Python:**
  - Pass the camera's rotation to MediaPipe (Android `ImageProcessingOptions`
    rotation; iOS `MPImage` orientation) so the face is upright.
  - Then **mirror x** (`x → 1 − x`) for the front camera, because the Python
    code mirrors frames before MediaPipe. Index the points by the same
    landmark numbers.
- **Timestamps:**
  - MediaPipe timestamps: milliseconds from a monotonic clock, strictly
    increasing.
  - Dart's `t`: `Stopwatch` seconds since the session started (like
    `perf_counter`).
- **Processing rate:** 15–20 Hz is enough. Drop frames rather than queue them,
  to save battery and avoid heat.

### H3. Porting the Python core
Port these files function by function. Keep the names, so the two code bases
can be compared side by side.

| Python | Dart | Notes |
|---|---|---|
| `face.compute_measurements`, `eye_aspect_ratio`, `iris_in_eye` | `measurements.dart` | Input: map index → (x,y) normalised + frame size |
| `face.Smoother`, `face.BlinkDetector` | `smoother.dart`, `blink_detector.dart` | |
| `gaze_mapping.GazeMapper`, `validation_summary` | `gaze_mapper.dart` | Solve the 8×8 ridge system with Gaussian elimination (partial pivoting). Standardise columns exactly as in Python (population SD + 1e-9). |
| `layout.wrap_text`, `paginate`, `line_at`, `nearest_line` | `layout.dart` | Use a bundled font and `TextPainter.computeLineMetrics()` for line widths. Store line boxes in logical pixels. |
| `probes.ProbeScheduler` | `probes.dart` | |
| `logging_io` | `logger.dart` | **Identical CSV columns and event names (Part C5)**, so `python -m mw_study train` reads phone sessions unchanged |
| `features.window_features`, `count_return_sweeps`, `RunningNorm` | `features.dart`, `running_norm.dart` | NaN handling must match: NaN in, NaN out |
| `export_model.predict_proba_json` | `model.dart` | Load `mw_model.json` (`format: mw-model-json/1`), from assets or a file picker |
| `alerts.AlertPolicy`, `StudyApp` | `alert_policy.dart`, `study_app.dart` | Same phases, transitions and events as C4/C8. Touch buttons replace keys: "Next page", "My mind wandered", and answer buttons. |
| `tests/sim.py` | `test/sim.dart` | Drives `study_app.dart` with simulated landmarks for integration tests |

**Parity requirement:** `packaging/mobile/parity_fixtures.json` holds inputs
and the exact Python outputs for measurements, smoother, blinks, gaze mapper,
window features, return sweeps, running normalisation and both model types.
`null` means NaN. Dart unit tests must reproduce every value (relative
tolerance 1e-6). If any Python maths changes, rerun
`python tools/make_parity_fixtures.py` and update the Dart code until the
tests pass.

### H4. Phone-specific settings and protocol
- **One `Settings` class**, mirroring `config.py`, with a `phone` profile. The
  canvas is the screen size in logical pixels, in portrait orientation. Lock
  the orientation and keep the screen awake during sessions (`wakelock_plus`).
- **Starting values:**
  - font 22–24 logical px, `line_pitch` 48–56
  - 16 px side margins, `text_width` = screen width − 32
  - `lines_per_page` = floor((screen height − 220) / line_pitch)
  - calibration dots at the same fractions as on the laptop
  - `text_margin_px` 30
  - `sweep_frac` 0.35 of the text width

  Tune them in pilots using `validation_error_lines`.
- **Hold the phone still:** a hand-held phone moves all the time, which breaks
  calibration. The protocol should use a **phone stand** at a fixed distance,
  or a tablet. Offer a quick recalibration between passages (E5).
- **Separate phone model:** a model trained on laptop data **will not
  transfer** to phones (different geometry, distance and camera). Collect
  phone `collect` sessions and train a phone model with the same
  `python -m mw_study train`. Record `platform` and `device_model` in
  `session.json` so the training script can filter by them. That filter is
  not built yet; add a `--platform` option.

### H5. Data, privacy and export
- **Folder:** sessions are written to the app's private documents folder
  (`path_provider`), using the same folder and file structure as Part C5.
- **No automatic upload** (edge-only). An **Export** screen zips selected
  sessions (`archive`) and opens the share sheet (`share_plus`) so the
  researcher can transfer them.
- **Encryption:** encrypt at rest before any real participant (E2 applies on
  mobile too).
- **Consent:** a consent/privacy screen comes before the camera check (E8).
- **Platform permissions:**
  - **Android:** `CAMERA`. For the optional M9 mode also `FOREGROUND_SERVICE`,
    `FOREGROUND_SERVICE_CAMERA` and `POST_NOTIFICATIONS`, plus a `<service
    android:foregroundServiceType="camera">`.
  - **iOS:** `NSCameraUsageDescription` (plain-language purpose). Do not
    declare camera background modes; iOS does not allow background camera use.

### H6. Dependencies
- **Android:** `com.google.mediapipe:tasks-vision` (latest version from
  Google Maven), CameraX (`camera-core`, `camera-camera2`, `camera-lifecycle`).
  `minSdk` ≥ 24.
- **iOS:** CocoaPod `MediaPipeTasksVision` (set the iOS deployment target to
  what the current pod requires).
- **Model file:** bundle `face_landmarker.task` as an asset on both platforms.
  Never download it at run time.
- **Flutter:** `path_provider`, `share_plus`, `archive`, `wakelock_plus`,
  `file_picker`, plus `flutter_local_notifications` and `health` for the
  background features (M8). Before adding any other package, ask whether it
  is needed.

### H7. Mobile milestones (each needs passing tests before the next)
| # | Milestone | Done when |
|---|---|---|
| M1 | `mobile/` Flutter project. Port the pure-Dart core (H3) and the parity tests. | `flutter test` reproduces every value in `parity_fixtures.json` |
| M2 | Android native plugin: camera → FaceLandmarker → 19 landmarks → EventChannel. Debug screen showing live `h`, `v`, `ear`. | ≥ 15 Hz on a mid-range phone. Looking left/right/up/down moves `h`/`v` in the same directions as the Python app. |
| M3 | iOS native plugin (same contract) | Same as M2 on an iPhone |
| M4 | Screens + `study_app.dart` state machine. Port `tests/sim.py`. | A Dart integration test with simulated participants meets the same assertions as `test_simulated_study.py` (files, events, no images) |
| M5 | Logging in the Python format | A session folder from M4 is read by `python -m mw_study train` without changes |
| M6 | Consent screen, export (zip + share), encryption at rest | Manual check on both platforms |
| M7 | Live model (`mw_model.json`), alert policy, highlight cue, alert/control conditions | Integration test: alerts in `alert`, only `alert_shadow` in `control` |
| M8 | Optional: experience-sampling notifications + Health Connect/HealthKit | Notifications fire on schedule with the app closed. Responses are logged as `esm_response` events. |
| M9 | Optional, Android only, experimental: foreground-service camera mode using only line-independent features | Owner and ethics approval first. Persistent notification visible. Stops cleanly. |

### H8. Building on a server
**Android (a Linux VPS is fine):**
```bash
# JDK 17, Android command-line tools, Flutter (stable channel)
sdkmanager "platform-tools" "platforms;android-35" "build-tools;35.0.0"
flutter doctor --android-licenses
cd mobile && flutter pub get && flutter test
flutter build apk --release        # build/app/outputs/flutter-apk/app-release.apk
flutter build appbundle --release  # .aab for Google Play testing tracks
```
- **Signing:** create a keystore (`keytool -genkey ...`) and reference it in
  `android/key.properties`. **Never commit the keystore or passwords.**
- **Distribution to participants:** install the APK directly, or use a Google
  Play internal or closed testing track.

**iPhone:**
- A Linux VPS cannot build it: Xcode is required. Use a Mac, a rented cloud
  Mac, or a macOS CI runner (GitHub Actions `macos-latest`, Codemagic).
- An Apple Developer Program membership is needed to install on iPhones and
  to use TestFlight. TestFlight is the practical way to give the app to study
  participants.
- Build: `cd mobile && flutter build ipa --release`, then upload with Xcode or
  Transporter.

**Testing limits on a server:**
- A VPS has no camera and no phone. Everything except the native camera code
  can be tested with `flutter test` (parity tests plus the simulated-participant
  integration test).
- The native plugins (M2/M3) must be checked on real phones by a person.
  State this in every report, and never claim the camera works without a
  real-device test.
