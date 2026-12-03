# PyInstaller spec for the reading study app.
#
# Build (on Windows, from the project root, after models/face_landmarker.task
# has been downloaded - build_windows.ps1 does all of this):
#     pyinstaller --noconfirm --clean packaging/windows/MWStudy.spec
# Output: dist/MWStudy/MWStudy.exe  (a folder build: starts faster and
# triggers fewer antivirus false alarms than a single-file .exe)
#
# The same spec also builds on Linux/macOS (used to test the bundling).
import os
import sys

from PyInstaller.utils.hooks import (collect_data_files, collect_dynamic_libs,
                                     collect_submodules)

ROOT = os.path.abspath(os.path.join(SPECPATH, "..", ".."))
MODEL = os.path.join(ROOT, "models", "face_landmarker.task")
if not os.path.exists(MODEL):
    sys.exit("models/face_landmarker.task is missing - run the build script, "
             "which downloads it, so the app never needs the internet.")

datas = (collect_data_files("mediapipe")
         + [(os.path.join(ROOT, "passages"), "passages"),
            (MODEL, "models")])
binaries = collect_dynamic_libs("mediapipe")
hiddenimports = (collect_submodules("mediapipe.tasks.python")
                 + collect_submodules("mw_study")
                 + ["sklearn.calibration", "sklearn.svm", "sklearn.linear_model",
                    "sklearn.impute", "sklearn.preprocessing", "sklearn.pipeline",
                    "PIL.ImageFont", "tkinter", "tkinter.ttk", "tkinter.filedialog"])

icon = os.path.join(SPECPATH, "mwstudy.ico")

a = Analysis(
    [os.path.join(SPECPATH, "mwstudy_entry.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "tests", "IPython"],   # NOT matplotlib: mediapipe imports it
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MWStudy",
    console=False,               # windowed: no black console box
    icon=icon if os.path.exists(icon) else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="MWStudy")
