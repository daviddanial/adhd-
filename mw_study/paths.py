"""
Where files live, both when running from source and as a packaged .exe.

From source (python -m mw_study ...): paths are relative to the current
folder, exactly as before (data/, models/, passages/).

As a packaged app (PyInstaller sets sys.frozen):
  * read-only files bundled inside the app (sample passages, face model)
    come from the app's own folder;
  * everything the app writes (session data, trained models, logs) goes to
    the user's own app-data folder, because Program Files is not writable:
        Windows: %LOCALAPPDATA%\\MWStudy\\
        Mac/Linux: ~/.local/share/MWStudy/
"""
import os
import sys
from pathlib import Path

APP_NAME = "MWStudy"


def is_frozen():
    return bool(getattr(sys, "frozen", False))


def resource_dir():
    """Folder holding bundled read-only files."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def user_dir():
    """Folder the app writes to."""
    if not is_frozen():
        return Path.cwd()
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


def default_model_path():
    return user_dir() / "models" / "mw_model.joblib"


def data_dir(cfg):
    return Path(cfg.data_dir)


def apply(cfg):
    """Point the settings' file paths at the right folders. Returns cfg."""
    if is_frozen():
        cfg.data_dir = str(user_dir() / "data")
        cfg.passages_file = str(resource_dir() / "passages" / "sample_passages.json")
        bundled = resource_dir() / "models" / "face_landmarker.task"
        cfg.face_model_path = str(bundled if bundled.exists()
                                  else user_dir() / "models" / "face_landmarker.task")
    return cfg
