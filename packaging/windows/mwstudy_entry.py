"""
Entry script for the packaged app (PyInstaller builds MWStudy.exe from this).

    MWStudy.exe                     opens the launcher window
    MWStudy.exe study --participant P001 ...
    MWStudy.exe train
"""
import multiprocessing
import sys


def _redirect_output():
    """A windowed .exe has no console (stdout/stderr are None). Send output
    to %LOCALAPPDATA%\\MWStudy\\logs\\app.log so problems can be diagnosed."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    from mw_study.paths import user_dir
    log_dir = user_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    f = open(log_dir / "app.log", "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stdout or f
    sys.stderr = sys.stderr or f


if __name__ == "__main__":
    multiprocessing.freeze_support()     # needed by scikit-learn/joblib when frozen
    _redirect_output()
    from mw_study.__main__ import main
    main()
