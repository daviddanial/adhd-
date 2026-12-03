"""
A small window for researchers: start a session, train the model, open the
data folder. This is what the Windows .exe opens by default, so nobody has to
type commands.

    python -m mw_study            (opens this window)
"""
import contextlib
import io
import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__, paths
from .config import Settings
from .logging_io import check_participant_id
from .study import CONDITIONS


class Launcher:
    def __init__(self, root):
        self.root = root
        self.cfg = paths.apply(Settings())
        root.title(f"Reading study {__version__}")
        root.resizable(False, False)

        f = ttk.Frame(root, padding=14)
        f.grid(sticky="nsew")
        row = 0

        def label(text):
            nonlocal row
            ttk.Label(f, text=text).grid(row=row, column=0, sticky="w", pady=4)

        label("Participant code")
        self.pid = tk.StringVar()
        ttk.Entry(f, textvariable=self.pid, width=18).grid(row=row, column=1, sticky="w")
        ttk.Label(f, text="e.g. P001 - never a name", foreground="grey").grid(
            row=row, column=2, sticky="w", padx=6)
        row += 1

        label("Condition")
        self.condition = tk.StringVar(value="collect")
        cb = ttk.Combobox(f, textvariable=self.condition, values=list(CONDITIONS),
                          state="readonly", width=15)
        cb.grid(row=row, column=1, sticky="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self._toggle_model())
        ttk.Label(f, text="collect = no alerts (data collection)",
                  foreground="grey").grid(row=row, column=2, sticky="w", padx=6)
        row += 1

        label("Model file")
        default_model = paths.default_model_path()
        self.model = tk.StringVar(value=str(default_model) if default_model.exists() else "")
        self.model_entry = ttk.Entry(f, textvariable=self.model, width=44)
        self.model_entry.grid(row=row, column=1, columnspan=2, sticky="w")
        self.model_btn = ttk.Button(f, text="Browse", command=self._pick_model)
        self.model_btn.grid(row=row, column=3, padx=4)
        row += 1

        label("Passages")
        self.passages = tk.StringVar(value=self.cfg.passages_file)
        ttk.Entry(f, textvariable=self.passages, width=44).grid(
            row=row, column=1, columnspan=2, sticky="w")
        ttk.Button(f, text="Browse", command=self._pick_passages).grid(
            row=row, column=3, padx=4)
        row += 1

        self.windowed = tk.BooleanVar(value=False)
        self.debug = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Windowed (not full screen)",
                        variable=self.windowed).grid(row=row, column=1, sticky="w")
        ttk.Checkbutton(f, text="Show gaze dot (testing only)",
                        variable=self.debug).grid(row=row, column=2, sticky="w")
        row += 1

        bar = ttk.Frame(f)
        bar.grid(row=row, column=0, columnspan=4, pady=(10, 6), sticky="w")
        ttk.Button(bar, text="Start session", command=self.start).pack(side="left")
        ttk.Button(bar, text="Train model", command=self.train).pack(side="left", padx=6)
        ttk.Button(bar, text="Open data folder", command=self.open_data).pack(side="left")
        row += 1

        self.out = tk.Text(f, width=86, height=16, font=("Courier", 9))
        self.out.grid(row=row, column=0, columnspan=4)
        self.say(f"Data folder: {Path(self.cfg.data_dir).resolve()}\n"
                 "Keys during a session: ENTER next page, SPACE mind wandered, "
                 "1-4 answers, P pause, ESC twice to stop.\n")
        self._toggle_model()

    # ------------------------------------------------------------ helpers
    def say(self, text):
        self.out.insert("end", text + "\n")
        self.out.see("end")

    def _toggle_model(self):
        state = "disabled" if self.condition.get() == "collect" else "normal"
        self.model_entry.configure(state=state)
        self.model_btn.configure(state=state)

    def _pick_model(self):
        p = filedialog.askopenfilename(filetypes=[("Model", "*.joblib")])
        if p:
            self.model.set(p)

    def _pick_passages(self):
        p = filedialog.askopenfilename(filetypes=[("Passages", "*.json")])
        if p:
            self.passages.set(p)

    def build_study_args(self):
        """Command-line arguments for study.main (raises ValueError)."""
        pid = self.pid.get().strip()
        check_participant_id(pid)
        args = ["--participant", pid, "--condition", self.condition.get()]
        if self.condition.get() != "collect":
            if not self.model.get() or not Path(self.model.get()).exists():
                raise ValueError("This condition needs a trained model file. "
                                 "Collect data, then press 'Train model'.")
            args += ["--model", self.model.get()]
        if self.passages.get():
            args += ["--passages", self.passages.get()]
        if self.windowed.get():
            args.append("--windowed")
        if self.debug.get():
            args.append("--debug")
        return args

    def _run(self, func, argv):
        """Run study/train main(), capturing printed output and exits."""
        buf = io.StringIO()
        result = None
        try:
            with contextlib.redirect_stdout(buf):
                result = func(argv)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                messagebox.showerror("Reading study", str(exc.code))
        except Exception as exc:          # show, don't crash the launcher
            messagebox.showerror("Reading study", f"{type(exc).__name__}: {exc}")
        self.say(buf.getvalue().strip())
        return result

    # ------------------------------------------------------------ actions
    def start(self):
        try:
            argv = self.build_study_args()
        except ValueError as exc:
            messagebox.showwarning("Reading study", str(exc))
            return
        from .study import main as study_main
        self.root.withdraw()
        try:
            self._run(study_main, argv)
        finally:
            self.root.deiconify()

    def train(self):
        from .train import main as train_main
        out = paths.default_model_path()
        self.say("Training... (this can take a minute)")
        self.root.update()
        report = self._run(train_main, ["--data", self.cfg.data_dir, "--out", str(out)])
        if report:
            self.model.set(str(out))

    def open_data(self):
        folder = Path(self.cfg.data_dir)
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(folder)                      # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open",
                              str(folder)])


def main():
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
