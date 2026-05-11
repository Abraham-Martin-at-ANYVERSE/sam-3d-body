"""
BodyMimic SAM-3D-Body – Tkinter UI
Wraps bodymimic-sam3d.py and persists widget values across sessions.
Settings are saved under the user's home directory in bodymimic/.
"""

import os
import sys
import json
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT_PATH = os.path.join(_HERE, "bodymimic-sam3d.py")
SETTINGS_DIR = os.path.join(os.path.expanduser("~"), "bodymimic")
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "bodymimic-sam3d-ui-settings.json")

DEFAULT_SETTINGS = {
    "input": "",
    "output_folder": "",
    "start_frame": "",
    "end_frame": "",
    "output_json": True,
    "json_name": "skeleton",
    "output_images": False,
    "images_name": "results",
    "output_video": True,
    "video_name": "results",
}

# ---------------------------------------------------------------------------
# Settings persistence
# ---------------------------------------------------------------------------

def load_settings() -> dict:
    if os.path.isfile(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
            merged = dict(DEFAULT_SETTINGS)
            merged.update(data)
            return merged
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)


def save_settings(settings: dict) -> None:
    try:
        os.makedirs(SETTINGS_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings, f, indent=2)
    except Exception as exc:
        print(f"Warning: could not save settings: {exc}")


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BodyMimic SAM-3D-Body")
        self.minsize(740, 580)
        self.resizable(True, True)

        self._settings = load_settings()
        self._process: subprocess.Popen | None = None

        self._build_ui()
        self._load_values()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        _p = {"padx": 6, "pady": 3}

        # ---- Input / Output ----
        io = ttk.LabelFrame(self, text="Input / Output", padding=8)
        io.pack(fill=tk.X, padx=10, pady=(10, 4))
        io.columnconfigure(1, weight=1)

        ttk.Label(io, text="Input:").grid(row=0, column=0, sticky=tk.W, **_p)
        self._var_input = tk.StringVar()
        ttk.Entry(io, textvariable=self._var_input).grid(
            row=0, column=1, sticky=tk.EW, **_p)
        ttk.Button(io, text="File…", width=7,
                   command=self._browse_input_file).grid(row=0, column=2, **_p)
        ttk.Button(io, text="Folder…", width=7,
                   command=self._browse_input_folder).grid(row=0, column=3, **_p)

        ttk.Label(io, text="Output Folder:").grid(row=1, column=0, sticky=tk.W, **_p)
        self._var_output_folder = tk.StringVar()
        ttk.Entry(io, textvariable=self._var_output_folder).grid(
            row=1, column=1, sticky=tk.EW, **_p)
        ttk.Button(io, text="Browse…", width=7,
                   command=self._browse_output).grid(
            row=1, column=2, columnspan=2, sticky=tk.W, **_p)

        # ---- Frame Range ----
        rng = ttk.LabelFrame(self, text="Frame Range (optional – leave blank to process all)", padding=8)
        rng.pack(fill=tk.X, padx=10, pady=4)

        ttk.Label(rng, text="Start Frame:").grid(row=0, column=0, sticky=tk.W, **_p)
        self._var_start_frame = tk.StringVar()
        ttk.Entry(rng, textvariable=self._var_start_frame, width=10).grid(
            row=0, column=1, sticky=tk.W, **_p)

        ttk.Label(rng, text="End Frame:").grid(row=0, column=2, sticky=tk.W, **_p)
        self._var_end_frame = tk.StringVar()
        ttk.Entry(rng, textvariable=self._var_end_frame, width=10).grid(
            row=0, column=3, sticky=tk.W, **_p)

        # ---- Outputs ----
        out = ttk.LabelFrame(self, text="Outputs", padding=8)
        out.pack(fill=tk.X, padx=10, pady=4)
        out.columnconfigure(3, weight=1)

        # JSON
        self._var_output_json = tk.BooleanVar()
        ttk.Checkbutton(out, text="Save JSON skeleton",
                        variable=self._var_output_json).grid(
            row=0, column=0, sticky=tk.W, **_p)
        ttk.Label(out, text="Filename:").grid(row=0, column=1, sticky=tk.W, **_p)
        self._var_json_name = tk.StringVar()
        ttk.Entry(out, textvariable=self._var_json_name, width=20).grid(
            row=0, column=2, sticky=tk.W, **_p)
        ttk.Label(out, text=".json", foreground="grey").grid(
            row=0, column=3, sticky=tk.W)

        # Images
        self._var_output_images = tk.BooleanVar()
        ttk.Checkbutton(out, text="Save rendered images",
                        variable=self._var_output_images).grid(
            row=1, column=0, sticky=tk.W, **_p)
        ttk.Label(out, text="Filename:").grid(row=1, column=1, sticky=tk.W, **_p)
        self._var_images_name = tk.StringVar()
        ttk.Entry(out, textvariable=self._var_images_name, width=20).grid(
            row=1, column=2, sticky=tk.W, **_p)
        ttk.Label(out, text=".png", foreground="grey").grid(
            row=1, column=3, sticky=tk.W)

        # Video
        self._var_output_video = tk.BooleanVar()
        ttk.Checkbutton(out, text="Save video (multi-frame only)",
                        variable=self._var_output_video).grid(
            row=2, column=0, sticky=tk.W, **_p)
        ttk.Label(out, text="Filename:").grid(row=2, column=1, sticky=tk.W, **_p)
        self._var_video_name = tk.StringVar()
        ttk.Entry(out, textvariable=self._var_video_name, width=20).grid(
            row=2, column=2, sticky=tk.W, **_p)
        ttk.Label(out, text=".mp4", foreground="grey").grid(
            row=2, column=3, sticky=tk.W)

        # ---- Buttons ----
        btns = ttk.Frame(self)
        btns.pack(fill=tk.X, padx=10, pady=6)

        self._btn_run = ttk.Button(btns, text="▶  Run", command=self._run)
        self._btn_run.pack(side=tk.LEFT)
        self._btn_stop = ttk.Button(btns, text="■  Stop",
                                    command=self._stop, state=tk.DISABLED)
        self._btn_stop.pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="Clear log",
                   command=self._clear_log).pack(side=tk.RIGHT)

        # ---- Log ----
        log_frame = ttk.LabelFrame(self, text="Log", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self._log = scrolledtext.ScrolledText(
            log_frame, state=tk.DISABLED, wrap=tk.WORD, height=12,
            font=("Consolas", 9))
        self._log.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Settings load / collect
    # ------------------------------------------------------------------

    def _load_values(self):
        s = self._settings
        self._var_input.set(s.get("input", ""))
        self._var_output_folder.set(s.get("output_folder", ""))
        self._var_start_frame.set(s.get("start_frame", ""))
        self._var_end_frame.set(s.get("end_frame", ""))
        self._var_output_json.set(s.get("output_json", True))
        self._var_json_name.set(s.get("json_name", "skeleton"))
        self._var_output_images.set(s.get("output_images", False))
        self._var_images_name.set(s.get("images_name", "results"))
        self._var_output_video.set(s.get("output_video", True))
        self._var_video_name.set(s.get("video_name", "results"))

    def _collect_settings(self) -> dict:
        return {
            "input": self._var_input.get(),
            "output_folder": self._var_output_folder.get(),
            "start_frame": self._var_start_frame.get().strip(),
            "end_frame": self._var_end_frame.get().strip(),
            "output_json": self._var_output_json.get(),
            "json_name": self._var_json_name.get(),
            "output_images": self._var_output_images.get(),
            "images_name": self._var_images_name.get(),
            "output_video": self._var_output_video.get(),
            "video_name": self._var_video_name.get(),
        }

    # ------------------------------------------------------------------
    # Browse dialogs
    # ------------------------------------------------------------------

    def _browse_input_file(self):
        path = filedialog.askopenfilename(
            title="Select input image or video",
            filetypes=[
                ("Images & Videos", "*.png *.jpg *.jpeg *.mp4 *.avi *.mov"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._var_input.set(os.path.normpath(path))

    def _browse_input_folder(self):
        path = filedialog.askdirectory(title="Select folder of images")
        if path:
            self._var_input.set(os.path.normpath(path))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self._var_output_folder.set(os.path.normpath(path))

    # ------------------------------------------------------------------
    # Log helpers
    # ------------------------------------------------------------------

    def _log_write(self, text: str):
        self._log.configure(state=tk.NORMAL)
        self._log.insert(tk.END, text)
        self._log.see(tk.END)
        self._log.configure(state=tk.DISABLED)

    def _clear_log(self):
        self._log.configure(state=tk.NORMAL)
        self._log.delete("1.0", tk.END)
        self._log.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Run / Stop
    # ------------------------------------------------------------------

    def _build_cmd(self, s: dict) -> list[str]:
        cmd = [
            sys.executable, SCRIPT_PATH,
            "--input", s["input"],
            "--output_folder", s["output_folder"],
        ]
        if s["start_frame"]:
            cmd += ["--start_frame", s["start_frame"]]
        if s["end_frame"]:
            cmd += ["--end_frame", s["end_frame"]]
        cmd += ["--output_json",  "on" if s["output_json"]  else "off"]
        cmd += ["--json_name",    s["json_name"]]
        cmd += ["--output_images", "on" if s["output_images"] else "off"]
        cmd += ["--images_name",  s["images_name"]]
        cmd += ["--output_video", "on" if s["output_video"] else "off"]
        cmd += ["--video_name",   s["video_name"]]
        return cmd

    def _run(self):
        s = self._collect_settings()

        if not s["input"]:
            self._log_write("[Error] Please specify an input path.\n")
            return
        if not s["output_folder"]:
            self._log_write("[Error] Please specify an output folder.\n")
            return

        save_settings(s)

        cmd = self._build_cmd(s)
        self._log_write("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n\n")

        self._btn_run.configure(state=tk.DISABLED)
        self._btn_stop.configure(state=tk.NORMAL)

        # Pass PYTHONUNBUFFERED so subprocess output is not buffered
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        threading.Thread(
            target=self._reader_thread,
            args=(self._process,),
            daemon=True,
        ).start()

    def _reader_thread(self, proc: subprocess.Popen):
        """Background thread: stream subprocess output to the log widget."""
        for line in iter(proc.stdout.readline, ""):
            self.after(0, self._log_write, line)
        proc.wait()
        self.after(0, self._on_process_done, proc.returncode)

    def _stop(self):
        if self._process and self._process.poll() is None:
            self._process.terminate()
            self._log_write("\n[Stopped by user]\n")

    def _on_process_done(self, returncode: int):
        self._btn_run.configure(state=tk.NORMAL)
        self._btn_stop.configure(state=tk.DISABLED)
        self._process = None
        status = "OK" if returncode == 0 else f"ERROR (code {returncode})"
        self._log_write(f"\n[Process finished — {status}]\n")

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------

    def _on_close(self):
        save_settings(self._collect_settings())
        if self._process and self._process.poll() is None:
            self._process.terminate()
        self.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = App()
    app.mainloop()
