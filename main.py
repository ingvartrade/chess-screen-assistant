from __future__ import annotations

import ctypes
import importlib.util
import logging
import sys
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox


def _get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


PROJECT_DIR = _get_app_dir()
LOG_PATH = PROJECT_DIR / "assistant.log"

REQUIRED_PACKAGES = [
    ("mss", "mss"),
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("chess", "python-chess"),
]


def _configure_logging() -> None:
    handlers: list[logging.Handler] = [logging.FileHandler(LOG_PATH, encoding="utf-8")]
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "ingvartrade.ChessScreenAssistant.1"
        )
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _check_dependencies() -> list[str]:
    if getattr(sys, "frozen", False):
        return []
    missing: list[str] = []
    for module_name, pip_name in REQUIRED_PACKAGES:
        if importlib.util.find_spec(module_name) is None:
            missing.append(pip_name)
    return missing


def main() -> int:
    _configure_logging()
    _enable_windows_dpi_awareness()

    missing = _check_dependencies()
    if missing:
        root = tk.Tk()
        root.withdraw()
        pkgs = " ".join(missing)
        messagebox.showerror(
            "Missing Dependencies",
            "Install required packages first:\n\n"
            f"pip install -r requirements.txt\n\n"
            f"Missing: {pkgs}",
        )
        root.destroy()
        return 1

    from config import DEFAULT_CONFIG_PATH, load_config
    from ui_app import ChessAssistantApp

    root = tk.Tk()

    def _report_tk_exception(
        exc_type: type[BaseException], exc_val: BaseException, exc_tb: object
    ) -> None:
        logging.error("Unhandled Tkinter exception", exc_info=(exc_type, exc_val, exc_tb))
        messagebox.showerror(
            "Error",
            f"Unexpected UI error:\n{exc_val}\n\nDetails saved to {LOG_PATH.name}.",
            parent=root,
        )

    root.report_callback_exception = _report_tk_exception  # type: ignore[assignment]

    try:
        config = load_config(DEFAULT_CONFIG_PATH)
        ChessAssistantApp(root, config)
        root.mainloop()
        return 0
    except Exception as exc:
        logging.critical("Fatal startup error:\n%s", traceback.format_exc())
        messagebox.showerror(
            "Startup Error",
            f"Failed to start application:\n{exc}\n\nDetails saved to {LOG_PATH.name}.",
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
