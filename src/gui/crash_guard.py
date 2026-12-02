"""Keep one bad slot from killing the whole application.

PyQt5.5+ and PyQt6 call qFatal() — SIGABRT, exit code 134 — when a Python
exception escapes a slot while sys.excepthook is the default. The window
then vanishes with no traceback and no chance to save a classification.
Checked on the lab workstation: an AttributeError in a connected slot
aborted the process.

install() replaces the hook. An unhandled exception is logged, appended to
ERROR_LOG, and reported in the main window's status bar; the event loop
keeps running.
"""

import logging
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("encore.crash_guard")

ERROR_LOG = Path.home() / ".encore" / "logs" / "errors.log"
CRASH_LOG = Path.home() / ".encore" / "logs" / "crash.log"
# Qt warnings written to CRASH_LOG per session; a paint loop can log thousands.
MAX_QT_MESSAGES = 200
_crash_lock = threading.Lock()


def _write_log(text, path):
    try:
        from src.build_info import describe
        build = describe()
    except Exception:
        build = "unknown build"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} · {build} ===\n{text}")
    except OSError:
        pass


def _tell_the_user(exc):
    try:
        from qtpy.QtCore import QThread, QTimer
        from qtpy.QtWidgets import QApplication
    except Exception:
        return
    app = QApplication.instance()
    if app is None:
        return
    msg = (
        f"Internal error: {type(exc).__name__}: {exc} "
        f"(details in {ERROR_LOG})"
    )

    def _show():
        for widget in app.topLevelWidgets():
            bar = getattr(widget, "status_bar", None)
            if bar is not None and hasattr(bar, "showMessage"):
                bar.showMessage(msg, 15000)
                return

    if QThread.currentThread() == app.thread():
        _show()
    else:
        QTimer.singleShot(0, app, _show)


def make_hook(log_path=None):
    path = Path(log_path) if log_path is not None else ERROR_LOG

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        logger.critical("Unhandled exception (kept running):\n%s", text)
        _write_log(text, path)
        _tell_the_user(exc)

    return hook


def install(log_path=None):
    """Replace sys.excepthook. Call once, after QApplication exists."""
    sys.excepthook = make_hook(log_path)


_crash_file = None  # faulthandler writes here from the signal handler


def install_crash_trace(log_path=None):
    """Leave a trace in CRASH_LOG when the process dies in native code.

    A segfault inside Qt (seen on macOS while dragging a tree folder) skips
    sys.excepthook, so errors.log stays empty. faulthandler writes the
    Python stack of every thread at SIGSEGV/SIGABRT/SIGBUS; Qt's own
    warnings ("QPainter::begin: Paint device returned engine == 0") go to
    the same file as they happen, so the lines before a crash survive it.
    """
    global _crash_file
    import faulthandler
    path = Path(log_path) if log_path is not None else CRASH_LOG
    _write_log("session start\n", path)
    old_file = _crash_file
    try:
        new_file = open(path, "a", encoding="utf-8")
    except OSError:
        return None
    with _crash_lock:
        _crash_file = new_file
    if old_file is not None and old_file is not new_file:
        try:
            old_file.close()
        except OSError:
            pass
    faulthandler.enable(file=_crash_file, all_threads=True)

    try:
        from qtpy.QtCore import QtMsgType, qInstallMessageHandler
    except Exception:
        return path
    count = [0]
    previous = [None]

    def handler(mode, context, message):
        if mode != QtMsgType.QtDebugMsg:
            with _crash_lock:
                if count[0] < MAX_QT_MESSAGES and _crash_file is not None:
                    count[0] += 1
                    try:
                        _crash_file.write(f"Qt {getattr(mode, 'name', mode)}: {message}\n")
                        _crash_file.flush()
                    except (OSError, ValueError):
                        pass
        if previous[0] is not None:
            previous[0](mode, context, message)
        elif sys.stderr is not None:
            try:
                sys.stderr.write(message + "\n")
            except OSError:
                pass

    previous[0] = qInstallMessageHandler(handler)
    return path
