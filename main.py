import sys
import argparse
import logging


def setup_logging(debug_mode):
    # If not in debug mode, set level to WARNING to hide INFO and DEBUG statements
    log_level = logging.DEBUG if debug_mode else logging.WARNING

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )

    # Optional: Silencing specific heavy libraries
    if not debug_mode:
        logging.getLogger('matplotlib').setLevel(logging.CRITICAL)
        logging.getLogger('OpenGL').setLevel(logging.CRITICAL)


def main():
    parser = argparse.ArgumentParser(description="Encore - Retinal Ganglion Cell Analysis Tool")
    parser.add_argument('--debug', action='store_true', help="Enable debug logging to console")
    parser.add_argument('--kilosort-dir', default=None,
                        help="Open this Kilosort directory instead of the last one used")
    parser.add_argument('--dat-file', default=None,
                        help="Raw .bin/.dat file to enable the Raw trace tab")
    parser.add_argument('--no-update', action='store_true',
                        help="Skip checking for updates on startup")
    args = parser.parse_args()

    if not args.no_update:
        from src.auto_update import maybe_auto_update
        maybe_auto_update(sys.argv[1:])

    from qt_bootstrap import prefer_bundled_qt, explain_qt_import_failure

    prefer_bundled_qt()

    try:
        from qtpy.QtCore import QCoreApplication, Qt
        from qtpy.QtGui import QSurfaceFormat
        from qtpy.QtWidgets import QApplication
    except Exception:
        # qtpy masks the real reason a binding would not load; show it. Catch
        # broadly -- QtBindingsNotFoundError has not always subclassed ImportError.
        explain_qt_import_failure()
        raise
    from src.gui.main_window import MainWindow

    setup_logging(args.debug)
    from src.build_info import describe
    logging.getLogger('encore').info('Encore %s', describe())

    try:
        QCoreApplication.setAttribute(Qt.AA_UseSoftwareOpenGL)
    except Exception:
        pass

    fmt = QSurfaceFormat()
    fmt.setVersion(2, 1)
    fmt.setProfile(QSurfaceFormat.NoProfile)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    # Without this, any exception in a Qt slot aborts the process (SIGABRT).
    from src.gui import crash_guard
    crash_guard.install()
    # A segfault in Qt skips the hook above; leave its stack in crash.log.
    crash_guard.install_crash_trace()
    window = MainWindow(args.kilosort_dir, args.dat_file)
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
