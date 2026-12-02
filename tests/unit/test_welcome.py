"""The welcome screen and the recent-runs list (PLAN.md Q49)."""

import pytest
from qtpy.QtCore import QSettings

from src.gui import recent_paths


@pytest.fixture
def settings(tmp_path, monkeypatch):
    s = QSettings(str(tmp_path / "t.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(recent_paths, "_settings", lambda: s)
    return s


def test_recent_runs_newest_first_unique_capped_and_existing(tmp_path, settings):
    dirs = []
    for i in range(8):
        d = tmp_path / f"run{i}" / "ksfiles"
        d.mkdir(parents=True)
        dirs.append(d)
        recent_paths.remember_recent(d)
    recent_paths.remember_recent(dirs[3])                      # reopened: moves to the top
    runs = recent_paths.recent_runs()
    assert runs[0] == str(dirs[3]) and len(runs) == recent_paths.RECENT_MAX
    assert len(set(runs)) == len(runs)
    dirs[7].rmdir()                                            # gone from disk: not offered
    assert str(dirs[7]) not in recent_paths.recent_runs()


def test_window_opens_on_the_welcome_page_and_leaves_it_for_a_load(qtbot, settings, tmp_path):
    from src.gui.main_window import MainWindow
    run = tmp_path / "20260220A" / "kilosort25" / "data022" / "ksfiles"
    run.mkdir(parents=True)
    recent_paths.remember_recent(run)
    w = MainWindow()
    try:
        assert w.central_stack.currentWidget() is w.welcome_panel
        assert [b.text() for b in w.welcome_panel.recent_buttons] == ["20260220A / kilosort25 / data022"]
        w.show_analysis_view()
        assert w.central_stack.currentWidget() is w.central_widget
    finally:
        w.data_manager = None
        w.close()
        w.deleteLater()


def test_empty_stimulus_tabs_say_what_would_fill_them():
    from src.analysis.data_manager import DataManager
    from src.gui import empty_states
    for kind, key in (("chirp", "Chirp"), ("grating", "DSOS"), ("contrast", "contrast")):
        text = empty_states.no_stimulus(kind)
        assert key in text and "ksfiles/" in text
        if kind != "contrast":
            assert "Match Runs" in text
        else:
            assert "Match Runs" not in text
    # the names it promises match what DataManager actually searches for
    globs = DataManager._ANALYSIS_GLOBS
    assert globs["chirp"] == ("*Chirp*.npy",) and "*DSOS*.npy" in globs["grating"]
    assert "Cell 7 has no chirp response" in empty_states.no_cell_response("chirp", 7)


def test_whats_new_is_on_the_welcome_page(qtbot, settings):
    from src.gui.main_window import MainWindow
    from src.gui.whats_new import WHATS_NEW
    w = MainWindow()
    try:
        assert WHATS_NEW[0][0] in w.welcome_panel.news.text()
    finally:
        w.data_manager = None
        w.close()
        w.deleteLater()
