"""Regression tests for P2 architecture, Qt-free boundary, theme, shortcuts, and cache hygiene."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def test_pure_analysis_submodules_import_without_qt():
    """Importing Qt-free analysis submodules must not eagerly import qtpy or DataManager."""
    code = (
        "import sys\n"
        "from src.analysis import storage, rf_geometry, electrode_map\n"
        "assert 'qtpy' not in sys.modules, 'qtpy leaked into Qt-free import!'\n"
        "assert 'src.analysis.data_manager' not in sys.modules, 'DataManager leaked!'\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr


def test_chirp_qi_trustworthy_green_highlight_works():
    """HighlightStatusPandasModel returns green foreground for trustworthy finite chirp_qi."""
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QColor
    from src.gui.widgets.widgets import HighlightStatusPandasModel

    df = pd.DataFrame({"cluster_id": [1, 2], "chirp_qi": [0.75, float("nan")]})
    m = HighlightStatusPandasModel(df)
    m.set_chirp_qi_context(trustworthy=True, n_repeats=12, min_repeats=8)
    fg0 = m.data(m.index(0, 1), Qt.ForegroundRole)
    fg1 = m.data(m.index(1, 1), Qt.ForegroundRole)
    good_color = QColor(m.STATUS_COLORS.get("Good", "#6EE7B7"))
    assert isinstance(fg0, QColor)
    assert fg0 == good_color
    assert fg1 != good_color
    tip = m.data(m.index(0, 1), Qt.ToolTipRole)
    assert "12 repeats" in tip


def test_population_group_plots_cached_checks_live_canvas_subset():
    """Revisiting an earlier cached folder must not skip redraw when another folder is drawn."""
    from src.gui.panels import population_panel as pp

    pp.invalidate_population_caches()
    key_a = frozenset([1, 2])
    key_b = frozenset([3, 4])
    for d in (pp._group_timecourse_cache, pp._group_acg_cache, pp._group_fr_cache):
        d[key_a] = "a"
        d[key_b] = "b"

    mw = SimpleNamespace(
        pop_timecourse_canvas=SimpleNamespace(_drawn_subset_key=key_b),
        pop_acg_canvas=SimpleNamespace(_drawn_subset_key=key_b),
        pop_fr_canvas=SimpleNamespace(_drawn_subset_key=key_b),
    )
    assert pp.population_group_plots_cached([1, 2]) is True
    assert pp.population_group_plots_cached([1, 2], main_window=mw) is False
    assert pp.population_group_plots_cached([3, 4], main_window=mw) is True
    pp.invalidate_population_caches()


def test_empty_states_mentions_match_runs_and_not_contrast_borrowing():
    from src.gui import empty_states

    assert "Match Runs" in empty_states.no_stimulus("chirp")
    assert "Match Runs" in empty_states.no_stimulus("grating")
    assert "Map Reference Run" not in empty_states.no_stimulus("chirp")
    assert "borrow" not in empty_states.no_stimulus("contrast")
