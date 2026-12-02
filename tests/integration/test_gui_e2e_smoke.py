"""End-to-end headless GUI smoke tests across MainWindow, all 11 tabs,
degenerate cells, Vision-only mode, empty folders, and Dark/Light toggling.

Hooks ``sys.excepthook`` so any unhandled Qt slot exception fails the test.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication, QMessageBox

from src.analysis.data_manager import DataManager
from src.gui import callbacks
from src.gui.main_window import MainWindow


def _pump(n=4):
    app = QApplication.instance()
    if app is not None:
        for _ in range(n):
            app.processEvents()


def _make_synthetic_dm(tmp_path, *, vision_only: bool = False) -> DataManager:
    """Build a realistic in-memory DataManager with good + degenerate cells."""
    dm = DataManager(str(tmp_path))
    dm.kilosort_dir = tmp_path
    dm.sampling_rate = 20_000.0
    dm.is_vision_only = vision_only
    dm.dat_path = None
    dm.raw_data_file = None

    # 16 electrodes on a 4x4 60um grid
    xs, ys = np.meshgrid(np.arange(4) * 60.0, np.arange(4) * 60.0)
    pos = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    dm.channel_positions = pos
    dm.vision_channel_positions = pos

    # 3 clusters: 0 (good), 1 (good, nearby), 2 (degenerate 1-spike / zero EI / NaN STA)
    rng = np.random.default_rng(42)
    t0 = np.sort(rng.uniform(0.1, 60.0, 500))
    t1 = np.sort(rng.uniform(0.1, 60.0, 320))
    t2 = np.array([12.5])
    all_t = np.concatenate([t0, t1, t2])
    all_c = np.concatenate([
        np.zeros(len(t0), dtype=np.int64),
        np.ones(len(t1), dtype=np.int64),
        np.full(len(t2), 2, dtype=np.int64),
    ])
    order = np.argsort(all_t)
    dm.spike_times = (all_t[order] * dm.sampling_rate).astype(np.int64)
    dm.spike_clusters = all_c[order]
    dm.spike_templates = dm.spike_clusters.copy()
    dm.amplitudes = np.ones(len(dm.spike_times), dtype=np.float32) * 15.0
    dm._build_cluster_spike_index()

    if not vision_only:
        tmpls = np.zeros((3, 61, 16), dtype=np.float32)
        t_ax = np.linspace(-1.0, 2.0, 61)
        wave = -80.0 * np.exp(-((t_ax) / 0.25) ** 2) + 25.0 * np.exp(-((t_ax - 0.5) / 0.4) ** 2)
        tmpls[0, :, 5] = wave
        tmpls[0, :, 6] = wave * 0.55
        tmpls[1, :, 6] = wave * 0.9
        tmpls[1, :, 10] = wave * 0.45
        dm.templates = tmpls
        dm.channel_map = np.arange(16, dtype=np.int64)
        dm.channel_best_templates = {0: 5, 1: 6, 2: 0}
        dm.cluster_df = pd.DataFrame({
            "cluster_id": [0, 1, 2],
            "KSLabel": ["good", "good", "noise"],
            "status": ["Original", "Original", "Original"],
            "n_spikes": [len(t0), len(t1), len(t2)],
            "firing_rate_hz": [len(t0) / 60.0, len(t1) / 60.0, len(t2) / 60.0],
            "best_chan": [5, 6, 0],
            "x_um": [pos[5, 0], pos[6, 0], pos[0, 0]],
            "y_um": [pos[5, 1], pos[6, 1], pos[0, 1]],
        })
        dm.cluster_info = dm.cluster_df.copy()
        dm.cluster_id_to_idx = {0: 0, 1: 1, 2: 2}
    else:
        dm.templates = None
        dm.spike_clusters = dm.spike_clusters + 1
        dm._build_cluster_spike_index()
        dm.cluster_df = pd.DataFrame({
            "cluster_id": [1, 2, 3],
            "status": ["Original", "Original", "Original"],
            "n_spikes": [len(t0), len(t1), len(t2)],
            "firing_rate_hz": [len(t0) / 60.0, len(t1) / 60.0, len(t2) / 60.0],
            "best_chan": [5, 6, 0],
            "x_um": [pos[5, 0], pos[6, 0], pos[0, 0]],
            "y_um": [pos[5, 1], pos[6, 1], pos[0, 1]],
        })
        dm.cluster_info = dm.cluster_df.copy()
        dm.cluster_id_to_idx = {1: 0, 2: 1, 3: 2}

    # Synthetic Vision EIs & STAs (Vision ID = cid + 1 for KS, or cid for Vision-only)
    vids = [1, 2, 3]
    ei0 = np.zeros((16, 40), dtype=np.float32)
    ei0[5, 15] = -120.0
    ei0[6, 17] = -60.0
    ei0[7, 19] = -30.0
    ei1 = np.zeros((16, 40), dtype=np.float32)
    ei1[6, 15] = -100.0
    ei1[10, 18] = -45.0
    ei2 = np.zeros((16, 40), dtype=np.float32)  # degenerate all-zero EI
    dm.vision_eis = {
        vids[0]: SimpleNamespace(ei=ei0, ei_error=np.zeros_like(ei0), n_spikes=len(t0)),
        vids[1]: SimpleNamespace(ei=ei1, ei_error=np.zeros_like(ei1), n_spikes=len(t1)),
        vids[2]: SimpleNamespace(ei=ei2, ei_error=np.zeros_like(ei2), n_spikes=len(t2)),
    }

    h, w, nt = 16, 20, 20
    yy, xx = np.mgrid[0:h, 0:w]
    g0 = np.exp(-((xx - 10.0) ** 2 + (yy - 8.0) ** 2) / (2 * 2.0 ** 2))
    cube0 = np.zeros((h, w, nt), dtype=np.float32)
    cube0[:, :, 15] = g0 * 0.9
    cube0[:, :, 11] = -g0 * 0.35

    g1 = np.exp(-((xx - 5.0) ** 2 + (yy - 4.0) ** 2) / (2 * 1.8 ** 2))
    cube1 = np.zeros((h, w, nt), dtype=np.float32)
    cube1[:, :, 16] = -g1 * 0.8

    cube2 = np.full((h, w, nt), np.nan, dtype=np.float32)  # degenerate all-NaN STA
    dm.vision_stas = {
        vids[0]: SimpleNamespace(red=cube0, green=cube0, blue=cube0, refresh_time=16.67),
        vids[1]: SimpleNamespace(red=cube1, green=cube1, blue=cube1, refresh_time=16.67),
        vids[2]: SimpleNamespace(red=cube2, green=cube2, blue=cube2, refresh_time=16.67),
    }

    stafit0 = SimpleNamespace(
        center_x=10.5, center_y=8.5, std_x=2.0, std_y=2.0, rot=0.0
    )
    stafit1 = SimpleNamespace(
        center_x=5.5, center_y=4.5, std_x=1.8, std_y=1.8, rot=0.2
    )
    dm.vision_params = SimpleNamespace(
        runtimemovie_params=SimpleNamespace(width=w, height=h, pixelsPerStixelX=1.0),
        get_stafit_for_cell=lambda vid: {1: stafit0, 2: stafit1}.get(int(vid)),
        get_cell_ids=lambda: vids,
    )
    return dm


@pytest.fixture
def capture_exceptions(monkeypatch):
    """Fail the test if any unhandled exception fires inside a Qt slot."""
    caught = []

    def _hook(exc_type, exc_val, exc_tb):
        caught.append((exc_type, exc_val))

    monkeypatch.setattr("sys.excepthook", _hook)
    return caught


def test_e2e_welcome_empty_folder_and_theme_toggle(qtbot, tmp_path, capture_exceptions):
    """Startup before dataset load: theme toggle, population hook, and wrong folder."""
    mw = MainWindow()
    qtbot.addWidget(mw)
    try:
        mw.resize(1200, 800)
        mw.show()
        _pump()

        # Previously crashed with AttributeError: NoneType has no attribute selectedIndexes
        mw._draw_population_panel_initial()
        callbacks.on_cluster_selection_changed(mw)
        _pump()

        # Toggle Light <-> Dark on welcome screen
        mw.toggle_theme()
        _pump()
        mw.toggle_theme()
        _pump()

        # Opening an empty/wrong folder must not crash or raise unhandled exceptions
        empty_dir = tmp_path / "wrong_folder"
        empty_dir.mkdir()
        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            mw.load_directory(str(empty_dir))
            _pump(6)

        assert capture_exceptions == [], f"Unhandled exceptions: {capture_exceptions}"
    finally:
        mw.data_manager = None
        mw.close()
        mw.deleteLater()
        _pump()


def test_e2e_all_tabs_controls_degenerate_cell_and_themes(qtbot, tmp_path, capture_exceptions):
    """Load full synthetic Kilosort+Vision run and exercise all 11 tabs & controls."""
    mw = MainWindow()
    qtbot.addWidget(mw)
    try:
        mw.resize(1280, 820)
        mw.show()
        dm = _make_synthetic_dm(tmp_path, vision_only=False)
        mw.data_manager = dm

        callbacks.populate_tree_view(mw)
        mw.central_widget.setEnabled(True)
        mw.show_analysis_view()
        _pump()

        # Focus cell 0 and walk every single tab in tab_widget
        assert mw.focus_cluster(0)
        _pump()
        n_tabs = mw.analysis_tabs.count()
        assert n_tabs >= 10

        for idx in range(n_tabs):
            mw.analysis_tabs.setCurrentIndex(idx)
            _pump()

        # Exercise upgraded STA controls & verify full autoRange on initial draw
        sta_idx = mw.analysis_tabs.indexOf(mw.sta_panel)
        mw.analysis_tabs.setCurrentIndex(sta_idx)
        _pump()
        xr, yr = mw.sta_panel.rf_view.viewRange()
        assert xr[0] <= 0.0 and xr[1] >= 20.0
        assert yr[0] <= 0.0 and yr[1] >= 16.0
        for mode in ("Heatmap", "Space–time", "Stimulus"):
            mw.sta_panel.sta_mode_combo.setCurrentText(mode)
            _pump(2)
        for ch in ("R", "G", "B", "Dom"):
            mw.sta_panel.sta_channel_combo.setCurrentText(ch)
            _pump(1)
        for ell in ("2σ", "Off", "1σ"):
            mw.sta_panel.sta_ellipse_combo.setCurrentText(ell)
            _pump(1)
        mw.sta_panel.sta_zoom_rf_btn.setChecked(True)
        _pump(2)
        mw.sta_panel.sta_reset_view_btn.click()
        _pump(2)
        mw.sta_panel.next_sta_frame()
        mw.sta_panel.prev_sta_frame()
        mw.sta_panel.jump_to_peak_frame()
        _pump(2)

        # Exercise upgraded EI controls (single + multi-cluster + Axon + Max + Waveforms)
        ei_idx = mw.analysis_tabs.indexOf(mw.ei_panel)
        mw.analysis_tabs.setCurrentIndex(ei_idx)
        _pump()
        mw.ei_panel.max_proj_btn.setChecked(True)
        _pump(2)
        mw.ei_panel.max_proj_btn.setChecked(False)
        _pump(2)
        mw.ei_panel.next_frame_btn.click()
        mw.ei_panel.prev_frame_btn.click()
        mw.ei_panel.axon_btn.setChecked(True)
        _pump(2)
        mw.ei_panel.view_combo.setCurrentText("3D")
        _pump(2)
        mw.ei_panel.view_combo.setCurrentText("Waveform")
        _pump(2)
        mw.ei_panel.update_ei([0, 1])
        _pump(2)
        mw.ei_panel.shared_scale_btn.setChecked(False)
        _pump(2)
        mw.ei_panel.view_combo.setCurrentText("Heatmap")
        _pump(2)

        # Switch to degenerate cell 2 (1 spike, all-zero EI, all-NaN STA) across all tabs
        assert mw.focus_cluster(2)
        _pump()
        for idx in range(n_tabs):
            mw.analysis_tabs.setCurrentIndex(idx)
            _pump(2)

        # Back to cell 0: toggle Dark -> Light -> Dark and walk tabs
        assert mw.focus_cluster(0)
        _pump()
        mw.toggle_theme()
        _pump()
        for idx in (sta_idx, ei_idx, mw.analysis_tabs.indexOf(mw.raw_panel)):
            if idx >= 0:
                mw.analysis_tabs.setCurrentIndex(idx)
                _pump(2)
        mw.toggle_theme()
        _pump()

        # Table view <-> Tree view + search + "All" button (must preserve tree!)
        mw._switch_left_view(1)
        _pump()
        mw.cluster_search_bar.setText("0")
        _pump()
        mw.filter_all_btn.click()
        _pump()
        assert mw.cluster_search_bar.text() == ""
        assert mw.tree_model.rowCount() > 0
        mw._switch_left_view(0)
        _pump()

        assert capture_exceptions == [], f"Unhandled exceptions: {capture_exceptions}"
    finally:
        mw.data_manager = None
        mw.close()
        mw.deleteLater()
        _pump()


def test_e2e_vision_only_mode_and_save_results(qtbot, tmp_path, capture_exceptions):
    """Vision-only dataset: no templates/dat_path/KSLabel — tabs + save_results work."""
    mw = MainWindow()
    qtbot.addWidget(mw)
    try:
        mw.resize(1200, 800)
        mw.show()
        dm = _make_synthetic_dm(tmp_path, vision_only=True)
        mw.data_manager = dm

        callbacks.populate_tree_view(mw)
        mw.central_widget.setEnabled(True)
        mw.show_analysis_view()
        _pump()

        assert mw.focus_cluster(1)
        _pump()
        for panel in (
            mw.standard_plots_panel,
            mw.waveforms_panel,
            mw.sta_panel,
            mw.ei_panel,
            mw.types_panel,
        ):
            idx = mw.analysis_tabs.indexOf(panel)
            if idx >= 0:
                mw.analysis_tabs.setCurrentIndex(idx)
                _pump(2)

        # Save Results + Good filter in Vision-only mode (no KSLabel column)
        callbacks.apply_good_filter(mw)
        _pump(1)
        out_txt = tmp_path / "vision_export.txt"
        crit_msgs = []
        with (
            patch.object(QMessageBox, "information"),
            patch.object(QMessageBox, "warning"),
            patch.object(QMessageBox, "critical", side_effect=lambda *a: crit_msgs.append(a)),
        ):
            callbacks.save_results(mw, str(out_txt))
            _pump(2)
        assert crit_msgs == [], f"save_results failed: {crit_msgs}"
        assert out_txt.exists() and out_txt.stat().st_size > 0
        assert capture_exceptions == [], f"Unhandled exceptions: {capture_exceptions}"
    finally:
        mw.data_manager = None
        mw.close()
        mw.deleteLater()
        _pump()
