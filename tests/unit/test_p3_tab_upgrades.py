"""Regression tests for P3 flagship tab upgrades (EI, STA, Contrast, Grating, Welcome, RunPicker)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np


def test_ei_panel_has_upgraded_controls_and_in_place_heatmap_update(qtbot):
    """EI panel exposes Max Proj, steppers, speed, Axon toggle, and updates heatmap in-place."""
    from src.gui.panels.ei_panel import EIPanel
    from src.gui.theme import DARK_COLORS

    mw = SimpleNamespace(
        data_manager=SimpleNamespace(
            sampling_rate=20_000.0,
            channel_positions=np.column_stack([np.arange(10) * 60.0, np.zeros(10)]),
            vision_channel_positions=None,
            vision_eis=None,
            is_vision_only=False,
        ),
        get_current_colors=lambda: dict(DARK_COLORS),
        status_bar=MagicMock(),
    )
    panel = EIPanel(mw)
    qtbot.addWidget(panel)

    assert hasattr(panel, "axon_btn")
    assert hasattr(panel, "max_proj_btn")
    assert hasattr(panel, "prev_frame_btn")
    assert hasattr(panel, "next_frame_btn")
    assert hasattr(panel, "speed_combo")
    assert hasattr(panel, "shared_scale_btn")

    # Populate synthetic EI and verify in-place heatmap artist reuse on frame step
    ei = np.zeros((10, 40), dtype=np.float32)
    ei[3, 15] = -120.0
    ei[4, 17] = -60.0
    panel.current_ei_data = [ei]
    panel.current_cluster_ids = [1]
    panel.current_channels = np.array([3, 4, 5])
    panel.n_frames = 40
    panel._soma_frame = 15
    panel._anim_frame = 15
    panel._draw_heatmap_frame(15)
    assert panel._hm_state is not None
    bubbles_first = panel._hm_state["bubbles"]

    # Stepping to frame 17 reuses the exact EllipseCollection artist (no fig.clear!)
    panel._step_frame(2)
    assert panel._anim_frame == 17
    assert panel._hm_state["bubbles"] is bubbles_first
    assert "f17" in panel.frame_label.text()


def test_sta_panel_upgraded_controls_and_borrowed_sta(qtbot):
    """STA panel has Peak/FPS/Channel/Ellipse/Zoom controls and shows borrowed STAs."""
    from src.gui.panels.sta_panel import STAPanel
    from src.gui.theme import DARK_COLORS

    h, w, t = 12, 16, 20
    cube = np.zeros((h, w, t), dtype=np.float32)
    cube[6, 8, 15] = 0.8
    cube[6, 8, 11] = -0.3
    fake_sta = SimpleNamespace(red=cube, green=cube, blue=cube, refresh_time=16.67)

    bridge = SimpleNamespace(
        has_sta=lambda vid: True,
        get_sta=lambda vid: fake_sta,
        get_stafit=lambda vid: None,
        pick=lambda vid, kind: SimpleNamespace(ref_run_path="/exp/data001"),
    )
    dm = SimpleNamespace(
        vision_stas=None,
        vision_params=None,
        reference_bridge=bridge,
        get_vision_id_for_cluster=lambda cid: int(cid) + 1,
        vision_sort_check=lambda: None,
    )
    mw = SimpleNamespace(
        data_manager=dm,
        get_current_colors=lambda: dict(DARK_COLORS),
        _get_selected_cluster_id=lambda: 5,
        status_bar=MagicMock(),
        current_sta_view="rf",
    )
    panel = STAPanel(mw)
    qtbot.addWidget(panel)

    assert hasattr(panel, "sta_peak_button")
    assert hasattr(panel, "sta_fps_combo")
    assert hasattr(panel, "sta_channel_combo")
    assert hasattr(panel, "sta_ellipse_combo")
    assert hasattr(panel, "sta_zoom_rf_btn")
    assert hasattr(panel, "sta_reset_view_btn")

    panel.update_view(5)
    assert panel.current_sta_data is fake_sta
    assert not panel.borrow_note.isHidden()
    assert "data001" in panel.borrow_note.text()
    assert panel.current_frame_index == 15
    xr, yr = panel.rf_view.viewRange()
    assert xr[0] <= 0.0 and xr[1] >= w
    assert yr[0] <= 0.0 and yr[1] >= h

    # Next frame does not double-render and updates label cleanly
    panel.next_sta_frame()
    assert panel.current_frame_index == 16
    assert "f17/20" in panel.sta_frame_label.text()
    panel.jump_to_peak_frame()
    assert panel.current_frame_index == 15


def test_run_picker_does_not_skip_dotted_sorter_dirs(tmp_path):
    """RunPicker must discover runs inside folders with dots like kilosort2.5."""
    from src.gui.panels.run_picker import list_runs

    run_dir = tmp_path / "kilosort2.5" / "data003"
    run_dir.mkdir(parents=True)
    (run_dir / "data003.ei").write_bytes(b"")
    (run_dir / "data003.sta").write_bytes(b"")

    runs = list_runs(tmp_path)
    assert any(r.name == "kilosort2.5/data003" or "data003" in r.name for r in runs)


def test_welcome_panel_has_scroll_area_and_open_vision_button(qtbot):
    from qtpy.QtWidgets import QScrollArea
    from src.gui.panels.welcome_panel import WelcomePanel

    from src.gui.theme import DARK_COLORS

    mw = SimpleNamespace(
        load_directory=MagicMock(),
        load_vision_directory=MagicMock(),
        get_current_colors=lambda: dict(DARK_COLORS),
    )
    wp = WelcomePanel(mw, recent=[])
    qtbot.addWidget(wp)
    assert wp.findChild(QScrollArea) is not None
    assert hasattr(wp, "open_vision_btn")
    wp.open_vision_btn.click()
    mw.load_vision_directory.assert_called_once()
