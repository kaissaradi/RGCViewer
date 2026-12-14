"""StandardPlotsPanel spatial template auto-scaling on cluster scroll."""

from types import SimpleNamespace
import numpy as np
import pytest
from qtpy.QtWidgets import QApplication

from src.gui.panels.standard_plots_panel import StandardPlotsPanel
from src.gui.theme import DARK_COLORS


def _make_panel(qtbot):
    """Create a StandardPlotsPanel with 3 clusters at widely separated electrodes."""
    n_ch = 16
    n_t = 61
    # Spread electrodes across a large [-800, 800] x [-600, 600] array.
    xs = np.linspace(-800.0, 800.0, 4)
    ys = np.linspace(-600.0, 600.0, 4)
    gx, gy = np.meshgrid(xs, ys)
    channel_positions = np.column_stack([gx.ravel(), gy.ravel()])

    # 3 clusters whose dominant channels sit at opposite corners and the middle.
    templates = np.zeros((3, n_t, n_ch), dtype=np.float32)
    wave = np.sin(np.linspace(0, 2 * np.pi, n_t)).astype(np.float32) * 100.0
    # Cluster 0: bottom-left (ch 0, 1, 4)
    templates[0, :, 0] = wave
    templates[0, :, 1] = wave * 0.6
    templates[0, :, 4] = wave * 0.4
    # Cluster 1: top-right (ch 15, 14, 11)
    templates[1, :, 15] = wave
    templates[1, :, 14] = wave * 0.5
    templates[1, :, 11] = wave * 0.3
    # Cluster 2: center (ch 5, 6, 9)
    templates[2, :, 5] = wave
    templates[2, :, 6] = wave * 0.7
    templates[2, :, 9] = wave * 0.5

    cached_data = {
        "acg_time_lags": np.arange(-50, 51, dtype=float),
        "acg_norm": np.ones(101, dtype=float),
        "fr_bin_centers": np.linspace(0.5, 9.5, 10),
        "fr_rate": np.full(10, 5.0),
    }

    class FakeDM:
        generation = 1
        sampling_rate = 20000.0
        stimulus_manifest = []
        kilosort_dir = SimpleNamespace(parent=SimpleNamespace(name="data000"))
        spike_times = np.arange(0, 200000, 2000, dtype=np.int64)

        def __init__(self):
            self.templates = templates
            self.channel_positions = channel_positions
            self.return_cache = True

        def get_cluster_mean_amplitude(self, cid, method="mean"):
            return 100.0

        def try_get_standard_plot_data(self, cid):
            return cached_data if self.return_cache else None

        def get_cluster_spikes(self, cid):
            return self.spike_times

        def get_cluster_spike_amplitudes(self, cid):
            return np.full(len(self.spike_times), 100.0)

        def get_refractory_period(self):
            return 1.0

    dm = FakeDM()
    mw = SimpleNamespace(
        data_manager=dm,
        get_current_colors=lambda: DARK_COLORS,
        _get_selected_cluster_id=lambda: 0,
        similarity_panel=None,
        standard_plots_worker=None,
    )
    panel = StandardPlotsPanel(mw)
    panel.resize(900, 700)
    panel.show()
    qtbot.addWidget(panel)
    QApplication.processEvents()
    return panel, dm


def _assert_channel_waveform_in_view(panel, pos, ch_indices, x_scale=1.5):
    QApplication.processEvents()
    xr, yr = panel.grid_plot.viewRange()
    for ch in ch_indices:
        cx, cy = pos[ch]
        wx0, wx1 = cx * x_scale - 10.0, cx * x_scale + 10.0
        wy0, wy1 = cy - 10.0, cy + 10.0
        assert xr[0] <= wx0 and xr[1] >= wx1, (
            f"Channel {ch} x=[{wx0}, {wx1}] outside viewRange x={xr}"
        )
        assert yr[0] <= wy0 and yr[1] >= wy1, (
            f"Channel {ch} y=[{wy0}, {wy1}] outside viewRange y={yr}"
        )


def test_main_channel_autoscales_on_every_scroll(qtbot):
    panel, dm = _make_panel(qtbot)
    panel.channel_mode_combo.setCurrentText("Main Channel")

    for cid, main_ch in [(0, 0), (1, 15), (2, 5), (0, 0)]:
        panel.update_all(cid)
        _assert_channel_waveform_in_view(panel, dm.channel_positions, [main_ch])


def test_main_channel_autoscales_after_manual_pan_or_zoom(qtbot):
    panel, dm = _make_panel(qtbot)
    panel.channel_mode_combo.setCurrentText("Main Channel")
    panel.update_all(0)

    # Simulate user panning/zooming far away, then scrolling to another cluster.
    panel.grid_plot.setXRange(5000.0, 5020.0, padding=0)
    panel.grid_plot.setYRange(5000.0, 5020.0, padding=0)
    panel.update_all(1)
    _assert_channel_waveform_in_view(panel, dm.channel_positions, [15])


def test_top_channels_autoscales_on_every_scroll(qtbot):
    panel, dm = _make_panel(qtbot)
    panel.channel_mode_combo.setCurrentText("Top Channels")

    for cid, top_chs in [(0, [0, 1, 4]), (1, [15, 14, 11]), (2, [5, 6, 9])]:
        panel.update_all(cid)
        _assert_channel_waveform_in_view(panel, dm.channel_positions, top_chs)


def test_whole_array_preserves_bounds_and_switching_back_autoscales(qtbot):
    panel, dm = _make_panel(qtbot)

    # Whole Array should frame the entire array (even on a cache miss).
    dm.return_cache = False
    panel.channel_mode_combo.setCurrentText("Whole Array")
    panel.update_all(0)
    QApplication.processEvents()
    xr_whole, yr_whole = panel.grid_plot.viewRange()
    assert xr_whole[1] - xr_whole[0] > 2000.0
    assert yr_whole[1] - yr_whole[0] > 1200.0

    # Switching back to Main Channel must zoom tightly onto the waveform again.
    dm.return_cache = True
    panel.channel_mode_combo.setCurrentText("Main Channel")
    panel.update_all(1)
    _assert_channel_waveform_in_view(panel, dm.channel_positions, [15])
    xr_main, _ = panel.grid_plot.viewRange()
    assert xr_main[1] - xr_main[0] < 200.0
