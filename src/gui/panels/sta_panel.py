"""
STA Panel — spike-triggered average viewer for Encore.

Layout
──────
  Toolbar  (frame nav | animation controls | display mode)
  ┌──────────────────────────┬─────────────────┐
  │  RF canvas (pyqtgraph)   │ Temporal filter  │  ~70% height
  └──────────────────────────┴─────────────────┘
  ┌──────────────────────────────────────────────┐
  │  Metrics strip (fixed-height pill bar)        │  ~90px
  └──────────────────────────────────────────────┘

Display modes
─────────────
  Stimulus    RGB frame as the stimulus looked. Zero maps to mid-gray.
  Heatmap     Dominant channel, signed, diverging colormap with a colorbar.
  Space–time  Dominant channel, one row (x–t) and one column (y–t) through
              the RF centre, against time before the spike.

Every mode uses ONE symmetric scale for the whole movie (±max|STA|), never a
per-frame min/max. Vision STAs are zero-mean, so a per-frame stretch moved
"gray" between frames and blew pure-noise frames up to full contrast.
"""

import logging

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QRectF, Qt, QTimer
from qtpy.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QSlider, QSplitter, QStackedWidget, QVBoxLayout,
    QWidget,
)

from ...analysis import analysis_core
from ...analysis import rf_geometry
from ...analysis.vision_sort_check import describe as describe_sort_check
from ..widgets.widgets import MplCanvas

logger = logging.getLogger(__name__)

# "No STA passed" for _load_sta_data; None means a read that failed.
_UNSET = object()

# Matplotlib channel colours — consistent everywhere in this file
_CH_COLORS = ['#e05555', '#55c155', '#5588e0']   # R, G, B (softer than pure)
_CH_NAMES  = ['Red', 'Green', 'Blue']

# Display modes, in combo order.
_MODE_STIMULUS  = "Stimulus"
_MODE_HEATMAP   = "Heatmap"
_MODE_SPACETIME = "Space–time"
_MODES = [_MODE_STIMULUS, _MODE_HEATMAP, _MODE_SPACETIME]


class _ComboBoxNoWheel(QComboBox):
    """QComboBox that ignores accidental mouse-wheel scrolling."""

    def wheelEvent(self, event):
        event.ignore()


def stimulus_frame(cube_frame: np.ndarray, absmax: float) -> np.ndarray:
    """Map a signed (H, W, 3) STA frame to [0, 1] display values.

    Zero goes to 0.5 (mid-gray). ``absmax`` is the peak |value| of the whole
    movie, so every frame shares one scale and a noise frame stays near gray.
    """
    if not absmax or not np.isfinite(absmax):
        return np.full(cube_frame.shape, 0.5, dtype=np.float32)
    out = 0.5 + 0.5 * (cube_frame.astype(np.float32) / absmax)
    return np.clip(out, 0.0, 1.0)


def space_time_slices(channel: np.ndarray, row: int, col: int):
    """Return (x–t, y–t) slices of a (H, W, T) channel through (row, col).

    x–t has shape (T, W): time along axis 0, column along axis 1.
    y–t has shape (T, H): time along axis 0, row along axis 1.
    Both are laid out for pyqtgraph ImageItem, which reads axis 0 as x.
    """
    h, w, _ = channel.shape
    row = int(np.clip(row, 0, h - 1))
    col = int(np.clip(col, 0, w - 1))
    return channel[row, :, :].T, channel[:, col, :].T


# ──────────────────────────────────────────────────────────────────────────────
# Metrics pill bar
# ──────────────────────────────────────────────────────────────────────────────

class _MetricsBar(QWidget):
    """
    Fixed-height horizontal bar of metric pills arranged in two labelled groups.

    Each pill is a pair of QLabels: a dim 'name' label and a bright 'value'
    label, painted inside a lightly rounded container frame.  No scrollbar
    ever appears — the 10 metrics fit comfortably at any reasonable width.
    """

    # Ordered display spec: (key_in_metrics_dict, short_display_name)
    _TEMPORAL_FIELDS = [
        ("Polarity",        ""),          # special — coloured badge
        ("Peak (ms)",       "Peak"),
        ("Time-to-Zero",    "t₀"),
        ("FWHM (ms)",       "FWHM"),
        ("Biphasic Index",  "BI"),
        ("SNR",             "SNR"),
    ]
    _SPATIAL_FIELDS = [
        ("RF σx (stix)",    "σx"),
        ("RF σy (stix)",    "σy"),
        ("RF Area (stix²)", "Area"),
        ("Orientation (°)", "θ"),
        ("Ellipticity",     "ε"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(88)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(8)

        self._val_labels: dict[str, QLabel] = {}

        for group_name, fields in [("Temporal", self._TEMPORAL_FIELDS),
                                    ("Spatial",  self._SPATIAL_FIELDS)]:
            group = self._make_group(group_name, fields)
            outer.addWidget(group, 1)

    # ── construction helpers ──────────────────────────────────────────────────

    def _make_group(self, title: str, fields: list) -> QFrame:
        frame = QFrame()
        frame.setObjectName("metricsGroup")
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(6, 2, 6, 2)
        vbox.setSpacing(2)

        title_lbl = QLabel(title.upper())
        title_lbl.setObjectName("metricsGroupTitle")
        vbox.addWidget(title_lbl)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(4)
        for key, short_name in fields:
            pill = self._make_pill(key, short_name)
            pills_row.addWidget(pill)
        pills_row.addStretch()
        vbox.addLayout(pills_row)

        return frame

    def _make_pill(self, key: str, short_name: str) -> QFrame:
        pill = QFrame()
        pill.setObjectName("metricsPill")
        pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        row = QHBoxLayout(pill)
        row.setContentsMargins(7, 3, 7, 3)
        row.setSpacing(4)

        if short_name:                        # normal pill: "FWHM  20.7ms"
            name_lbl = QLabel(short_name)
            name_lbl.setObjectName("pillName")
            row.addWidget(name_lbl)

        val_lbl = QLabel("—")
        val_lbl.setObjectName("pillValue" if short_name else "pillPolarity")
        row.addWidget(val_lbl)

        self._val_labels[key] = val_lbl
        return pill

    # ── public API ────────────────────────────────────────────────────────────

    def update_metrics(self, metrics: dict | None):
        """Populate pills from the metrics dict returned by compute_sta_metrics."""
        if not metrics:
            for lbl in self._val_labels.values():
                lbl.setText("—")
                lbl.setStyleSheet("")
            return

        for key, lbl in self._val_labels.items():
            val = metrics.get(key, "—")

            if key == "Polarity":
                is_off = (val == "OFF")
                color  = "#d95f5f" if is_off else "#5fc45f"
                lbl.setText(val)
                lbl.setStyleSheet(
                    f"color: {color}; font-weight: 700; font-size: 12px;"
                )
            else:
                lbl.setText(str(val))
                lbl.setStyleSheet("")

    def apply_theme(self, colors: dict):
        bg      = colors.get('bg_surface',     '#1e1e1e')
        bg_pill = colors.get('bg_panel',        '#252525')
        border  = colors.get('border_subtle',   '#333333')
        dim     = colors.get('text_secondary',  '#888888')
        bright  = colors.get('text_primary',    '#dddddd')

        self.setStyleSheet(f"""
            QFrame#metricsGroup {{
                background: {bg};
                border: 1px solid {border};
                border-radius: 4px;
            }}
            QLabel#metricsGroupTitle {{
                color: {dim};
                font-size: 9px;
                font-weight: 600;
                letter-spacing: 1px;
            }}
            QFrame#metricsPill {{
                background: {bg_pill};
                border: 1px solid {border};
                border-radius: 3px;
            }}
            QLabel#pillName {{
                color: {dim};
                font-size: 10px;
            }}
            QLabel#pillValue {{
                color: {bright};
                font-size: 11px;
                font-weight: 600;
            }}
            QLabel#pillPolarity {{
                font-size: 12px;
                font-weight: 700;
            }}
        """)


# ──────────────────────────────────────────────────────────────────────────────
# Main panel
# ──────────────────────────────────────────────────────────────────────────────

class STAPanel(QWidget):
    """
    Three-zone STA viewer:
      • RF canvas (pyqtgraph) — left, full height of upper zone
      • Temporal filter plot (matplotlib) — right, full height of upper zone
      • Metrics bar (_MetricsBar) — bottom strip, fixed height
    """

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window

        # ── animation state ───────────────────────────────────────────────────
        self.current_frame_index    = 0
        self.total_sta_frames       = 0
        self.current_sta_data       = None
        self.current_sta_cluster_id = None
        self.current_stafit         = None
        self._rf_params_table       = None
        self.sta_animation_timer    = None

        # ── display state ─────────────────────────────────────────────────────
        self._display_mode  = _MODE_STIMULUS
        self._absmax_all    = 0.0     # peak |STA| over all channels and frames
        self._absmax_dom    = 0.0     # peak |STA| of the dominant channel
        self._dom_idx       = 2       # 0/1/2 = R/G/B; B/W runs duplicate into all
        self._channel_override = None # None = Dominant, else 0/1/2 (R/G/B)
        self._ellipse_mode  = "1σ"    # "1σ" | "2σ" | "Off"
        self._zoom_rf       = False
        self._peak_frame    = 0
        self._last_sta_shape = None
        self._slice_rc      = None    # (row, col) the space–time slices go through
        self._slice_source  = ""      # "fit centre" | "peak pixel" | "clicked"
        self._tf_cursor_line = None   # vertical current-frame cursor on temporal filter
        self._borrowed_run_name = None

        # ── cached metrics (set by _load_sta_data, read by all draw methods) ─
        self._current_metrics: dict | None = None

        # ── background STA read (PLAN.md Q5) ─────────────────────────────────
        self._sta_inflight = None    # (cluster_id, vision_id, dm) being read
        self._sta_wanted = None      # latest request while a read runs
        self._sta_signals = None     # keeps the BackgroundCall signals alive

        self._setup_ui()

        # Sync button text with initial view state
        if getattr(main_window, 'current_sta_view', 'rf') == 'animation':
            self.sta_animation_button.setText("⏸  Pause")

    # ──────────────────────────────────────────────────────────────────────────
    # UI construction
    # ──────────────────────────────────────────────────────────────────────────

    def _setup_ui(self):
        colors = self.main_window.get_current_colors()
        root   = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addLayout(self._build_toolbar(colors), 0)
        # Shown when displaying a borrowed STA from File ▸ Match Runs
        self.borrow_note = QLabel("")
        self.borrow_note.setWordWrap(True)
        self.borrow_note.setStyleSheet(
            f"color: {colors.get('text_secondary', '#888')};"
            f"background: {colors.get('bg_elevated', 'transparent')};"
            "padding: 3px 8px; font-size: 11px;"
        )
        self.borrow_note.hide()
        root.addWidget(self.borrow_note, 0)

        # Shown when the .sta looks made from another sort (PLAN.md Q32):
        # the STA drawn is then probably another cell's.
        self.sort_warning = QLabel(
            "⚠ These STAs may belong to other cells: the Vision files do not "
            "match this sort (see the status bar).")
        self.sort_warning.setWordWrap(True)
        self.sort_warning.setStyleSheet(
            f"color: {colors.get('status_mua_text', '#8A6500')};"
            f"background: {colors.get('status_mua_bg', 'transparent')};"
            "padding: 3px 8px; font-size: 11px;")
        self.sort_warning.hide()
        root.addWidget(self.sort_warning, 0)
        root.addWidget(self._build_main_splitter(colors), 1)
        root.addWidget(self._build_metrics_bar(colors), 0)

    # ── toolbar ───────────────────────────────────────────────────────────────

    def _build_toolbar(self, colors) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 3, 4, 3)
        bar.setSpacing(5)

        # Frame navigation
        self.sta_frame_prev_button = QPushButton("‹")
        self.sta_frame_prev_button.setFixedWidth(26)
        self.sta_frame_prev_button.setToolTip("Previous frame (←)")

        self.sta_frame_slider = QSlider(Qt.Horizontal)
        self.sta_frame_slider.setFixedWidth(150)
        self.sta_frame_slider.setMaximumHeight(22)
        self.sta_frame_slider.setToolTip("Scrub STA frames")

        self.sta_frame_next_button = QPushButton("›")
        self.sta_frame_next_button.setFixedWidth(26)
        self.sta_frame_next_button.setToolTip("Next frame (→)")

        self.sta_peak_button = QPushButton("Peak")
        self.sta_peak_button.setFixedWidth(44)
        self.sta_peak_button.setToolTip("Jump to peak-energy frame")

        self.sta_frame_label = QLabel("—")
        self.sta_frame_label.setMinimumWidth(92)
        self.sta_frame_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.sta_frame_label.setStyleSheet(
            f"color: {colors.get('text_secondary','#888')}; font-size: 10px;"
        )

        bar.addWidget(self.sta_frame_prev_button)
        bar.addWidget(self.sta_frame_slider)
        bar.addWidget(self.sta_frame_next_button)
        bar.addWidget(self.sta_peak_button)
        bar.addWidget(self.sta_frame_label)

        # Separator
        self._sep1 = QFrame()
        self._sep1.setFrameShape(QFrame.VLine)
        self._sep1.setStyleSheet(f"color: {colors.get('border_subtle','#333')};")
        bar.addWidget(self._sep1)

        # Animation controls
        self.sta_animation_button      = QPushButton("▶  Play")
        self.sta_animation_stop_button = QPushButton("■  Stop")
        self.sta_animation_button.setFixedWidth(74)
        self.sta_animation_stop_button.setFixedWidth(64)

        self.sta_fps_combo = _ComboBoxNoWheel()
        self.sta_fps_combo.addItems(["5 fps", "10 fps", "20 fps"])
        self.sta_fps_combo.setCurrentText("10 fps")
        self.sta_fps_combo.setFixedWidth(62)
        self.sta_fps_combo.setToolTip("Animation frame rate")
        self.sta_fps_combo.currentTextChanged.connect(self._on_fps_changed)

        bar.addWidget(self.sta_animation_button)
        bar.addWidget(self.sta_animation_stop_button)
        bar.addWidget(self.sta_fps_combo)

        self._sep2 = QFrame()
        self._sep2.setFrameShape(QFrame.VLine)
        self._sep2.setStyleSheet(f"color: {colors.get('border_subtle','#333')};")
        bar.addWidget(self._sep2)

        self.sta_mode_combo = _ComboBoxNoWheel()
        self.sta_mode_combo.addItems(_MODES)
        self.sta_mode_combo.setToolTip(
            "Stimulus: the frame as shown on the monitor (0 = gray).\n"
            "Heatmap: signed channel with diverging colormap.\n"
            "Space–time: x–t and y–t slices through the RF crosshair."
        )
        self.sta_mode_combo.currentTextChanged.connect(self._on_mode_changed)
        bar.addWidget(self.sta_mode_combo)

        self.sta_channel_combo = _ComboBoxNoWheel()
        self.sta_channel_combo.addItems(["Dom", "R", "G", "B"])
        self.sta_channel_combo.setFixedWidth(56)
        self.sta_channel_combo.setToolTip("Channel shown in Heatmap & Space–time modes")
        self.sta_channel_combo.currentTextChanged.connect(self._on_channel_changed)
        bar.addWidget(self.sta_channel_combo)

        self.sta_ellipse_combo = _ComboBoxNoWheel()
        self.sta_ellipse_combo.addItems(["1σ", "2σ", "Off"])
        self.sta_ellipse_combo.setFixedWidth(52)
        self.sta_ellipse_combo.setToolTip("RF Gaussian contour level")
        self.sta_ellipse_combo.currentTextChanged.connect(self._on_ellipse_mode_changed)
        bar.addWidget(self.sta_ellipse_combo)

        self.sta_zoom_rf_btn = QPushButton("Zoom RF")
        self.sta_zoom_rf_btn.setCheckable(True)
        self.sta_zoom_rf_btn.setChecked(False)
        self.sta_zoom_rf_btn.setToolTip("Crop view to ±5σ around the RF centre")
        self.sta_zoom_rf_btn.toggled.connect(self._on_zoom_rf_toggled)
        bar.addWidget(self.sta_zoom_rf_btn)

        self.sta_reset_view_btn = QPushButton("↺")
        self.sta_reset_view_btn.setFixedWidth(26)
        self.sta_reset_view_btn.setToolTip("Reset RF zoom to full stimulus grid")
        self.sta_reset_view_btn.clicked.connect(self._reset_rf_view)
        bar.addWidget(self.sta_reset_view_btn)

        bar.addStretch()

        # Wire signals
        self.sta_frame_prev_button.clicked.connect(self.prev_sta_frame)
        self.sta_frame_next_button.clicked.connect(self.next_sta_frame)
        self.sta_peak_button.clicked.connect(self.jump_to_peak_frame)
        self.sta_frame_slider.valueChanged.connect(self.update_sta_frame_manual)
        self.sta_animation_button.clicked.connect(self.toggle_animation)
        self.sta_animation_stop_button.clicked.connect(self.stop_animation)

        return bar

    # ── upper splitter (RF | temporal filter) ─────────────────────────────────

    def _build_main_splitter(self, colors) -> QSplitter:
        self.main_splitter = QSplitter(Qt.Horizontal)

        # ── RF canvas (pyqtgraph) ─────────────────────────────────────────────
        self.rf_canvas = pg.GraphicsLayoutWidget()
        self.rf_canvas.setBackground(colors.get('bg_panel', '#1a1a1a'))
        self.rf_canvas.setToolTip("STA receptive field  —  click Play to animate")

        self.rf_view = self.rf_canvas.addViewBox()
        self.rf_view.setAspectLocked(True)
        self.rf_view.invertY(True)

        self._pg_image_item = pg.ImageItem()
        self.rf_view.addItem(self._pg_image_item)

        # Gaussian ellipse outline
        self.rf_ellipse_item = pg.PlotCurveItem(
            pen=pg.mkPen(colors.get('text_primary', '#ddd'), width=1.5,
                         style=Qt.DashLine)
        )
        self.rf_view.addItem(self.rf_ellipse_item)

        # Gaussian centre dot (theme-safe plot_peak)
        self.rf_center_item = pg.ScatterPlotItem(
            size=7,
            pen=pg.mkPen(None),
            brush=pg.mkBrush(colors.get('plot_peak', '#E9B520')),
        )
        self.rf_view.addItem(self.rf_center_item)

        # Interactive slice crosshair (updated when clicking any stixel)
        ch_pen = pg.mkPen(colors.get('plot_highlight', '#4A82D6'), width=0.9, style=Qt.DotLine)
        self._rf_crosshair_h = pg.InfiniteLine(angle=0, movable=False, pen=ch_pen)
        self._rf_crosshair_v = pg.InfiniteLine(angle=90, movable=False, pen=ch_pen)
        self._rf_crosshair_h.hide()
        self._rf_crosshair_v.hide()
        self.rf_view.addItem(self._rf_crosshair_h, ignoreBounds=True)
        self.rf_view.addItem(self._rf_crosshair_v, ignoreBounds=True)
        self.rf_canvas.scene().sigMouseClicked.connect(self._on_rf_scene_clicked)

        # Colorbar for the signed Heatmap mode. Deliberately not linked to the
        # ImageItem: a linked bar owns the image's levels and LUT, which would
        # fight the RGB Stimulus mode.
        self._cmap = pg.colormap.get('CET-D1')
        self.rf_colorbar = self._make_colorbar(colors)
        self.rf_canvas.addItem(self.rf_colorbar, row=0, col=1)
        self.rf_colorbar.hide()

        # ── Space–time canvas (swapped in for the RF canvas) ──────────────────
        self.st_canvas = pg.GraphicsLayoutWidget()
        self.st_canvas.setBackground(colors.get('bg_panel', '#1a1a1a'))
        self._xt_plot = self.st_canvas.addPlot(row=0, col=0)
        self._yt_plot = self.st_canvas.addPlot(row=1, col=0)
        self._yt_plot.invertY(True)            # row 0 at the top, as in the RF view
        self._yt_plot.setXLink(self._xt_plot)
        self._xt_image = pg.ImageItem()
        self._yt_image = pg.ImageItem()
        self._xt_cursor = pg.InfiniteLine(angle=90, movable=False)
        self._yt_cursor = pg.InfiniteLine(angle=90, movable=False)
        for plot, img, cursor, axis_name in (
            (self._xt_plot, self._xt_image, self._xt_cursor, "x"),
            (self._yt_plot, self._yt_image, self._yt_cursor, "y"),
        ):
            plot.addItem(img)
            plot.addItem(cursor)
            plot.setMenuEnabled(False)
            plot.setLabel('left', f"{axis_name} (stixel)")
            plot.setLabel('bottom', "Time before spike (ms)")
        self.st_colorbar = self._make_colorbar(colors)
        self.st_canvas.addItem(self.st_colorbar, row=0, col=1, rowspan=2)
        self._style_st_plots(colors)

        self.image_stack = QStackedWidget()
        self.image_stack.addWidget(self.rf_canvas)   # index 0
        self.image_stack.addWidget(self.st_canvas)   # index 1

        # ── Temporal filter (matplotlib) ──────────────────────────────────────
        self.temporal_filter_canvas = MplCanvas(self, width=4, height=5, dpi=110)
        self.temporal_filter_canvas.fig.canvas.mpl_connect(
            "button_press_event", self._on_temporal_filter_clicked
        )
        self._draw_temporal_placeholder(colors)

        from ..widgets.widgets import make_nav_toolbar

        temporal_col = QWidget()
        temporal_layout = QVBoxLayout(temporal_col)
        temporal_layout.setContentsMargins(0, 0, 0, 0)
        temporal_layout.setSpacing(0)
        temporal_layout.addWidget(self.temporal_filter_canvas, stretch=1)
        self.temporal_toolbar = make_nav_toolbar(self.temporal_filter_canvas, temporal_col)
        temporal_layout.addWidget(self.temporal_toolbar)

        self.main_splitter.addWidget(self.image_stack)
        self.main_splitter.addWidget(temporal_col)
        self.main_splitter.setSizes([580, 320])
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)

        return self.main_splitter

    # ── metrics bar ───────────────────────────────────────────────────────────

    def _build_metrics_bar(self, colors) -> _MetricsBar:
        self.metrics_bar = _MetricsBar(self)
        self.metrics_bar.apply_theme(colors)
        return self.metrics_bar

    # ──────────────────────────────────────────────────────────────────────────
    # Theme
    # ──────────────────────────────────────────────────────────────────────────

    def _make_colorbar(self, colors):
        bar = pg.ColorBarItem(
            values=(-1.0, 1.0), colorMap=self._cmap, interactive=False,
            width=14, colorMapMenu=False,
        )
        self._style_colorbar(bar, colors)
        return bar

    @staticmethod
    def _style_colorbar(bar, colors):
        text = colors.get('text_secondary', '#888')
        axis = bar.getAxis('right')
        axis.setTextPen(text)
        axis.setPen(text)

    def _style_st_plots(self, colors):
        text = colors.get('text_secondary', '#888')
        for plot in (self._xt_plot, self._yt_plot):
            for side in ('left', 'bottom'):
                axis = plot.getAxis(side)
                axis.setTextPen(text)
                axis.setPen(text)
            plot.titleLabel.setAttr('color', text)
        pen = pg.mkPen(colors.get('text_primary', '#ddd'), width=1, style=Qt.DashLine)
        self._xt_cursor.setPen(pen)
        self._yt_cursor.setPen(pen)

    def restyle_plots(self, colors):
        self.rf_canvas.setBackground(colors.get('bg_panel', '#1a1a1a'))
        self.st_canvas.setBackground(colors.get('bg_panel', '#1a1a1a'))
        self._style_colorbar(self.rf_colorbar, colors)
        self._style_colorbar(self.st_colorbar, colors)
        self._style_st_plots(colors)
        self.rf_ellipse_item.setPen(
            pg.mkPen(colors.get('text_primary', '#ddd'), width=1.5,
                     style=Qt.DashLine)
        )
        self.rf_center_item.setBrush(pg.mkBrush(colors.get('plot_peak', '#E9B520')))
        ch_pen = pg.mkPen(colors.get('plot_highlight', '#4A82D6'), width=0.9, style=Qt.DotLine)
        self._rf_crosshair_h.setPen(ch_pen)
        self._rf_crosshair_v.setPen(ch_pen)
        self.sta_frame_label.setStyleSheet(
            f"color: {colors.get('text_secondary', '#888')}; font-size: 10px;"
        )
        self.sort_warning.setStyleSheet(
            f"color: {colors.get('status_mua_text', '#8A6500')};"
            f"background: {colors.get('status_mua_bg', 'transparent')};"
            "padding: 3px 8px; font-size: 11px;"
        )
        self.borrow_note.setStyleSheet(
            f"color: {colors.get('text_secondary', '#888')};"
            f"background: {colors.get('bg_elevated', 'transparent')};"
            "padding: 3px 8px; font-size: 11px;"
        )
        for sep in (getattr(self, "_sep1", None), getattr(self, "_sep2", None)):
            if sep is not None:
                sep.setStyleSheet(f"color: {colors.get('border_subtle', '#333')};")
        self.temporal_filter_canvas.restyle(colors)
        self.metrics_bar.apply_theme(colors)

        # Redraw in-place without resetting the currently scrubbed frame
        if self.current_sta_data is not None:
            self._draw_temporal_filter()
            self._update_pg_image()
        else:
            self._draw_temporal_placeholder(colors)

    # ──────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ──────────────────────────────────────────────────────────────────────────

    def update_view(self, cluster_id: int):
        """
        Full refresh for a new cell selection.  Loads data once, then
        dispatches to the three draw methods.
        """
        dm = getattr(self.main_window, 'data_manager', None)
        logger.debug(
            "update_view(cluster_id=%d): dm=%s",
            cluster_id,
            "None" if dm is None else "ok",
        )

        if dm is None:
            self._clear_all()
            return

        vision_id = dm.get_vision_id_for_cluster(cluster_id)
        logger.debug("get_vision_id_for_cluster(%d) -> %s", cluster_id, vision_id)

        # Native STA first; if absent, check borrowed STA from File ▸ Match Runs
        has_native = bool(dm.vision_stas) and (vision_id in dm.vision_stas)
        if not has_native:
            self._sta_wanted = None
            bridge = getattr(dm, "reference_bridge", None)
            if bridge is not None and bridge.has_sta(vision_id):
                sta_data = bridge.get_sta(vision_id)
                if sta_data is not None and getattr(sta_data, "red", None) is not None:
                    b_run = None
                    pick = getattr(bridge, "pick", None)
                    sub = pick(vision_id, "sta") if callable(pick) else bridge
                    if sub is not None and getattr(sub, "ref_run_path", None):
                        from pathlib import Path
                        b_run = Path(str(sub.ref_run_path)).name
                    self._borrowed_run_name = b_run or "matched run"
                    self.borrow_note.setText(
                        f"Borrowed STA from {self._borrowed_run_name} (File ▸ Match Runs)"
                    )
                    self.borrow_note.show()
                    self.sort_warning.hide()
                    stafit = bridge.get_stafit(vision_id)
                    self._show_sta(cluster_id, vision_id, dm, sta_data, stafit_override=stafit)
                    return
            self._borrowed_run_name = None
            self.borrow_note.hide()
            self._clear_all()
            return

        self._borrowed_run_name = None
        self.borrow_note.hide()
        self._sync_sort_warning(dm)

        # A cold read over the network can take seconds (PLAN.md Q5): draw a
        # RAM hit now, read a miss in the background.
        stas = dm.vision_stas
        if hasattr(stas, "cached"):
            sta_data = stas.cached(vision_id)
            if sta_data is None:
                self._request_sta(cluster_id, vision_id, dm)
                return
        else:
            sta_data = stas[vision_id]    # a plain dict (tests)
        # Cancel any stale queued request so an earlier slow read finishing
        # later cannot overwrite this cached cell.
        self._sta_wanted = None
        self._show_sta(cluster_id, vision_id, dm, sta_data)

    def _request_sta(self, cluster_id, vision_id, dm):
        """Read one STA off the GUI thread; at most one read in flight.

        While a read runs, only the latest request is kept: scrolling past
        ten cells reads the one the user stops on, not all ten, and parallel
        reads on the CIFS mount are slower, not faster.
        """
        self._clear_all(reason="Loading STA…")
        self._sta_wanted = (cluster_id, vision_id, dm)
        if getattr(self, "_sta_inflight", None) is not None:
            return
        self._sta_inflight = (cluster_id, vision_id, dm)
        from ..workers.workers import BackgroundCall
        from qtpy.QtCore import QThreadPool
        task = BackgroundCall(lambda: dm.vision_stas[vision_id])
        self._sta_signals = task.signals          # keep alive until it fires
        task.signals.done.connect(self._on_sta_read)
        task.signals.failed.connect(lambda _exc: self._on_sta_read(None))
        QThreadPool.globalInstance().start(task)

    def _on_sta_read(self, sta_data):
        cluster_id, vision_id, dm = self._sta_inflight
        self._sta_inflight = None
        wanted = getattr(self, "_sta_wanted", None)
        current_dm = getattr(self.main_window, "data_manager", None)
        selected = self.main_window._get_selected_cluster_id()
        if wanted == (cluster_id, vision_id, dm) and dm is current_dm and selected == cluster_id:
            self._sta_wanted = None
            self._show_sta(cluster_id, vision_id, dm, sta_data)
            return
        # The user moved on while this read ran. Fetch what they want now,
        # unless it belongs to a run that is no longer loaded.
        if wanted is not None and wanted[2] is current_dm:
            self._sta_wanted = None
            self.update_view(wanted[0])

    def _show_sta(self, cluster_id, vision_id, dm, sta_data, stafit_override=_UNSET):
        # Load & cache
        if not self._load_sta_data(
            cluster_id, vision_id, dm, sta_data, stafit_override=stafit_override
        ):
            # vision_stas[vision_id] returned None (corrupt byte offset, or
            # the per-cell read timed out — see LazySTADict.__getitem__).
            # That's an expected, documented possibility, not a crash.
            logger.debug("_load_sta_data returned False for vision_id=%s", vision_id)
            self._clear_all(reason="STA unavailable for this cell\n(corrupt data or read timeout)")
            return

        # Draw
        self._draw_rf_frame()
        self._draw_temporal_filter()
        self._update_metrics_bar()

        # Honour animation state if it was already running
        if getattr(self.main_window, 'current_sta_view', 'rf') == 'animation':
            self._start_animation_timer()

    def _sync_sort_warning(self, dm):
        """Show the warning strip when vision_sort_check flags the files (cached)."""
        try:
            check = dm.vision_sort_check()
            # "is True": test doubles return mocks, which are truthy.
            mismatch = getattr(check, "warn", False) is True
        except Exception:
            logger.debug("vision_sort_check failed", exc_info=True)
            mismatch = False
        self.sort_warning.setVisible(mismatch)
        if mismatch:
            if check.noisy_stas:
                text = "⚠ These STAs are mostly noise, so the RF shown may not be this cell's."
            elif check.mismatch:
                text = ("⚠ These STAs may belong to other cells: the Vision files do not "
                        "match this sort (see the status bar).")
            else:
                text = ("⚠ The Vision files match this sort only weakly: some STAs may "
                        "belong to other cells (see the status bar).")
            self.sort_warning.setText(text)
            self.sort_warning.setToolTip(describe_sort_check(check))

    # ──────────────────────────────────────────────────────────────────────────
    # Data loading  (single call per cell selection)
    # ──────────────────────────────────────────────────────────────────────────

    def _load_sta_data(
        self, cluster_id: int, vision_id: int, dm, sta_data=_UNSET, stafit_override=_UNSET
    ) -> bool:
        """
        Fetch sta_data, stafit, and the full metrics dict.  Results cached on
        self so every draw method reads the same objects without re-fetching.

        Returns False (and leaves self.current_sta_data alone) if the STA
        read failed — LazySTADict.__getitem__ deliberately returns None for
        cells with corrupt byte offsets or reads that timed out.
        """
        if sta_data is _UNSET:
            sta_data = dm.vision_stas[vision_id]

        if not hasattr(sta_data, 'red') or sta_data.red is None:
            logger.warning(
                "STA read returned no data for vision_id=%d (cluster_id=%d); "
                "leaving panel cleared.", vision_id, cluster_id,
            )
            return False

        if stafit_override is not _UNSET:
            stafit = stafit_override
        else:
            try:
                stafit = (
                    dm.vision_params.get_stafit_for_cell(vision_id)
                    if dm.vision_params is not None
                    else None
                )
            except Exception as exc:
                logger.debug("get_stafit_for_cell(%d) failed: %s", vision_id, exc)
                stafit = None

        # Fallback to 2D-Gaussian STA fit when Vision .params fit is absent or unmoved (1, 1)
        if stafit is None or rf_geometry.fit_is_unmoved(
            getattr(stafit, "std_x", None), getattr(stafit, "std_y", None)
        ):
            try:
                fallback = rf_geometry.fit_from_sta(sta_data)
                if fallback is not None:
                    stafit = rf_geometry.as_stafit(
                        fallback, getattr(dm.vision_params, "runtimemovie_params", None)
                    )
            except Exception:
                logger.debug("STA Gaussian fallback failed for %d", vision_id, exc_info=True)

        try:
            metrics = analysis_core.compute_sta_metrics(
                sta_data, stafit, dm.vision_params, vision_id
            )
            raw_t = (metrics or {}).get("_raw_temporal") or {}
            tz = raw_t.get("t_zero_ms", float("nan"))
            metrics["Time-to-Zero"] = f"{tz:.1f}" if np.isfinite(tz) else "—"
        except Exception as exc:
            logger.error("compute_sta_metrics failed for cell %d: %s", vision_id, exc)
            metrics = {}

        # Animation state
        n_frames = sta_data.red.shape[2]
        sta_hw = (sta_data.red.shape[0], sta_data.red.shape[1])
        grid_changed = sta_hw != self._last_sta_shape
        self._last_sta_shape = sta_hw

        self.current_sta_data       = sta_data
        self.current_stafit         = stafit
        self._rf_params_table       = dm.vision_params
        self.current_sta_cluster_id = cluster_id
        self.total_sta_frames       = n_frames
        self._current_metrics       = metrics

        # Park the frame slider on the highest-energy frame (warning-free on all-NaN STAs)
        all_ch         = np.stack([sta_data.red, sta_data.green, sta_data.blue])
        abs_ch         = np.nan_to_num(np.abs(all_ch), nan=0.0, posinf=0.0, neginf=0.0)
        frame_energies = np.max(abs_ch, axis=(0, 1, 2))
        peak_frame     = int(np.argmax(frame_energies)) if frame_energies.size else 0
        self._peak_frame = peak_frame
        self.current_frame_index = peak_frame

        # One scale per movie (see module docstring), and the channel the
        # signed views show. compute_sta_metrics already picked the dominant
        # channel for the temporal plot; use the same one.
        self._absmax_all = float(np.max(frame_energies)) if frame_energies.size else 0.0
        raw = (metrics or {}).get('_raw_temporal') or {}
        dom_idx = raw.get('dom_idx')
        if dom_idx not in (0, 1, 2):
            dom_idx = int(np.argmax(np.sum(abs_ch ** 2, axis=(1, 2, 3))))
        self._dom_idx = int(dom_idx)
        dom = all_ch[self._active_channel_idx()]
        self._absmax_dom = float(np.max(abs_ch[self._active_channel_idx()])) if dom.size else 0.0
        self._slice_rc, self._slice_source = self._slice_centre(
            dom, peak_frame, stafit, dm.vision_params)
        self._rf_crosshair_h.hide()
        self._rf_crosshair_v.hide()

        self.sta_frame_slider.blockSignals(True)
        self.sta_frame_slider.setMinimum(0)
        self.sta_frame_slider.setMaximum(max(n_frames - 1, 0))
        self.sta_frame_slider.setValue(peak_frame)
        self.sta_frame_slider.blockSignals(False)
        self.sta_frame_slider.setEnabled(True)
        self._update_frame_label()
        if grid_changed:
            # Defer autoRange until after _update_pg_image() pushes the new
            # image; calling autoRange() while ImageItem is empty locks the
            # ViewBox onto [-0.6, 0.6] x [-0.5, 0.5] and hides the stimulus.
            self._needs_rf_autorange = True

        return True

    # ──────────────────────────────────────────────────────────────────────────
    # Draw: RF image + ellipse
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _slice_centre(dom, peak_frame, stafit, params_table):
        """(row, col) for the space–time slices, and where it came from.

        The fit centre when there is a fit inside the image, so the slices go
        through the ellipse the user sees. Otherwise the pixel with the
        largest |STA| in the peak frame.
        """
        h, w, _ = dom.shape
        if stafit is not None:
            fit = rf_geometry.rf_fit_from_stafit(
                stafit, getattr(params_table, 'runtimemovie_params', None))
            if fit is not None:
                cx_p, cy_p, _w, _h, _a = rf_geometry.image_ellipse(fit, h)
                row, col = int(np.floor(cy_p)), int(np.floor(cx_p))
                if 0 <= row < h and 0 <= col < w:
                    return (row, col), "fit centre"
        frame = np.abs(dom[:, :, peak_frame])
        row, col = np.unravel_index(int(np.argmax(frame)), frame.shape)
        return (int(row), int(col)), "peak pixel"

    def _frame_times_ms(self):
        """Centre time of every frame, in ms before the spike (last frame = 0)."""
        n = self.total_sta_frames
        refresh = float(getattr(self.current_sta_data, 'refresh_time', 0) or 1000.0 / 60.0)
        return refresh, -(n - 1 - np.arange(n)) * refresh

    def _on_mode_changed(self, mode: str):
        if mode not in _MODES:
            return
        self._display_mode = mode
        self.image_stack.setCurrentIndex(1 if mode == _MODE_SPACETIME else 0)
        self.rf_colorbar.setVisible(mode == _MODE_HEATMAP)
        self._draw_rf_frame()

    def _draw_rf_frame(self):
        """Push the current frame to pyqtgraph and update the fit overlay."""
        if self._display_mode == _MODE_SPACETIME:
            self._draw_space_time()
        self._update_pg_image()
        self._update_rf_overlay()
        if (
            getattr(self, "_needs_rf_autorange", False)
            and self._display_mode != _MODE_SPACETIME
            and self._pg_image_item.image is not None
        ):
            self._needs_rf_autorange = False
            if not self._zoom_rf:
                self.rf_view.autoRange(padding=0.02)

    def _active_channel_idx(self) -> int:
        if self._channel_override in (0, 1, 2):
            return int(self._channel_override)
        return int(self._dom_idx)

    def _safe_absmax_dom(self) -> float:
        a = self._absmax_dom
        return float(a) if (a is not None and np.isfinite(a) and a > 0) else 1.0

    def _update_frame_label(self):
        if self.total_sta_frames <= 0:
            self.sta_frame_label.setText("—")
            return
        _refresh, times = self._frame_times_ms()
        idx = self.current_frame_index
        t_str = f" · {times[idx]:.0f} ms" if 0 <= idx < len(times) else ""
        self.sta_frame_label.setText(f"f{idx + 1}/{self.total_sta_frames}{t_str}")

    def _update_tf_cursor(self):
        line = self._tf_cursor_line
        if line is None:
            return
        _refresh, times = self._frame_times_ms()
        idx = self.current_frame_index
        if not (0 <= idx < len(times)):
            return
        line.set_xdata([times[idx], times[idx]])
        line.set_visible(True)
        canvas = self.temporal_filter_canvas
        bg = getattr(self, "_tf_blit_bg", None)
        size_sig = (canvas.width(), canvas.height())
        if bg is not None and getattr(self, "_tf_blit_size", None) == size_sig and line.axes is not None:
            try:
                canvas.restore_region(bg)
                line.axes.draw_artist(line)
                canvas.blit(canvas.fig.bbox)
                return
            except Exception:
                self._tf_blit_bg = None
        canvas.draw_idle()

    def _on_fps_changed(self, text: str):
        fps = {"5 fps": 5, "10 fps": 10, "20 fps": 20}.get(text, 10)
        if self.sta_animation_timer is not None:
            self.sta_animation_timer.setInterval(max(20, int(round(1000 / fps))))

    def _on_channel_changed(self, text: str):
        self._channel_override = {"Dom": None, "R": 0, "G": 1, "B": 2}.get(text, None)
        if self.current_sta_data is not None:
            ch = (self.current_sta_data.red, self.current_sta_data.green,
                  self.current_sta_data.blue)[self._active_channel_idx()]
            m = float(np.nanmax(np.abs(ch))) if ch.size else 0.0
            self._absmax_dom = m if np.isfinite(m) else 0.0
            if self._display_mode == _MODE_SPACETIME:
                self._draw_space_time()
            self._update_pg_image()

    def _on_ellipse_mode_changed(self, text: str):
        self._ellipse_mode = text
        self._update_rf_overlay()

    def _on_zoom_rf_toggled(self, checked: bool):
        self._zoom_rf = bool(checked)
        self._apply_rf_zoom()

    def _reset_rf_view(self):
        self._zoom_rf = False
        self.sta_zoom_rf_btn.blockSignals(True)
        self.sta_zoom_rf_btn.setChecked(False)
        self.sta_zoom_rf_btn.blockSignals(False)
        self.rf_view.autoRange()

    def _apply_rf_zoom(self):
        if self.current_sta_data is None:
            return
        if not self._zoom_rf:
            self.rf_view.autoRange()
            return
        stafit = self.current_stafit
        if stafit is None:
            return
        fit = rf_geometry.rf_fit_from_stafit(
            stafit, getattr(self._rf_params_table, 'runtimemovie_params', None)
        )
        if fit is None:
            return
        height = self.current_sta_data.red.shape[0]
        cx_p, cy_p, w, h, _ang = rf_geometry.image_ellipse(fit, height)
        rad = max(w, h, 4.0) * 2.5
        self.rf_view.setRange(
            xRange=(cx_p - rad, cx_p + rad),
            yRange=(cy_p - rad, cy_p + rad),
            padding=0.05,
        )

    def _on_rf_scene_clicked(self, event):
        if self.current_sta_data is None or event.button() != Qt.LeftButton:
            return
        pt = self.rf_view.mapSceneToView(event.scenePos())
        col, row = int(np.floor(pt.x())), int(np.floor(pt.y()))
        h, w, _ = self.current_sta_data.red.shape
        if not (0 <= row < h and 0 <= col < w):
            return
        self._slice_rc = (row, col)
        self._slice_source = "clicked"
        self._rf_crosshair_v.setValue(col + 0.5)
        self._rf_crosshair_h.setValue(row + 0.5)
        self._rf_crosshair_v.show()
        self._rf_crosshair_h.show()
        ch = (self.current_sta_data.red, self.current_sta_data.green,
              self.current_sta_data.blue)[self._active_channel_idx()]
        val = float(ch[row, col, self.current_frame_index])
        if hasattr(self.main_window, "status_bar"):
            self.main_window.status_bar.showMessage(
                f"STA stixel (x={col}, y={row})  val={val:+.4f}  (Space–time crosshair updated)",
                4000,
            )
        if self._display_mode == _MODE_SPACETIME:
            self._draw_space_time()

    def _on_temporal_filter_clicked(self, event):
        if (
            self.current_sta_data is None
            or event.inaxes is None
            or event.xdata is None
            or event.button != 1
        ):
            return
        _refresh, times = self._frame_times_ms()
        if len(times) == 0:
            return
        frame = int(np.argmin(np.abs(times - float(event.xdata))))
        self.sta_frame_slider.setValue(frame)

    def jump_to_peak_frame(self):
        if self.current_sta_data is None:
            return
        self.stop_animation()
        self.current_frame_index = int(
            np.clip(self._peak_frame, 0, max(self.total_sta_frames - 1, 0))
        )
        self.sta_frame_slider.blockSignals(True)
        self.sta_frame_slider.setValue(self.current_frame_index)
        self.sta_frame_slider.blockSignals(False)
        self._update_frame_label()
        self._update_pg_image()

    def _update_pg_image(self):
        """Push the current frame (or time cursor) for the active mode."""
        if self.current_sta_data is None:
            self._pg_image_item.clear()
            return

        idx = self.current_frame_index
        self._update_tf_cursor()
        if self._display_mode == _MODE_SPACETIME:
            _refresh, times = self._frame_times_ms()
            if 0 <= idx < len(times):
                self._xt_cursor.setValue(times[idx])
                self._yt_cursor.setValue(times[idx])
            return

        if self._display_mode == _MODE_HEATMAP:
            ch = (self.current_sta_data.red, self.current_sta_data.green,
                  self.current_sta_data.blue)[self._active_channel_idx()]
            a = self._safe_absmax_dom()
            self._pg_image_item.setColorMap(self._cmap)
            # pyqtgraph ImageItem reads axis 0 as x, so (H, W) -> (W, H)
            self._pg_image_item.setImage(
                ch[:, :, idx].T, autoLevels=False, levels=(-a, a))
            self.rf_colorbar.setLevels((-a, a))
            return

        r = self.current_sta_data.red  [:, :, idx]
        g = self.current_sta_data.green[:, :, idx]
        b = self.current_sta_data.blue [:, :, idx]
        frame = stimulus_frame(np.stack([r, g, b], axis=-1), self._absmax_all)

        # pyqtgraph ImageItem expects (width, height, 3) with row=x, col=y.
        # Fixed levels: ImageItem auto-levels by default, which would undo
        # the shared scale.
        self._pg_image_item.setLookupTable(None)
        self._pg_image_item.setImage(
            frame.transpose(1, 0, 2), autoLevels=False, levels=(0.0, 1.0))

    def _draw_space_time(self):
        """Fill the x–t and y–t images for the current cell."""
        if self.current_sta_data is None or self._slice_rc is None:
            self._xt_image.clear()
            self._yt_image.clear()
            return
        ch = (self.current_sta_data.red, self.current_sta_data.green,
              self.current_sta_data.blue)[self._active_channel_idx()]
        row, col = self._slice_rc
        xt, yt = space_time_slices(ch, row, col)
        a = self._safe_absmax_dom()
        refresh, times = self._frame_times_ms()
        t_left = times[0] - refresh / 2.0
        span = refresh * len(times)
        h, w, _ = ch.shape
        for img, data, extent in ((self._xt_image, xt, w), (self._yt_image, yt, h)):
            img.setColorMap(self._cmap)
            img.setImage(data, autoLevels=False, levels=(-a, a))
            img.setRect(QRectF(t_left, 0.0, span, float(extent)))
        self._xt_plot.setTitle(f"x–t through row {row} ({self._slice_source})")
        self._yt_plot.setTitle(f"y–t through column {col}")
        self.st_colorbar.setLevels((-a, a))
        self._xt_plot.autoRange()
        self._yt_plot.autoRange()

    def _update_rf_overlay(self):
        """Draw Gaussian ellipse outline (1σ / 2σ / Off) and centre dot from stafit."""
        stafit = self.current_stafit
        if stafit is None or self._ellipse_mode == "Off":
            self.rf_ellipse_item.setData([], [])
            self.rf_center_item.setData([], [])
            return

        fit = rf_geometry.rf_fit_from_stafit(
            stafit, getattr(self._rf_params_table, 'runtimemovie_params', None))
        if fit is None:
            self.rf_ellipse_item.setData([], [])
            self.rf_center_item.setData([], [])
            return

        height = self.current_sta_data.red.shape[0]
        cx_p, cy_p, w, h, ang = rf_geometry.image_ellipse(fit, height)
        scale = 2.0 if self._ellipse_mode == "2σ" else 1.0
        x_el, y_el = rf_geometry.ellipse_outline(cx_p, cy_p, w * scale, h * scale, ang)

        self.rf_ellipse_item.setData(x_el, y_el)
        self.rf_center_item.setData([cx_p], [cy_p])
        if self._zoom_rf:
            self._apply_rf_zoom()

    # ──────────────────────────────────────────────────────────────────────────
    # Draw: temporal filter
    # ──────────────────────────────────────────────────────────────────────────

    def _draw_temporal_filter(self):
        """
        Plot the normalised dominant-channel temporal filter with:
          • ghost traces for the other channels (alpha 0.18)
          • filled dominant trace
          • FWHM bracket with tick marks
          • peak time annotation
          • ON/OFF badge in the corner
          • spike-time dashed line
        All annotation values come from _raw_temporal in the metrics dict —
        no recomputation here.
        """
        fig    = self.temporal_filter_canvas.fig
        if self.temporal_filter_canvas.width() < 2 or self.temporal_filter_canvas.height() < 2:
            return
        colors = self.main_window.get_current_colors()
        fig.clear()

        metrics = self._current_metrics
        raw     = (metrics or {}).get('_raw_temporal')

        ax = fig.add_subplot(111)
        self._style_ax(ax, colors)

        if raw is None:
            ax.text(0.5, 0.5, "No STA data",
                    transform=ax.transAxes,
                    ha='center', va='center',
                    color=colors.get('text_secondary', '#888'), fontsize=11)
            self.temporal_filter_canvas.draw()
            return

        time_axis   = raw['time_axis']
        norm_trace  = raw['norm_trace']   # smoothed, normalised dom channel
        raw_tc      = raw['raw_tc']       # (n_t, 3) un-normalised all channels
        dom_idx     = raw['dom_idx']
        is_off      = raw['is_off']
        peak_ms     = raw['peak_ms']
        peak_val    = raw['peak_val']
        fwhm_ms     = raw['fwhm_ms']
        fwhm_t0     = raw['fwhm_t_start']
        fwhm_t1     = raw['fwhm_t_end']
        fwhm_h      = raw['fwhm_h']
        source      = raw['source']

        dom_color   = _CH_COLORS[dom_idx]

        if len(time_axis) < 2:
            ax.text(0.5, 0.5, "Insufficient STA data",
                    transform=ax.transAxes,
                    ha='center', va='center',
                    color=colors.get('text_secondary', '#888'), fontsize=11)
            self.temporal_filter_canvas.draw()
            return

        # ── ghost traces (other channels; skip identical channels on B/W stimuli) ─
        if raw_tc.shape[1] == 3:
            is_bw = (
                np.allclose(raw_tc[:, 0], raw_tc[:, 1], rtol=1e-4, atol=1e-6)
                and np.allclose(raw_tc[:, 0], raw_tc[:, 2], rtol=1e-4, atol=1e-6)
            )
            if not is_bw:
                abs_max = np.max(np.abs(raw_tc))
                tc_norm = raw_tc / abs_max if abs_max > 0 else raw_tc
                for i in range(3):
                    if i == dom_idx:
                        continue
                    ax.plot(time_axis, tc_norm[:, i],
                            color=_CH_COLORS[i], linewidth=0.9,
                            alpha=0.28, zorder=1)

        # ── dominant trace ────────────────────────────────────────────────────
        ax.plot(time_axis, norm_trace,
                color=dom_color, linewidth=2.0, zorder=3, solid_capstyle='round')
        ax.fill_between(time_axis, norm_trace, 0,
                        color=dom_color, alpha=0.10, zorder=2)

        y_abs = max(np.max(np.abs(norm_trace)), 0.05)
        ax.set_xlim(time_axis[0], time_axis[-1])
        ax.set_ylim(-y_abs * 1.30, y_abs * 1.30)

        # Theme-safe annotation colors (WCAG AA in both Dark and Light themes)
        peak_col = colors.get('plot_peak', '#8A6500')
        # ── FWHM bracket ──────────────────────────────────────────────────────
        import math
        if not math.isnan(fwhm_ms) and not math.isnan(fwhm_t0):
            tick_h = 0.06 * np.sign(fwhm_h)           # short vertical tick
            ax.hlines(fwhm_h, fwhm_t0, fwhm_t1,
                      colors=peak_col, linewidth=1.8, zorder=4)
            ax.vlines([fwhm_t0, fwhm_t1],
                      fwhm_h - tick_h, fwhm_h + tick_h,
                      colors=peak_col, linewidth=1.8, zorder=4)
            ax.text((fwhm_t0 + fwhm_t1) / 2,
                    fwhm_h + 0.10 * np.sign(fwhm_h),
                    f"{fwhm_ms:.1f} ms",
                    ha='center', va='bottom' if fwhm_h > 0 else 'top',
                    color=peak_col, fontsize=8, zorder=5)

        # ── peak annotation ───────────────────────────────────────────────────
        ax.scatter([peak_ms], [peak_val],
                   color=peak_col, s=42, zorder=6, linewidths=0)
        y_offset = 0.13 if peak_val > 0 else -0.13
        ax.text(peak_ms, peak_val + y_offset,
                f"{peak_ms:.0f} ms",
                ha='center', va='bottom' if y_offset > 0 else 'top',
                color=peak_col, fontsize=8, zorder=6)

        # ── live vertical current-frame cursor (click curve to scrub!) ────────
        _refresh, frame_times = self._frame_times_ms()
        cur_t = (
            float(frame_times[self.current_frame_index])
            if 0 <= self.current_frame_index < len(frame_times)
            else peak_ms
        )
        self._tf_cursor_line = ax.axvline(
            cur_t,
            color=colors.get('plot_highlight', '#4A82D6'),
            linestyle='-', linewidth=1.2, alpha=0.8, zorder=5,
        )

        # ── reference lines ───────────────────────────────────────────────────
        ax.axhline(0,   color=colors.get('text_secondary', '#888'),
                   linestyle=':', linewidth=0.8, alpha=0.6, zorder=0)
        ax.axvline(0,   color=colors.get('text_primary', '#ccc'),
                   linestyle='--', linewidth=0.8, alpha=0.55, zorder=0)
        ax.text(0, ax.get_ylim()[1] * 0.88, " spike",
                color=colors.get('text_secondary', '#888'),
                fontsize=7, va='top', zorder=5)

        # ── ON / OFF badge (top-left corner — theme-safe status colors) ───────
        polarity_str  = "OFF" if is_off else "ON"
        polarity_color = (
            colors.get('status_noise_text', '#C8322B')
            if is_off
            else colors.get('status_good_text', '#1F7A4D')
        )
        ax.text(0.04, 0.96, polarity_str,
                transform=ax.transAxes,
                ha='left', va='top',
                color=polarity_color,
                fontsize=13, fontweight='bold', zorder=7)

        # ── channel label (top-right corner) ─────────────────────────────────
        chan_name = raw['dom_name']
        ax.text(0.97, 0.96, chan_name,
                transform=ax.transAxes,
                ha='right', va='top',
                color=dom_color,
                fontsize=8, alpha=0.8, zorder=7)

        # ── data provenance (bottom-right, tiny) ─────────────────────────────
        src_label = "⚡ precalc" if source == 'precalculated' else "⟳ recomputed"
        ax.text(0.98, 0.03, src_label,
                transform=ax.transAxes,
                ha='right', va='bottom',
                color=colors.get('text_secondary', '#888'),
                fontsize=7, alpha=0.6, zorder=7)

        ax.set_xlabel("Time before spike (ms)",
                      color=colors.get('text_secondary', '#888'), fontsize=9)
        ax.tick_params(axis='both', labelsize=8,
                       colors=colors.get('text_secondary', '#888'))

        fig.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.19)
        if self._tf_cursor_line is not None:
            self._tf_cursor_line.set_visible(False)
        self.temporal_filter_canvas.draw()
        try:
            self._tf_blit_bg = self.temporal_filter_canvas.copy_from_bbox(fig.bbox)
            self._tf_blit_size = (
                self.temporal_filter_canvas.width(),
                self.temporal_filter_canvas.height(),
            )
            if self._tf_cursor_line is not None:
                self._tf_cursor_line.set_visible(True)
                ax.draw_artist(self._tf_cursor_line)
                self.temporal_filter_canvas.blit(fig.bbox)
        except Exception:
            self._tf_blit_bg = None
            if self._tf_cursor_line is not None:
                self._tf_cursor_line.set_visible(True)
                self.temporal_filter_canvas.draw_idle()

    def _draw_temporal_placeholder(self, colors, message="Select a cell"):
        """Blank placeholder shown before any cell is selected, or to
        surface a reason why the panel is empty (e.g. a failed STA read)."""
        self._tf_blit_bg = None
        fig = self.temporal_filter_canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        self._style_ax(ax, colors)
        ax.text(0.5, 0.5, message,
                transform=ax.transAxes,
                ha='center', va='center',
                color=colors.get('text_secondary', '#888'), fontsize=11)
        self.temporal_filter_canvas.draw()

    @staticmethod
    def _style_ax(ax, colors):
        """Apply dark-theme styling to a matplotlib Axes."""
        bg = colors.get('bg_panel', '#1a1a1a')
        ax.set_facecolor(bg)
        ax.get_figure().patch.set_facecolor(bg)
        ax.tick_params(colors=colors.get('text_secondary', '#888'), labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(colors.get('border_default', '#444'))
        ax.grid(True, color=colors.get('border_subtle', '#333'),
                linewidth=0.5, alpha=0.5)

    # ──────────────────────────────────────────────────────────────────────────
    # Draw: metrics bar
    # ──────────────────────────────────────────────────────────────────────────

    def _update_metrics_bar(self):
        self.metrics_bar.update_metrics(self._current_metrics)

    # ──────────────────────────────────────────────────────────────────────────
    # Clear state
    # ──────────────────────────────────────────────────────────────────────────

    def _clear_all(self, reason: str = "Select a cell"):
        """Reset everything to the no-data state.

        Drops the previous cell's movie too. Keeping it let the animation
        timer, the slider, or Play repaint the old cell into a panel that
        looked cleared. The Play/Pause mode itself is kept, so the next cell
        with an STA resumes animating.
        """
        if self.sta_animation_timer is not None and self.sta_animation_timer.isActive():
            self.sta_animation_timer.stop()
        self.current_sta_data = None
        self.current_stafit = None
        self.current_sta_cluster_id = None
        self.total_sta_frames = 0
        self._slice_rc = None
        self._xt_image.clear()
        self._yt_image.clear()
        self._pg_image_item.clear()
        self.rf_ellipse_item.setData([], [])
        self.rf_center_item.setData([], [])
        self._rf_crosshair_h.hide()
        self._rf_crosshair_v.hide()
        self.sta_frame_slider.setEnabled(False)
        self.sta_frame_label.setText("—")
        self._current_metrics = None
        self.metrics_bar.update_metrics(None)

        colors = self.main_window.get_current_colors()
        self._draw_temporal_placeholder(colors, message=reason)

    # ──────────────────────────────────────────────────────────────────────────
    # Animation
    # ──────────────────────────────────────────────────────────────────────────

    def toggle_animation(self):
        if self.current_sta_data is None:
            return
        if self.main_window._get_selected_cluster_id() is None:
            return

        if self.sta_animation_timer and self.sta_animation_timer.isActive():
            self.stop_animation()
        else:
            self._start_animation_timer()
            self.main_window.current_sta_view = 'animation'
            self.sta_animation_button.setText("⏸  Pause")

    def stop_animation(self):
        if self.sta_animation_timer and self.sta_animation_timer.isActive():
            self.sta_animation_timer.stop()
        self.main_window.current_sta_view = 'rf'
        self.sta_animation_button.setText("▶  Play")

    def _start_animation_timer(self):
        if self.current_sta_data is None:
            return
        fps = {"5 fps": 5, "10 fps": 10, "20 fps": 20}.get(
            self.sta_fps_combo.currentText(), 10
        )
        interval_ms = max(20, int(round(1000 / fps)))
        if self.sta_animation_timer is None:
            self.sta_animation_timer = QTimer(self)
            self.sta_animation_timer.timeout.connect(self._advance_frame_internal)
        self.sta_animation_timer.setInterval(interval_ms)
        if not self.sta_animation_timer.isActive():
            self.sta_animation_timer.start()

    def _advance_frame_internal(self):
        """Timer tick — advance one frame without stopping the timer."""
        if self.current_sta_data is None:
            return
        self.current_frame_index = (
            self.current_frame_index + 1) % self.total_sta_frames

        self.sta_frame_slider.blockSignals(True)
        self.sta_frame_slider.setValue(self.current_frame_index)
        self.sta_frame_slider.blockSignals(False)

        self._update_frame_label()
        self._update_pg_image()

    # ── frame scrubbing ───────────────────────────────────────────────────────

    def update_sta_frame_manual(self, frame_index: int):
        if self.current_sta_data is None:
            return
        self.stop_animation()
        self.current_frame_index = frame_index
        self._update_frame_label()
        self._update_pg_image()

    def prev_sta_frame(self):
        if self.current_sta_data is None:
            return
        self.stop_animation()
        self.current_frame_index = (
            self.current_frame_index - 1) % self.total_sta_frames
        self.sta_frame_slider.blockSignals(True)
        self.sta_frame_slider.setValue(self.current_frame_index)
        self.sta_frame_slider.blockSignals(False)
        self._update_frame_label()
        self._update_pg_image()

    def next_sta_frame(self):
        if self.current_sta_data is None:
            return
        self.stop_animation()
        self.current_frame_index = (
            self.current_frame_index + 1) % self.total_sta_frames
        self.sta_frame_slider.blockSignals(True)
        self.sta_frame_slider.setValue(self.current_frame_index)
        self.sta_frame_slider.blockSignals(False)
        self._update_frame_label()
        self._update_pg_image()

    # ── RF canvas click → toggle animation ────────────────────────────────────

    def on_rf_canvas_clicked(self):
        dm = getattr(self.main_window, 'data_manager', None)
        if not dm or not dm.vision_stas:
            return
        if self.main_window._get_selected_cluster_id() is None:
            return

        view = getattr(self.main_window, 'current_sta_view', 'rf')
        if view == 'animation':
            self.stop_animation()
            self.main_window.current_sta_view = 'rf'
            self.main_window.status_bar.showMessage("Animation stopped.", 1500)
        else:
            self._start_animation_timer()
            self.sta_animation_button.setText("⏸  Pause")
            self.main_window.current_sta_view = 'animation'
            self.main_window.status_bar.showMessage(
                "Animating STA  —  click RF or Pause to stop.", 2000)
