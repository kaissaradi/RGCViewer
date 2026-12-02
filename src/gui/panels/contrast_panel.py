"""Contrast-response across light levels, for one cell and for a tree group.

A concatenated sort that spans several ContrastResponseGrating runs recorded at
different NDF settings is the only way to ask how a cell's contrast response
changes with light level, because every run is otherwise spike-sorted
independently and the IDs do not correspond.

Two things about this data drive the design:

*The interesting result is often "no response".* On 20260715A the fraction of
cells with a measurable response collapses as the light dims — 26.5% at NDF2,
29.1% at NDF3, 2.8% at NDF4, 1.0% at NDF5. A panel that draws four curves per
cell would mostly be drawing noise, so a level with no measurable response is
shown as an explicit absence rather than a flat line, and the per-level
responsive counts sit next to the curves.

*Light level is free text.* Levels are labelled with the experimenter's epoch
group ("NDF5wheel", "NDF3ish"), which is the only record of it anywhere. They
are ordered by acquisition, not parsed into numbers.
"""

import logging

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QSizePolicy, QStackedLayout, QVBoxLayout,
    QWidget,
)

from ..theme import apply_plot_theme, plot_grid_alpha, resolve_theme_colors
from .. import empty_states
from ...analysis import contrast_calc

logger = logging.getLogger(__name__)

pg.setConfigOptions(antialias=True)

# Dim -> bright, in acquisition order. Distinguishable in both themes and
# ordered so the ramp itself reads as a light-level axis.
LEVEL_COLORS = [
    (120, 130, 145),
    (90, 140, 220),
    (60, 190, 160),
    (240, 170, 60),
    (235, 110, 90),
    (190, 120, 220),
]


class ContrastPanel(QWidget):
    """Per-cell and per-group contrast-response functions, split by light level."""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self._group_ids = []
        self._cluster_id = None
        self._curves = []
        self._dirty = False

        colors = resolve_theme_colors(self.main_window.get_current_colors())
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedLayout()
        outer.addLayout(self.stack)

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # --- header ---
        header = QHBoxLayout()
        title = QLabel(
            f"<span style='color:{colors['text_tertiary']}; font-size:10px; "
            f"letter-spacing:0.06em;'>CONTRAST RESPONSE ACROSS LIGHT LEVELS</span>")
        header.addWidget(title)
        header.addStretch()
        # Controls sit on their own row: on one row with the title they set a
        # ~980 px minimum width for the tab and the window (PLAN.md Q17).
        controls = QHBoxLayout()

        self.measure_combo = QComboBox()
        self.measure_combo.addItems(["F1 (at drift frequency)", "F0 (mean rate)",
                                     "F2 (frequency doubled)"])
        self.measure_combo.setToolTip(
            "F1 is the modulated response at the grating's drift frequency.\n"
            "F2 picks out frequency-doubling (Y-like) cells.")
        self.measure_combo.currentIndexChanged.connect(self.refresh)
        controls.addWidget(QLabel("Measure:"))
        controls.addWidget(self.measure_combo)

        self.fit_chk = QCheckBox("Naka-Rushton fit")
        self.fit_chk.setChecked(True)
        self.fit_chk.setToolTip(
            "Overlay the saturation fit and report c50, the contrast at which\n"
            "the cell reaches half its maximum. c50 is flagged when the curve\n"
            "is still rising at the highest contrast shown, where it is an\n"
            "extrapolation rather than a measurement.")
        self.fit_chk.toggled.connect(self.refresh)
        controls.addWidget(self.fit_chk)

        self.responsive_only_chk = QCheckBox("Responsive levels only")
        self.responsive_only_chk.setChecked(False)
        self.responsive_only_chk.setToolTip(
            "Hide light levels where this cell has no measurable response\n"
            "(active measure at the top contrast below twice the blank contrast).")
        self.responsive_only_chk.toggled.connect(self.refresh)
        controls.addWidget(self.responsive_only_chk)

        self.log_x_chk = QCheckBox("Log X")
        self.log_x_chk.setChecked(False)
        self.log_x_chk.setToolTip("Display contrast on a log₁₀ axis (positive contrasts only)")
        self.log_x_chk.toggled.connect(self.refresh)
        controls.addWidget(self.log_x_chk)
        controls.addStretch()

        self.lbl_summary = QLabel("")
        self.lbl_summary.setStyleSheet(
            f"color: {colors['text_secondary']}; font-size: 11px;")
        header.addSpacing(10)
        # A plain QLabel is never narrower than its text; this long summary
        # set the Contrast tab's (and so the window's) minimum width (Q17).
        self.lbl_summary.setSizePolicy(QSizePolicy.Policy.Ignored,
                                       QSizePolicy.Policy.Preferred)
        self.lbl_summary.setMinimumWidth(40)
        header.addWidget(self.lbl_summary, 1)
        layout.addLayout(header)
        layout.addLayout(controls)

        # --- plots ---
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground(colors["bg_panel"])
        layout.addWidget(self.glw)

        self.cell_plot = self.glw.addPlot(title="Selected cell")
        self.cell_plot.setLabel("bottom", "Contrast")
        self.cell_plot.setLabel("left", "Response (Hz)")
        self.cell_plot.addLegend(offset=(-10, 10), labelTextSize="7pt")

        self.group_plot = self.glw.addPlot(title="Group mean")
        self.group_plot.setLabel("bottom", "Contrast")
        self.group_plot.setLabel("left", "Response (Hz)")

        self.glw.nextRow()
        self.count_plot = self.glw.addPlot(colspan=2, title="Responsive cells per light level")
        self.count_plot.setLabel("left", "Cells")
        self.glw.ci.layout.setRowStretchFactor(0, 3)
        self.glw.ci.layout.setRowStretchFactor(1, 2)

        self.plots = [self.cell_plot, self.group_plot, self.count_plot]
        for p in self.plots:
            self._style_plot(p, colors)

        self.stack.addWidget(page)

        placeholder = QWidget()
        pl = QVBoxLayout(placeholder)
        self.placeholder_label = QLabel(empty_states.no_stimulus("contrast"))
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setWordWrap(True)
        pl.addWidget(self.placeholder_label)
        self.stack.addWidget(placeholder)
        self.stack.setCurrentIndex(1)

    # ── chrome ───────────────────────────────────────────────────────────────

    def _style_plot(self, p, colors):
        apply_plot_theme(p, colors)
        p.showGrid(x=True, y=True, alpha=plot_grid_alpha(colors))
        if p.titleLabel:
            p.titleLabel.setText(p.titleLabel.text, color=colors["text_secondary"],
                                 size="9pt")

    def restyle_plots(self, colors):
        colors = resolve_theme_colors(colors)
        self.glw.setBackground(colors["bg_panel"])
        for p in self.plots:
            self._style_plot(p, colors)
        self.lbl_summary.setStyleSheet(
            f"color: {colors['text_secondary']}; font-size: 11px;")
        self.refresh()

    @staticmethod
    def _level_color(i):
        return LEVEL_COLORS[i % len(LEVEL_COLORS)]

    def _measure_key(self):
        return ["f1", "f0", "f2"][self.measure_combo.currentIndex()]

    # ── data entry points ────────────────────────────────────────────────────

    def update_all(self, cluster_id):
        """Selection changed to a single cell."""
        self._cluster_id = cluster_id
        self._refresh_if_visible()

    def update_group(self, cluster_ids):
        """A tree folder was selected; its members drive the group curves.

        Deferred while the tab is hidden. A group view costs one contrast-
        response computation per member per light level — about a second for a
        40-cell folder before the cache is warm — and this is called from the
        settled-selection path, so paying it for a tab nobody is looking at
        would be felt as lag in the tree.
        """
        self._group_ids = [int(c) for c in (cluster_ids or [])]
        self._refresh_if_visible()

    def _refresh_if_visible(self):
        if self.isVisible():
            self._dirty = False
            self.refresh()
        else:
            self._dirty = True

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_dirty", False):
            self._dirty = False
            self.refresh()

    def refresh(self, *_):
        dm = self.main_window.data_manager
        if dm is None or not getattr(dm, "contrast_available", False):
            self.stack.setCurrentIndex(1)
            self.placeholder_label.setText(empty_states.no_stimulus("contrast"))
            return
        self.stack.setCurrentIndex(0)
        self._clear_curves()
        levels = dm.contrast_light_levels()
        self._draw_cell(dm, levels)
        self._draw_group(dm, levels)

    def _clear_curves(self):
        self._curves.clear()
        for p in self.plots:
            p.clear()
        if self.cell_plot.legend is not None:
            self.cell_plot.legend.clear()

    @staticmethod
    def _effective_levels(levels, entries):
        """Include fallback run keys (e.g. 'all' on unsplit files) when levels is empty."""
        if levels:
            return list(levels)
        if not entries:
            return []
        return [(k, "All trials" if k == "all" else str(k)) for k in entries.keys()]

    @staticmethod
    def _entry_responsive(entry, measure_key):
        by_m = entry.get("responsive_by_measure")
        if isinstance(by_m, dict) and measure_key in by_m:
            return bool(by_m[measure_key])
        return bool(entry.get("responsive", False))

    # ── per-cell ─────────────────────────────────────────────────────────────

    def _draw_cell(self, dm, levels):
        key = self._measure_key()
        cid = self._cluster_id
        entries = dm.get_contrast_data_for_cluster(cid) if cid is not None else None
        if not entries:
            self.lbl_summary.setText(
                "<b>Cell:</b> no contrast trials" if cid is not None else "")
            return

        use_log_x = hasattr(self, "log_x_chk") and self.log_x_chk.isChecked()
        self.cell_plot.setLogMode(x=use_log_x, y=False)
        self.group_plot.setLogMode(x=use_log_x, y=False)

        eff_levels = self._effective_levels(levels, entries)
        bits = []
        nl_ratios = []
        for i, (run, label) in enumerate(eff_levels):
            e = entries.get(run)
            if e is None:
                continue
            is_resp = self._entry_responsive(e, key)
            if self.responsive_only_chk.isChecked() and not is_resp:
                continue
            col = self._level_color(i)
            x, y = np.asarray(e["contrasts"], dtype=float), np.asarray(e[key], dtype=float)
            mask = (x > 0) if use_log_x else np.ones(len(x), dtype=bool)
            xp, yp = x[mask], y[mask]
            if not xp.size:
                continue
            pen = pg.mkPen(col, width=2 if is_resp else 1,
                           style=Qt.SolidLine if is_resp else Qt.DashLine)
            name = f"{label} ({run})" + ("" if is_resp else " — no response")
            curve = self.cell_plot.plot(xp, yp, pen=pen, symbol="o", symbolSize=5,
                                        symbolBrush=col, symbolPen=None, name=name)
            self._curves.append(curve)

            sem = {"f1": e.get("f1_sem"), "f0": e.get("f0_sem"), "f2": e.get("f2_sem")}.get(key)
            if sem is not None:
                sem_p = np.asarray(sem, dtype=float)[mask]
                if np.isfinite(sem_p).any():
                    ex = np.log10(xp) if use_log_x else xp
                    err = pg.ErrorBarItem(x=ex, y=yp, height=2 * np.nan_to_num(sem_p),
                                          pen=pg.mkPen(col, width=1))
                    self.cell_plot.addItem(err)

            # F2/F1 nonlinearity index at peak contrast (Y-like vs X-like)
            f1_top = float(e["f1"][-1]) if len(e.get("f1", [])) else np.nan
            f2_top = float(e["f2"][-1]) if len(e.get("f2", [])) else np.nan
            if np.isfinite(f1_top) and np.isfinite(f2_top) and f1_top > 1e-3:
                nl_ratios.append(f2_top / f1_top)

            if self.fit_chk.isChecked() and is_resp:
                fit = contrast_calc.fit_naka_rushton(x, y)
                if fit is not None:
                    x_lo = float(xp.min()) if use_log_x else float(x.min())
                    xf = (
                        np.geomspace(max(x_lo, 1e-4), float(x.max()), 100)
                        if use_log_x and x.max() > 0
                        else np.linspace(float(x.min()), float(x.max()), 100)
                    )
                    self.cell_plot.plot(
                        xf, contrast_calc.naka_rushton(xf, fit["r_max"], fit["c50"],
                                                       fit["n"], fit["offset"]),
                        pen=pg.mkPen(col, width=1, style=Qt.DotLine))
                    flag = "*" if fit["c50_at_bound"] else ""
                    bits.append(f"{label}: c50={fit['c50']:.2f}{flag}")

        n_resp = sum(1 for e in entries.values() if self._entry_responsive(e, key))
        summary = f"<b>Cell {cid}:</b> responds at {n_resp}/{len(entries)} levels"
        if nl_ratios:
            summary += f" &nbsp; F2/F1={float(np.nanmedian(nl_ratios)):.2f}"
        if bits:
            summary += " &nbsp; " + ", ".join(bits)
        if any("*" in b for b in bits):
            summary += " &nbsp; <i>*still rising at the top contrast</i>"
        self.lbl_summary.setText(summary)
        self.lbl_summary.setToolTip(summary)   # the label may be clipped
        self.cell_plot.enableAutoRange()

    # ── per-group ────────────────────────────────────────────────────────────

    def _draw_group(self, dm, levels):
        key = self._measure_key()
        ids = self._group_ids
        if not ids:
            self.group_plot.setTitle("Group mean — select a folder in the tree")
            self.count_plot.setTitle("Responsive cells per light level")
            self.count_plot.getAxis("bottom").setTicks([[]])
            return

        # Support unsplit files whose only key is 'all'
        eff_levels = list(levels)
        if not eff_levels:
            for cid in ids:
                sample = dm.get_contrast_data_for_cluster(cid)
                if sample:
                    eff_levels = self._effective_levels(levels, sample)
                    break

        self.group_plot.setTitle(f"Group mean ({len(ids)} cells)")
        per_level_counts, tick_labels = [], []
        for i, (run, label) in enumerate(eff_levels):
            stack, x_ref, n_resp = [], None, 0
            for cid in ids:
                entries = dm.get_contrast_data_for_cluster(cid, run=None if run == "all" else run)
                e = (entries or {}).get(run)
                if e is None:
                    continue
                if self._entry_responsive(e, key):
                    n_resp += 1
                    y_vals = np.asarray(e[key], dtype=float)
                    if x_ref is None:
                        x_ref = np.asarray(e["contrasts"], dtype=float)
                        stack.append(y_vals)
                    elif len(y_vals) == len(x_ref):
                        stack.append(y_vals)
            per_level_counts.append(n_resp)
            tick_labels.append((i, f"{label}\n{n_resp}/{len(ids)}"))

            if not stack or x_ref is None:
                continue
            arr = np.vstack(stack)
            mean = np.nanmean(arr, axis=0)
            sem = (np.nanstd(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0])
                   if arr.shape[0] > 1 else np.zeros_like(mean))
            col = self._level_color(i)
            use_log_x = hasattr(self, "log_x_chk") and self.log_x_chk.isChecked()
            gmask = (x_ref > 0) if use_log_x else np.ones(len(x_ref), dtype=bool)
            gx, gm, gs = x_ref[gmask], mean[gmask], sem[gmask]
            if not gx.size:
                continue
            self.group_plot.plot(gx, gm, pen=pg.mkPen(col, width=2), symbol="o",
                                 symbolSize=5, symbolBrush=col, symbolPen=None)
            if np.isfinite(gs).any():
                ex = np.log10(gx) if use_log_x else gx
                self.group_plot.addItem(pg.ErrorBarItem(
                    x=ex, y=gm, height=2 * np.nan_to_num(gs),
                    pen=pg.mkPen(col, width=1)))
            if self.fit_chk.isChecked():
                gfit = contrast_calc.fit_naka_rushton(x_ref, mean)
                if gfit is not None:
                    xf = (
                        np.geomspace(max(float(gx.min()), 1e-4), float(x_ref.max()), 100)
                        if use_log_x and x_ref.max() > 0
                        else np.linspace(float(x_ref.min()), float(x_ref.max()), 100)
                    )
                    self.group_plot.plot(
                        xf,
                        contrast_calc.naka_rushton(
                            xf, gfit["r_max"], gfit["c50"], gfit["n"], gfit["offset"]
                        ),
                        pen=pg.mkPen(col, width=1, style=Qt.DotLine),
                    )

        # Only cells with a measurable response contribute to the means above,
        # so the counts are needed to read them: a confident-looking curve over
        # 3 of 40 cells is not a property of the group.
        bar = pg.BarGraphItem(
            x=np.arange(len(per_level_counts)), height=per_level_counts, width=0.6,
            brushes=[pg.mkBrush(self._level_color(i))
                     for i in range(len(per_level_counts))])
        self.count_plot.addItem(bar)
        self.count_plot.getAxis("bottom").setTicks([tick_labels])
        self.count_plot.setYRange(0, max(max(per_level_counts, default=1), 1) * 1.15)
        self.group_plot.enableAutoRange()

    # ── lifecycle ────────────────────────────────────────────────────────────

    def cleanup(self):
        for p in self.plots:
            if p:
                p.clear()
        if hasattr(self.glw, "close"):
            self.glw.close()

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)
