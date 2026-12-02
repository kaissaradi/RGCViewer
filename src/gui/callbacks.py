from __future__ import annotations
import os
import threading
import time
from pathlib import Path
from qtpy.QtWidgets import QFileDialog, QMessageBox, QApplication, QLabel
from qtpy.QtCore import QThread, QThreadPool, Qt, QTimer

from ..analysis.data_manager import DataManager
from ..analysis import params_classification as pc
from ..analysis.vision_sort_check import NO_CHECK as NO_SORT_CHECK, SortCheck
from ..analysis.vision_sort_check import describe as describe_sort_check
from .workers.workers import (
    BackgroundCall,
    RefinementWorker,
    SpatialWorker,
    StandardPlotsWorker,
    KilosortLoadWorker,
    VisionLoadWorker,
    StimulusAnalysisLoadWorker,
)
from .widgets.widgets import (
    HighlightStatusPandasModel,
    TREE_COL_SPIKES,
    TREE_HEADERS,
    make_cell_row,
    make_group_row,
    refresh_tree_group_counts,
    set_count_item,
    tree_item_from_index,
)
from .panels.population_panel import (
    draw_population_timecourse_panel,
    invalidate_population_caches,
)
from .panels.feature_extraction import FeatureExtractionWindow
from . import recent_paths
from .theme import resolve_theme_colors
from typing import TYPE_CHECKING
import logging

logger = logging.getLogger(__name__)
if TYPE_CHECKING:
    from gui.main_window import MainWindow


def _show_load_progress(main_window, msg):
    """Paint a load status line now. Safe to call from a worker via BlockingQueuedConnection."""
    bar = getattr(main_window, "status_bar", None)
    if bar is not None:
        bar.showMessage(msg)
        # update(), not repaint(): the worker waits on this call, not the GUI
        # thread, so the bar paints on the next pass of the event loop. An
        # immediate repaint() landing inside another widget's paint logged
        # "Recursive repaint detected" / "paintEngine: Should no longer be
        # called" on a Vision-native open (2026-09-29).
        bar.update()


def _cache_progress_state(total, std_done, physics_done, expect_physics):
    """Map cache counters to a 0–100 bar value.

    After Kilosort the UI is already up. Two things still fill in the
    background: ISI/ACG/FR (``standard_plot_cache``) and, when Vision is
    coming, ``get_cell_physics``. Those used to share one bar that switched
    metric the moment ``vision_stas`` appeared — physics was still 0, so the
    bar jumped back to empty and sat there until standard plots finished.

    First half is spike plots, second half is physics. Vision arriving with
    physics still at 0 no longer drops the value.
    """
    if total <= 0:
        return 0, True, "Caching spike plots: %p%"
    std_frac = min(float(std_done) / total, 1.0)
    phys_frac = min(float(physics_done) / total, 1.0)
    if expect_physics:
        val = int(50.0 * std_frac + 50.0 * phys_frac)
        ready = std_done >= total and physics_done >= total
        # Physics warmup used to flip this label as soon as one STA
        # finished, while the remaining minutes were still ACG/ISI.
        label = (
            "Caching spike plots: %p%"
            if std_frac < 1.0
            else "Pre-computing Physics Cache: %p%"
        )
    else:
        val = int(100.0 * std_frac)
        ready = std_done >= total
        label = "Caching spike plots: %p%"
    return min(val, 100), ready, label


def _ensure_cache_progress_timer(main_window):
    """Main-thread timer: physics warm-up no longer emits finished_cluster."""
    timer = getattr(main_window, "_cache_progress_timer", None)
    if timer is None:
        timer = QTimer(main_window)
        timer.setInterval(250)
        timer.timeout.connect(lambda: update_cache_progress(main_window))
        main_window._cache_progress_timer = timer
    return timer


def start_cache_progress_polling(main_window):
    """Poll cache counters on the UI thread while the progress bar is visible."""
    _ensure_cache_progress_timer(main_window).start()


def stop_cache_progress_polling(main_window):
    timer = getattr(main_window, "_cache_progress_timer", None)
    if timer is not None:
        timer.stop()


def update_cache_progress(main_window):
    """Updates the main window progress bar based on actual cache state."""
    if not main_window.data_manager or main_window.data_manager.cluster_df.empty:
        return
    # Until the dataset is revealed the bar is the load indicator, and it is
    # not this function's to change (PLAN.md Q19).
    if not getattr(main_window, "_dataset_revealed", True):
        return

    dm = main_window.data_manager
    total = len(dm.cluster_df)
    if total <= 0:
        return

    physics_done = getattr(dm, "_physics_done_count", 0)
    std_done = len(getattr(dm, "standard_plot_cache", {}) or {})
    expect_physics = bool(getattr(main_window, "_expect_physics", False)) or bool(
        getattr(dm, "vision_stas", None)
    )

    val, ready, label = _cache_progress_state(
        total, std_done, physics_done, expect_physics
    )

    bar = main_window.cache_progress
    # A determinate range is required — the KS-load spinner uses (0, 0).
    if bar.minimum() == 0 and bar.maximum() == 0:
        bar.setRange(0, 100)
    bar.setFormat(label)
    bar.setValue(val)

    if ready and not getattr(main_window, "_cache_save_triggered", False):
        # Marks the warm-up milestone only. closeEvent saves again on exit, so
        # work done after this point is no longer lost.
        main_window._cache_save_triggered = True
        stop_cache_progress_polling(main_window)
        bar.hide()
        main_window.status_bar.showMessage(
            "Physics Cache Ready: UMAP and Population panels optimized.", 8000
        )
        dm.save_standard_plot_cache()


def _retire_inflight_load(main_window):
    """Detach a running dataset load so a new one can start safely.

    The Kilosort worker's ``run()`` is one long blocking call, so it cannot be
    interrupted and waiting for it would freeze the UI for the length of a
    load. Instead its signals are disconnected — its results would otherwise
    land on the DataManager the new load is about to replace — and both the
    thread and the worker are parked until it finishes on its own.

    **Both** references matter, and this is the actual crash. ``moveToThread``
    does not give the thread a Python reference to its worker, so
    ``main_window.ks_load_worker`` is the only one. The old code reassigned
    that attribute for the new load, which garbage-collected a worker whose
    ``run()`` was still executing on another thread — a segfault, not an
    exception, which is why the app vanished with no traceback.

    Returns the threads it parked, so the caller can wait for them before it
    touches anything the retired load still owns.
    """
    parked = []
    retired = getattr(main_window, "_retired_load_threads", None)
    if retired is None:
        retired = main_window._retired_load_threads = []

    # Physics warm is a plain threading.Thread; flip its stop event so
    # ensure_physics_cache returns and does not emit physics_warm_done
    # against the dataset we are about to replace.
    stop = getattr(main_window, "_physics_warm_stop", None)
    if stop is not None:
        stop.set()

    for thread_attr, worker_attr in (
        ("ks_load_thread", "ks_load_worker"),
        ("vision_load_thread", "vision_load_worker"),
        ("analysis_load_thread", "analysis_load_worker"),
        ("_grating_batch_thread", "_grating_batch_worker"),
        ("feature_worker_thread", "feature_worker"),
    ):
        thread = getattr(main_window, thread_attr, None)
        worker = getattr(main_window, worker_attr, None)
        try:
            running = thread is not None and thread.isRunning()
        except RuntimeError:
            running = False  # wrapper already deleted; nothing to retire
        if not running:
            continue

        logger.info("Retiring an in-flight load before starting a new one (%s)",
                    thread_attr)
        if worker is not None:
            if hasattr(worker, "stop"):
                try:
                    worker.stop()
                except RuntimeError:
                    pass
            for signal_name in ("finished", "progress", "error", "features_ready"):
                signal = getattr(worker, signal_name, None)
                if signal is None:
                    continue
                try:
                    signal.disconnect()
                except (TypeError, RuntimeError):
                    pass  # nothing connected, or already gone

        # Park the pair together and only release it once the thread reports
        # it has actually finished.
        entry = (thread, worker)
        retired.append(entry)

        def _drop(e=entry):
            if e in retired:
                retired.remove(e)
            try:
                e[0].deleteLater()
            except RuntimeError:
                pass

        try:
            thread.finished.connect(_drop)
            thread.quit()  # takes effect once run() returns
            parked.append(thread)
        except RuntimeError:
            pass
        setattr(main_window, thread_attr, None)
        setattr(main_window, worker_attr, None)

    return parked


def _forget_previous_dataset_views(main_window):
    """Drop view caches that outlive a DataManager (PLAN.md Q13).

    They are keyed by cluster ID, and cluster IDs repeat between runs, so
    the next run's cell 5 would be drawn from the previous run's cell 5.
    The Waveforms PCA cache and the EI map cache also key by
    DataManager.generation, which covers a worker that finishes after this.
    """
    from .panels import waveforms_panel
    waveforms_panel._PCA_CACHE.clear()
    invalidate_population_caches()
    ei_panel = getattr(main_window, "ei_panel", None)
    if ei_panel is not None and hasattr(ei_panel, "reset_for_new_dataset"):
        ei_panel.reset_for_new_dataset()
    # Pinned cells are cluster IDs of the old run (PLAN.md Q45).
    main_window._pinned_cells = []
    # A raw read queued for the old run's cell must not start on the new one.
    main_window._feature_pending = None
    types_panel = getattr(main_window, "types_panel", None)
    if types_panel is not None:
        types_panel.reset_for_new_dataset()
    main_window._suggestions = None          # suggestions belong to the old run (Q36)
    label = getattr(main_window, "suggestion_label", None)
    if label is not None:
        label.hide()


def _release_previous_dataset(main_window):
    """Free the dataset that the next load replaces.

    Assigning a new DataManager over ``main_window.data_manager`` does not
    free the old one — the panels and the worker threads still reference it —
    so without this both datasets are resident at once. The Vision EI table
    alone is more than 500 MB, and that peak is what makes the app run out of
    memory when a user moves between runs during a session.

    Stopping the workers first is also correct on its own: a spatial or
    standard-plots worker left running against the old dataset goes on
    emitting results keyed by the old run's cluster IDs, which the panels
    would apply to the new run. Cell IDs do not carry between runs, so those
    results are meaningless.

    A load that is still in flight owns the old DataManager from another
    thread, so it cannot be released here. ``_retire_inflight_load`` parks
    that thread and reports it, and the release then waits for it to finish.
    """
    stop_worker(main_window)
    # The old run's progress poll would read the NEW DataManager as soon as
    # its Kilosort files load, see a warm cache, hide "Loading dataset..."
    # and announce "Physics Cache Ready" mid-load (PLAN.md Q19).
    stop_cache_progress_polling(main_window)
    _forget_previous_dataset_views(main_window)
    parked = _retire_inflight_load(main_window)

    old_dm = getattr(main_window, "data_manager", None)
    if old_dm is None or not hasattr(old_dm, "close"):
        return

    if not parked:
        old_dm.close()
        return

    # Still running. Release it once every parked thread has returned from
    # run(); until then the load worker is free to keep writing to it.
    #
    # ``released`` guards the case where a thread reports finished more than
    # once: the emptied list would otherwise read as "all done" a second time.
    pending = list(parked)
    released = []

    def _release_when_idle(thread):
        if thread in pending:
            pending.remove(thread)
        if pending or released:
            return
        released.append(True)
        old_dm.close()

    for thread in parked:
        try:
            thread.finished.connect(lambda t=thread: _release_when_idle(t))
        except RuntimeError:
            _release_when_idle(thread)  # wrapper gone; the thread is done


def load_directory(main_window, kilosort_dir=None, dat_file=None):
    """Triggers the background loading of a Kilosort directory."""
    if kilosort_dir is None:
        ks_dir_name = QFileDialog.getExistingDirectory(
            main_window,
            "Select Kilosort Output Directory",
            recent_paths.last_dir(main_window, "kilosort"),
        )
    else:
        ks_dir_name = kilosort_dir

    if not ks_dir_name:
        return

    # Remember the *parent*: run folders sit side by side (data006, data007…),
    # so reopening the dialog inside the run you just picked would show only
    # its contents. The parent is where the next run actually lives.
    recent_paths.remember_dir(Path(ks_dir_name).parent, "kilosort")

    # A load already in flight has to be retired before its attributes are
    # overwritten below. Reassigning ks_load_thread while the old one is still
    # running drops the last reference to a live QThread, so Qt destroys it
    # mid-run — "QThread: Destroyed while thread is still running", followed by
    # the process aborting. This was always latent; it only became reachable
    # when the app started auto-loading the remembered dataset at startup,
    # because until then a session only ever performed one load.
    #
    # The same step also stops the background workers and frees the dataset
    # being replaced, so the old run does not stay resident behind the new one.
    _release_previous_dataset(main_window)

    # 1. Lock UI and Prep DataManager
    if hasattr(main_window, "show_analysis_view"):
        main_window.show_analysis_view()          # leave the welcome screen (Q49)
    main_window.central_widget.setEnabled(False)
    main_window.status_bar.showMessage("Initializing loader...")
    main_window._expect_physics = False
    main_window._cache_save_triggered = False
    # Nothing of this dataset is on screen yet, and no secondary load has
    # registered. _finalize_dataset_load flips these back when it reveals.
    main_window._load_phases_pending = set()
    main_window._dataset_revealed = False
    main_window._vision_load_succeeded = False
    main_window._deferred_stimulus_load = False
    bar = getattr(main_window, "cache_progress", None)
    if bar is not None:
        bar.setRange(0, 0)
        bar.setFormat("Loading dataset...")
        bar.show()
    main_window.data_manager = DataManager(ks_dir_name, main_window)
    main_window.setWindowTitle(f"Encore - {ks_dir_name}")

    # 2. Setup Thread and Worker
    main_window.ks_load_thread = QThread()
    main_window.ks_load_worker = KilosortLoadWorker(
        main_window.data_manager, ks_dir_name, dat_file
    )
    main_window.ks_load_worker.moveToThread(main_window.ks_load_thread)

    # 3. Connect Signals
    main_window.ks_load_thread.started.connect(main_window.ks_load_worker.run)
    main_window.ks_load_worker.progress.connect(
        lambda msg: _show_load_progress(main_window, msg),
        Qt.QueuedConnection,
    )

    # Connect the finished signal to our new UI-thread cleanup function
    main_window.ks_load_worker.finished.connect(
        lambda success, msg: _on_kilosort_loaded(
            main_window, success, msg, ks_dir_name, dat_file
        )
    )

    # 4. Fire!
    main_window.ks_load_thread.start()


def _begin_load_phase(main_window, name):
    """Register a load still owed before the dataset may be shown."""
    pending = getattr(main_window, "_load_phases_pending", None)
    if pending is None:
        pending = main_window._load_phases_pending = set()
    pending.add(name)


def _end_load_phase(main_window, name):
    """Mark *name* done and reveal the dataset if it was the last one.

    Safe to call twice for the same phase — a worker that fails still has to
    release its phase, and the failure paths are easier to read if doing so is
    unconditional.
    """
    pending = getattr(main_window, "_load_phases_pending", None)
    if pending is not None:
        pending.discard(name)
    _maybe_finalize_dataset_load(main_window)


def _maybe_finalize_dataset_load(main_window):
    """Reveal the dataset once nothing is outstanding."""
    if getattr(main_window, "_load_phases_pending", None):
        return
    _finalize_dataset_load(main_window)


def set_tab_available(main_window, panel, available):
    """Enable or disable the analysis tab that holds ``panel``.

    Never call show() or hide() on a QTabWidget page. A page shown by hand
    stays visible on top of whichever tab is current: with STAs loaded, the
    whole STA panel covered the Standard tab (PLAN.md Q29).
    """
    tabs = main_window.analysis_tabs
    tabs.setTabEnabled(tabs.indexOf(panel), bool(available))
    if hasattr(main_window, "sync_header_tab_enabled"):
        main_window.sync_header_tab_enabled()


def _finalize_dataset_load(main_window):
    """Attach every derived column, build the table once, and show the result.

    The single place a freshly opened dataset becomes visible. Everything that
    used to trail in behind the unlock — the STA quality column, the chirp
    columns, panel visibility, the UMAP feature gate — happens here instead, in
    one pass, so the user sees a loading bar and then a finished window rather
    than a table that keeps rearranging itself for the next eight seconds.

    Also where the background workers start. Holding them until now keeps
    StandardPlotsWorker's readers off the disk while the Vision and stimulus
    loads are still streaming, which matters on a network mount: those reads
    share one link, and overlapping them only makes each slower.

    Runs again, minus the reveal, when Vision is attached by hand to a run that
    is already open (File ▸ Load Vision). That path adds the same columns and
    panels, so it needs the same pass; what it must not do is re-unlock a
    window that is already unlocked or start a second StandardPlotsWorker.
    """
    dm = getattr(main_window, "data_manager", None)
    if dm is None or getattr(dm, "cluster_df", None) is None or dm.cluster_df.empty:
        return
    first_reveal = not getattr(main_window, "_dataset_revealed", False)
    main_window._dataset_revealed = True

    # 1. Every derived column, before the one and only table build.
    for attach in (
        "attach_sta_quality_column",
        "attach_chirp_qi_column",
        "attach_chirp_onoff_column",
    ):
        fn = getattr(dm, attach, None)
        if fn is None:
            continue
        try:
            fn()
        except Exception:
            logger.warning("%s failed during load finalize", attach, exc_info=True)
    _attach_grating_columns(main_window)
    _warn_if_vision_from_other_sort(main_window)

    if hasattr(main_window, "refresh_table_model"):
        main_window.refresh_table_model()

    # 2. Panels that depend on what actually loaded.
    set_tab_available(main_window, main_window.sta_panel,
                      bool(getattr(dm, "vision_stas", None)))

    if hasattr(main_window, "similarity_panel") and getattr(
        dm, "vision_available", False
    ):
        main_window.similarity_panel.on_vision_loaded()

    if hasattr(main_window, "umap_panel"):
        main_window.umap_panel.refresh_feature_availability()

    # 3. The cache bar, which from here on tracks warm-up rather than loading.
    if first_reveal:
        n_clusters = len(dm.cluster_df)
        std_ready = len(getattr(dm, "standard_plot_cache", {}) or {})
        phys_ready = int(getattr(dm, "_physics_done_count", 0) or 0)
        expect_physics = bool(getattr(main_window, "_expect_physics", False))
        bar = getattr(main_window, "cache_progress", None)
        if bar is not None:
            bar.setRange(0, 100)
            if std_ready >= n_clusters and (
                not expect_physics or phys_ready >= n_clusters
            ):
                # A previous session already wrote the pkls. Do not flash
                # "Caching spike plots: 0%" over a finished warm-up.
                bar.hide()
                main_window._cache_save_triggered = True
            else:
                bar.setValue(0)
                bar.setFormat("Caching spike plots: %p%")
                bar.show()
                start_cache_progress_polling(main_window)

        # 5. Background work, now that nothing else competes for the disk.
        start_worker(main_window)

    # 4. Hand the window back — on every pass, not only the first reveal.
    # File ▸ Load Vision locks the window before it attaches Vision to an
    # open run, and this is the only place that unlocks it again. Unlocking
    # only on first reveal left the window disabled for good after a manual
    # attach, which looked like a freeze (PLAN.md Q11). This runs
    # only once no load phase is pending, so unlocking here is always safe.
    main_window.central_widget.setEnabled(True)

    if getattr(dm, "vision_eis", None) is not None:
        dm.precompute_ei_correlations_background()
    if getattr(main_window, "_vision_load_succeeded", False):
        start_physics_warmup(main_window)

    if main_window._get_selected_cluster_id() is not None:
        on_cluster_selection_changed(main_window)


def _on_kilosort_loaded(main_window, success, message, ks_dir_name, dat_file):
    """Callback triggered on the UI thread when KilosortLoadWorker finishes."""
    if getattr(main_window, "ks_load_thread", None):
        main_window.ks_load_thread.quit()
        main_window.ks_load_thread.wait()
        main_window.ks_load_thread = None

    if not success:
        # A remembered dataset that no longer loads must not be reoffered on
        # every launch — that would leave the app unable to start cleanly until
        # the user found the setting.
        if getattr(main_window, "_reopening_remembered", False):
            recent_paths.forget_dataset()
            main_window._reopening_remembered = False
        main_window.status_bar.showMessage("Loading failed.", 5000)
        main_window.central_widget.setEnabled(True)
        bar = getattr(main_window, "cache_progress", None)
        if bar is not None:
            bar.hide()
            bar.setRange(0, 100)
        # Deferred, NOT called here. This function runs inside the worker's
        # finished-signal emission, and a modal dialog spins a nested event
        # loop that processes the worker's and thread's pending deleteLater
        # while that emission is still on the stack — an access violation, so
        # the app vanishes with no traceback. Handing the dialog to the event
        # loop lets the signal unwind first.
        QTimer.singleShot(
            0, lambda: QMessageBox.critical(main_window, "Loading Error", message)
        )
        return

    # Only a load that actually worked is worth reopening next launch.
    main_window._reopening_remembered = False
    recent_paths.remember_dataset(ks_dir_name, dat_file)
    recent_paths.remember_recent(ks_dir_name)

    n_clusters = len(main_window.data_manager.cluster_df)
    if hasattr(main_window, "refresh_run_meta"):
        main_window.refresh_run_meta()
    if hasattr(main_window, "sync_header_tab_enabled"):
        main_window.sync_header_tab_enabled()
    # Take "Checking for…" off the bar before tree / UMAP setup. That work
    # used to leave the last check message on screen and look like the
    # check itself was still running.
    main_window.status_bar.showMessage(
        f"Loaded {n_clusters} clusters. Preparing views..."
    )
    main_window.status_bar.repaint()

    # --- GUI UPDATES (Safe because we are back on the main thread) ---
    _ui_t0 = time.perf_counter()

    # 1. Raw Tab: always on. Without a raw file it shows spike rasters (Q38).
    main_window.analysis_tabs.setTabEnabled(
        main_window.analysis_tabs.indexOf(main_window.raw_panel), True
    )
    if hasattr(main_window, "sync_header_tab_enabled"):
        main_window.sync_header_tab_enabled()

    # 2. Tree/Table Population
    tree_file_path = os.path.join(ks_dir_name, "cluster_group_refined_tree.json")
    if os.path.exists(tree_file_path):
        main_window.data_manager.load_tree_structure(tree_file_path)
    else:
        populate_tree_view(main_window)
    logger.debug("load-ui tree/table: %.2fs", time.perf_counter() - _ui_t0)

    _ui_t1 = time.perf_counter()
    # Tree colours only. The table highlight path rebuilds the whole
    # model (and used to re-measure every cell) — EI correlations are
    # not ready yet, so there are no duplicates to mark.
    main_window._update_tree_view_duplicate_highlight()
    logger.debug("load-ui highlights: %.2fs", time.perf_counter() - _ui_t1)

    # 3. Note what else is still coming. The UI stays locked until it lands.
    #
    # Vision is located during the KS worker; if it found files we will
    # warm physics after that load. Tell the bar now so it does not flip
    # from a 0–100 spike-plot scale to a 0–100 physics scale (and jump
    # back to 0) when vision_stas appears.
    #
    # Nothing is revealed here. Kilosort is only the first of three loads, and
    # unlocking at this point is what made a server run feel broken: the table
    # appeared, the user started clicking, and then Vision (~8 s) and the
    # stimulus analyses (~4 s) each arrived later and rebuilt the table under
    # them. _finalize_dataset_load does the reveal once, when the dataset is
    # whole. On a local run the difference is invisible — all three finish
    # inside a second either way.
    auto_dir_early = getattr(main_window.data_manager, "_auto_vision_dir", None)
    auto_dataset_early = getattr(main_window.data_manager, "_auto_vision_dataset", None)
    main_window._expect_physics = bool(auto_dir_early and auto_dataset_early)
    main_window.cache_progress_count = 0

    main_window.load_raw_action.setEnabled(True)
    main_window.load_vision_action.setEnabled(True)
    main_window.load_classification_action.setEnabled(True)
    main_window.save_action.setEnabled(True)
    main_window.save_classification_action.setEnabled(True)
    # The .params actions check for a loaded .params file when triggered,
    # so Vision files attached later need no extra enable step.
    main_window.save_params_action.setEnabled(True)
    main_window.load_params_classification_action.setEnabled(True)
    main_window.calibrate_array_action.setEnabled(True)
    if hasattr(main_window, 'map_reference_action'):
        main_window.map_reference_action.setEnabled(True)
    # A cache can only be rebuilt once there is a run to rebuild it for.
    if hasattr(main_window, 'rebuild_cache_action'):
        main_window.rebuild_cache_action.setEnabled(True)

    # 4. Handle Vision specific UI updates
    #
    # Panel visibility is settled in _finalize_dataset_load, once Vision has
    # actually been read — deciding it here can only ever answer "no", since
    # the Vision worker has not started yet.

    # Drop everything the UMAP panel derived from the *previous* preparation
    # and re-gate its feature checkboxes against this one. Both matter here:
    # runs are sorted independently, so a stale embedding and mosaic describe
    # cells that no longer exist under those IDs, and the panel was constructed
    # back in MainWindow.__init__ when data_manager was still None, so its
    # chirp row came up disabled regardless of the dataset. Chirp/grating
    # files are only globbed here; they load after the UI unlocks, and
    # refresh_feature_availability runs again then.
    if hasattr(main_window, "umap_panel"):
        _ui_t4 = time.perf_counter()
        main_window.umap_panel.reset_for_new_dataset()
        logger.debug("load-ui umap reset: %.2fs", time.perf_counter() - _ui_t4)

    # 5. Array Transform check
    transform_path = (
        main_window.data_manager.kilosort_dir.parent
        / "transforms"
        / "array_transform.json"
    )
    if transform_path.exists() and hasattr(main_window, "standard_plots_panel"):
        main_window.standard_plots_panel.refresh_array_image(str(transform_path))
        cid = main_window._get_selected_cluster_id()
        if cid is not None:
            main_window.standard_plots_panel.update_all(cid)

    # Auto-start Vision loading if the KS worker found .ei files in the directory.
    # It runs on a SEPARATE VisionLoadWorker, but the UI stays locked until it
    # and the stimulus load are both done — see _finalize_dataset_load.
    auto_dir = getattr(main_window.data_manager, "_auto_vision_dir", None)
    auto_dataset = getattr(main_window.data_manager, "_auto_vision_dataset", None)
    if auto_dir and auto_dataset:
        _begin_load_phase(main_window, "vision")
        main_window.status_bar.showMessage(
            f"Loaded {n_clusters} clusters. Loading Vision data...", 6000
        )
        # Reuse the existing load_vision_directory plumbing but bypass the dialog
        # VisionLoadWorker is already imported at the top of this module
        main_window.vision_load_thread = QThread()
        main_window.vision_load_worker = VisionLoadWorker(
            main_window.data_manager, auto_dir, dataset_name=auto_dataset
        )
        main_window.vision_load_worker.moveToThread(main_window.vision_load_thread)
        main_window.vision_load_thread.started.connect(
            main_window.vision_load_worker.run
        )
        main_window.vision_load_worker.progress.connect(
            lambda msg: _show_load_progress(main_window, msg),
            Qt.QueuedConnection,
        )
        main_window.vision_load_worker.finished.connect(
            lambda success, msg, is_partial: _on_vision_loaded(
                main_window, success, msg, is_partial
            )
        )
        main_window.vision_load_thread.start()
    else:
        main_window.status_bar.showMessage(
            f"Successfully loaded {n_clusters} clusters.", 5000
        )

    # Run the stimulus load alongside Vision, or after it on a network mount.
    #
    # The two together need ~5.4 s of link time on the lab's CIFS share, but
    # overlapping them took 11.2 s: they share one saturated 1 GbE link, and
    # two interleaved streams of seeks slow each other by more than the
    # concurrency wins back. This is the same effect that makes io_workers 1
    # over there. On local disk they genuinely overlap, so nothing is deferred.
    if getattr(main_window.data_manager, "is_network_dataset", False) and (
        auto_dir and auto_dataset
    ):
        # Registered now, launched from _on_vision_loaded. Claiming the phase
        # up front is what stops the barrier from firing in the gap between
        # Vision finishing and this worker starting.
        if _stimulus_load_needed(main_window):
            _begin_load_phase(main_window, "stimulus")
            main_window._deferred_stimulus_load = True
    else:
        _start_stimulus_analysis_load(main_window)

    # Both loaders have been given the chance to register. If neither did,
    # Kilosort was the whole dataset and it is already time to reveal it.
    _maybe_finalize_dataset_load(main_window)


def _stimulus_load_needed(main_window):
    """True when this run has chirp/contrast/grating files worth loading."""
    dm = main_window.data_manager
    cands = getattr(dm, "_analysis_candidates", None) or {}
    return any(cands.get(k) for k in ("chirp", "contrast", "grating"))


def _start_stimulus_analysis_load(main_window, phase_already_claimed=False):
    """Unpickle chirp/contrast/grating before the dataset is revealed."""
    if not _stimulus_load_needed(main_window):
        if phase_already_claimed:
            # Claimed on the assumption there was work; release it or the
            # window never opens.
            _end_load_phase(main_window, "stimulus")
        return

    if not phase_already_claimed:
        _begin_load_phase(main_window, "stimulus")

    dm = main_window.data_manager
    main_window.analysis_load_thread = QThread()
    main_window.analysis_load_worker = StimulusAnalysisLoadWorker(dm)
    main_window.analysis_load_worker.moveToThread(main_window.analysis_load_thread)
    main_window.analysis_load_thread.started.connect(
        main_window.analysis_load_worker.run
    )
    main_window.analysis_load_worker.progress.connect(
        lambda msg: _show_load_progress(main_window, msg),
        Qt.QueuedConnection,
    )
    main_window.analysis_load_worker.finished.connect(
        lambda success, msg: _on_stimulus_analyses_loaded(main_window, success, msg)
    )
    main_window.analysis_load_thread.start()


def _finish_load_thread(main_window, thread_attr: str, worker_attr: str, label: str):
    """Quit a completed load QThread cleanly without unsafe terminate()."""
    thread = getattr(main_window, thread_attr, None)
    if thread is not None:
        try:
            thread.quit()
            if not thread.wait(2000):
                logger.warning("%s thread didn't exit cleanly; retiring safely", label)
                retired = getattr(main_window, "_retired_load_threads", None)
                if retired is None:
                    retired = []
                    main_window._retired_load_threads = retired
                retired.append(thread)
                try:
                    thread.finished.connect(
                        lambda t=thread: retired.remove(t) if t in retired else None
                    )
                    thread.finished.connect(thread.deleteLater)
                except Exception:
                    pass
        except RuntimeError:
            pass
        setattr(main_window, thread_attr, None)

    worker = getattr(main_window, worker_attr, None)
    if worker is not None:
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
        setattr(main_window, worker_attr, None)


def _on_stimulus_analyses_loaded(main_window, success, message):
    """Attach chirp columns and re-gate UMAP once the .npy files are in RAM."""
    _finish_load_thread(
        main_window, "analysis_load_thread", "analysis_load_worker", "Analysis load"
    )

    if not success:
        main_window.status_bar.showMessage(
            f"Stimulus analysis load failed: {message}", 5000
        )
        # Still owed, even on failure — otherwise the dataset is never revealed
        # and the window stays locked behind a bar that will not finish.
        _end_load_phase(main_window, "stimulus")
        return

    # The chirp columns, the UMAP re-gate and the selection refresh are applied
    # in _finalize_dataset_load, in the same pass as the Vision columns.
    main_window.status_bar.showMessage(message, 4000)
    _end_load_phase(main_window, "stimulus")


def update_tree_channels(main_window, chans_by_cluster: dict) -> int:
    """Set the tree's channel column for these cells in place (groups untouched)."""
    from .widgets.widgets import TREE_COL_CH, TREE_SORT_ROLE, format_channel
    n = 0

    def walk(item):
        nonlocal n
        for r in range(item.rowCount()):
            child = item.child(r, 0)
            if child is None:
                continue
            cid = child.data(Qt.ItemDataRole.UserRole)
            if cid is None:
                walk(child)
            elif int(cid) in chans_by_cluster:
                ch_item = item.child(r, TREE_COL_CH)
                if ch_item is not None:
                    ch = chans_by_cluster[int(cid)]
                    ch_item.setText(format_channel(ch))
                    ch_item.setData(int(ch), TREE_SORT_ROLE)
                    n += 1

    model = getattr(main_window, "tree_model", None)
    if model is not None:
        walk(model.invisibleRootItem())
    return n


def _fill_native_channels(main_window):
    """Vision-native run with placeholder seeds: channels and positions from the EIs.

    Reads the .ei once in the background (5–7 s on the share), then updates
    the table, the tree's channel column and the Vision/sort check, which
    wrongly said the STAs belonged to other cells while every cell sat on
    channel 0 (2026-09-28).
    """
    dm = main_window.data_manager
    if dm is None or not getattr(dm, "native_channels_pending", False):
        return
    main_window.status_bar.showMessage(
        "Finding each cell's electrode from its EI… (you can keep working)")

    def done(chans):
        if main_window.data_manager is not dm:
            return
        n = dm.apply_native_channels(chans)
        update_tree_channels(main_window, {c: v[0] for c, v in chans.items()})
        if hasattr(main_window, "refresh_table_model"):
            main_window.refresh_table_model()
        _warn_if_vision_from_other_sort(main_window)
        cid = main_window._get_selected_cluster_id() if hasattr(main_window, "_get_selected_cluster_id") else None
        if cid is not None and hasattr(main_window, "_draw_plots"):
            main_window._draw_plots(cid, None)
        main_window.status_bar.showMessage(f"Electrodes from the EIs: {n} cells.", 6000)

    def failed(exc):
        logger.warning("channels from the EIs failed", exc_info=exc)
        main_window.status_bar.showMessage(f"Could not read the EIs for channels: {exc}", 8000)

    _run_in_background(main_window, dm.native_channels_from_eis, done, failed)


def _on_vision_native_loaded(main_window, success, message, vision_dir_name):
    """Cleanup and GUI update after StandaloneVisionWorker finishes."""
    _finish_load_thread(
        main_window, "vision_load_thread", "vision_load_worker", "Vision native load"
    )

    # --- Always re-enable UI, even on failure ---
    main_window.central_widget.setEnabled(True)

    if not success:
        main_window.status_bar.showMessage("Loading failed.", 5000)
        _crit = QMessageBox.critical
        QTimer.singleShot(
            0, lambda _fn=_crit: _fn(main_window, "Loading Error", message)
        )
        return

    if getattr(main_window, "data_manager", None) is not None:
        main_window.data_manager.main_window = main_window

    # --- Raw tab: no .bin in Vision-native mode, so it shows spike rasters (Q38) ---
    main_window.analysis_tabs.setTabEnabled(
        main_window.analysis_tabs.indexOf(main_window.raw_panel), True
    )

    # --- Populate tree and tables ---
    populate_tree_view(main_window)
    main_window._update_tree_view_duplicate_highlight()
    # The header said "No run loaded" after a native open (2026-09-28).
    if hasattr(main_window, "refresh_run_meta"):
        main_window.refresh_run_meta()
    # Placeholder seed electrodes: find each cell's electrode from its EI.
    _fill_native_channels(main_window)

    # --- Drop the previous dataset's UMAP results ---
    # Path A of load_vision_directory builds a brand-new DataManager, so this is
    # a different preparation just as much as a Kilosort load is. Same reasoning
    # as in _on_kilosort_loaded. reset_for_new_dataset() re-gates the feature
    # checkboxes itself, which this path was not doing at all before.
    if hasattr(main_window, "umap_panel"):
        main_window.umap_panel.reset_for_new_dataset()

    # --- Enable actions ---
    main_window.load_raw_action.setEnabled(True)
    main_window.save_action.setEnabled(True)
    main_window.save_classification_action.setEnabled(True)
    # The .params actions check for a loaded .params file when triggered,
    # so Vision files attached later need no extra enable step.
    main_window.save_params_action.setEnabled(True)
    main_window.load_params_classification_action.setEnabled(True)
    if hasattr(main_window, 'map_reference_action'):
        main_window.map_reference_action.setEnabled(True)
    # A cache can only be rebuilt once there is a run to rebuild it for.
    if hasattr(main_window, 'rebuild_cache_action'):
        main_window.rebuild_cache_action.setEnabled(True)

    # --- STA tab only when there are STAs ---
    set_tab_available(main_window, main_window.sta_panel,
                      bool(main_window.data_manager.vision_stas))

    # Vision-native runs never go through the phase barrier — there is only one
    # load — but mark the dataset shown so a later hand-attached Vision load
    # takes the refresh path rather than trying to reveal it again.
    main_window._dataset_revealed = True
    main_window._vision_load_succeeded = True

    # --- Start standard plots background worker ---
    start_worker(main_window)

    # --- Kick off EI correlation precompute on background thread ---
    if main_window.data_manager.vision_eis is not None:
        main_window.data_manager.precompute_ei_correlations_background()
        main_window.status_bar.showMessage(
            "Vision loaded. Computing EI correlations in background...", 4000
        )

    if success:
        start_physics_warmup(main_window)


def rebuild_physics_cache(main_window):
    """Delete the persisted physics caches and recompute them from source.

    The safety valve behind the File ▸ Rebuild Physics Cache action: if a run's
    ``feature_cache.pkl`` is stale or corrupt there is otherwise no way out of
    it from inside the app. Deletes the pkls, clears RAM, then re-runs the
    normal warm-up — which writes fresh files at the end, so the cache is
    *overwritten*, not merely dropped.
    """
    dm = main_window.data_manager
    if dm is None or dm.cluster_df is None or dm.cluster_df.empty:
        QMessageBox.information(
            main_window,
            "Rebuild Physics Cache",
            "Load a dataset first — there is no cache to rebuild.",
        )
        return

    reply = QMessageBox.question(
        main_window,
        "Rebuild Physics Cache",
        "Recompute and overwrite the cached physics for this run?\n\n"
        "The cached ISI/ACG, physics and grating DS/OS files are deleted and "
        "rebuilt from source. This takes as long as a first-time load.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    if reply != QMessageBox.StandardButton.Yes:
        return

    removed = dm.rebuild_caches()
    logger.info("Rebuild requested by user; removed %s", removed or "nothing")

    # start_worker() resets _cache_save_triggered and re-queues every cluster
    # (the caches it checks are now empty), so the save fires again at the end.
    start_worker(main_window)
    start_physics_warmup(main_window, fill_grating=True)
    main_window.status_bar.showMessage("Rebuilding physics cache...", 5000)


def _warn_if_vision_from_other_sort(main_window):
    """Log and show (no dialog) when the Vision files look made from another sort.

    No modal here on purpose; see the note in _on_vision_loaded. Ctrl+S
    repeats the warning in its dialog, where a wrong pairing would do harm.
    """
    try:
        _show_vision_sort_check(main_window, main_window.data_manager.vision_sort_check())
    except Exception:
        # A warning must never stop a dataset from opening.
        logger.warning("Vision/sort pairing check failed", exc_info=True)


def _show_vision_sort_check(main_window, check):
    if not isinstance(check, SortCheck):
        return
    dm = main_window.data_manager
    # A permanent status-bar label: a timed message is overwritten by the
    # next progress message within seconds.
    label = getattr(main_window, "vision_sort_warning_label", None)
    if label is None:
        label = QLabel()
        main_window.status_bar.addPermanentWidget(label)
        main_window.vision_sort_warning_label = label
    label.setVisible(check.warn)
    if check.warn:
        msg = describe_sort_check(check)
        logger.warning("%s (%s)", msg, getattr(dm, "_vision_source", None))
        # status_mua_text: the palette's AA-safe yellow text (docs/design/palette.md)
        get_colors = getattr(main_window, "get_current_colors", None)
        colors = resolve_theme_colors(get_colors() if callable(get_colors) else None)
        label.setStyleSheet(f"color: {colors['status_mua_text']}; padding: 0 8px;")
        label.setText(check.short)
        label.setMinimumWidth(label.sizeHint().width())
        label.setToolTip(msg)
        main_window.status_bar.showMessage(f"Warning: {msg}", 30000)
    elif check.decided:
        logger.info("Vision/sort pairing OK: R² %.2f over %d cells",
                    check.r2_robust, check.n_cells)


def _attach_grating_columns(main_window):
    """DS/OS, DSI and OSI table columns at the population slider threshold."""
    dm = getattr(main_window, "data_manager", None)
    fn = getattr(dm, "attach_grating_columns", None)
    if fn is None:
        return False
    try:
        return bool(fn(getattr(main_window, "dsos_threshold", None)))
    except Exception:
        logger.warning("attach_grating_columns failed", exc_info=True)
        return False


def refresh_grating_columns(main_window):
    """Recompute the grating columns and rebuild the table (keeps sort/selection)."""
    if _attach_grating_columns(main_window) and hasattr(main_window, "refresh_table_model"):
        main_window.refresh_table_model()


def maybe_fill_grating_cache(main_window, cluster_ids=None):
    """Background DSI/OSI for cells that are not already cached.

    Started with physics warm-up so DS/OS is part of the same cache pass,
    not a second wait after it. Untuned cells skip the permutation test,
    so this is cheap relative to the old 1000-shuffle full sweep.
    """
    dm = getattr(main_window, "data_manager", None)
    if dm is None or getattr(dm, "cluster_df", None) is None:
        return
    if cluster_ids is None:
        try:
            cluster_ids = dm.cluster_df["cluster_id"].astype(int).tolist()
        except Exception:
            return
    missing = dm.grating_ids_needing_compute(cluster_ids)
    if not missing:
        return
    existing = getattr(main_window, "_grating_batch_thread", None)
    if existing is not None and existing.isRunning():
        return
    _start_grating_batch(main_window, missing)


def _start_grating_batch(main_window, cluster_ids):
    """Run GratingBatchWorker for *cluster_ids* and persist when it finishes."""
    from .workers.workers import GratingBatchWorker

    ids = [int(c) for c in cluster_ids]
    if not ids:
        return

    def _on_progress(done, total):
        main_window.status_bar.showMessage(
            f"Computing grating DS/OS tuning... ({done}/{total})"
        )

    thread = QThread()
    worker = GratingBatchWorker(main_window.data_manager, ids)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    def _on_batch_finished():
        if getattr(main_window, "_grating_batch_thread", None) is not thread:
            return
        main_window.status_bar.showMessage(
            "Grating DS/OS tuning computed for all clusters.", 4000
        )
        dm = getattr(main_window, "data_manager", None)
        if dm is not None:
            dm.save_standard_plot_cache()
        # The table's DS/OS columns were blank for cells the batch had not
        # reached yet when the dataset opened.
        refresh_grating_columns(main_window)
        if getattr(main_window, "population_view_enabled", False):
            canvas = getattr(main_window, "pop_mosaic_canvas", None)
            if canvas is not None and hasattr(canvas, "_pop_plot_state"):
                try:
                    del canvas._pop_plot_state
                except Exception:
                    canvas._pop_plot_state = {}
            # Defer so this does not nest a matplotlib draw inside a
            # selection/paint that is already running.
            QTimer.singleShot(0, main_window._draw_population_panel_initial)
        thread.quit()
        thread.wait(2000)
        try:
            worker.deleteLater()
            thread.deleteLater()
        except RuntimeError:
            pass
        if getattr(main_window, "_grating_batch_thread", None) is thread:
            main_window._grating_batch_thread = None
            main_window._grating_batch_worker = None

    worker.progress.connect(_on_progress)
    worker.finished.connect(_on_batch_finished)
    main_window._grating_batch_thread = thread
    main_window._grating_batch_worker = worker
    thread.start()


def start_physics_warmup(main_window, all_ids=None, fill_grating=True):
    """Queue physics warm-up and, by default, grating DS/OS in parallel.

    Called once per dataset load and again by Rebuild Physics Cache.
    Grating used to wait until physics finished, so the DS/OS pass felt
    like a second load. Both read from RAM (spikes / raw grating trials)
    so they can run at the same time. ``fill_grating=False`` skips DS/OS.

    Nothing here computes on the GUI thread: ``_warm_physics`` runs on a
    daemon thread. Grating uses a QThread started here (GUI thread).
    """
    if all_ids is None:
        all_ids = (
            main_window.data_manager.cluster_df["cluster_id"].astype(int).tolist()
        )
    _all_ids = all_ids

    def _on_physics_warm_done():
        # Self-disconnect so repeated Vision loads in one session don't
        # stack duplicate connections.
        try:
            main_window.physics_warm_done.disconnect(_on_physics_warm_done)
        except (RuntimeError, TypeError):
            pass

    main_window.physics_warm_done.connect(_on_physics_warm_done)

    warm_stop = threading.Event()
    prev_stop = getattr(main_window, "_physics_warm_stop", None)
    if prev_stop is not None:
        prev_stop.set()
    main_window._physics_warm_stop = warm_stop
    dm_for_warm = main_window.data_manager

    def _warm_physics():
        if warm_stop.is_set():
            return
        # max_workers unset: the DataManager picks it from where the run
        # lives — 4 locally, 1 on a network mount (storage.io_workers).
        dm_for_warm.ensure_physics_cache(_all_ids, stop_event=warm_stop)
        if warm_stop.is_set():
            return
        main_window.physics_warm_done.emit()

    # Start now. Waiting for StandardPlotsWorker.all_done used to reset the
    # bar to 0 and, if that signal had already fired (empty queue), skip
    # physics entirely. get_cell_physics shares get_standard_plot_data's
    # per-cell lock, so the two workers do not recompute the same ACG.
    warm_thread = threading.Thread(
        target=_warm_physics, daemon=True, name="physics-warm"
    )
    main_window._physics_warm_thread = warm_thread
    warm_thread.start()

    if fill_grating:
        maybe_fill_grating_cache(main_window, _all_ids)


def load_vision_directory(main_window):
    """Smart router: Loads Vision-only if no KS exists, otherwise appends Vision to KS."""
    vision_dir_name = QFileDialog.getExistingDirectory(
        main_window,
        "Select Vision Analysis Directory",
        recent_paths.last_dir(main_window, "vision"),
    )
    if not vision_dir_name:
        return

    recent_paths.remember_dir(Path(vision_dir_name).parent, "vision")

    main_window.central_widget.setEnabled(False)

    # PATH A: Standalone Vision Load (No Kilosort loaded, or already in Vision-only mode)
    if not main_window.data_manager or getattr(
        main_window.data_manager, "is_vision_only", False
    ):
        main_window.status_bar.showMessage("Initializing Vision-native loader...")
        # Leave the welcome screen, as a Kilosort open does. Without this a
        # Vision-native run loaded behind the welcome page and the window
        # looked empty after "loaded" (2026-09-28, regression from Q49).
        if hasattr(main_window, "show_analysis_view"):
            main_window.show_analysis_view()

        # Retire any load still in flight, stop the workers, and free the
        # dataset this one replaces — see _release_previous_dataset().
        _release_previous_dataset(main_window)

        # Initialize a fresh DataManager and set the flag immediately
        main_window.data_manager = DataManager(vision_dir_name, main_window)
        main_window.data_manager.is_vision_only = True
        main_window.setWindowTitle(
            f"Encore - {Path(vision_dir_name).name} (Vision Native)"
        )

        from .workers.workers import StandaloneVisionWorker

        main_window.vision_load_thread = QThread()
        main_window.vision_load_worker = StandaloneVisionWorker(
            main_window.data_manager, vision_dir_name
        )
        main_window.vision_load_worker.moveToThread(main_window.vision_load_thread)

        main_window.vision_load_worker.finished.connect(
            lambda success, msg: _on_vision_native_loaded(
                main_window, success, msg, vision_dir_name
            )
        )

    # PATH B: Append Vision to Kilosort (Standard flow)
    else:
        # Guard against overwriting an already-running Vision load thread
        existing_vt = getattr(main_window, "vision_load_thread", None)
        try:
            if existing_vt is not None and existing_vt.isRunning():
                main_window.central_widget.setEnabled(True)
                main_window.status_bar.showMessage(
                    "Vision data is already loading; wait for it to finish.", 5000
                )
                return
        except RuntimeError:
            pass
        main_window.status_bar.showMessage(
            "Appending Vision data to Kilosort dataset..."
        )
        # A physics warm-up may still be reading the previous Vision files.
        # Stop it now: its results would describe the old files, and it would
        # compete with this load for the network link.
        stop = getattr(main_window, "_physics_warm_stop", None)
        if stop is not None:
            stop.set()
        main_window.vision_load_thread = QThread()
        main_window.vision_load_worker = VisionLoadWorker(
            main_window.data_manager, vision_dir_name
        )
        main_window.vision_load_worker.moveToThread(main_window.vision_load_thread)

        main_window.vision_load_worker.finished.connect(
            lambda success, msg, is_partial: _on_vision_loaded(
                main_window, success, msg, is_partial
            )
        )

    main_window.vision_load_thread.started.connect(main_window.vision_load_worker.run)
    main_window.vision_load_worker.progress.connect(
        lambda msg: _show_load_progress(main_window, msg),
        Qt.QueuedConnection,
    )
    main_window.vision_load_thread.start()


def _on_vision_loaded(main_window, success, message, is_partial):
    """Callback triggered on the UI thread when VisionLoadWorker finishes."""
    _finish_load_thread(
        main_window, "vision_load_thread", "vision_load_worker", "Vision load"
    )

    # No unlock here. During an ordinary open this runs while the load is still
    # in progress; _finalize_dataset_load hands the window back once every
    # phase is in. A hand-attached Vision load reaches that same function with
    # the window already unlocked, so nothing is owed either way.
    main_window._vision_load_succeeded = bool(success)
    if hasattr(main_window, "refresh_run_meta"):
        main_window.refresh_run_meta()
    if hasattr(main_window, "sync_header_tab_enabled"):
        main_window.sync_header_tab_enabled()

    if success and not is_partial:
        invalidate_population_caches()
        main_window.status_bar.showMessage(message, 5000)
    elif is_partial:
        invalidate_population_caches()
        main_window.status_bar.showMessage(
            f"Loaded partial Vision data: {message}", 5000
        )
        _warn = QMessageBox.warning
        QTimer.singleShot(
            0,
            lambda _fn=_warn: _fn(
                main_window,
                "Vision Loading Warning",
                f"Could not load all Vision data, but some files were found.\n{message}",
            ),
        )
    else:
        main_window.status_bar.showMessage("Vision loading failed.", 5000)
        main_window._expect_physics = False
        update_cache_progress(main_window)
        _crit = QMessageBox.critical
        QTimer.singleShot(
            0,
            lambda _fn=_crit: _fn(
                main_window, "Vision Loading Error", message
            ),
        )

    # The STA panel, the sta_snr column, the EI precompute and the physics
    # warm-up all happen in _finalize_dataset_load now, together with the chirp
    # columns from the stimulus load. Doing them here meant two table rebuilds
    # seconds apart on a slow mount, each one dropping the user's selection.
    #
    # No provenance dialog on this path either. Partial overlap between the
    # .sta id set and the sort is the normal case, not a stale file: the noise
    # run is sorted on its own and simply does not yield an STA for every unit.
    # 20260715A/data007-010 is typical — 678 of 731 .sta cells match, and the
    # leftovers are cells without a usable STA. Raising a box for that trained
    # the user to click through a dialog on every single open, and a modal one
    # here would additionally stall the warm-up (a nested event loop blocks
    # start_physics_warmup, which is what drives _physics_done_count to
    # completion — and with it the save_standard_plot_cache that makes the
    # *next* open a warm one).

    # On a network mount the stimulus load waits for this one so the two do not
    # interleave over the same link. Launched before the phase below is
    # released: the barrier must never see an empty pending set in between.
    if getattr(main_window, "_deferred_stimulus_load", False):
        main_window._deferred_stimulus_load = False
        _start_stimulus_analysis_load(main_window, phase_already_claimed=True)

    _end_load_phase(main_window, "vision")


def redraw_population_panels(main_window: MainWindow, subset=None):
    # draws the middle panel (and optionally clears bottom)
    # If an explicit subset is provided by the caller, use it; otherwise derive it.
    if subset is None:
        subset = main_window._get_pop_subset_ids()

    # Import and call all population plots. draw_population_dsos_plot
    # (the standalone array-space DS/OS probe map) was removed — DS/OS is
    # now drawn directly on the Population Receptive Fields plot via
    # _draw_dsos_markers, called from draw_population_rfs_plot itself.
    from .panels.population_panel import (
        draw_population_acg_panel,
        draw_population_fr_panel,
    )

    draw_population_timecourse_panel(main_window, subset_ids=subset)
    draw_population_acg_panel(main_window, subset_ids=subset)
    draw_population_fr_panel(main_window, subset_ids=subset)
    # A full redraw rebuilds the axes; lay the selected / pinned cells back on.
    refresh_population_overlays(main_window)


def refresh_population_overlays(main_window, cluster_id=None):
    """Selected + pinned cells over the population panes (PLAN.md Q45)."""
    from .panels.population_compare import update_overlays
    try:
        if cluster_id is None:
            cluster_id = main_window._get_selected_cluster_id()
        update_overlays(main_window, cluster_id, getattr(main_window, "_pinned_cells", []))
    except Exception:
        logger.warning("population overlay update failed", exc_info=True)


def on_cluster_selection_changed(main_window: MainWindow):
    """
    Handles a cluster selection by delegating to the main window controller.

    OPTIMIZED: Direct plotting calls removed.
    main_window.update_cluster_views() now orchestrates:
      - Tier 1: Immediate updates (RFs, Histograms, Cached Data)
      - Tier 2: Debounced updates (Raw Data, Heavy Feature Extraction)
    """
    cluster_id = main_window._get_selected_cluster_id()

    if cluster_id is not None:
        # Single unit selected
        # Delegate to the controller to handle immediate vs delayed updates
        main_window.update_cluster_views(cluster_id)

    else:
        # Group Folder selected (Tree View)
        if main_window.view_stack.currentIndex() == 0:  # Tree View
            sel_model = main_window.tree_view.selectionModel()
            selection = sel_model.selectedIndexes() if sel_model is not None else []
            if selection:
                item = tree_item_from_index(
                    main_window.tree_model, selection[0]
                )

                # Check if it is a group (groups store None in UserRole)
                if item and item.data(Qt.ItemDataRole.UserRole) is None:
                    main_window._pending_folder_item = item
                    main_window.folder_selection_timer.start()
                    return


def on_spatial_data_ready(main_window: MainWindow, cluster_id: int, _features: dict):
    """Callback for when heavyweight spatial features are ready from the worker."""
    # The EI panel queues this work on a Kilosort-only run and shows
    # "Loading spatial features…"; redraw it once the result is in. This
    # used to compare against a `summary_tab` that no longer exists, which
    # raised AttributeError in the slot and aborted the app (PLAN.md Q22).
    current_id = main_window._get_selected_cluster_id()
    ei_panel = getattr(main_window, "ei_panel", None)
    if (
        cluster_id == current_id
        and ei_panel is not None
        and main_window.analysis_tabs.currentWidget() is ei_panel
    ):
        ei_panel.update_ei([cluster_id])
        main_window.status_bar.showMessage("Spatial analysis complete.", 2000)


def on_refine_cluster(main_window: MainWindow):
    """Starts the cluster refinement process in a background thread."""
    cluster_id = main_window._get_selected_cluster_id()
    if cluster_id is None:
        QMessageBox.warning(
            main_window,
            "No Cluster Selected",
            "Please select a cluster from the table to refine.",
        )
        return

    main_window.refine_button.setEnabled(False)
    main_window.status_bar.showMessage(
        f"Starting refinement for Cluster {cluster_id}..."
    )

    main_window.refine_thread = QThread()
    main_window.refinement_worker = RefinementWorker(
        main_window.data_manager, cluster_id
    )
    main_window.refinement_worker.moveToThread(main_window.refine_thread)
    main_window.refinement_worker.finished.connect(
        main_window.handle_refinement_results
    )
    main_window.refinement_worker.error.connect(main_window.handle_refinement_error)
    main_window.refinement_worker.progress.connect(
        lambda msg: main_window.status_bar.showMessage(msg, 3000)
    )
    main_window.refine_thread.started.connect(main_window.refinement_worker.run)
    main_window.refine_thread.start()


def handle_refinement_results(
    main_window: MainWindow, parent_id: int, new_clusters: list[int]
):
    """Handles the results from a successful refinement operation."""
    main_window.status_bar.showMessage(
        f"Refinement of C{parent_id} complete. Found {len(new_clusters)} sub-clusters.",
        5000,
    )
    main_window.data_manager.update_after_refinement(parent_id, new_clusters)
    invalidate_population_caches()
    # Refresh the tree view to show updated cluster information
    populate_tree_view(main_window)
    main_window.refine_button.setEnabled(True)
    main_window.save_action.setEnabled(True)
    if hasattr(main_window, 'map_reference_action'):
        main_window.map_reference_action.setEnabled(True)
    main_window.setWindowTitle("*Encore (unsaved changes)")
    main_window.refine_thread.quit()
    main_window.refine_thread.wait()


def handle_refinement_error(main_window: MainWindow, error_message: str):
    """Handles an error from the refinement worker."""
    QMessageBox.critical(main_window, "Refinement Error", error_message)
    main_window.status_bar.showMessage("Refinement failed.", 5000)
    main_window.refine_button.setEnabled(True)
    main_window.refine_thread.quit()
    main_window.refine_thread.wait()


# In callbacks.py
def on_save_action(main_window: MainWindow):
    """Handles the save action from the menu or UMAP button."""
    if not main_window.data_manager:
        QMessageBox.warning(
            main_window, "No Data", "No DataManager found. Load data first."
        )
        return

    # Default beside the data it describes; fall back to wherever the user last
    # saved when no dataset path is available.
    if main_window.data_manager.info_path:
        original_path = main_window.data_manager.info_path
        suggested = recent_paths.suggested_path(
            main_window,
            "export",
            f"{original_path.stem}_refined.tsv",
            preferred_dir=original_path.parent,
        )
    else:
        suggested = recent_paths.suggested_path(
            main_window,
            "export",
            "classification_export.tsv",
            preferred_dir=main_window.data_manager.kilosort_dir,
        )

    # This dialog MUST appear if the function is reached
    save_path, _ = QFileDialog.getSaveFileName(
        main_window, "Save Classification Results", suggested, "TSV Files (*.tsv)"
    )

    if save_path:
        recent_paths.remember_dir(save_path, "export")
        # This calls the actual file-writing logic
        save_results(main_window, save_path)


UNCLASSIFIED_GROUP_NAME = "Unclassified"
# Kilosort's label folders at the root of the tree (good / mua / noise, or
# "Unknown" when the run has none). They say where a cell came from, not
# its class, so they are not written into the classification: a cell in
# good/ON/brisk sustained is "All/ON/brisk sustained" (user 2026-09-28).
KS_LABEL_FOLDERS = frozenset({"good", "mua", "noise", "unsorted", "unknown"})


def tree_vision_groups(main_window):
    """``[(vision id, [group, subgroup, ...]), ...]`` for every cell in the tree.

    Cells in the root "Unclassified" group get ``None``; cells at the root
    get ``[]``. A Kilosort label folder at the root (KS_LABEL_FOLDERS) is
    not part of the path. Ids go through DataManager's translation
    (AGENTS.md Law 1).
    """
    dm = main_window.data_manager
    out = []

    def recurse(item, groups):
        for i in range(item.rowCount()):
            child = item.child(i)
            cluster_id = child.data(Qt.ItemDataRole.UserRole)
            if cluster_id is not None:
                out.append((dm.get_vision_id_for_cluster(int(cluster_id)), groups))
            elif groups == [] and child.text() == UNCLASSIFIED_GROUP_NAME:
                recurse(child, None)
            elif item is root and child.text().strip().lower() in KS_LABEL_FOLDERS:
                recurse(child, [])
            else:
                recurse(child, None if groups is None else [*groups, child.text()])

    root = main_window.tree_model.invisibleRootItem()
    recurse(root, [])
    return out


def tree_cluster_groups(main_window):
    """Cluster id → name of the group the cell sits in (its innermost folder)."""
    out = {}

    def recurse(item):
        for i in range(item.rowCount()):
            child = item.child(i)
            cluster_id = child.data(Qt.ItemDataRole.UserRole)
            if cluster_id is None:
                recurse(child)
            elif item is not root:
                out[int(cluster_id)] = item.text()

    root = main_window.tree_model.invisibleRootItem()
    recurse(root)
    return out


def vision_classification_lines(main_window):
    """The tree as Vision classification lines: ``"<vision id>  All/<path>/"``.

    Same format as a Vision classification.txt: two spaces, an ``All/`` root,
    a trailing slash. Every cell is written; one with no class (the root
    "Unclassified" group, or straight in a Kilosort label folder) is
    ``All/``. Both File ▸ Save and File ▸ Save Classification write this, so
    the two files agree.
    """
    return [f"{vid}  All/" + "".join(f"{g}/" for g in (groups or []))
            for vid, groups in tree_vision_groups(main_window)]


def vision_class_ids(main_window):
    """Vision id → ``classID`` string for the .params file.

    ``"All/ON/brisk transient"``; ``"All"`` for cells at the root or in the
    root "Unclassified" group. A "/" inside a group name makes a sub-level,
    as it does in the .txt export.
    """
    return {vid: pc.class_path(pc.class_groups("/".join(groups or [])))
            for vid, groups in tree_vision_groups(main_window)}


def save_results(main_window, output_path):
    """Saves internal data AND the Vision-compatible text file."""
    try:
        # 1. Save internal TSV and JSON tree (works in both Kilosort & Vision-native modes)
        df = main_window.data_manager.cluster_df
        final_df = df[["cluster_id"]].copy()
        if "KSLabel" in df.columns:
            base_labels = df["KSLabel"].tolist()
        else:
            base_labels = ["Unclassified"] * len(df)
        # KSLabel follows menu moves only; a drag-and-drop leaves it stale, so
        # trashed cells were saved as "good". The label is the cell's group.
        tree_groups = tree_cluster_groups(main_window)
        final_df["KSLabel"] = [tree_groups.get(int(c), lab) for c, lab
                               in zip(final_df["cluster_id"], base_labels)]
        out_p = Path(output_path)
        if out_p.suffix.lower() != ".tsv":
            out_p = out_p.with_suffix(".tsv")
        final_df.to_csv(str(out_p), sep="\t", index=False)
        tree_save_path = str(out_p.with_name(f"{out_p.stem}_tree.json"))
        try:
            main_window.data_manager.save_tree_structure(
                tree_save_path, tree_model=main_window.tree_model
            )
        except TypeError:
            main_window.data_manager.save_tree_structure(tree_save_path)

        # 2. Export the Vision-compatible .txt classification. This used to
        # write "id path/" with no All/ root and one space, which does not
        # match Vision's format (PLAN.md Q24).
        txt_output_path = str(out_p.with_suffix(".txt"))
        with open(txt_output_path, "w") as f:
            f.write("\n".join(vision_classification_lines(main_window)) + "\n")

        main_window.status_bar.showMessage("Saved: .tsv, .json, and Vision .txt", 5000)
    except Exception as e:
        QMessageBox.critical(main_window, "Save Error", f"Could not save files: {e}")


def apply_good_filter(main_window: MainWindow):
    """Filters the tree view to show only 'good' clusters."""
    if main_window.data_manager is None:
        return
    cdf = main_window.data_manager.cluster_df
    if cdf is None or "KSLabel" not in cdf.columns:
        main_window.status_bar.showMessage("No Kilosort 'good' labels in this dataset.", 3000)
        return

    df = cdf[cdf["KSLabel"] == "good"].copy()

    populate_tree_view(main_window, df)


def reset_views(main_window: MainWindow):
    """Resets the views to their original, unfiltered state."""
    if main_window.data_manager is None:
        return
    # Repopulate the tree with original data
    populate_tree_view(main_window)


def start_worker(main_window: MainWindow):
    """Starts the background worker threads (spatial features + standard plots)."""
    main_window._cache_save_triggered = False
    if (
        main_window.worker_thread is not None
        or getattr(main_window, "standard_worker_thread", None) is not None
    ):
        stop_worker(main_window)

    # --- Spatial features worker (existing behaviour) ---
    main_window.worker_thread = QThread()
    main_window.spatial_worker = SpatialWorker(main_window.data_manager)
    main_window.spatial_worker.moveToThread(main_window.worker_thread)
    main_window.worker_thread.started.connect(main_window.spatial_worker.run)
    main_window.spatial_worker.result_ready.connect(main_window.on_spatial_data_ready)
    main_window.worker_thread.start()

    # --- NEW: Standard plots worker for ISI/ACG/FR caching ---
    main_window.standard_worker_thread = QThread()
    main_window.standard_plots_worker = StandardPlotsWorker(main_window.data_manager)
    main_window.standard_plots_worker.moveToThread(main_window.standard_worker_thread)

    # Connect the progress bar signal BEFORE starting or queueing
    main_window.standard_plots_worker.finished_cluster.connect(
        lambda cid: update_cache_progress(main_window)
    )
    # Auto-refresh the Standard Plots panel when the viewed cluster becomes ready
    main_window.standard_plots_worker.finished_cluster.connect(
        main_window.on_standard_plot_ready
    )

    main_window.standard_worker_thread.started.connect(
        main_window.standard_plots_worker.run
    )
    main_window.standard_worker_thread.start()

    # Kick off low-priority background caching for all clusters
    dm = main_window.data_manager
    if dm is not None and not dm.cluster_df.empty:
        main_window.cache_progress_count = 0

        for cid in dm.cluster_df["cluster_id"]:
            cid_int = int(cid)

            # Check if it's already cached. feature_cache presence is not
            # enough — the ACG pass leaves half-built {"acg": ...} rows behind,
            # and treating those as done would skip the cell's physics.
            has_std = cid_int in getattr(dm, "standard_plot_cache", {})
            has_feat = bool(
                getattr(dm, "feature_cache", {}).get(cid_int, {}).get("_computed")
            )

            if not (has_std and has_feat):
                # Only queue cells that actually need math done
                main_window.standard_plots_worker.add_to_queue(cid_int)

        # Update once after queueing/checking all
        update_cache_progress(main_window)


def _cell_row_from_record(record):
    """Build an ID / Spikes / Ch row from a DataFrame row or namedtuple."""
    if hasattr(record, "_asdict"):
        cluster_id = record.cluster_id
        n_spikes = getattr(record, "n_spikes", None)
        best_chan = getattr(record, "best_chan", None)
    else:
        cluster_id = record["cluster_id"]
        n_spikes = record["n_spikes"] if "n_spikes" in record.index else None
        best_chan = record["best_chan"] if "best_chan" in record.index else None
    return make_cell_row(cluster_id, n_spikes, best_chan)


def populate_tree_view(main_window: MainWindow, df=None):
    """
    Builds the tree and table from the cluster data.

    Args:
        main_window: The main window instance.
        df: Optional dataframe to use. If None, uses main_window.data_manager.cluster_df.
    """
    if df is None:
        df = main_window.data_manager.cluster_df

    # --- Populate Table View ---
    main_window.main_cluster_model = HighlightStatusPandasModel(df)
    main_window.setup_table_model(main_window.main_cluster_model)

    # --- Populate Tree View ---
    main_window.tree_view.setUpdatesEnabled(False)
    model = main_window.tree_model
    model.clear()  # Clear any previous data
    model.setHorizontalHeaderLabels(list(TREE_HEADERS))

    # Use a copy for tree construction to ensure we have KSLabel without warning
    df_tree = df.copy()
    if "KSLabel" not in df_tree.columns:
        df_tree["KSLabel"] = "Unknown"

    # Pre-compute string conversions ONCE (O(n) total, not O(n²))
    df_tree["KSLabel_str"] = df_tree["KSLabel"].astype(str)
    unique_labels = sorted(df_tree["KSLabel_str"].unique())

    # Create top-level nodes for each unique KSLabel
    groups = {}
    group_cell_rows = {}

    for label in unique_labels:
        group_row = make_group_row(label, 0)
        groups[label] = group_row
        group_cell_rows[label] = []

    for row in df_tree.itertuples():
        label = row.KSLabel_str
        if label not in group_cell_rows:
            continue
        group_cell_rows[label].append(
            make_cell_row(
                row.cluster_id,
                getattr(row, "n_spikes", None),
                getattr(row, "best_chan", None),
            )
        )

    for label in unique_labels:
        group_row = groups[label]
        group_item = group_row[0]
        cell_rows = group_cell_rows[label]
        for cell_row in cell_rows:
            group_item.appendRow(cell_row)
        set_count_item(group_row[TREE_COL_SPIKES], len(cell_rows))
        model.appendRow(group_row)

    main_window.setup_tree_model(model)
    main_window.tree_view.collapseAll()
    main_window.tree_view.setUpdatesEnabled(True)


def add_new_group(main_window, name: str, parent_item=None):
    """Adds a new group, safely nesting it at the top of the selected folder or root."""
    group_row = make_group_row(name, 0)

    # If a valid folder was clicked, insert inside it at the top
    if parent_item is not None and parent_item.data(Qt.ItemDataRole.UserRole) is None:
        parent_item.insertRow(0, group_row)
        main_window.tree_view.expand(parent_item.index())
    else:
        # Safe insertion at the absolute root of the tree
        main_window.tree_model.invisibleRootItem().insertRow(0, group_row)


def delete_group(main_window, item):
    """Deletes a group folder, moving all its children up one level to its parent."""
    from qtpy.QtCore import Qt

    if item is None or item.data(Qt.ItemDataRole.UserRole) is not None:
        return  # Safety check: not a group

    model = main_window.tree_model
    parent_item = item.parent()
    if parent_item is None:
        parent_item = model.invisibleRootItem()

    parent_name = (
        parent_item.text()
        if parent_item is not model.invisibleRootItem()
        and hasattr(parent_item, "text")
        and parent_item.text()
        else "Unclassified"
    )

    # Track clusters for DataFrame update
    cluster_ids = []

    def extract_cids(node):
        for i in range(node.rowCount()):
            child = node.child(i)
            if child:
                cid = child.data(Qt.ItemDataRole.UserRole)
                if cid is not None:
                    cluster_ids.append(cid)
                if child.hasChildren():
                    extract_cids(child)

    extract_cids(item)

    # Move children up to the parent layer safely
    target_row = item.row()
    while item.rowCount() > 0:
        row_items = item.takeRow(0)
        parent_item.insertRow(target_row + 1, row_items)
        target_row += 1

    # Remove the empty folder
    parent_item.removeRow(item.row())

    # Sync DataFrame in the background
    if cluster_ids:
        df = main_window.data_manager.cluster_df
        df.loc[df["cluster_id"].isin(cluster_ids), "KSLabel"] = parent_name


def flatten_group(main_window, item):
    """Removes all sub-folders within a group, pulling all units directly into this group."""
    from qtpy.QtCore import Qt

    if item is None or item.data(Qt.ItemDataRole.UserRole) is not None:
        return

    cluster_items = []
    direct_subfolders = []  # Changed: We only need to delete top-level subfolders

    def gather_children(node, is_root=False):
        for i in range(node.rowCount()):
            child = node.child(i)
            if not child:
                continue

            if child.data(Qt.ItemDataRole.UserRole) is not None:
                if not is_root:
                    cluster_items.append(child)
            else:
                if is_root:
                    # Only track folders directly under the main item for deletion
                    direct_subfolders.append(child)
                # Keep digging for cells
                gather_children(child)

    gather_children(item, is_root=True)

    # Extract all deeply nested cells and pull them up to this folder
    for cell in cluster_items:
        parent = cell.parent()
        if parent:
            row_items = parent.takeRow(cell.row())
            item.appendRow(row_items)

    # Delete the direct sub-folders (this safely destroys all nested folders within them)
    for folder in direct_subfolders:
        # We know the parent is 'item', so we can bypass folder.parent() safely
        item.removeRow(folder.row())

    # Sync DataFrame in the background
    cluster_ids = [
        c.data(Qt.ItemDataRole.UserRole)
        for c in cluster_items
        if c.data(Qt.ItemDataRole.UserRole) is not None
    ]
    if cluster_ids:
        df = main_window.data_manager.cluster_df
        df.loc[df["cluster_id"].isin(cluster_ids), "KSLabel"] = item.text()


def group_clusters_in_tree(main_window, cluster_ids, group_name, expand_new=True):
    """
    Dynamically groups selected clusters into a new folder exactly where they are,
    without destroying the rest of the tree. Safe against numpy/Qt type issues.

    ``expand_new`` is True for a hand-made folder so the user sees the cells
    land. Feature Extraction Nc* groups pass False so the new folder stays
    collapsed.
    """
    model = main_window.tree_model

    # Safely cast all incoming IDs (especially from NumPy) to Python ints
    target_ids = set(int(c) for c in cluster_ids)

    # 1. Manually and safely find the actual cell items in the tree
    items_to_move = []

    def find_cells(parent_item):
        for i in range(parent_item.rowCount()):
            child = parent_item.child(i)
            if child is None:
                continue

            # Only check items that have actual cluster IDs
            cid_data = child.data(
                Qt.ItemDataRole.UserRole if hasattr(Qt, "ItemDataRole") else Qt.UserRole
            )
            if cid_data is not None:
                try:
                    if int(cid_data) in target_ids:
                        items_to_move.append(child)
                except (ValueError, TypeError):
                    pass

            # Recurse into folders
            if child.hasChildren():
                find_cells(child)

    find_cells(model.invisibleRootItem())

    if not items_to_move:
        return

    # 2. Determine where the new folder should go (use the parent of the first item)
    parent_item = items_to_move[0].parent()
    if parent_item is None:
        parent_item = model.invisibleRootItem()

    # 3. Create the new folder item
    group_row = make_group_row(group_name, 0)
    group_item = group_row[0]

    # 4. Insert the new folder at the TOP of the parent (Row 0)
    parent_item.insertRow(0, group_row)

    # 5. Move the clusters into the new folder safely
    for item in items_to_move:
        current_parent = item.parent()
        if current_parent is None:
            current_parent = model.invisibleRootItem()

        row_idx = item.row()
        if row_idx >= 0:
            row_items = current_parent.takeRow(row_idx)
            group_item.appendRow(row_items)

    # 6. Update the DataFrame so saving still works
    df = main_window.data_manager.cluster_df
    df.loc[df["cluster_id"].isin(list(target_ids)), "KSLabel"] = group_name

    # Parent stays open so the new folder is visible in the tree. The folder
    # itself opens only when the caller wants the cells in view.
    if hasattr(parent_item, "index"):
        main_window.tree_view.expand(parent_item.index())
    if expand_new:
        main_window.tree_view.expand(group_item.index())
    else:
        main_window.tree_view.collapse(group_item.index())


# ─────────────────────────────────────────────────────────────────────────────
#  Moving items between groups (multi-select aware)
# ─────────────────────────────────────────────────────────────────────────────

TRASH_GROUP_NAME = "Trash"


def is_group_item(item) -> bool:
    """True when *item* is a folder rather than a cell.

    Cells carry their cluster_id in UserRole; folders carry None. Note that
    ``hasChildren()`` is NOT a reliable test on its own — an empty folder has
    no children but is still a folder.
    """
    return item is not None and item.data(Qt.ItemDataRole.UserRole) is None


#: Name of the cluster_df column carrying each cell's innermost folder.
GROUP_COLUMN = "group"


def build_cluster_group_map(main_window) -> dict:
    """``{cluster_id: innermost folder title}`` for every cell in the tree.

    The *innermost* folder is the one that actually names a cell — a cell in
    ``All/ON/OnParasol`` is an OnParasol, and reporting the whole path or the
    outermost folder would say nothing useful in a table column. Cells sitting
    at the top level, outside any folder, are absent from the map.
    """
    model = getattr(main_window, "tree_model", None)
    if model is None:
        return {}

    out: dict = {}

    def walk(item, folder_title):
        for i in range(item.rowCount()):
            child = item.child(i)
            if child is None:
                continue
            if is_group_item(child):
                # Folders carry None in UserRole, so this is the reliable test;
                # an empty folder still has to be recursed into for correctness
                # even though it contributes nothing.
                walk(child, child.text())
            elif folder_title is not None:
                cid = child.data(Qt.ItemDataRole.UserRole)
                if cid is not None:
                    out[int(cid)] = folder_title

    walk(model.invisibleRootItem(), None)
    return out


def iter_cluster_ids(item) -> list:
    """Every cluster_id at or below *item*, in tree order."""
    out = []

    def recurse(node):
        cid = node.data(Qt.ItemDataRole.UserRole)
        if cid is not None:
            out.append(int(cid))
        for i in range(node.rowCount()):
            child = node.child(i)
            if child is not None:
                recurse(child)

    recurse(item)
    return out


def _is_descendant_of(item, possible_ancestor) -> bool:
    """True when *item* sits anywhere beneath *possible_ancestor*."""
    node = item.parent()
    while node is not None:
        if node is possible_ancestor:
            return True
        node = node.parent()
    return False


def prune_redundant_items(items: list) -> list:
    """Drop any item that already sits inside another item in the list.

    Moving both a folder and one of its children would move the child twice —
    the second take would pull it out of the folder it just travelled with.
    Keeping only the topmost items makes the move idempotent.
    """
    kept = []
    for item in items:
        if any(_is_descendant_of(item, other) for other in items if other is not item):
            continue
        kept.append(item)
    return kept


def move_items_to_group(main_window, items: list, target_item) -> int:
    """Move *items* (cells and/or folders) into *target_item*.

    ``target_item`` may be a folder item or the model's invisible root. Returns
    the number of top-level items actually moved.

    Items already sitting directly in the target are skipped, and a folder can
    never be moved into itself or one of its own descendants — that would
    detach the whole subtree from the model.
    """
    model = main_window.tree_model
    root = model.invisibleRootItem()

    if target_item is None:
        target_item = root
    if target_item is not root and not is_group_item(target_item):
        return 0  # cells cannot contain other items

    movable = []
    for item in prune_redundant_items([i for i in items if i is not None]):
        if item is target_item or _is_descendant_of(target_item, item):
            continue  # would re-parent a folder beneath itself
        parent = item.parent() or root
        if parent is target_item:
            continue  # already there
        movable.append(item)

    if not movable:
        return 0

    moved_cluster_ids = []
    for item in movable:
        moved_cluster_ids.extend(iter_cluster_ids(item))
        parent = item.parent() or root
        row = item.row()
        if row < 0:
            continue
        # Re-read item.row() per iteration: taking a row shifts its siblings.
        target_item.appendRow(parent.takeRow(row))

    # Keep cluster_df in step so saving and the table view reflect the move.
    group_name = target_item.text() if target_item is not root else "Unclassified"
    if moved_cluster_ids and main_window.data_manager is not None:
        df = main_window.data_manager.cluster_df
        df.loc[df["cluster_id"].isin(moved_cluster_ids), "KSLabel"] = group_name

    if target_item is not root:
        main_window.tree_view.expand(target_item.index())
    return len(movable)


def get_or_create_trash(main_window):
    """Return the Trash folder, creating it pinned to the bottom of the root."""
    model = main_window.tree_model
    root = model.invisibleRootItem()

    for i in range(root.rowCount()):
        child = root.child(i)
        if child is not None and is_group_item(child):
            if child.text() == TRASH_GROUP_NAME:
                return child

    trash_row = make_group_row(TRASH_GROUP_NAME, 0)
    root.appendRow(trash_row)
    return trash_row[0]


def find_trash(main_window):
    """Return the Trash folder if it exists, else None (never creates it)."""
    root = main_window.tree_model.invisibleRootItem()
    for i in range(root.rowCount()):
        child = root.child(i)
        if child is not None and is_group_item(child):
            if child.text() == TRASH_GROUP_NAME:
                return child
    return None


def get_trashed_cluster_ids(main_window) -> set:
    """Cluster IDs currently sitting in Trash — used to exclude them from analyses."""
    trash = find_trash(main_window)
    if trash is None:
        return set()
    return set(iter_cluster_ids(trash))


def items_are_in_trash(main_window, items: list) -> bool:
    """True when every item in *items* sits strictly inside the Trash folder.

    The Trash folder itself does not count as being in the trash — otherwise
    right-clicking it would offer to restore it out of itself.
    """
    trash = find_trash(main_window)
    if trash is None or not items:
        return False
    return all(_is_descendant_of(item, trash) for item in items)


def move_items_to_trash(main_window, items: list) -> int:
    """Move *items* into the Trash folder, creating it on first use."""
    trash = get_or_create_trash(main_window)
    n = move_items_to_group(main_window, items, trash)
    if n:
        main_window.status_bar.showMessage(
            f"Moved {n} item{'s' if n != 1 else ''} to {TRASH_GROUP_NAME}", 4000
        )
    return n


def find_items_by_cluster_ids(main_window, cluster_ids) -> list:
    """Locate the tree cell items for *cluster_ids*, wherever they currently sit.

    Lets the table view — which knows only cluster IDs, not tree items — drive
    the same move operations the tree context menu uses.
    """
    targets = {int(c) for c in cluster_ids}
    found = []

    def recurse(node):
        for i in range(node.rowCount()):
            child = node.child(i)
            if child is None:
                continue
            cid = child.data(Qt.ItemDataRole.UserRole)
            if cid is not None:
                try:
                    if int(cid) in targets:
                        found.append(child)
                except (TypeError, ValueError):
                    pass
            elif child.hasChildren():
                recurse(child)

    recurse(main_window.tree_model.invisibleRootItem())
    return found


def move_cluster_ids_to_group(main_window, cluster_ids, target_item) -> int:
    """Move cells named by ID into *target_item*."""
    items = find_items_by_cluster_ids(main_window, cluster_ids)
    if not items:
        return 0
    return move_items_to_group(main_window, items, target_item)


def move_cluster_ids_to_trash(main_window, cluster_ids) -> int:
    """Move cells named by ID into Trash — the table view's entry point."""
    items = find_items_by_cluster_ids(main_window, cluster_ids)
    if not items:
        main_window.status_bar.showMessage(
            "Those cells were not found in the tree — nothing moved.", 4000
        )
        return 0
    return move_items_to_trash(main_window, items)


def restore_items_from_trash(main_window, items: list) -> int:
    """Move *items* out of Trash and back to the top level of the tree."""
    root = main_window.tree_model.invisibleRootItem()
    n = move_items_to_group(main_window, items, root)
    if n:
        main_window.status_bar.showMessage(
            f"Restored {n} item{'s' if n != 1 else ''} from {TRASH_GROUP_NAME}", 4000
        )
    return n


def collect_group_items(main_window, exclude: list = None) -> list:
    """All folders in the tree as ``(display_path, item)``, in tree order.

    ``exclude`` suppresses a folder *and its whole subtree* — used to keep the
    "Move to group" menu from offering a destination inside the very items the
    user is moving.
    """
    exclude = exclude or []
    out = []

    def recurse(node, path):
        for i in range(node.rowCount()):
            child = node.child(i)
            if child is None or not is_group_item(child):
                continue
            if any(
                child is ex or _is_descendant_of(child, ex) for ex in exclude
            ):
                continue
            child_path = f"{path}/{child.text()}" if path else child.text()
            out.append((child_path, child))
            recurse(child, child_path)

    recurse(main_window.tree_model.invisibleRootItem(), "")
    return out


def rename_class(
    main_window: MainWindow,
    original_group_name: str,
    new_group_name: str,
    item=None,
):
    """Renames a group non-destructively without rebuilding the tree."""
    model = main_window.tree_model
    target_item = item
    if target_item is None:
        matches = model.match(
            model.index(0, 0),
            Qt.DisplayRole,
            original_group_name,
            1,
            Qt.MatchExactly | Qt.MatchRecursive,
        )
        if matches:
            target_item = model.itemFromIndex(matches[0])

    if target_item is not None:
        target_item.setText(new_group_name)

    df = main_window.data_manager.cluster_df
    if "KSLabel" in df.columns:
        if target_item is not None:
            # Update only clusters inside the renamed folder (avoids leaf collisions)
            child_ids = []

            def _collect(node):
                for r in range(node.rowCount()):
                    c = node.child(r)
                    if c is None:
                        continue
                    cid = c.data(Qt.ItemDataRole.UserRole)
                    if cid is not None:
                        child_ids.append(cid)
                    if c.hasChildren():
                        _collect(c)

            _collect(target_item)
            if child_ids:
                df.loc[df["cluster_id"].isin(child_ids), "KSLabel"] = new_group_name
        else:
            df.loc[df["KSLabel"] == original_group_name, "KSLabel"] = new_group_name


def feature_extraction(main_window: MainWindow, cluster_ids):
    """Feature extraction for selected clusters."""
    logger.info(f"feature extraction for clusters: {cluster_ids}")
    dlg = FeatureExtractionWindow(main_window, cluster_ids)
    dlg.exec()


def stop_worker(main_window: MainWindow):
    """Stops the background worker threads (spatial + standard plots)."""
    # Spatial worker
    if (
        getattr(main_window, "worker_thread", None)
        and main_window.worker_thread.isRunning()
    ):
        if getattr(main_window, "spatial_worker", None) is not None:
            main_window.spatial_worker.stop()
        main_window.worker_thread.quit()
        main_window.worker_thread.wait()
        main_window.worker_thread = None
        main_window.spatial_worker = None

    # Standard plots worker
    if (
        getattr(main_window, "standard_worker_thread", None)
        and main_window.standard_worker_thread.isRunning()
    ):
        if getattr(main_window, "standard_plots_worker", None) is not None:
            main_window.standard_plots_worker.stop()
        main_window.standard_worker_thread.quit()
        main_window.standard_worker_thread.wait()
        main_window.standard_worker_thread = None
        main_window.standard_plots_worker = None


def load_classification_file(main_window: MainWindow):
    """Load a Vision classification file and populate the tree structure based on it."""
    if not main_window.data_manager:
        QMessageBox.warning(
            main_window, "No Data Loaded", "Please load a Kilosort directory first."
        )
        return

    file_path, _ = QFileDialog.getOpenFileName(
        main_window,
        "Select Classification File",
        recent_paths.last_dir(main_window, "classification"),
        "Text Files (*.txt);;All Files (*)",
    )

    if not file_path:
        return

    recent_paths.remember_dir(file_path, "classification")

    try:
        with open(file_path, "r") as f:
            groups_by_vid = parse_classification_text(f.readlines())
        dm = main_window.data_manager
        n = apply_classification(
            main_window,
            {dm.get_cluster_id_for_vision(v): g for v, g in groups_by_vid.items()},
        )
        main_window.status_bar.showMessage(
            f"Loaded classification file with {n} classified clusters.", 5000
        )
    except Exception as e:
        QMessageBox.critical(
            main_window, "Loading Error", f"Error loading classification file: {e}"
        )
        main_window.status_bar.showMessage("Classification file loading failed.", 5000)


def parse_classification_text(lines):
    """Vision classification.txt lines → ``{vision id: [group, subgroup, ...]}``.

    A line is ``"<id>  All/<group>/<subgroup>/"``. Group names can contain
    spaces ("brisk transient"), so only the first run of whitespace splits
    the line. ``"All/"`` gives ``[]``: the cell goes at the root of the tree.
    """
    out = {}
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out[int(parts[0])] = pc.class_groups(parts[1])
    return out


def apply_classification(main_window, groups_by_cluster):
    """Rebuild the tree from ``{cluster id: [group, ...] or None}``.

    ``[]`` puts the cell at the root; ``None``, or a cluster that is not in
    the mapping, puts it in the root "Unclassified" group. Ids that are not
    in cluster_df are ignored. Returns the number of cells placed in groups
    or at the root.
    """
    dm = main_window.data_manager
    df = dm.cluster_df
    all_cluster_ids = set(int(c) for c in df["cluster_id"])
    placed = {int(c): g for c, g in groups_by_cluster.items()
              if int(c) in all_cluster_ids and g is not None}

    main_window.tree_model.clear()

    by_path = {}
    for cluster_id, groups in placed.items():
        by_path.setdefault(tuple(groups), []).append(cluster_id)

    for path_parts, cluster_ids in by_path.items():
        # Navigate/create the nested groups for this path
        current_parent = main_window.tree_model
        for part in path_parts:
            found_item = None
            for row in range(current_parent.rowCount()):
                # QStandardItemModel has item(row); a nested QStandardItem has child(row)
                if type(current_parent).__name__ == "QStandardItemModel":
                    item = current_parent.item(row)
                else:
                    item = current_parent.child(row)
                if item and item.text() == part:
                    found_item = item
                    break
            if found_item is None:
                group_row = make_group_row(part, 0)
                current_parent.appendRow(group_row)
                current_parent = group_row[0]
            else:
                current_parent = found_item

        for cluster_id in cluster_ids:
            # Sync the dataframe so background plots know the cell's new group
            leaf_name = path_parts[-1] if path_parts else UNCLASSIFIED_GROUP_NAME
            df.loc[df["cluster_id"] == cluster_id, "KSLabel"] = leaf_name
            cluster_info = df[df["cluster_id"] == cluster_id].iloc[0]
            current_parent.appendRow(_cell_row_from_record(cluster_info))

    unclassified_ids = [c for c in df["cluster_id"] if int(c) not in placed]
    if unclassified_ids:
        unclassified_row = make_group_row(UNCLASSIFIED_GROUP_NAME, 0)
        main_window.tree_model.appendRow(unclassified_row)
        for cluster_id in unclassified_ids:
            cluster_info = df[df["cluster_id"] == cluster_id].iloc[0]
            unclassified_row[0].appendRow(_cell_row_from_record(cluster_info))

    refresh_tree_group_counts(main_window.tree_model.invisibleRootItem())
    main_window.setup_tree_model(main_window.tree_model)
    main_window.tree_view.collapseAll()
    return len(placed)


def save_classification_to_file(main_window: MainWindow):
    """
    Saves the current Tree View structure to a text file in the Vision format.
    Format: [VisionID]  [Path/To/Group/]
    Excludes the root 'Unclassified' group.
    """
    if not main_window.data_manager:
        return

    # 1. Dialog for user to choose location and name
    suggested_name = recent_paths.suggested_path(
        main_window,
        "classification",
        "classification.txt",
        preferred_dir=main_window.data_manager.kilosort_dir,
    )

    file_path, _ = QFileDialog.getSaveFileName(
        main_window,
        "Save Classification Text File",
        suggested_name,
        "Text Files (*.txt)",
    )

    if not file_path:
        return  # User cancelled

    recent_paths.remember_dir(file_path, "classification")

    lines_to_write = vision_classification_lines(main_window)

    # Write to file
    try:
        with open(file_path, "w") as f:
            f.write("\n".join(lines_to_write) + "\n")

        main_window.status_bar.showMessage(f"Classification saved to {file_path}", 5000)
    except Exception as e:
        QMessageBox.critical(main_window, "Save Error", f"Could not save file:\n{e}")


# ── Classification in the Vision .params file (Ctrl+S) ─────────────────────

def _run_in_background(main_window, fn, on_done, on_failed):
    """Run ``fn()`` on the thread pool; then ``on_done(result)`` or ``on_failed(exc)`` here."""
    task = BackgroundCall(fn)
    keep = getattr(main_window, "_background_calls", None)
    if keep is None:
        keep = main_window._background_calls = set()
    keep.add(task.signals)

    def finish(handler, value):
        keep.discard(task.signals)
        handler(value)

    task.signals.done.connect(lambda result: finish(on_done, result))
    task.signals.failed.connect(lambda exc: finish(on_failed, exc))
    QThreadPool.globalInstance().start(task)


def _loaded_params_path(main_window):
    dm = main_window.data_manager
    return None if dm is None else getattr(dm, "vision_params_path", None)


def params_save_needs_confirm(main_window, path, stamp, diff, check=NO_SORT_CHECK):
    """Ask first, unless this session saved this exact file version and the save is not risky."""
    last = getattr(main_window, "_params_saved_stamps", {}).get(str(path))
    return last != tuple(stamp) or params_save_is_risky(diff, check)


def params_save_is_risky(diff, check=NO_SORT_CHECK):
    """Warn and default to Cancel: cells lose a class, or the file is from another sort."""
    return bool(diff.unclassified) or check.mismatch


def params_save_summary(path, diff, check=NO_SORT_CHECK):
    """The text of the confirmation dialog for a .params save."""
    s = lambda n: "" if n == 1 else "s"  # noqa: E731
    n = diff.n_changed
    parts = []
    if check.mismatch:
        parts.append(f"WARNING: {describe_sort_check(check)} If so, this save puts classes "
                     "on the wrong cells in Vision.")
    parts.append(f"{n} cell{s(n)} will change class in {path.name}.")
    if diff.unclassified:
        k = len(diff.unclassified)
        parts.append(f"{k} of them {'is' if k == 1 else 'are'} classified in the file now and "
                     f"will become unclassified (\"All\").")
    if diff.not_in_file:
        k = len(diff.not_in_file)
        parts.append(f"{k} Encore cell{s(k)} {'has' if k == 1 else 'have'} no row in this "
                     "file and will not be saved.")
    if diff.not_in_encore:
        k = len(diff.not_in_encore)
        parts.append(f"{k} row{s(k)} in the file {'has' if k == 1 else 'have'} no cell in "
                     "this sort (usually clusters deleted after the STA run) and will stay "
                     f"as {'it is' if k == 1 else 'they are'}.")
    parts.append(f"The current file is kept as {pc.backup_path(path).name}.")
    parts.append("If this dataset is open in Vision, close it there first. When Vision and "
                 "Encore both save the same file, one of the two saves can be lost.")
    if diff.unclassified:
        parts.append("To start from the file's classification instead, cancel and use "
                     "File ▸ Load Classification from Vision .params.")
    return "\n\n".join(parts)


def _confirm_params_save(main_window, path, diff, check=NO_SORT_CHECK):
    risky = params_save_is_risky(diff, check)
    box = QMessageBox(main_window)
    box.setIcon(QMessageBox.Icon.Warning if risky else QMessageBox.Icon.Question)
    box.setWindowTitle("Save classification to Vision .params")
    box.setText(params_save_summary(path, diff, check))
    save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel if risky else save)
    box.exec()
    return box.clickedButton() is save


def _report_params_error(main_window, path, exc, doing="save to"):
    logger.warning("Could not %s %s: %s", doing, path, exc)
    if isinstance(exc, pc.ParamsChangedError):
        QMessageBox.warning(main_window, "Not saved",
                            f"{exc}\n\nNothing was written. Press Ctrl+S again to compare "
                            "with the new version.")
    elif isinstance(exc, pc.ParamsFileError):
        QMessageBox.critical(main_window, "Vision .params file is damaged",
                             f"Encore did not {doing} {path.name} because the file does not "
                             f"read correctly:\n\n{exc}\n\nNothing was changed.")
    else:
        QMessageBox.critical(main_window, "Vision .params error",
                             f"Could not {doing} {path}:\n\n{type(exc).__name__}: {exc}")
    main_window.status_bar.showMessage(f"Could not {doing} {path.name}.", 6000)


def save_classification_to_params(main_window):
    """Ctrl+S: write the tree's classification into the loaded Vision .params.

    1. Read the file and compare it with the tree (thread pool).
    2. Ask the user, when params_save_needs_confirm() says so (GUI thread).
    3. Write it with params_classification.write_classes (thread pool). The
       write is refused if the file changed after step 1.
    """
    bar = main_window.status_bar
    if main_window.data_manager is None:
        bar.showMessage("No dataset is loaded; nothing to save.", 5000)
        return
    path = _loaded_params_path(main_window)
    if path is None:
        bar.showMessage("No Vision .params file is loaded, so there is nowhere to save the "
                        "classification. File ▸ Save Classification Text File writes a .txt.",
                        8000)
        return
    if getattr(main_window, "_params_busy", False):
        return
    dm = main_window.data_manager
    new = vision_class_ids(main_window)
    check = dm.vision_sort_check()
    main_window._params_busy = True
    bar.showMessage(f"Reading {path.name}…")

    def compare():
        table = pc.read_table(path)
        return table.stamp, pc.diff_classes(table.classes(), new)

    def compared(result):
        if main_window.data_manager is not dm:
            main_window._params_busy = False
            return
        stamp, diff = result
        if diff.n_changed == 0:
            main_window._params_busy = False
            bar.showMessage(f"{path.name} already has this classification.", 5000)
            return
        if (params_save_needs_confirm(main_window, path, stamp, diff, check)
                and not _confirm_params_save(main_window, path, diff, check)):
            main_window._params_busy = False
            bar.showMessage("Not saved.", 4000)
            return
        bar.showMessage(f"Saving to {path.name}…")
        _run_in_background(
            main_window, lambda: pc.write_classes(path, new, expected_stamp=stamp),
            saved, failed)

    def saved(report):
        main_window._params_busy = False
        if main_window.data_manager is not dm:
            return
        stamps = getattr(main_window, "_params_saved_stamps", None)
        if stamps is None:
            stamps = main_window._params_saved_stamps = {}
        stamps[str(path)] = tuple(report.stamp)
        n = len(report.changed)
        bar.showMessage(f"Saved the class of {n} cell{'' if n == 1 else 's'} to {path.name} "
                        f"(previous version: {report.backup.name}).", 8000)

    def failed(exc):
        main_window._params_busy = False
        if main_window.data_manager is not dm:
            return
        _report_params_error(main_window, path, exc)

    _run_in_background(main_window, compare, compared, failed)


def load_classification_from_params(main_window):
    """Replace the tree with the classID column of the loaded Vision .params."""
    if main_window.data_manager is None:
        QMessageBox.warning(main_window, "No Data Loaded", "Please load a dataset first.")
        return
    path = _loaded_params_path(main_window)
    if path is None:
        QMessageBox.information(main_window, "No Vision .params file",
                                "This dataset has no Vision .params file loaded.")
        return
    if getattr(main_window, "_params_busy", False):
        return
    answer = QMessageBox.question(
        main_window, "Load classification from Vision .params",
        f"Replace the tree with the classification in {path.name}?\n\n"
        "The current tree is replaced. Save it first if you need it.")
    if answer != QMessageBox.StandardButton.Yes:
        return
    dm = main_window.data_manager
    main_window._params_busy = True
    main_window.status_bar.showMessage(f"Reading {path.name}…")

    def loaded(classes):
        main_window._params_busy = False
        if main_window.data_manager is not dm:
            return
        n = apply_classification(
            main_window,
            {dm.get_cluster_id_for_vision(v): (pc.class_groups(c) or None)
             for v, c in classes.items()})
        main_window.status_bar.showMessage(
            f"Loaded the classification of {n} cells from {path.name}.", 6000)

    def failed(exc):
        main_window._params_busy = False
        if main_window.data_manager is not dm:
            return
        _report_params_error(main_window, path, exc, doing="read")

    _run_in_background(main_window, lambda: pc.read_classes(path), loaded, failed)


def load_raw_data(main_window):
    """Handles manually loading raw data after Kilosort is loaded.

    Presents a two-option dialog so the user can choose between:
    - **Litke directory** (folder containing chunked data000.bin, data001.bin …)
      → opens via PyBinFileReader, which handles the multi-file format natively.
    - **Flat binary file** (.dat / .bin, Kilosort-concatenated)
      → opened as a numpy memmap (legacy path).

    ``DataManager.set_dat_path`` routes to the correct backend automatically
    based on whether the supplied path is a directory or a file.
    """
    if not main_window.data_manager:
        QMessageBox.warning(
            main_window, "No Data", "Please load a Kilosort directory first."
        )
        return

    start_dir = recent_paths.last_dir(main_window, "raw")

    # Ask the user which format they are loading.
    choice = QMessageBox(main_window)
    choice.setWindowTitle("Select Raw Data Format")
    choice.setText("Which raw data format would you like to load?")
    btn_litke = choice.addButton("Litke .bin folder", QMessageBox.ButtonRole.AcceptRole)
    choice.addButton("Flat .dat / .bin file", QMessageBox.ButtonRole.AcceptRole)
    btn_cancel = choice.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
    choice.exec()

    clicked = choice.clickedButton()
    if clicked is btn_cancel or clicked is None:
        return

    raw_path = None

    if clicked is btn_litke:
        # Litke directory: let PyBinFileReader find data000.bin, data001.bin …
        selected = QFileDialog.getExistingDirectory(
            main_window,
            "Select Litke Dataset Folder (containing data*.bin files)",
            start_dir,
        )
        if selected:
            raw_path = Path(selected)
    else:
        # Legacy flat file
        selected, _ = QFileDialog.getOpenFileName(
            main_window,
            "Select Raw Data File (.dat or .bin)",
            start_dir,
            "Binary Files (*.dat *.bin);;All Files (*)",
        )
        if selected:
            raw_path = Path(selected)

    if not raw_path:
        return  # user cancelled the file/folder dialog

    # Directory pick: remember its parent (sibling runs live there). File pick:
    # remember_dir already stores the containing folder.
    recent_paths.remember_dir(
        raw_path.parent if raw_path.is_dir() else raw_path, "raw"
    )

    main_window.status_bar.showMessage("Loading raw data...")
    QApplication.processEvents()

    main_window.data_manager.set_dat_path(raw_path)

    # Unlock the Raw Trace tab
    main_window.analysis_tabs.setTabEnabled(
        main_window.analysis_tabs.indexOf(main_window.raw_panel), True
    )

    display_name = raw_path.name or str(raw_path)
    main_window.status_bar.showMessage(f"Raw data loaded: {display_name}", 5000)

    # Refresh immediately if the raw tab is currently visible
    if main_window.analysis_tabs.currentWidget() == main_window.raw_panel:
        cluster_id = main_window._get_selected_cluster_id()
        if cluster_id is not None:
            main_window.raw_panel.load_data(cluster_id)


def load_lisp_stimulus(main_window, path=None):
    """File ▸ Load Stimulus File (Lisp): this run's gratings from its sequence file (Q61).

    The user picks the file; the dialog opens in the ``stimuli/`` folder
    above the run and preselects ``sNN`` when there is one. Reading runs in
    the background (the ``.neurons`` is read again for its triggers).
    """
    from ..analysis import lisp_stimulus as ls
    dm = main_window.data_manager
    if dm is None or getattr(dm, "cluster_df", None) is None:
        QMessageBox.information(main_window, "Load Stimulus File", "Open a run first.")
        return
    src = dm.vision_neurons_source() if hasattr(dm, "vision_neurons_source") else None
    if src is None:
        QMessageBox.information(
            main_window, "Load Stimulus File",
            "This run has no Vision .neurons file loaded. Its trial triggers are in that "
            "file: open the run's Vision folder first (File ▸ Load Vision Files).")
        return
    if path is None:
        found = ls.find_sequence_files(src[0], src[1])
        dirs = ls.stimulus_dirs(src[0])
        start = str(found[0]) if found else (str(dirs[0]) if dirs else
                                             recent_paths.last_dir(main_window, "lisp"))
        path, _ = QFileDialog.getOpenFileName(
            main_window, f"Stimulus sequence for {src[1]} (s02, s15.txt or s15.mat)", start,
            "Stimulus sequence (s[0-9]* *.txt *.mat *.lisp);;All files (*)")
        if not path:
            return
    recent_paths.remember_dir(Path(path).parent, "lisp")
    try:
        seq = ls.read_sequence(path)
    except ls.LispStimulusError as exc:
        QMessageBox.warning(main_window, "Stimulus File", str(exc))
        return
    choice = _confirm_stimulus_file(main_window, seq, src[1])
    if choice is None:
        return
    refresh_hz, select = choice

    def read():
        return dm.read_lisp_grating(path, refresh_hz=refresh_hz, select=select)

    def done(trials):
        if main_window.data_manager is not dm:
            return
        dm.apply_lisp_grating(trials)
        text = ls.describe(trials.summary)
        logger.info("Lisp stimulus loaded: %s", text)
        main_window.status_bar.showMessage(f"Gratings from {text}", 12000)
        _after_bridge_installed(main_window)
        maybe_fill_grating_cache(main_window)

    def failed(exc):
        if main_window.data_manager is not dm:
            return
        main_window.status_bar.clearMessage()
        if isinstance(exc, ls.LispStimulusError):
            QMessageBox.warning(main_window, "Stimulus File", str(exc))
        else:
            logger.warning("Lisp stimulus load failed", exc_info=exc)
            QMessageBox.critical(main_window, "Stimulus File", f"Could not read {Path(path).name}:\n{exc}")

    main_window.status_bar.showMessage(f"Reading {Path(path).name} and the run's triggers…")
    _run_in_background(main_window, read, done, failed)


def _confirm_stimulus_file(main_window, seq, dataset):
    """(frame rate, {key: value}) the user confirms for a stimulus file, or None.

    The frame rate is not in the file: 120 Hz for the Lisp rig, 60 Hz for the
    MATLAB one (its scripts write frames as seconds × 60). A trial parameter
    beyond the grating's (the background, BACK_RGB) is analysed one value at a
    time: Encore's conditions do not keep two backgrounds apart.
    """
    from qtpy.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                                QFormLayout, QLabel, QVBoxLayout)
    from ..analysis import lisp_stimulus as ls
    if seq.stim_type not in ls.GRATING_TYPES:
        QMessageBox.warning(main_window, "Stimulus File",
                            f"{seq.path.name} is a {seq.stim_type.lower() or 'unknown'} stimulus; "
                            "Encore reads drifting gratings from these files.")
        return None
    dlg = QDialog(main_window)
    dlg.setWindowTitle("Stimulus file")
    lay = QVBoxLayout(dlg)
    kind = "MATLAB stimulus file" if seq.source == "matlab" else "Lisp stimulus file"
    frames = seq.header.get("FRAMES")
    intro = QLabel(f"{seq.path.name} ({kind}) for {dataset}: {seq.stim_type.lower().replace('-', ' ')}, "
                   f"{len(seq.combinations)} conditions, {len(seq.trials)} trials of {frames} frames.")
    intro.setWordWrap(True)
    lay.addWidget(intro)
    form = QFormLayout()
    rate = QDoubleSpinBox()
    rate.setRange(10.0, 500.0)
    rate.setDecimals(2)
    rate.setSuffix(" Hz")
    rate.setValue(ls.default_refresh_hz(seq))
    rate.setToolTip("The display's frame rate. It sets the trial length (frames / rate) and the "
                    "temporal frequency (rate / temporal period). Lisp rig: 120 Hz; MATLAB rig "
                    "(OLED): 60 Hz.")
    form.addRow("Display frame rate:", rate)
    length = QLabel("")
    form.addRow("Trial length:", length)

    def show_length():
        if isinstance(frames, (int, float)):
            length.setText(f"{float(frames) / rate.value():.2f} s")
    rate.valueChanged.connect(lambda _v: show_length())
    show_length()
    combos = {}
    for key, values in seq.varying_extras().items():
        box = QComboBox()
        for v in values:
            n = sum(1 for t in seq.trials if t.get(key, seq.header.get(key)) == v)
            box.addItem(f"{ls._fmt_value(v)}  ({n} trials)", v)
        combos[key] = box
        form.addRow(f"Analyse {key}:", box)
    lay.addLayout(form)
    if combos:
        note = QLabel("The trials also differ in the values above. One value is analysed at a "
                      "time; load the file again for another.")
        note.setWordWrap(True)
        note.setObjectName("mutedLabel")
        lay.addWidget(note)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    lay.addWidget(buttons)
    if not dlg.exec():
        return None
    return rate.value(), {k: box.currentData() for k, box in combos.items()}


def map_reference_run(main_window, ref_dir=None, ref_dirs=None, rematch=False):
    """File ▸ Match Runs: match this run's cells to one or more other runs by EI (Q52, Q62).

    The user ticks runs of this experiment (``run_picker``). Each run is
    matched in turn in the background (sequential: the share is CIFS), its
    STAs, chirp and gratings are loaded (a Lisp sequence file too, Q61), and
    the bridges are installed together: a cell takes each response from the
    first ticked run that has it. A saved match (``_mapping_to_*.json``) is
    reused unless ``rematch``. ``ref_dir`` / ``ref_dirs`` skip the picker
    (harness, tests). One summary at the end says what came from where.
    """
    from ..analysis.cross_run_matcher import CrossRunMatcher, MatchingReport, get_mapping_path
    from ..analysis.reference_bridge import MultiBridge, ReferenceBridge
    from .panels.run_picker import current_run_dir, pick_runs

    dm = main_window.data_manager
    if dm is None:
        QMessageBox.warning(main_window, "No Data", "Load a dataset first.")
        return
    if dm.vision_eis is None:
        QMessageBox.warning(
            main_window, "No EI Data",
            "The current run has no EI data loaded.\n"
            "Load Vision files for the current run first, or ensure the .ei file exists.")
        return

    if ref_dirs is None and ref_dir:
        ref_dirs = [ref_dir]
    if ref_dirs is None:
        has = [k for k, flag in (("chirp", "chirp_available"), ("grating", "grating_available"),
                                 ("contrast", "contrast_available"))
               if getattr(dm, flag, False)]
        if getattr(dm, "vision_stas", None):
            has.append("white noise")
        held = getattr(dm, "reference_bridge", None)
        already = [str(b.ref_run_path) for b in getattr(held, "bridges", [])] if held else []
        ref_dirs, rematch = pick_runs(main_window, current_run_dir(dm), has,
                                      recent_paths.last_dir(main_window, "reference"), already)
    if not ref_dirs:
        return
    recent_paths.remember_dir(Path(ref_dirs[0]).parent, "reference")

    jobs, skipped = [], []
    for d in ref_dirs:
        eis = sorted(Path(d).glob("*.ei"))
        (jobs.append((Path(d), eis[0].stem)) if eis else skipped.append(Path(d).name))
    if not jobs:
        QMessageBox.warning(main_window, "No EI File",
                            "None of the chosen folders has an .ei file:\n" + "\n".join(map(str, ref_dirs)))
        return

    current_run_path = str(dm.kilosort_dir) if getattr(dm, "kilosort_dir", None) else str(jobs[0][0])
    ref_vision_only = bool(getattr(dm, "is_vision_only", False))
    threshold = getattr(main_window, "dsos_threshold", None)
    state = {"i": 0, "done": [], "errors": [(n, "no .ei file") for n in skipped]}

    def saved_report(ref_path):
        path = get_mapping_path(current_run_path, ref_path)
        if rematch or not path.exists():
            return None
        try:
            report = MatchingReport.load(path)
        except Exception:
            logger.warning("saved mapping %s unreadable; matching again", path, exc_info=True)
            return None
        # The file name is per folder name; a same-named run of another sort is not it.
        try:
            same = Path(report.reference_run_path).resolve() == Path(ref_path).resolve()
        except OSError:
            same = False
        return report if same else None

    def work(ref_path, ref_dataset):
        report = saved_report(ref_path)
        reused = report is not None
        if report is None:
            from ..analysis.vision_integration import load_ei_data
            bundle = load_ei_data(ref_path, ref_dataset)
            ref_eis = bundle.get("ei_data") if bundle else None
            if ref_eis is None:
                raise RuntimeError("could not load its EIs")
            report = CrossRunMatcher(current_eis=dm.vision_eis, reference_eis=ref_eis,
                                     current_run_path=current_run_path,
                                     reference_run_path=str(ref_path)).run()
            try:
                report.save(get_mapping_path(current_run_path, ref_path))
            except Exception:
                logger.warning("could not save the mapping JSON for %s", ref_path, exc_info=True)
        bridge = ReferenceBridge.from_matching_report(
            report, ref_path, ref_dataset, load_stas=True, load_params=True,
            load_chirp=True, load_grating=True, ref_is_vision_only=ref_vision_only)
        # Score every matched cell's grating now (~10 ms a cell), so the
        # population arrows and table columns can read them at once (Q58).
        bridge.precompute_gratings()
        # And fit the STAs of matched cells the reference .params has no fit
        # for (20260514A/data000: none at all), off the GUI thread (Q64).
        n_fit = bridge.precompute_rf_fits()
        if n_fit:
            logger.info("Fitted %d reference STAs without a Vision fit (%s)", n_fit, ref_path.name)
        return report, bridge, reused

    def next_run():
        if main_window.data_manager is not dm:          # another run was opened meanwhile
            return
        i = state["i"]
        if i >= len(jobs):
            finish()
            return
        ref_path, ref_dataset = jobs[i]
        main_window.status_bar.showMessage(
            f"Matching cells to {ref_path.name} ({i + 1} of {len(jobs)}) by their EIs, then "
            "loading its STAs, chirp and gratings… (you can keep working)")

        def ok(result):
            state["done"].append((ref_path, *result))
            state["i"] += 1
            next_run()

        def bad(exc):
            logger.warning("matching to %s failed", ref_path, exc_info=exc)
            state["errors"].append((ref_path.name, str(exc)))
            state["i"] += 1
            next_run()

        _run_in_background(main_window, lambda: work(ref_path, ref_dataset), ok, bad)

    def finish():
        done = state["done"]
        if not done:
            main_window.status_bar.clearMessage()
            QMessageBox.critical(main_window, "Matching Failed", "\n".join(
                f"{n}: {e}" for n, e in state["errors"]) or "No run could be matched.")
            return
        bridges = [b for _p, _r, b, _u in done]
        bridge = bridges[0] if len(bridges) == 1 else MultiBridge(bridges)
        dm.install_reference_bridge(bridge, report=done[0][1])
        main_window.status_bar.showMessage(
            f"Matched to {', '.join(p.name for p, *_ in done)}.", 8000)
        _after_bridge_installed(main_window)

        def counted(c):
            if main_window.data_manager is not dm:
                return
            box = QMessageBox(main_window)
            box.setWindowTitle("What the matched runs add")
            name = " + ".join(p.name for p, *_ in done)
            text = borrow_summary(c, name)
            if state["errors"]:
                text += "\n\nNot matched: " + "; ".join(f"{n} ({e})" for n, e in state["errors"])
            box.setText(text)
            box.setDetailedText(_matching_details(done))
            box.exec()

        _run_in_background(main_window, lambda: borrow_counts(dm, bridge, threshold), counted,
                           lambda exc: logger.warning("borrow counts failed", exc_info=exc))

    next_run()


def _matching_details(done) -> str:
    """Per run: the matcher's summary, whether it was a saved match, and marginal pairs."""
    lines = []
    for ref_path, report, _bridge, reused in done:
        lines.append(f"{ref_path.name}{' (saved match)' if reused else ''}: {report.summary()}")
        marginal = list(report.marginal)
        if marginal:
            lines.append("  Marginal matches (review recommended):")
            for m in marginal[:20]:
                lines.append(f"    {m.current_id} → {m.reference_id}  "
                             f"(corr={m.confidence:.3f}, next={m.next_best_corr:.3f})")
            if len(marginal) > 20:
                lines.append(f"    ... and {len(marginal) - 20} more")
        lines.append("")
    return "\n".join(lines).strip()


def borrow_counts(dm, bridge, dsos_threshold=None) -> dict:
    """What the bridge adds, counted over this run's cells (runs in the background).

    ``by_run`` says which matched run supplied each kind (Match Runs can hold several).
    """
    from ..analysis import grating_calc
    thr = grating_calc.DSI_THRESHOLD if dsos_threshold is None else float(dsos_threshold)
    c = {"cells": 0, "matched": 0, "high": 0, "marginal": 0, "grating": 0, "ds": 0, "os": 0,
         "chirp": 0, "rf": 0, "own_grating": 0, "stimuli": list(getattr(bridge, "stimuli_loaded", ())),
         "by_run": {}}
    pick = getattr(bridge, "pick", None)

    def credit(vid, kind):
        b = pick(vid, kind) if callable(pick) else bridge
        name = Path(str(getattr(b, "ref_run_path", ""))).name if b is not None else ""
        row = c["by_run"].setdefault(name, {"grating": 0, "chirp": 0, "rf": 0})
        row[kind] += 1

    df = getattr(dm, "cluster_df", None)
    ids = [] if df is None else [int(x) for x in df["cluster_id"].to_numpy()]
    c["cells"] = len(ids)
    for cid in ids:
        vid = dm.get_vision_id_for_cluster(cid)
        if vid is None or not bridge.has_match(vid):
            continue
        c["matched"] += 1
        status = bridge.get_status(vid)
        if status in ("high", "marginal"):
            c[status] += 1
        own = dm.get_grating_data_for_cluster(cid) if getattr(dm, "grating_available", False) else None
        if own:
            c["own_grating"] += 1
        else:
            entry = bridge.get_grating_entry_if_ready(vid)
            if entry:
                c["grating"] += 1
                credit(vid, "grating")
                sel = grating_calc.select_best_dsos_condition(entry, dsi_threshold=thr, osi_threshold=thr)
                if sel and sel["classification"] == "DS":
                    c["ds"] += 1
                elif sel and sel["classification"] == "OS":
                    c["os"] += 1
        if bridge.has_chirp(vid):
            c["chirp"] += 1
            credit(vid, "chirp")
        try:
            if bridge.get_rf_ellipse_params(vid) is not None:
                c["rf"] += 1
                credit(vid, "rf")
        except Exception:
            pass
    return c


def _from_runs(c: dict, kind: str) -> str:
    """" (from data002)" or " (data000: 12, data002: 30)" when several runs supplied ``kind``."""
    rows = [(name, row[kind]) for name, row in (c.get("by_run") or {}).items() if row.get(kind)]
    if len(rows) < 2:
        return ""
    return " (" + ", ".join(f"{n}: {k}" for n, k in rows) + ")"


def borrow_summary(c: dict, ref_name: str) -> str:
    """Plain words for borrow_counts: what was borrowed, for how many cells, and where it shows."""
    lines = [f"Matched {c['matched']} of {c['cells']} cells to {ref_name} by their electrical "
             f"images ({c['high']} high confidence, {c['marginal']} marginal).", "",
             f"For matched cells that lack their own, Encore now shows {ref_name}'s:"]
    if c["grating"]:
        lines.append(f"• Drifting gratings: {c['grating']} cells{_from_runs(c, 'grating')}, scored "
                     f"with the Grating tab's test: {c['ds']} DS, {c['os']} OS. Shown in the Grating "
                     "tab (with a \"Borrowed from\" note and the reference cell's rasters), as "
                     "arrows on the population RF map, and in the table's DS/OS columns.")
    elif c["own_grating"]:
        lines.append("• Drifting gratings: this run has its own for the matched cells.")
    else:
        lines.append(f"• Drifting gratings: none ({ref_name} has no grating file).")
    lines.append(f"• Chirp: {c['chirp']} cells{_from_runs(c, 'chirp')}, in the Chirp tab with a note."
                 if c["chirp"] else f"• Chirp: none ({ref_name} has no chirp file).")
    empty = "sta-empty" in (c.get("stimuli") or [])
    lines.append(f"• Receptive fields and STA time courses: {c['rf']} cells{_from_runs(c, 'rf')}, "
                 "where this run has no fit of its own (population RF map, UMAP)." if c["rf"]
                 else f"• Receptive fields and STAs: none ({ref_name}'s STA file is empty: every "
                      "value is NaN, as Vision writes it for a run without a stimulus)." if empty
                 else f"• Receptive fields and STAs: none ({ref_name} has no white-noise STA).")
    lines += ["", "A cell's own data always comes first; borrowed values only fill what this run lacks."]
    return "\n".join(lines)


def _after_bridge_installed(main_window):
    """Re-gate the UMAP features and redraw the population RFs with borrowed cells."""
    # DS/OS table columns now include the matched cells' borrowed calls (Q58).
    try:
        refresh_grating_columns(main_window)
    except Exception:
        logger.debug("grating columns after map failed", exc_info=True)
    # --- Re-gate UMAP feature checkboxes (effective chirp/grating) ---
    try:
        if hasattr(main_window, "umap_panel") and main_window.umap_panel is not None:
            main_window.umap_panel.refresh_feature_availability()
    except Exception:
        logger.debug("UMAP feature re-gate after map failed", exc_info=True)

    # --- Refresh population panel (native + borrowed RFs) ---
    try:
        from .panels.population_panel import (
            invalidate_population_caches,
            draw_population_rfs_plot,
        )
        invalidate_population_caches()
        # Drop the canvases' plot state: with the same cell subset the redraw
        # took the hot-swap path (highlight only) and never drew the borrowed
        # DS/OS arrows (2026-09-25). Same reset as after the grating batch.
        for name in ("pop_mosaic_canvas", "rf_canvas"):
            canvas = getattr(main_window, name, None)
            if canvas is not None and hasattr(canvas, "_pop_plot_state"):
                try:
                    del canvas._pop_plot_state
                except Exception:
                    canvas._pop_plot_state = {}
        if getattr(main_window, "population_view_enabled", False) and \
                hasattr(main_window, "_draw_population_panel_initial"):
            QTimer.singleShot(0, main_window._draw_population_panel_initial)
        else:
            draw_population_rfs_plot(main_window)
    except Exception:
        logger.debug("Population RF redraw after map failed", exc_info=True)
    # The open cell may now have a borrowed response.
    try:
        cid = main_window._get_selected_cluster_id()
        if cid is not None:
            main_window.grating_panel.update_all(cid)
            main_window.chirp_panel.update_all(cid)
    except Exception:
        logger.debug("redraw of the open cell after map failed", exc_info=True)
