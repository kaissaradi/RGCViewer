"""Regression tests for P1 scientific math & correctness fixes."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_sta_biphasic_index_searches_earlier_lobe_and_requires_opposite_polarity(monkeypatch):
    from src.analysis import analysis_core

    t_ms = np.linspace(-500.0, 0.0, 51)
    # Pure monophasic ON cell (peak near -60 ms, no negative rebound before peak)
    mono = np.exp(-0.5 * ((t_ms - (-60.0)) / 30.0) ** 2)
    tc_mono = np.column_stack([mono, mono, mono])
    monkeypatch.setattr(
        analysis_core, "get_sta_timecourse_data", lambda *a, **kw: (t_ms, tc_mono, "test")
    )
    m_mono = analysis_core.compute_sta_metrics(None, None, None, 1)
    assert m_mono["_raw_temporal"]["biphasic"] == pytest.approx(0.0, abs=1e-6)

    # Biphasic ON cell: negative rebound at -180 ms (earlier), positive peak at -60 ms
    bi = np.exp(-0.5 * ((t_ms - (-60.0)) / 25.0) ** 2) - 0.5 * np.exp(
        -0.5 * ((t_ms - (-180.0)) / 30.0) ** 2
    )
    tc_bi = np.column_stack([bi, bi, bi])
    monkeypatch.setattr(
        analysis_core, "get_sta_timecourse_data", lambda *a, **kw: (t_ms, tc_bi, "test")
    )
    m_bi = analysis_core.compute_sta_metrics(None, None, None, 1)
    assert 0.35 < m_bi["_raw_temporal"]["biphasic"] < 0.65
    assert np.isfinite(m_bi["_raw_temporal"]["t_zero_ms"])

    # Green-only cell must pick Green (not all-zero Blue!)
    tc_green = np.column_stack([np.zeros_like(mono), mono, np.zeros_like(mono)])
    monkeypatch.setattr(
        analysis_core, "get_sta_timecourse_data", lambda *a, **kw: (t_ms, tc_green, "test")
    )
    m_green = analysis_core.compute_sta_metrics(None, None, None, 1)
    assert m_green["Dominant Channel"] == "Green"


def test_chirp_on_off_index_flat_spontaneous_cell_is_not_pure_on():
    from src.analysis.chirp_calc import ChirpTiming, on_off_index

    timing = ChirpTiming()
    bin_ms = 20.0
    n = int(round(timing.total / (bin_ms / 1000.0)))
    # Flat 15 Hz spontaneous firing, completely unresponsive
    psth = np.full(n, 15.0)
    idx, on, off = on_off_index(psth, timing, bin_ms)
    assert np.isnan(idx)
    assert on == pytest.approx(0.0, abs=1e-6)
    assert off == pytest.approx(0.0, abs=1e-6)


def test_type_suggest_does_not_inflate_tiny_same_polarity_probability():
    from src.analysis.type_library import Library
    from src.analysis.type_suggest import Suggester

    rng = np.random.default_rng(42)
    X_on = rng.normal(loc=5.0, scale=0.3, size=(20, 4))
    X_off = rng.normal(loc=-5.0, scale=0.3, size=(20, 4))
    X = np.vstack([X_on, X_off])
    y = np.array(["ON bt"] * 20 + ["OFF bt"] * 20)
    prep = np.array(["p1"] * 40)
    run = np.array(["r1"] * 40)
    pol = np.array([1] * 20 + [-1] * 20)
    lib = Library(X, y, prep, run, pol, [])
    sug = Suggester(lib, seed=0)

    # Query sits right inside OFF cluster, but tagged polarity=+1 (ON):
    # should NOT inflate tiny residual ON probability to 1.00!
    res = sug.suggest(np.array([[-5.0, -5.0, -5.0, -5.0]]), polarity=[1])[0]
    assert not res.confident
    if res.best is not None:
        assert res.best[1] < 0.5


def test_ei_corr_preserves_electrode_alignment_and_does_not_mutate_input():
    from src.analysis.data_manager import ei_corr

    # Two cells with negative somatic spikes on DIFFERENT channels (ch 2 vs ch 8),
    # and shared axonal signal on channel 5. Old np.delete shifted ch 5 to ch 4 for cell A!
    ei_a = np.zeros((12, 20), dtype=np.float64)
    ei_a[2, 10] = -100.0  # soma on ch 2
    ei_a[5, 12] = -30.0   # shared feature on ch 5
    ei_b = np.zeros((12, 20), dtype=np.float64)
    ei_b[8, 10] = -100.0  # soma on ch 8
    ei_b[5, 12] = -30.0   # same feature on ch 5

    orig_a = ei_a.copy()
    d_a = {1: SimpleNamespace(ei=ei_a)}
    d_b = {2: SimpleNamespace(ei=ei_b)}

    corr = ei_corr(d_a, d_b, method="space", n_removed_channels=1)
    assert corr.shape == (1, 1)
    assert corr[0, 0] > 0.99, f"Expected high alignment on ch 5, got {corr[0, 0]}"
    assert np.array_equal(ei_a, orig_a), "ei_corr must not mutate caller EI arrays"


def test_electrode_map_9999_not_misclassified_as_519():
    from src.analysis import electrode_map as em

    with pytest.raises(ValueError):
        em.determine_array_type(9999)
    assert em.get_disconnected_electrode_set_by_array_id(9999) == set()


def test_storage_autofs_overmount_and_local_fuse(monkeypatch):
    from src.analysis import storage

    fake_mounts = [
        ("/", "ext4"),
        ("/mnt/lab", "autofs"),
        ("/mnt/lab", "cifs"),
        ("/media/usb", "fuse.exfat"),
    ]
    monkeypatch.setattr(storage, "_mount_table", lambda: fake_mounts)
    assert storage.filesystem_type("/mnt/lab/data/run1") == "cifs"
    assert storage.is_network_path("/mnt/lab/data/run1") is True
    assert storage.is_network_path("/media/usb/run1") is False


def test_grating_shuffle_null_handles_nan_trial():
    from src.analysis.grating_calc import shuffle_null

    rng = np.random.default_rng(0)
    dirs = [0.0, 90.0, 180.0, 270.0]
    by_dir = {
        0.0: np.array([20.0, 22.0, np.nan]),
        90.0: np.array([2.0, 3.0, 1.0]),
        180.0: np.array([1.0, 2.0, 2.0]),
        270.0: np.array([2.0, 1.0, 3.0]),
    }
    obs, null = shuffle_null(dirs, by_dir, harmonic=1, n_shuffles=20, rng=rng)
    assert np.isfinite(obs)
    assert np.isfinite(null).all()


def test_contrast_calc_no_overshoot_and_f2_responsiveness():
    from src.analysis.contrast_calc import contrast_response

    # Pure F2-modulating cell (spikes at 2x tf = 4 Hz, symmetric halves -> F1 ~ 0, F2 high)
    tf = 2.0
    t_stim = np.arange(0.0, 2000.0, 250.0)  # every 250 ms = 4 Hz
    trials = [
        np.array([]),          # blank c=0
        np.array([]),
        500.0 + t_stim,        # c=1.0 during [500, 2500)
        500.0 + t_stim,
    ]
    params = [
        {"preTime": 500.0, "stimTime": 2000.0, "temporalFrequency": tf, "contrast": 0.0},
        {"preTime": 500.0, "stimTime": 2000.0, "temporalFrequency": tf, "contrast": 0.0},
        {"preTime": 500.0, "stimTime": 2000.0, "temporalFrequency": tf, "contrast": 1.0},
        {"preTime": 500.0, "stimTime": 2000.0, "temporalFrequency": tf, "contrast": 1.0},
    ]
    res = contrast_response(trials, params)
    assert res is not None
    assert res["responsive_by_measure"]["f2"] is True
    assert res["f2"][-1] > res["f1"][-1]
