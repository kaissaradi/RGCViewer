"""
Analysis package initialization.

Uses lazy attribute loading (PEP 562) so importing Qt-free analysis submodules
(e.g. ``storage``, ``rf_geometry``, ``params_classification``, ``electrode_map``)
never triggers an eager ``DataManager`` / ``qtpy`` import.
"""

__all__ = [
    "DataManager",
    "load_vision_data",
    "extract_snippets",
    "baseline_correct",
    "compute_ei",
    "select_channels",
    "get_sta_timecourse_data",
    "compute_sta_metrics",
    "compute_spatial_features",
    "ISI_REFRACTORY_PERIOD_MS",
    "EI_CORR_THRESHOLD",
]

_LAZY_MAP = {
    "DataManager": (".data_manager", "DataManager"),
    "load_vision_data": (".vision_integration", "load_vision_data"),
    "extract_snippets": (".analysis_core", "extract_snippets"),
    "baseline_correct": (".analysis_core", "baseline_correct"),
    "compute_ei": (".analysis_core", "compute_ei"),
    "select_channels": (".analysis_core", "select_channels"),
    "get_sta_timecourse_data": (".analysis_core", "get_sta_timecourse_data"),
    "compute_sta_metrics": (".analysis_core", "compute_sta_metrics"),
    "compute_spatial_features": (".analysis_core", "compute_spatial_features"),
    "ISI_REFRACTORY_PERIOD_MS": (".constants", "ISI_REFRACTORY_PERIOD_MS"),
    "EI_CORR_THRESHOLD": (".constants", "EI_CORR_THRESHOLD"),
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        import importlib
        mod_path, attr = _LAZY_MAP[name]
        mod = importlib.import_module(mod_path, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
