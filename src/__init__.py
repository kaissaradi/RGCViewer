"""Top-level Encore package (lazy submodule imports so analysis stays Qt-free)."""

__all__ = ["analysis", "gui"]


def __getattr__(name: str):
    if name in ("analysis", "gui"):
        import importlib
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
