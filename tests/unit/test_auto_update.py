"""Startup auto-update on the `encore` command (src/auto_update.py)."""

import io
import shutil
import subprocess
from pathlib import Path

import pytest

from src import auto_update

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_origin_and_clone(tmp_path: Path):
    """Create a bare origin with `main` and a local clone tracking it."""
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    _git(src, "config", "user.email", "test@example.com")
    _git(src, "config", "user.name", "Tester")
    (src / "app.py").write_text("VERSION = 1\n")
    (src / "pyproject.toml").write_text("[project]\nname = 'encore'\n")
    _git(src, "add", ".")
    _git(src, "commit", "-q", "-m", "initial")

    origin = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(src), str(origin)], check=True)

    install = tmp_path / "install"
    subprocess.run(
        ["git", "clone", "-q", "--branch", "main", str(origin), str(install)],
        check=True,
    )
    _git(install, "config", "user.email", "test@example.com")
    _git(install, "config", "user.name", "Tester")
    return src, origin, install


def _push_commit(src: Path, origin: Path, filename: str, content: str, msg: str) -> str:
    (src / filename).write_text(content)
    _git(src, "add", filename)
    _git(src, "commit", "-q", "-m", msg)
    _git(src, "push", "-q", str(origin), "main")
    return _git(src, "rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(auto_update.ENV_DISABLE, raising=False)
    monkeypatch.delenv(auto_update.ENV_RELAUNCHED, raising=False)


def test_up_to_date_is_noop(tmp_path):
    _src, _origin, install = _make_origin_and_clone(tmp_path)
    buf = io.StringIO()
    res = auto_update.check_and_update(root=install, stream=buf)
    assert res.status == "up_to_date"
    assert res.branch == "main"
    assert res.old_sha == res.new_sha
    assert buf.getvalue() == ""


def test_fast_forwards_when_origin_main_advances(tmp_path, monkeypatch):
    src, origin, install = _make_origin_and_clone(tmp_path)
    # Untracked runtime caches must survive and not block auto-update.
    (install / "cache.pkl").write_text("runtime")

    new_sha = _push_commit(src, origin, "app.py", "VERSION = 2\n", "bump")
    pip_called = []
    monkeypatch.setattr(
        auto_update, "_install_dependencies", lambda *a, **k: pip_called.append(1) or True
    )

    buf = io.StringIO()
    res = auto_update.check_and_update(root=install, stream=buf)
    assert res.status == "updated"
    assert res.new_sha == new_sha
    assert res.old_sha != new_sha
    assert res.deps_updated is False
    assert pip_called == []
    assert (install / "app.py").read_text() == "VERSION = 2\n"
    assert (install / "cache.pkl").read_text() == "runtime"
    assert "Updating Encore (main:" in buf.getvalue()


def test_reinstalls_dependencies_when_pyproject_changes(tmp_path, monkeypatch):
    src, origin, install = _make_origin_and_clone(tmp_path)
    _push_commit(
        src,
        origin,
        "pyproject.toml",
        "[project]\nname = 'encore'\ndependencies = ['numpy<3']\n",
        "deps",
    )
    pip_called = []
    monkeypatch.setattr(
        auto_update, "_install_dependencies", lambda *a, **k: pip_called.append(a) or True
    )

    buf = io.StringIO()
    res = auto_update.check_and_update(root=install, stream=buf)
    assert res.status == "updated"
    assert res.deps_updated is True
    assert len(pip_called) == 1
    assert "Updating Encore dependencies" in buf.getvalue()


def test_skips_when_working_tree_has_local_edits(tmp_path):
    src, origin, install = _make_origin_and_clone(tmp_path)
    _push_commit(src, origin, "app.py", "VERSION = 2\n", "bump")
    (install / "app.py").write_text("LOCAL EDIT\n")

    res = auto_update.check_and_update(root=install, stream=io.StringIO())
    assert res.status == "dirty"
    assert (install / "app.py").read_text() == "LOCAL EDIT\n"


def test_skips_non_channel_branch(tmp_path):
    src, origin, install = _make_origin_and_clone(tmp_path)
    _push_commit(src, origin, "app.py", "VERSION = 2\n", "bump")
    _git(install, "checkout", "-q", "-b", "feature/my-work")

    res = auto_update.check_and_update(root=install, stream=io.StringIO())
    assert res.status == "skipped_branch"
    assert res.branch == "feature/my-work"
    assert (install / "app.py").read_text() == "VERSION = 1\n"


def test_skips_when_local_main_diverged(tmp_path):
    src, origin, install = _make_origin_and_clone(tmp_path)
    _push_commit(src, origin, "app.py", "VERSION = 2\n", "remote bump")
    (install / "local.py").write_text("local\n")
    _git(install, "add", "local.py")
    _git(install, "commit", "-q", "-m", "local unpushed")

    res = auto_update.check_and_update(root=install, stream=io.StringIO())
    assert res.status == "diverged"
    assert (install / "local.py").exists()


def test_offline_remote_is_non_fatal(tmp_path):
    _src, _origin, install = _make_origin_and_clone(tmp_path)
    _git(install, "remote", "set-url", "origin", str(tmp_path / "missing.git"))

    res = auto_update.check_and_update(root=install, stream=io.StringIO())
    assert res.status == "offline"


def test_env_guards_and_non_git_directory(tmp_path, monkeypatch):
    _src, _origin, install = _make_origin_and_clone(tmp_path)

    monkeypatch.setenv(auto_update.ENV_DISABLE, "1")
    assert auto_update.check_and_update(root=install).status == "disabled"
    monkeypatch.delenv(auto_update.ENV_DISABLE)

    monkeypatch.setenv(auto_update.ENV_RELAUNCHED, "1")
    assert auto_update.check_and_update(root=install).status == "already_updated"
    monkeypatch.delenv(auto_update.ENV_RELAUNCHED)

    plain = tmp_path / "plain"
    plain.mkdir()
    assert auto_update.check_and_update(root=plain).status == "not_git"


def test_maybe_auto_update_relaunches_after_update(tmp_path, monkeypatch):
    src, origin, install = _make_origin_and_clone(tmp_path)
    _push_commit(src, origin, "app.py", "VERSION = 2\n", "bump")

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    relaunched = []
    monkeypatch.setattr(
        auto_update,
        "relaunch",
        lambda argv, *, root=auto_update.ROOT, **k: relaunched.append((list(argv), root)),
    )

    buf = io.StringIO()
    res = auto_update.maybe_auto_update(["--debug"], root=install, stream=buf)
    assert res.status == "updated"
    assert relaunched == [(["--debug"], install)]
    assert "Encore updated. Starting..." in buf.getvalue()
