"""Automatic fast-forward update on Encore startup.

When Encore is launched via the ``encore`` command from a clean git checkout on
an update channel (``main`` or ``beta``), check whether ``origin/<branch>`` has
new commits.  If so, fast-forward in place, refresh dependencies when
``pyproject.toml`` or ``requirements.txt`` changed, and relaunch so the new
code takes effect on the same run.

All failures (offline, no git, timeout, dirty working tree, non-channel branch,
diverged history) are non-fatal: Encore simply proceeds to open.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, TextIO

ROOT = Path(__file__).resolve().parents[1]
CHANNELS: tuple[str, ...] = ("main", "beta")
DEPENDENCY_FILES: frozenset[str] = frozenset({"pyproject.toml", "requirements.txt"})

ENV_DISABLE = "ENCORE_NO_AUTO_UPDATE"
ENV_RELAUNCHED = "ENCORE_AUTO_UPDATED"


@dataclass(frozen=True)
class UpdateResult:
    status: str
    branch: str | None = None
    old_sha: str | None = None
    new_sha: str | None = None
    deps_updated: bool = False
    message: str = ""


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    # Never block startup waiting for interactive credentials.
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git(
    root: Path, *args: str, timeout: float = 5.0
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_git_env(),
    )


def _install_dependencies(
    root: Path, python_executable: str, *, timeout: float = 180.0
) -> bool:
    """Refresh Python dependencies when pyproject.toml or requirements.txt changed."""
    req_file = root / "requirements.txt"
    if sys.platform == "win32" and req_file.is_file():
        # Avoid rewriting Scripts\encore.exe while it is locked by the running process.
        cmd = [python_executable, "-m", "pip", "install", "--quiet", "-r", str(req_file)]
    else:
        cmd = [python_executable, "-m", "pip", "install", "--quiet", "-e", str(root)]
    try:
        res = subprocess.run(cmd, timeout=timeout)
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def check_and_update(
    root: Path = ROOT,
    *,
    channels: Iterable[str] = CHANNELS,
    python_executable: str = sys.executable,
    ls_remote_timeout: float = 4.0,
    fetch_timeout: float = 20.0,
    pip_timeout: float = 180.0,
    stream: TextIO | None = None,
) -> UpdateResult:
    """Check ``origin/<branch>`` and fast-forward ``root`` if behind."""
    out = sys.stdout if stream is None else stream

    if os.environ.get(ENV_RELAUNCHED) == "1":
        return UpdateResult("already_updated")

    if os.environ.get(ENV_DISABLE, "").strip().lower() in ("1", "true", "yes"):
        return UpdateResult("disabled")

    if not (root / ".git").exists():
        return UpdateResult("not_git")

    try:
        branch_res = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD", timeout=2.0)
        if branch_res.returncode != 0:
            return UpdateResult("error", message=branch_res.stderr.strip())
        branch = branch_res.stdout.strip()
        if branch not in tuple(channels):
            return UpdateResult("skipped_branch", branch=branch)

        dirty_res = _run_git(
            root, "status", "--porcelain", "--untracked-files=no", timeout=2.0
        )
        if dirty_res.returncode != 0:
            return UpdateResult("error", branch=branch, message=dirty_res.stderr.strip())
        if dirty_res.stdout.strip():
            return UpdateResult("dirty", branch=branch)

        head_res = _run_git(root, "rev-parse", "HEAD", timeout=2.0)
        if head_res.returncode != 0:
            return UpdateResult("error", branch=branch, message=head_res.stderr.strip())
        local_sha = head_res.stdout.strip()

        remote_res = _run_git(
            root,
            "ls-remote",
            "--heads",
            "origin",
            f"refs/heads/{branch}",
            timeout=ls_remote_timeout,
        )
        if remote_res.returncode != 0 or not remote_res.stdout.strip():
            return UpdateResult("offline", branch=branch, old_sha=local_sha)

        remote_sha = remote_res.stdout.strip().splitlines()[0].split()[0]
        if remote_sha == local_sha:
            return UpdateResult(
                "up_to_date", branch=branch, old_sha=local_sha, new_sha=local_sha
            )

        fetch_res = _run_git(
            root, "fetch", "--quiet", "origin", branch, timeout=fetch_timeout
        )
        if fetch_res.returncode != 0:
            return UpdateResult("offline", branch=branch, old_sha=local_sha)

        anc_res = _run_git(
            root, "merge-base", "--is-ancestor", "HEAD", "FETCH_HEAD", timeout=5.0
        )
        if anc_res.returncode != 0:
            return UpdateResult("diverged", branch=branch, old_sha=local_sha)

        print(
            f"==> Updating Encore ({branch}: {local_sha[:7]} -> {remote_sha[:7]})...",
            file=out,
            flush=True,
        )
        merge_res = _run_git(
            root, "merge", "--ff-only", "--quiet", "FETCH_HEAD", timeout=15.0
        )
        if merge_res.returncode != 0:
            return UpdateResult(
                "error",
                branch=branch,
                old_sha=local_sha,
                message=merge_res.stderr.strip(),
            )

        new_head_res = _run_git(root, "rev-parse", "HEAD", timeout=2.0)
        new_sha = new_head_res.stdout.strip() if new_head_res.returncode == 0 else remote_sha

        deps_updated = False
        diff_res = _run_git(
            root, "diff", "--name-only", local_sha, new_sha, timeout=5.0
        )
        if diff_res.returncode == 0:
            changed = {line.strip() for line in diff_res.stdout.splitlines() if line.strip()}
            if changed & DEPENDENCY_FILES:
                print("==> Updating Encore dependencies...", file=out, flush=True)
                deps_updated = _install_dependencies(
                    root, python_executable, timeout=pip_timeout
                )
                if not deps_updated:
                    print(
                        "WARN: Could not refresh Encore dependencies; continuing anyway.",
                        file=sys.stderr,
                        flush=True,
                    )

        return UpdateResult(
            "updated",
            branch=branch,
            old_sha=local_sha,
            new_sha=new_sha,
            deps_updated=deps_updated,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return UpdateResult("offline", message=str(exc))


def relaunch(
    argv: Sequence[str],
    *,
    root: Path = ROOT,
    python_executable: str = sys.executable,
) -> None:
    """Re-execute Encore so the freshly pulled code runs immediately."""
    cmd = [python_executable, str(root / "main.py"), *argv]
    env = os.environ.copy()
    env[ENV_RELAUNCHED] = "1"
    if sys.platform == "win32":
        raise SystemExit(subprocess.call(cmd, env=env))
    os.execve(python_executable, cmd, env)


def maybe_auto_update(
    argv: Sequence[str] | None = None,
    *,
    root: Path = ROOT,
    stream: TextIO | None = None,
) -> UpdateResult:
    """Entry point called from ``main.py`` before Qt/GUI imports."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return UpdateResult("disabled")
    result = check_and_update(root=root, stream=stream)
    if result.status == "updated":
        out = sys.stdout if stream is None else stream
        print("==> Encore updated. Starting...", file=out, flush=True)
        relaunch(list(sys.argv[1:] if argv is None else argv), root=root)
    return result
