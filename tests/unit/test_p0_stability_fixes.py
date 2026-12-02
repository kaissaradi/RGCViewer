"""Regression tests for P0 stability, data-loss, race, and packaging fixes."""

import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def test_no_pyqt5_only_exec_or_bare_sip_in_src():
    """PyQt6 removed .exec_() and top-level `import sip`."""
    bad = []
    for p in (REPO / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if ".exec_(" in line or line.strip() == "import sip":
                bad.append(f"{p.relative_to(REPO)}:{lineno}: {line.strip()}")
    assert not bad, "Found PyQt5-only calls:\n" + "\n".join(bad)


def test_save_results_vision_native_and_non_tsv_extension(tmp_path):
    """save_results works without KSLabel and does not overwrite its own files."""
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QStandardItem, QStandardItemModel
    from src.gui import callbacks

    model = QStandardItemModel()
    grp = QStandardItem("ON/bt")
    cell = QStandardItem("Cell 7")
    cell.setData(7, Qt.ItemDataRole.UserRole)
    grp.appendRow(cell)
    model.invisibleRootItem().appendRow(grp)

    saved_tree_paths = []
    dm = SimpleNamespace(
        cluster_df=pd.DataFrame({"cluster_id": [7]}),  # Vision-native: no KSLabel
        is_vision_only=True,
        get_vision_id_for_cluster=lambda cid: int(cid),
        save_tree_structure=lambda p: saved_tree_paths.append(p),
    )
    mw = SimpleNamespace(
        data_manager=dm,
        tree_model=model,
        status_bar=MagicMock(),
    )

    out_base = tmp_path / "my_labels"  # no .tsv suffix
    callbacks.save_results(mw, str(out_base))

    tsv_path = tmp_path / "my_labels.tsv"
    txt_path = tmp_path / "my_labels.txt"
    assert tsv_path.exists()
    assert txt_path.exists()
    assert saved_tree_paths == [str(tmp_path / "my_labels_tree.json")]
    df = pd.read_csv(tsv_path, sep="\t")
    assert list(df["cluster_id"]) == [7]
    assert list(df["KSLabel"]) == ["ON/bt"]
    assert "7  All/ON/bt/" in txt_path.read_text()


def test_rename_class_targets_exact_item_on_leaf_collision():
    """Renaming OFF/brisk transient must not rename ON/brisk transient."""
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QStandardItem, QStandardItemModel
    from src.gui import callbacks

    model = QStandardItemModel()
    on_grp = QStandardItem("ON")
    on_leaf = QStandardItem("brisk transient")
    c1 = QStandardItem("1")
    c1.setData(1, Qt.ItemDataRole.UserRole)
    on_leaf.appendRow(c1)
    on_grp.appendRow(on_leaf)

    off_grp = QStandardItem("OFF")
    off_leaf = QStandardItem("brisk transient")
    c2 = QStandardItem("2")
    c2.setData(2, Qt.ItemDataRole.UserRole)
    off_leaf.appendRow(c2)
    off_grp.appendRow(off_leaf)

    root = model.invisibleRootItem()
    root.appendRow(on_grp)
    root.appendRow(off_grp)

    df = pd.DataFrame({"cluster_id": [1, 2], "KSLabel": ["brisk transient", "brisk transient"]})
    mw = SimpleNamespace(data_manager=SimpleNamespace(cluster_df=df), tree_model=model)

    callbacks.rename_class(mw, "brisk transient", "OFF-BT", item=off_leaf)
    assert on_leaf.text() == "brisk transient"
    assert off_leaf.text() == "OFF-BT"
    assert df.loc[df["cluster_id"] == 1, "KSLabel"].iloc[0] == "brisk transient"
    assert df.loc[df["cluster_id"] == 2, "KSLabel"].iloc[0] == "OFF-BT"


def test_vision_load_worker_honors_explicit_dataset_name(tmp_path):
    """VisionLoadWorker uses explicit dataset_name rather than scandir order."""
    from src.gui.workers.workers import VisionLoadWorker

    (tmp_path / "data001.ei").write_bytes(b"")
    (tmp_path / "data002.ei").write_bytes(b"")
    loaded = []
    dm = SimpleNamespace(
        kilosort_dir=tmp_path / "data002",
        vision_eis=None,
        vision_stas=None,
        load_vision_data=lambda d, name: (loaded.append(name) or (True, "ok")),
        prepare_sta_quality_column=lambda: None,
    )
    w = VisionLoadWorker(dm, str(tmp_path), dataset_name="data002")
    w.run()
    assert loaded == ["data002"]


def test_lazy_ei_dict_serializes_shared_reader_fallback(monkeypatch):
    """Shared-reader fallback in LazyEIDict must serialize concurrent reads."""
    from src.analysis import vision_integration as vi

    active = [0]
    overlap = [False]
    calls = [0]

    class FakeReader:
        cell_id_to_offset = {1: 0, 2: 1, 3: 2, 4: 3}

        def __init__(self, *_a, **_kw):
            calls[0] += 1
            if calls[0] > 1:
                raise OSError("simulated EMFILE")

        def get_cell_ids(self):
            return [1, 2, 3, 4]

        def get_ei_for_cell_id(self, cid):
            active[0] += 1
            if active[0] > 1:
                overlap[0] = True
            time.sleep(0.01)
            active[0] -= 1
            return f"ei_{cid}"

        def close(self):
            pass

    monkeypatch.setattr(vi.vl, "EIReader", FakeReader)
    d = vi.LazyEIDict("/nonexistent/vision", "data000")
    results = {}

    def fetch(cid):
        results[cid] = d[cid]

    threads = [threading.Thread(target=fetch, args=(c,)) for c in (1, 2, 3, 4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not overlap[0], "Concurrent unsynchronized access to shared EI reader!"
    assert results == {1: "ei_1", 2: "ei_2", 3: "ei_3", 4: "ei_4"}
    assert d["bad"] is None
    assert d[999] is None
    d.close()


def test_install_sh_clone_checkout_into_nonempty_runtime_dir(tmp_path):
    """install.sh clone_checkout succeeds even when ~/.encore/logs already exists."""
    remote = tmp_path / "remote"
    remote.mkdir()
    for args in (
        ("init", "-q", "-b", "main"),
        ("config", "user.email", "t@t"),
        ("config", "user.name", "t"),
    ):
        subprocess.run(["git", "-C", str(remote), *args], check=True)
    (remote / "README.md").write_text("encore")
    subprocess.run(["git", "-C", str(remote), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(remote), "commit", "-q", "-m", "init"], check=True)

    target = tmp_path / ".encore"
    (target / "logs").mkdir(parents=True)
    (target / "logs" / "errors.log").write_text("existing log")

    script = (
        f'set -euo pipefail; ENCORE_INSTALL_NO_MAIN=1 source "{REPO / "install.sh"}"; '
        f'REPO="{remote}"; clone_checkout "{target}" main'
    )
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert (target / ".git").is_dir()
    assert (target / "README.md").read_text() == "encore"
    assert (target / "logs" / "errors.log").read_text() == "existing log"
