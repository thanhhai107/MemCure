import json
import sqlite3

import pytest

from memcure.core.checkpoint import Checkpoint, capture_tree


def test_checkpoint_forks_hashes_and_tampering(tmp_path):
    checkpoint = Checkpoint.create(tmp_path / "checkpoint", {"scope": "test"}, {"workspace/MEMORY.md": b"original"})
    checkpoint.materialize(tmp_path / "branch-a")
    checkpoint.materialize(tmp_path / "branch-b")
    (tmp_path / "branch-a/workspace/MEMORY.md").write_bytes(b"changed")
    assert (tmp_path / "branch-b/workspace/MEMORY.md").read_bytes() == b"original"
    assert checkpoint.read()[1]["workspace/MEMORY.md"] == b"original"
    with pytest.raises(ValueError, match="existing"):
        checkpoint.materialize(tmp_path / "branch-a")
    blob = next((checkpoint.path / "blobs").iterdir())
    blob.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        checkpoint.materialize(tmp_path / "branch-c")
    assert not (tmp_path / "branch-c").exists()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../../b", "C:/outside", "a\\b"])
def test_checkpoint_rejects_escaping_paths(tmp_path, name):
    with pytest.raises(ValueError):
        Checkpoint.create(tmp_path / "snapshot", {}, {name: b"x"})


def test_sqlite_backup_includes_committed_wal_and_no_journals(tmp_path):
    root = tmp_path / "runtime"
    (root / "state").mkdir(parents=True)
    db = sqlite3.connect(root / "state/session.sqlite")
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE turns (content TEXT)")
        db.execute("INSERT INTO turns VALUES ('persisted')")
        db.commit()
        files = capture_tree(root)
        assert set(files) == {"state/session.sqlite"}
        checkpoint = Checkpoint.create(tmp_path / "snapshot", {}, files)
        checkpoint.materialize(tmp_path / "restored")
        restored = sqlite3.connect(tmp_path / "restored/state/session.sqlite")
        try:
            assert restored.execute("SELECT content FROM turns").fetchall() == [("persisted",)]
        finally:
            restored.close()
    finally:
        db.close()


def test_manifest_modification_is_detected(tmp_path):
    checkpoint = Checkpoint.create(tmp_path / "snapshot", {"runtime": "v1"}, {})
    (checkpoint.path / "manifest.json").write_text(json.dumps({"schema_version": 1, "metadata": {}, "files": {}}))
    with pytest.raises(ValueError, match="manifest"):
        checkpoint.read()


def test_restore_deep_branch_paths(tmp_path):
    from memcure.core.checkpoint import filesystem_path
    name = "home/AppData/Local/Microsoft/Windows/PowerShell/StartupProfileData-NonInteractive"
    checkpoint = Checkpoint.create(tmp_path / "snapshot", {}, {name: b"native cache"})
    destination = tmp_path / ("experiment-" + "a" * 90) / ("branch-" + "b" * 90)
    checkpoint.materialize(destination)
    assert filesystem_path(destination / name).read_bytes() == b"native cache"


def test_create_and_read_deep_checkpoint_path(tmp_path):
    from memcure.core.checkpoint import filesystem_path

    path = tmp_path / ("experiment-" + "a" * 85) / ("branch-" + "b" * 85) / "checkpoint"
    checkpoint = Checkpoint.create(path, {"scope": "deep"}, {"workspace/MEMORY.md": b"saved"})
    assert checkpoint.read()[1]["workspace/MEMORY.md"] == b"saved"
    assert filesystem_path(path / "manifest.json").is_file()
