"""Compact only owned work directories when independent checkpoints verify."""

import json

import pytest

from memcure.core.checkpoint import Checkpoint
from memcure.experiment.artifacts import compact_runtime


def setup_run(root):
    runtime = root / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "working.txt").write_text("working data")
    for name in ("metadata.json", "manifest.json", "evaluation.json", "provenance.json"):
        (root / name).write_text(json.dumps({"status": "completed"}))
    checkpoint = Checkpoint.create(root / "checkpoints/incident", {"kind": "test"}, {"data": b"retained state"})
    return checkpoint


def test_compaction_preserves_verified_checkpoint_and_outputs(tmp_path):
    checkpoint = setup_run(tmp_path)
    compact_runtime(tmp_path, [checkpoint])
    assert not (tmp_path / "runtime").exists()
    assert checkpoint.read()[1] == {"data": b"retained state"}
    assert (tmp_path / "evaluation.json").exists()
    report = json.loads((tmp_path / "retention.json").read_text())
    assert report["status"] == "completed" and report["bytes_to_remove"] > 0


def test_compaction_refuses_failed_run_or_corrupt_checkpoint(tmp_path):
    checkpoint = setup_run(tmp_path)
    (tmp_path / "metadata.json").write_text(json.dumps({"status": "failed"}))
    with pytest.raises(ValueError, match="incomplete"):
        compact_runtime(tmp_path, [checkpoint])
    assert (tmp_path / "runtime/working.txt").exists()
    (tmp_path / "metadata.json").write_text(json.dumps({"status": "completed"}))
    next((checkpoint.path / "blobs").iterdir()).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        compact_runtime(tmp_path, [checkpoint])
    assert (tmp_path / "runtime/working.txt").exists()


def test_compaction_refuses_checkpoint_inside_working_runtime(tmp_path):
    setup_run(tmp_path)
    checkpoint = Checkpoint.create(tmp_path / "runtime/checkpoint", {}, {})
    with pytest.raises(ValueError, match="depends on runtime"):
        compact_runtime(tmp_path, [checkpoint])
    assert checkpoint.path.exists() and (tmp_path / "runtime/working.txt").exists()
