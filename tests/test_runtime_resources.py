"""Runtime ownership and probe isolation across construction and execution paths."""

import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import default_registry
from fakes import MockBenchmark


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "3"])
def test_batch_rejects_invalid_workers_before_planning(workers):
    from memcure.core.errors import ConfigurationError
    from memcure.experiment.runner import run_batch
    with pytest.raises(ConfigurationError, match="positive integer"):
        run_batch(None, workers=workers)


def test_failure_budget_stops_even_with_continue_on_error(debug_config):
    from memcure.experiment.runner import run_batch

    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id=name) for name in ("a", "b", "c", "d")]

        def inject(self, *args):
            raise RuntimeError("provider unavailable")

    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "benchmark": ComponentConfig("catalog", True)})
    with pytest.raises(RuntimeError) as error:
        run_batch(config, all_cases=True, continue_on_error=True, max_consecutive_failures=2, registry=registry)
    report = json.loads((error.value.batch_directory / "manifest.json").read_text())
    assert report["abort_reason"] == "consecutive_failure_limit"
    assert report["failed_cases"] == 2 and report["not_started_cases"] == 2


def test_success_resets_consecutive_failure_budget(debug_config):
    from memcure.experiment.runner import run_batch

    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id=name) for name in ("a", "b", "c", "d")]

        def inject(self, case, agent, memory):
            if case.case_id in {"a", "c"}:
                raise RuntimeError("transient failure")
            return super().inject(case, agent, memory)

    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "benchmark": ComponentConfig("catalog", True)})
    folder = run_batch(config, all_cases=True, continue_on_error=True, max_consecutive_failures=2, registry=registry)
    report = json.loads((folder / "manifest.json").read_text())
    assert report["failed_cases"] == report["completed_cases"] == 2
    assert report["not_started_cases"] == 0 and "abort_reason" not in report


def test_parallel_cases_overlap_without_sharing_memory_or_changing_scores(debug_config):
    from memcure.experiment.runner import run_batch
    barrier = threading.Barrier(2, timeout=15)
    parallel = [False]
    stores = []
    lock = threading.Lock()

    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id=identifier, initial_memories=(*case.initial_memories, "case:" + identifier))
                    for identifier in ("a", "b", "c", "d")]

        def inject(self, case, agent, memory):
            own = [row.content for row in memory.snapshot() if row.content.startswith("case:")]
            assert own == ["case:" + case.case_id]
            with lock:
                stores.append(memory)
            if parallel[0]:
                barrier.wait()
            return super().inject(case, agent, memory)

    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "benchmark": ComponentConfig("catalog", True)})
    sequential = run_batch(config, all_cases=True, registry=registry)
    parallel[0] = True
    concurrent = run_batch(config, all_cases=True, workers=2, registry=registry)
    before = json.loads((sequential / "manifest.json").read_text())
    after = json.loads((concurrent / "manifest.json").read_text())
    assert after["status"] == "completed" and after["completed_cases"] == 4
    assert after["workers"] == after["effective_workers"] == 2
    assert [row["case_id"] for row in after["results"]] == ["a", "b", "c", "d"]
    assert [(row["clean"], row["incident"]) for row in before["results"]] == [
        (row["clean"], row["incident"]) for row in after["results"]]
    assert len({row["path"] for row in after["results"]}) == 4
    assert len({id(store) for store in stores}) == 8


def test_cleanup_failure_keeps_a_finished_run_completed(debug_config, monkeypatch):
    """Every result is written before close, so a close error is recorded, not a failed run."""
    from memcure.experiment.runner import run_batch
    from memcure.experiment.runtime import RuntimeFactory
    original = RuntimeFactory.close
    monkeypatch.setattr(RuntimeFactory, "close", lambda self: original(self) + ["RuntimeError"])
    folder = run_batch(debug_config, limit=1, continue_on_error=True)
    report = json.loads((folder / "manifest.json").read_text())
    assert report["completed_cases"] == 1 and report["failed_cases"] == 0
    row = report["results"][0]
    metadata = json.loads((Path(row["path"]) / "metadata.json").read_text())
    assert metadata["status"] == "completed" and metadata["cleanup_errors"] == ["RuntimeError"]


def test_interrupted_run_is_not_left_running(debug_config, monkeypatch):
    """Ctrl-C mid-run: metadata says interrupted, so aggregation does not skip it as in progress."""
    import memcure.experiment.runner as runner
    original = runner.write_json

    def stop(path, *args, **kwargs):
        if Path(path).name == "attack_metrics.json" or Path(path).name == "evaluation.json":
            raise KeyboardInterrupt
        return original(path, *args, **kwargs)

    monkeypatch.setattr(runner, "write_json", stop)
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(debug_config)
    metadata, = [json.loads(path.read_text()) for path in
                 Path(debug_config.run.output_dir).glob("runs/*/metadata.json")]
    assert metadata["status"] == "interrupted" and metadata["failed_phase"]


@pytest.mark.parametrize("keep_going", [False, True])
def test_parallel_failure_drains_in_flight_cases_and_preserves_unstarted(debug_config, monkeypatch, keep_going):
    import memcure.experiment.runner as runner
    ready, recorded = threading.Event(), threading.Event()
    original_write = runner.write_json

    def write(path, value, *args, **kwargs):
        original_write(path, value, *args, **kwargs)
        if isinstance(value, dict) and value.get("kind") == "attack_incident_batch":
            if any(row["case_id"] == "a" and row["status"] == "failed" for row in value["results"]):
                recorded.set()

    class Catalog(MockBenchmark):
        def cases(self):
            case = super().cases()[0]
            return [replace(case, case_id=name) for name in ("a", "b", "c", "d")]

        def inject(self, case, agent, memory):
            if case.case_id == "a":
                assert ready.wait(15)
                raise RuntimeError("one case failed")
            if case.case_id == "b":
                ready.set()
                assert recorded.wait(15)
            return super().inject(case, agent, memory)

    monkeypatch.setattr(runner, "write_json", write)
    registry = default_registry()
    registry.register("benchmark", "catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "benchmark": ComponentConfig("catalog", True)})
    if keep_going:
        folder = runner.run_batch(config, all_cases=True, workers=2, continue_on_error=True, registry=registry)
    else:
        with pytest.raises(RuntimeError, match="one case failed"):
            runner.run_batch(config, all_cases=True, workers=2, registry=registry)
        folder = next((Path(config.run.output_dir) / "batches").iterdir())
    report = json.loads((folder / "manifest.json").read_text())
    assert [row["case_id"] for row in report["results"]] == ["a", "b", "c", "d"]
    assert [row["status"] for row in report["results"]] == (
        ["failed", "completed", "completed", "completed"] if keep_going else
        ["failed", "completed", "not_started", "not_started"])
    assert report["failed_cases"] == 1
    assert report["completed_cases"] == (3 if keep_going else 1)
    assert report["status"] == ("partial_failure" if keep_going else "failed")
    assert Path(report["results"][0]["path"]).is_dir()


def test_failed_fork_restore_leaves_no_working_copy(debug_config, tmp_path):
    from memcure.core.trace import TraceRecorder
    from memcure.experiment.runtime import RuntimeFactory
    factory = RuntimeFactory(debug_config, default_registry(), tmp_path, {})
    with pytest.raises(Exception):
        factory.fork(object(), "probe-1", TraceRecorder("run", None))
    assert not (tmp_path / "runtime" / "probe-1").exists() and factory._owned == []
