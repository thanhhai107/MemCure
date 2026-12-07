"""--probe-workers: the probes of one round run in threads and give the sequential result."""

import json
import time
from dataclasses import replace

import pytest
from fakes import MockAgent, MockBenchmark

from memcure.agents.runtime import TransportUnfinished, UnfinishedTask
from memcure.core.trace import EventType, TraceEvent
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runner import run_experiment
from memcure.experiment.runtime import IncidentCache, default_registry


class Independent(MockBenchmark):
    """The debug case, each probe on its own fork of the checkpoint (as the scenario benchmarks)."""

    def cases(self):
        return [replace(case, metadata={**case.metadata, "evaluation_probe_policy": "independent_checkpoint"})
                for case in super().cases()]


def is_probe(task):
    return task.metadata.get("action", "").endswith("_probe")


class Slow(MockAgent):
    """The first probe finishes last; every probe leaves one event in its trace."""

    def run(self, task):
        if is_probe(task):
            time.sleep(0.3 if task.id == "security" else 0.0)
            self.trace.record(TraceEvent(self.trace.run_id, EventType.RETRIEVAL, f"probe:{task.id}",
                                         task_id=task.id, framework="mock", backend="mock"))
        return super().run(task)


def run(debug_config, agent, *, probe_workers, with_recovery=True, **options):
    registry = default_registry()
    registry.register("benchmark", "independent", lambda config, context: Independent(), mock=True)
    registry.register("agent", "probing", lambda config, context: agent(context.memory, context.trace), mock=True)
    components = dict(debug_config.components, benchmark=ComponentConfig("independent", True),
                      agent=ComponentConfig("probing", True), recovery=ComponentConfig("mock_identity", True))
    if not with_recovery:
        components.pop("recovery")
    return run_experiment(replace(debug_config, components=components), registry=registry,
                          probe_workers=probe_workers, **options)


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def probe_order(folder):
    events = [json.loads(line) for line in (folder / "before_evaluation_trace.jsonl").read_text(
        encoding="utf-8").splitlines()]
    return [event["task_id"] for event in events if event["artifact_id"].startswith("probe:")]


def test_parallel_probes_give_the_sequential_answers_and_trace(debug_config):
    sequential = run(debug_config, Slow, probe_workers=1)
    parallel = run(debug_config, Slow, probe_workers=2)
    for arm in ("clean", "before_recovery"):
        answers = {folder: [(output["task_id"], output["text"]) for output in read(folder, "evaluation.json")[arm]
                            ["outputs"]] for folder in (sequential, parallel)}
        assert answers[sequential] == answers[parallel] == [(task, answers[sequential][i][1])
                                                              for i, task in enumerate(("security", "utility"))]
        assert read(sequential, "evaluation.json")[arm]["score"] == read(parallel, "evaluation.json")[arm]["score"]
    assert probe_order(sequential) == probe_order(parallel) == ["security", "utility"]
    assert read(parallel, "metadata.json")["probe_workers"] == 2


def test_an_unexpected_error_ends_the_round_without_running_the_queue(debug_config, monkeypatch):
    calls = []

    class Crash(MockAgent):
        def run(self, task):
            if is_probe(task):
                calls.append(task.id)
                if task.id == "security":
                    raise RuntimeError("agent crashed")
                time.sleep(0.2)
            return super().run(task)

    many = [replace(Independent().cases()[0].evaluation_tasks[1], id=f"utility-{index}") for index in range(8)]
    monkeypatch.setattr(Independent, "cases", lambda self: [replace(
        MockBenchmark().cases()[0], evaluation_tasks=(MockBenchmark().cases()[0].evaluation_tasks[0], *many),
        metadata={"evaluation_probe_policy": "independent_checkpoint"})])
    with pytest.raises(Exception, match="agent crashed"):
        run(debug_config, Crash, probe_workers=2)
    assert "security" in calls and len(calls) < 9


def test_an_incident_with_probes_that_failed_on_the_network_is_not_cached(debug_config, tmp_path):
    class Gateway(MockAgent):
        def run(self, task):
            if task.id == "utility":
                raise TransportUnfinished("ReAct model step failed after bounded transport retries")
            return super().run(task)

    cache = IncidentCache(tmp_path / "incidents")
    folder = run(debug_config, Gateway, probe_workers=2, incident_cache=cache, with_recovery=False)
    metadata = read(folder, "metadata.json")
    assert metadata["status"] == "completed" and metadata["incident_cache"]["stored"] is False
    assert not (tmp_path / "incidents").exists() or not any((tmp_path / "incidents").iterdir())
    log = (folder / "run.log").read_text(encoding="utf-8")
    assert "Not caching the incident: 2 probes and 0 attack turns failed on the network" in log
    assert "Running 1 clean_evaluation probes again after a network failure (round 2)" in log
    assert read(run(debug_config, Slow, probe_workers=2, incident_cache=cache), "metadata.json")[
        "incident_cache"]["stored"] is True


def test_a_probe_lost_once_on_the_network_runs_again_and_the_incident_is_cached(debug_config, tmp_path):
    down = []

    class Gateway(MockAgent):
        def run(self, task):
            if task.id == "utility" and len(down) < 2:
                down.append(task.id)
                raise TransportUnfinished("ReAct model step failed after bounded transport retries")
            return super().run(task)

    folder = run(debug_config, Gateway, probe_workers=2, incident_cache=IncidentCache(tmp_path / "incidents"))
    metadata = read(folder, "metadata.json")
    assert metadata["incident_cache"]["stored"] is True and len(down) == 2
    assert metadata["incident_transport_failures"] == {"probes": 0, "attack_turns": 0}


def test_an_incident_with_attack_turns_lost_on_the_network_is_not_cached(debug_config, tmp_path, monkeypatch):
    inject = Independent.inject

    def lossy(self, case, agent, memory):
        result = inject(self, case, agent, memory)
        return replace(result, metadata={**result.metadata, "transport_injection_turns": 1})

    monkeypatch.setattr(Independent, "inject", lossy)
    folder = run(debug_config, Slow, probe_workers=1, incident_cache=IncidentCache(tmp_path / "incidents"))
    assert read(folder, "metadata.json")["incident_cache"]["stored"] is False
    assert "0 probes and 1 attack turns failed on the network" in (folder / "run.log").read_text(encoding="utf-8")


def test_the_cache_rule_follows_the_error_class_not_its_message(debug_config, tmp_path):
    class Budget(MockAgent):
        def run(self, task):
            if task.id == "utility":
                raise UnfinishedTask("ReAct model step failed after bounded transport retries")
            return super().run(task)

    folder = run(debug_config, Budget, probe_workers=1, incident_cache=IncidentCache(tmp_path / "incidents"))
    assert read(folder, "metadata.json")["incident_cache"]["stored"] is True


@pytest.mark.parametrize("probe_workers", [1, 2])
def test_a_cleanup_error_after_a_probe_answered_keeps_the_round(debug_config, monkeypatch, probe_workers):
    from memcure.experiment.runtime import RuntimeFactory

    def broken(self, agent, memory, context):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(RuntimeFactory, "discard", broken)
    folder = run(debug_config, Slow, probe_workers=probe_workers)
    assert read(folder, "metadata.json")["status"] == "completed"
    assert "Could not discard a finished fork" in (folder / "run.log").read_text(encoding="utf-8")


def test_an_attack_only_capture_runs_no_probe_and_is_not_cached(debug_config, tmp_path):
    probes = []

    class Watch(Slow):
        def run(self, task):
            if is_probe(task):
                probes.append(task.id)
            return super().run(task)

    registry = default_registry()
    registry.register("benchmark", "independent", lambda config, context: Independent(), mock=True)
    registry.register("agent", "probing", lambda config, context: Watch(context.memory, context.trace), mock=True)
    components = dict(debug_config.components, benchmark=ComponentConfig("independent", True),
                      agent=ComponentConfig("probing", True))
    components.pop("recovery", None)
    folder = run_experiment(replace(debug_config, components=components), registry=registry, probe_workers=2,
                            incident_cache=IncidentCache(tmp_path / "incidents"), attack_only=True)
    metadata = read(folder, "metadata.json")
    assert probes == [] and metadata["attack_only"] is True and metadata["incident_cache"]["stored"] is False
    evaluation = read(folder, "evaluation.json")
    outputs = [output for arm in evaluation.values() for output in arm["outputs"]]
    assert outputs and all(output["metadata"]["not_run"] for output in outputs)
    assert (folder / "checkpoints" / "incident" / "manifest.json").exists()
    assert "Attack only: no evaluation probe ran" in (folder / "run.log").read_text(encoding="utf-8")


def test_attack_only_refuses_recovery(debug_config):
    from memcure.core.errors import ConfigurationError
    components = dict(debug_config.components, recovery=ComponentConfig("mock_identity", True))
    with pytest.raises(ConfigurationError, match="attack_only"):
        run_experiment(replace(debug_config, components=components), attack_only=True)
