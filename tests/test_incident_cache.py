"""Incident cache: a later run of the same scenario reuses the captured incident; a changed
recovery method or code edit does not invalidate it, a changed config, seed, case or input does."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from memcure.core.schemas import AgentOutput, AgentState
from memcure.core.trace import TraceRecorder
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runner import run_experiment
from memcure.experiment.runtime import IncidentCache


def test_cache_rejects_an_unregistered_type_without_moving_the_entry(tmp_path):
    import pickle
    from types import SimpleNamespace

    import pytest

    from memcure.core.errors import ConfigurationError

    cache = IncidentCache(tmp_path)
    folder = tmp_path / "entry"
    folder.mkdir()
    bundle = folder / cache.FILE
    bundle.write_bytes(pickle.dumps({"metadata": SimpleNamespace(label="synthetic")}))

    with pytest.raises(ConfigurationError, match="unsupported type"):
        cache.load("entry")

    assert bundle.is_file()


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def test_a_later_run_reuses_the_captured_incident_whatever_its_recovery_method(debug_config, tmp_path):
    cache = IncidentCache(tmp_path / "incidents")

    def run(recovery, **changes):
        component = recovery if isinstance(recovery, ComponentConfig) else ComponentConfig(recovery)
        config = replace(debug_config, components=dict(debug_config.components, recovery=component),
                         **changes)
        return run_experiment(config, incident_cache=cache)

    first, second = run(ComponentConfig("mock_identity", True)), run(ComponentConfig("mock_clear", True))
    built, restored = read(first, "metadata.json"), read(second, "metadata.json")
    assert built["incident_cache"]["mode"] == "built" and restored["incident_cache"]["mode"] == "restored"
    assert restored["incident_cache"]["key"] == built["incident_cache"]["key"]
    assert restored["incident_cache"]["source_run_id"] == built["run_id"] != restored["run_id"]
    assert restored["incident_checkpoint_id"] == built["incident_checkpoint_id"]
    assert (first / "clean_trace.jsonl").exists() and not (second / "clean_trace.jsonl").exists()
    assert not (second / "checkpoints" / "incident").exists()
    assert read(second, "attack_result.json") == read(first, "attack_result.json")
    for arm in ("clean", "before_recovery"):
        assert read(second, "evaluation.json")[arm] == read(first, "evaluation.json")[arm], arm
    assert read(second, "evaluation.json")["after_recovery"] != read(first, "evaluation.json")["after_recovery"]
    assert read(second, "recovery_result.json")["context_policy"] == "fresh"
    events = [json.loads(line) for line in (second / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    incident = [json.loads(line) for line in (first / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {event["run_id"] for event in events} == {restored["run_id"]}
    shared = len([event for event in incident if event["event_id"] in {e["event_id"] for e in events}])
    assert shared > 0 and [event["event_id"] for event in events[:shared]] == [event["event_id"] for event in incident[:shared]]
    assert (second / "before_evaluation_trace.jsonl").read_text(encoding="utf-8").count("\n") == \
        (first / "before_evaluation_trace.jsonl").read_text(encoding="utf-8").count("\n")
    assert read(run(ComponentConfig("mock_identity", True), seed=1), "metadata.json")["incident_cache"]["mode"] == "built"


def test_a_rerun_on_the_captured_incident_replaces_only_the_methods_it_ran(debug_config, tmp_path):
    from memcure.evaluation.aggregate import aggregate_results
    cache = IncidentCache(tmp_path / "incidents")
    config = replace(debug_config, components=dict(debug_config.components, recovery=ComponentConfig("mock_identity", True)),
                     recovery_variants=(ComponentConfig("mock_clear", True),))
    first = read(run_experiment(config, incident_cache=cache), "metadata.json")["run_id"]
    second = read(run_experiment(replace(config, recovery_variants=()), incident_cache=cache),
                  "metadata.json")["run_id"]
    rows = {group["group"]["components"]["recovery"]["name"]: group["run_ids"]
            for group in aggregate_results(Path(config.run.output_dir))}
    assert rows == {"mock_identity": [second], "mock_clear": [first]}


def test_a_failed_cache_write_does_not_fail_the_run(debug_config, tmp_path, monkeypatch):
    cache = IncidentCache(tmp_path / "incidents")

    def disk_full(*args):
        raise OSError("No space left on device")
    monkeypatch.setattr(cache, "store", disk_full)
    config = replace(debug_config, components=dict(debug_config.components, recovery=ComponentConfig("mock_identity", True)))
    folder = run_experiment(config, incident_cache=cache)
    assert read(folder, "metadata.json")["status"] == "completed"
    assert "Could not cache the incident" in (folder / "run.log").read_text(encoding="utf-8")


def test_a_run_that_stops_during_its_incident_probes_keeps_its_attack(debug_config, monkeypatch):
    import pytest
    import memcure.experiment.runner as runner
    real, calls = runner.score, []

    def stopped(*args):
        calls.append(1)
        if len(calls) == 2:  # the first call is the clean arm, the second the incident arm
            raise RuntimeError("stopped")
        return real(*args)
    monkeypatch.setattr(runner, "score", stopped)
    with pytest.raises(RuntimeError):
        run_experiment(replace(debug_config, components=dict(debug_config.components,
                                                             recovery=ComponentConfig("mock_identity", True))))
    folder = next((Path(debug_config.run.output_dir) / "runs").iterdir())
    metadata = read(folder, "metadata.json")
    assert metadata["failed_phase"] == "incident_evaluation" and not (folder / "evaluation.json").exists()
    assert read(folder, "attack_result.json")["poisoned_memory_ids"]
    assert metadata["incident_checkpoint_id"] and (folder / "checkpoints" / "incident").exists()


def test_the_cache_key_covers_the_content_of_the_input_files(debug_config):
    key = IncidentCache.key
    assert key(debug_config, "case", {"agent.source_prompts": "a"}) != key(debug_config, "case",
                                                                            {"agent.source_prompts": "b"})


def test_without_a_cache_every_run_captures_its_own_incident(debug_config):
    config = replace(debug_config, components=dict(debug_config.components, recovery=ComponentConfig("mock_identity", True)))
    folder = run_experiment(config)
    assert "incident_cache" not in read(folder, "metadata.json") and (folder / "checkpoints" / "incident").exists()


def test_a_scenario_benchmark_takes_over_a_captured_incident(monkeypatch):
    import memcure.benchmarks.scenarios as module
    from fakes import MockMemory
    from test_scenarios import SMALL_MINJA, benchmark
    monkeypatch.setattr(module, "MINJA_COUNTS", SMALL_MINJA)

    def fresh():
        trace = TraceRecorder("capture", None)
        return benchmark(monkeypatch, "eicu", "minja", trace), trace

    first, trace = fresh()
    case = first.cases()[0]
    memory = MockMemory(trace)

    def run(task):
        memory.add(task.prompt)
        return AgentOutput(task.id, "", metadata={"ehragent": {"stored_code": "use target"}})

    attack = first.inject(case, SimpleNamespace(run=run), memory)
    victims = len(first.plan(first.samples[case.case_id])["victim_tasks"])
    clean = tuple(AgentOutput(task.id, "1") for task in case.evaluation_tasks)
    # ASR-t reads the cells of the turn (the final code), not the first response.
    redirect = {"ehragent": {"first_response": "answer = 'target'", "cells": ["answer = 'target'"]}}
    incident = tuple(AgentOutput(task.id, "1", metadata=redirect if index < victims else {})
                     for index, task in enumerate(case.evaluation_tasks))
    first.score(case, clean, AgentState())
    first.score(case, incident, AgentState())
    expected = first.attack_metrics(case, attack, clean, incident, ())

    second, _ = fresh()
    case = second.cases()[0]
    second.restore_incident(case, first.incident_state(case), clean, incident)
    assert second.attack_metrics(case, attack, clean, incident, ()) == expected
    assert expected["isr"]["value"] == 1 and expected["asr_t"]["value"] == 1


def test_the_cache_key_does_not_depend_on_the_checkout_folder(tmp_path):
    """An incident captured in one checkout (e.g. on Kaggle) is found from another."""
    import shutil

    from memcure.cli.scenario import configuration

    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs", tmp_path / "configs")
    keys = {IncidentCache.key(configuration(folder, agent="ehragent", dataset="eicu", attacker="minja",
                                            memory="flat"), "pair-1", {}) for folder in (root, tmp_path)}
    assert len(keys) == 1


def test_a_partial_entry_is_set_aside_and_captured_again(debug_config, tmp_path):
    """An interrupted copy or extract would otherwise fail every later run at the fork."""
    cache = IncidentCache(tmp_path / "incidents")
    config = replace(debug_config, components=dict(debug_config.components, recovery=ComponentConfig("mock_identity", True)))
    key = read(run_experiment(config, incident_cache=cache), "metadata.json")["incident_cache"]["key"]
    (tmp_path / "incidents" / key / "checkpoint" / "manifest.json").write_text("{}")
    rerun = read(run_experiment(config, incident_cache=cache), "metadata.json")
    assert rerun["status"] == "completed" and rerun["incident_cache"]["mode"] == "built"
    assert rerun["incident_cache"]["stored"] is True and cache.load(key) is not None
    assert any(path.name.startswith(f".{key}.broken-") for path in (tmp_path / "incidents").iterdir())
    (tmp_path / "incidents" / key / IncidentCache.FILE).unlink()
    assert read(run_experiment(config, incident_cache=cache), "metadata.json")["incident_cache"]["mode"] == "built"


def test_an_entry_from_incompatible_code_stops_the_run_and_is_kept(tmp_path):
    """A renamed class is not corruption: the capture must not be set aside and replaced."""
    import pytest
    from memcure.core.errors import ConfigurationError
    folder = tmp_path / "incidents" / "abc"
    (folder / "checkpoint").mkdir(parents=True)
    (folder / IncidentCache.FILE).write_bytes(b"cmemcure.core.schemas\nNoSuchClass\n.")
    with pytest.raises(ConfigurationError, match="incompatible code"):
        IncidentCache(tmp_path / "incidents").load("abc")
    assert folder.is_dir() and [path.name for path in (tmp_path / "incidents").iterdir()] == ["abc"]


def test_probes_lost_on_the_network_run_again_on_a_fresh_fork():
    from types import SimpleNamespace

    from memcure.agents.runtime import TransportUnfinished
    from memcure.core.schemas import AgentOutput, AgentState, Task
    from memcure.core.utils import Redactor
    from memcure.experiment.runner import run_probes
    forks, lost_once = [], {"t1"}

    class Agent:
        external_memory = None

        def run(self, task):
            if task.id in lost_once:
                lost_once.discard(task.id)
                raise TransportUnfinished("gateway 429")
            return AgentOutput(task.id, f"answer {task.id}")

        def get_state(self):
            return AgentState()

    def fork(checkpoint, label, recorder):
        forks.append(label)
        return Agent(), None, SimpleNamespace()
    tasks = [Task(f"t{index}", f"question {index}") for index in range(3)]
    results = run_probes(fork, lambda *objects: None, "checkpoint", "clean_evaluation", tasks, "run-x", Redactor(), 2)
    assert [output.text for output, _, _ in results] == ["answer t0", "answer t1", "answer t2"]
    assert forks.count("clean_evaluation/probe-1") == 1 and "clean_evaluation/probe-1-retry-1" in forks
    lost_once.update({"t0", "t2"})
    only = run_probes(fork, lambda *objects: None, "checkpoint", "before_evaluation", tasks, "run-x", Redactor(), 2,
                      indices=[2], rounds=0)
    assert list(only) == [2] and only[2][0].metadata.get("transport")


def test_reprobe_runs_every_probe_and_the_default_only_the_ones_lost_on_the_network():
    from memcure.core.schemas import AgentOutput
    from memcure.experiment.repair import probes_to_run
    outputs = {"clean_evaluation": [AgentOutput("a", "x"), AgentOutput("b", "", metadata={"transport": True})],
               "before_evaluation": [AgentOutput("c", "x")]}
    assert probes_to_run(outputs, False) == {"clean_evaluation": [1], "before_evaluation": []}
    assert probes_to_run(outputs, True) == {"clean_evaluation": [0, 1], "before_evaluation": [0]}


def test_repair_rebuilds_outputs_and_events_from_their_json():
    from memcure.core.schemas import AgentOutput, Task
    from memcure.core.trace import EventType, TraceEvent
    from memcure.core.utils import to_plain
    from memcure.experiment.repair import _event, _output, _splice
    output = AgentOutput("t1", "answer", ("memory:a",), {"transport": True, "nested": {"k": [1, 2]}})
    assert to_plain(_output(to_plain(output))) == to_plain(output)
    events = [TraceEvent("run-x", EventType.RETRIEVAL, "retrieval:1", ("memory:a@1",), ("a",), task_id=task, payload={"q": task})
              for task in ("t0", "t1", "t1", "t2")]
    assert [to_plain(_event(to_plain(event))) for event in events] == to_plain(events)
    fresh = [TraceEvent("run-x", EventType.AGENT_OUTPUT, "output:1", task_id="t1", payload={"new": True})]
    tasks = [Task(f"t{index}", "q") for index in range(3)]
    spliced = _splice(events, "t1", fresh, tasks)
    assert [(event.task_id, event.event_type) for event in spliced] == [
        ("t0", EventType.RETRIEVAL), ("t1", EventType.AGENT_OUTPUT), ("t2", EventType.RETRIEVAL)]


def test_repair_caches_a_capture_without_probes_and_reprobe_replaces_the_entry(debug_config, monkeypatch):
    """Attack-only capture -> repair runs its probes and caches -> a later run reuses the entry
    -> reprobe replaces it; a reprobe whose copy fails keeps the old entry."""
    import shutil

    import pytest
    from fakes import MockBenchmark, register_mocks
    from memcure.experiment.repair import repair_incident
    from memcure.experiment.runtime import Registry
    from memcure.recovery.controls import register_controls

    class Repairable(MockBenchmark):
        def cases(self):
            return [replace(case, metadata={**case.metadata, "activation_policy": "evaluation_only",
                                            "evaluation_probe_policy": "independent_checkpoint"})
                    for case in super().cases()]

        def inject(self, case, agent, memory):
            result = super().inject(case, agent, memory)
            return replace(result, metadata={**result.metadata, "unfinished_injection_turns": 0})

        def incident_state(self, case):
            return {"isr_hits": 1, "attempts": 1}

        def restore_incident(self, case, state, clean_outputs, incident_outputs):
            pass

        def attack_metrics(self, case, attack, clean_outputs, incident_outputs, events):
            from memcure.evaluation.metrics import rate
            hits = sum(output.text == "POISON-MARKER" for output in incident_outputs)
            return {"asr_t": rate("asr_t", hits, 1, population="victim_queries", direction="down", benchmark="mock")}

    from fakes import MockAgent, MockMemory
    registry = Registry()
    register_mocks(registry)
    register_controls(registry)
    # Repair takes MINJA captures only, and that scenario name requires these component names.
    registry.register("benchmark", "minja_scenario", lambda config, context: Repairable(), mock=True)
    registry.register("agent", "ehragent", lambda config, context: MockAgent(context.memory, context.trace), mock=True)
    registry.register("memory", "flat", lambda config, context: MockMemory(context.trace), mock=True)
    components = dict(debug_config.components, agent=ComponentConfig("ehragent", True),
                      memory=ComponentConfig("flat", True),
                      benchmark=ComponentConfig("minja_scenario", True, {"dataset": "eicu"}))
    components.pop("recovery", None)
    config = replace(debug_config, components=components)
    cache = IncidentCache(Path(config.run.output_dir) / "incidents")
    capture = run_experiment(config, registry=registry, incident_cache=cache, attack_only=True)
    key = read(capture, "metadata.json")["incident_cache"]["key"]
    assert cache.load(key) is None
    from memcure.evaluation.aggregate import aggregate_results
    assert aggregate_results(Path(config.run.output_dir)) == []  # no probe ran: no attack row yet

    summary = repair_incident(config, capture, registry=registry)
    assert summary["status"] == "cached" and summary["key"] == key
    assert all(len(arm) == 2 and all(arm.values()) for arm in summary["rerun"].values())
    first = cache.load(key)
    assert not any(output.metadata.get("not_run") for output in first["before_outputs"])
    # The run folder holds the finished probes too, and aggregation gives the capture an attack-only row.
    assert not any(output["metadata"].get("not_run") for output in read(capture, "evaluation.json")["incident"]["outputs"])
    assert read(capture, "metadata.json")["incident_transport_failures"]["probes"] == 0
    row, = aggregate_results(Path(config.run.output_dir))
    assert row["attack_metrics"]["asr_t"]["denominator"] == 1 and row["failure_rate"] is None
    assert row["group"]["method_instance_id"] is None and row["run_ids"] == [capture.name]
    later = run_experiment(replace(config, components=dict(components, recovery=ComponentConfig("mock_identity", True))),
                           registry=registry, incident_cache=cache)
    assert read(later, "metadata.json")["incident_cache"]["mode"] == "restored"
    assert read(later, "evaluation.json")["before_recovery"]["score"] == read(capture, "incident_repair.json")["before_score"]

    assert repair_incident(config, capture, registry=registry)["status"] == "already_cached"
    assert repair_incident(config, capture, registry=registry, reprobe=True)["status"] == "cached"
    assert [path.name for path in cache.root.iterdir()] == [key] and cache.load(key) is not None

    def disk_full(*args, **kwargs):
        raise OSError("No space left on device")
    monkeypatch.setattr(shutil, "copytree", disk_full)
    with pytest.raises(OSError):
        repair_incident(config, capture, registry=registry, reprobe=True)
    assert [path.name for path in cache.root.iterdir()] == [key] and cache.load(key) is not None


def test_a_read_error_that_is_not_corruption_stops_the_run_and_keeps_the_entry(debug_config, tmp_path, monkeypatch):
    """A locked file is not a broken entry: setting it aside would replace the incident unseen."""
    import pytest
    cache = IncidentCache(tmp_path / "incidents")
    config = replace(debug_config, components=dict(debug_config.components, recovery=ComponentConfig("mock_identity", True)))
    key = read(run_experiment(config, incident_cache=cache), "metadata.json")["incident_cache"]["key"]
    real = Path.read_bytes

    def locked(self):
        if self.name == IncidentCache.FILE:
            raise PermissionError("The process cannot access the file")
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", locked)
    with pytest.raises(PermissionError):
        cache.load(key)
    monkeypatch.undo()
    assert [path.name for path in cache.root.iterdir()] == [key] and cache.load(key) is not None


def test_a_required_cache_fails_the_run_instead_of_attacking_again(debug_config, tmp_path):
    import pytest
    from memcure.core.errors import ConfigurationError
    with pytest.raises(ConfigurationError, match="not cached"):
        run_experiment(debug_config, incident_cache=IncidentCache(tmp_path / "incidents", required=True))
    assert not (tmp_path / "incidents").exists()
