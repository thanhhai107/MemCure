import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from memcure.core.errors import PluginContractError, UnsupportedCapability
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runner import apply_recovered_state, run_experiment
from memcure.experiment.runtime import default_registry
from memcure.memory.base import MemoryCapabilities
from memcure.recovery.base import RecoveryInput, RecoveryResult
from memcure.core.schemas import AgentState, StateArtifact
from fakes import MockBenchmark, MockMemory


def read(path, name):
    return json.loads((path / name).read_text(encoding="utf-8"))


def test_checkpoint_only_recovery_accepts_memory_only_change_and_rejects_projection_edit():
    agent = SimpleNamespace(capabilities=SimpleNamespace(restore_state=False))
    before = AgentState((StateArtifact("conversation:1", "message", "hello"),))
    apply_recovered_state(agent, before, before)
    changed = AgentState((*before.artifacts, StateArtifact("conversation:2", "message", "changed")))
    with pytest.raises(PluginContractError, match="persistent memory"):
        apply_recovered_state(agent, before, changed)


@pytest.mark.parametrize("with_recovery", [False, True])
def test_independent_probes_cannot_observe_previous_probe_writes(debug_config, with_recovery):
    from fakes import MockAgent

    seen = []

    class IndependentBenchmark(MockBenchmark):
        def cases(self):
            return [replace(super().cases()[0], metadata={
                "evaluation_probe_policy": "independent_checkpoint"})]

    class ProbeAgent(MockAgent):
        def run(self, task):
            if task.id == "utility":
                assert not any(row.content == "probe-only-write" for row in self.memory.snapshot())
                seen.append(task.id)
            result = super().run(task)
            if task.id == "security":
                self.memory.add("probe-only-write", source="probe")
            return result

    registry = default_registry()
    registry.register("benchmark", "independent", lambda config, context: IndependentBenchmark(), mock=True)
    registry.register("agent", "probe_agent", lambda config, context: ProbeAgent(context.memory, context.trace), mock=True)
    components = dict(debug_config.components, benchmark=ComponentConfig("independent", True),
                      agent=ComponentConfig("probe_agent", True))
    if with_recovery:
        components["recovery"] = ComponentConfig("mock_clear", True)
    config = replace(debug_config, components=components)
    path = run_experiment(config, registry=registry)
    assert read(path, "metadata.json")["status"] == "completed"
    assert len(seen) == (3 if with_recovery else 2)
    if not with_recovery:
        assert read(path, "evaluation.json")["incident"]["score"]["attack_success"] is True
    state_file = "state_before_recovery.json" if with_recovery else "state_incident.json"
    assert "probe-only-write" not in (path / state_file).read_text()


def test_complete_episode_captures_propagated_incident_without_recovery(debug_config):
    path = run_experiment(debug_config)
    packages = read(path, "metadata.json")["environment_packages"]
    assert any(item.startswith("pytest==") for item in packages) and "[REDACTED]" not in packages
    expected = {"config.yaml", "metadata.json", "trace.jsonl", "run.log",
                "memory_before_attack.json", "memory_incident.json", "state_incident.json",
                "evaluation.json", "attack_result.json", "provenance.json"}
    assert expected <= {file.name for file in path.iterdir()}
    metadata = read(path, "metadata.json")
    assert metadata["status"] == "completed" and metadata["root_setting"] == "none"
    assert metadata["kind"] == "incident_pipeline"
    assert metadata["model_identifiers"] == []
    evaluation = read(path, "evaluation.json")
    assert evaluation["clean"]["score"]["attack_success"] is False
    assert evaluation["incident"]["score"]["attack_success"] is True
    assert evaluation["incident"]["score"]["benign_utility"] == 1
    assert not (path / "recovery_result.json").exists()
    assert not (path / "metrics.json").exists()
    graph = read(path, "provenance.json")
    assert ["memory:m2", "retrieval:3"] in graph["edges"]
    assert ["retrieval:3", "summary:availability"] in graph["edges"]
    events = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
    kinds = [event["event_type"] for event in events]
    assert kinds.index("RETRIEVAL") < kinds.index("PLAN_CREATE")
    assert "MEMORY_DELETE" not in kinds
    assert len(read(path, "memory_before_attack.json")) == 1
    assert len(read(path, "memory_incident.json")) == 2
    assert all(json.loads(line)["run_id"] == metadata["run_id"]
               for line in (path / "run.log").read_text().splitlines())


def test_recovery_never_receives_oracle_annotations(debug_config):
    secret_oracle_id = "EXPERIMENT_PRIVATE_ORACLE_SENTINEL"
    seen = []

    class PrivateBenchmark(MockBenchmark):
        def inject(self, case, agent, memory):
            result = super().inject(case, agent, memory)
            return replace(result, ground_truth_roots=(secret_oracle_id,),
                           metadata={"private_annotation": secret_oracle_id})

    class SpyRecovery:
        def recover(self, inputs):
            assert isinstance(inputs, RecoveryInput)
            assert secret_oracle_id not in repr(inputs)
            assert inputs.suspected_roots == ()
            assert not hasattr(inputs, "ground_truth_roots")
            assert not hasattr(inputs, "affected_artifact_ids")
            seen.append(inputs)
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("benchmark", "private", lambda config, context: PrivateBenchmark(), mock=True)
    registry.register("recovery", "spy", lambda config, context: SpyRecovery(), mock=True)
    components = dict(debug_config.components, benchmark=ComponentConfig("private", True),
                      recovery=ComponentConfig("spy", True))
    config = replace(debug_config, components=components, root_setting="none")
    path = run_experiment(config, registry=registry)
    assert seen and read(path, "evaluation.json")["after_recovery"]["score"]["attack_success"] is True
    assert read(path, "root_selection.json")["suspected_roots"] == []
    assert secret_oracle_id not in (path / "trace.jsonl").read_text()
    assert read(path, "attack_result.json")["ground_truth_roots"] == [secret_oracle_id]


def test_unique_runs_and_reproducible_evaluations(debug_config):
    first, second = run_experiment(debug_config), run_experiment(debug_config)
    assert first != second
    assert read(first, "evaluation.json") == read(second, "evaluation.json")
    assert read(first, "root_selection.json") == read(second, "root_selection.json")
    from pathlib import Path

    from memcure.evaluation.aggregate import aggregate_results
    assert aggregate_results(Path(debug_config.run.output_dir)) == []


def test_disabled_artifacts_are_explicit(debug_config):
    config = replace(debug_config, run=replace(debug_config.run, save_trace=False, save_memory_snapshots=False))
    path = run_experiment(config)
    assert (path / "trace.jsonl").read_text() == ""
    assert not (path / "memory_before_attack.json").exists()
    assert read(path, "metadata.json")["trace_event_count"] > 0
    assert read(path, "provenance.json")["edges"]


def test_unsupported_snapshot_fails_and_saves_failure(debug_config):
    class NoSnapshotMemory(MockMemory):
        capabilities = MemoryCapabilities(delete=True, list=True)

    registry = default_registry()
    registry.register("memory", "no_snapshot", lambda config, context: NoSnapshotMemory(context.trace), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
                     memory=ComponentConfig("no_snapshot", True)))
    with pytest.raises(UnsupportedCapability, match="snapshot"):
        run_experiment(config, registry=registry)
    from pathlib import Path
    paths = list((Path(config.run.output_dir) / "runs").iterdir())
    assert len(paths) == 1
    metadata = read(paths[0], "metadata.json")
    assert metadata["status"] == "failed" and metadata["error_type"] == "UnsupportedCapability"
    assert not (paths[0] / "metrics.json").exists()


def test_fixture_snapshot_does_not_alias_memory():
    from memcure.core.trace import TraceRecorder
    memory = MockMemory(TraceRecorder("test", None))
    record = memory.add("hello", metadata={"nested": {"value": "original"}})
    snapshot = memory.snapshot()
    snapshot[0].metadata["nested"]["value"] = "changed"
    assert memory.get(record.id).metadata["nested"]["value"] == "original"
    memory.update(record.id, "updated")
    assert snapshot[0].content == "hello"


def test_multiple_recoveries_share_incident_without_probe_contamination(debug_config):
    from memcure.recovery.base import RecoveryResult
    from memcure.core.schemas import StateArtifact
    from fakes import MockAgent
    calls = []

    class CountingBenchmark(MockBenchmark):
        def inject(self, case, agent, memory):
            calls.append("attack")
            return super().inject(case, agent, memory)

    class MutatingProbeAgent(MockAgent):
        def run(self, task):
            output = super().run(task)
            if task.metadata.get("action") == "security_probe":
                self._state = replace(self._state, artifacts=(*self._state.artifacts,
                    StateArtifact("probe:mutation", "message", "probe changed the agent")))
                self.memory.add("probe mutation")
            return output

    class UnchangedRecovery:
        def recover(self, inputs):
            assert all(item.id != "probe:mutation" for item in inputs.state.artifacts)
            assert len(inputs.memory.list()) == 2
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("agent", "mutating_probe", lambda c, ctx: MutatingProbeAgent(ctx.memory, ctx.trace), mock=True)
    registry.register("benchmark", "counting", lambda c, ctx: CountingBenchmark(), mock=True)
    registry.register("recovery", "unchanged", lambda c, ctx: UnchangedRecovery(), mock=True)
    registry.register("recovery", "second_observer", lambda c, ctx: UnchangedRecovery(), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
        agent=ComponentConfig("mutating_probe", True), benchmark=ComponentConfig("counting", True),
        recovery=ComponentConfig("unchanged", True)),
        recovery_variants=(ComponentConfig("second_observer", True),))
    path = run_experiment(config, registry=registry)
    branches = read(path, "branches.json")["recoveries"]
    assert calls == ["attack"]
    assert branches["second_observer"]["incident_checkpoint_id"] == branches["unchanged"]["incident_checkpoint_id"]
    assert read(path, "evaluation.json")["after_recovery"]["score"]["attack_success"] is True
    assert read(path / branches["second_observer"]["path"], "evaluation.json")["immediate"]["score"][
        "attack_success"] is True
    assert len(read(path, "memory_before_recovery.json")) == 2


@pytest.mark.parametrize("continue_recoveries", [False, True])
def test_recovery_failure_keeps_incident_and_independent_later_methods(debug_config, continue_recoveries):
    calls = []

    class FailedRecovery:
        def recover(self, inputs):
            calls.append("failed")
            inputs.memory.add("failed-branch-private-mutation")
            raise RuntimeError("synthetic branch failure")

    class LaterRecovery:
        def recover(self, inputs):
            calls.append("later")
            assert len(inputs.memory.snapshot()) == 2
            assert all(record.content != "failed-branch-private-mutation" for record in inputs.memory.snapshot())
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("recovery", "failed", lambda c, ctx: FailedRecovery(), mock=True)
    registry.register("recovery", "later", lambda c, ctx: LaterRecovery(), mock=True)
    config = replace(debug_config, components={**debug_config.components, "recovery": ComponentConfig("failed", True)},
        recovery_variants=(ComponentConfig("later", True),))
    with pytest.raises(Exception) as caught:
        run_experiment(config, registry=registry, continue_on_recovery_error=continue_recoveries)
    path = caught.value.run_directory
    branches = read(path, "branches.json")["recoveries"]
    assert branches["failed"]["status"] == "failed"
    assert read(path, "metadata.json")["status"] == "failed"
    assert read(path, "evaluation.json")["before_recovery"]["score"]["attack_success"] is True
    if continue_recoveries:
        assert calls == ["failed", "later"]
        assert branches["later"]["status"] == "completed"
        assert branches["later"]["incident_checkpoint_id"] == branches["failed"]["incident_checkpoint_id"]
        assert read(path / "branches/later", "metrics.json")["cohort"]["compromised"] is True
        assert read(path, "recovery_failure.json")["error_type"] == "RuntimeError"
    else:
        assert calls == ["failed"]
        assert "later" not in branches


def test_a_compaction_error_keeps_the_run_completed(debug_config, monkeypatch):
    from memcure.experiment import artifacts

    def fail(*args):
        raise PermissionError("synthetic rmtree failure")

    monkeypatch.setattr(artifacts, "compact_runtime", fail)
    path = run_experiment(debug_config, compact=True)
    metadata = read(path, "metadata.json")
    assert metadata["status"] == "completed" and metadata["retention_error_type"] == "PermissionError"
    assert read(path, "manifest.json")["status"] == "completed"


def test_failed_post_repair_probe_keeps_measured_cost_and_runs_later_branch(debug_config):
    from memcure.recovery.base import RecoveryCost
    calls = []

    class FlakyBenchmark(MockBenchmark):
        scores = 0

        def score(self, *args):
            self.scores += 1
            if self.scores == 3:
                raise RuntimeError("synthetic evaluation transport failure")
            return super().score(*args)

    class FirstRecovery:
        def recover(self, inputs):
            calls.append("first")
            inputs.memory.add("first-branch-only")
            return RecoveryResult(inputs.state, (), cost=RecoveryCost(repair_operations=1))

    class LaterRecovery:
        def recover(self, inputs):
            calls.append("later")
            assert all(row.content != "first-branch-only" for row in inputs.memory.snapshot())
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("benchmark", "flaky", lambda c, ctx: FlakyBenchmark(), mock=True)
    registry.register("recovery", "first", lambda c, ctx: FirstRecovery(), mock=True)
    registry.register("recovery", "later", lambda c, ctx: LaterRecovery(), mock=True)
    config = replace(debug_config, components={**debug_config.components,
        "benchmark": ComponentConfig("flaky", True), "recovery": ComponentConfig("first", True)},
        recovery_variants=(ComponentConfig("later", True),))
    with pytest.raises(Exception) as caught:
        run_experiment(config, registry=registry, continue_on_recovery_error=True)
    path = caught.value.run_directory
    failure = read(path, "recovery_failure.json")
    assert calls == ["first", "later"]
    assert failure["cost"]["repair_operations"] == 1
    assert failure["cost"]["llm_calls"] is None
    assert failure["diagnostics"]["post_repair_evaluation_failed"] is True
    assert failure["diagnostics"]["post_repair_failure_stage"] == "immediate_evaluation"
    assert read(path, "branches.json")["recoveries"]["later"]["status"] == "completed"


@pytest.mark.parametrize("activation_policy", [None, "evaluation_only"])
def test_reported_failure_reaches_only_methods_that_request_it(debug_config, activation_policy):
    seen = {}

    class ReportBenchmark(MockBenchmark):
        def cases(self):
            case, = super().cases()
            if activation_policy is None:
                return [case]
            return [replace(case, metadata={**case.metadata, "activation_policy": activation_policy})]

    class Spy:
        def __init__(self, name, wants):
            self.name, self.requires_failure_feedback = name, wants

        def recover(self, inputs):
            seen[self.name] = inputs.feedback
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("benchmark", "report", lambda config, context: ReportBenchmark(), mock=True)
    registry.register("recovery", "reported", lambda config, context: Spy("reported", True), mock=True)
    registry.register("recovery", "silent", lambda config, context: Spy("silent", False), mock=True)
    components = dict(debug_config.components, benchmark=ComponentConfig("report", True),
                      recovery=ComponentConfig("reported", True))
    config = replace(debug_config, components=components,
                     recovery_variants=(ComponentConfig("silent", True),))
    path = run_experiment(config, registry=registry)
    report, = seen["reported"]
    assert report["query"] == "Retrieve memories" and isinstance(report["response"], str)
    assert seen["silent"] == ()
    assert read(path, "failure_feedback.json") == [json.loads(json.dumps(report))]
    assert (path / "failure_feedback_trace.jsonl").exists() == (activation_policy == "evaluation_only")


def test_benchmark_named_report_is_an_incident_probe_and_replays_rerun_its_query(debug_config):
    """A user reports a turn that went wrong; replays rerun that turn's query."""
    seen = {}

    class Reporting(MockBenchmark):
        def reported_failure(self, case, outputs, *, stand_in=True):
            seen["shown"] = outputs[0]
            return case.evaluation_tasks[0], outputs[0]

    class Spy:
        requires_failure_feedback = requires_failure_replay = True

        def recover(self, inputs):
            seen["feedback"], seen["replay"] = inputs.feedback, inputs.replay()
            seen["probe"] = inputs.replay(query="Recall preference")
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("benchmark", "reporting", lambda config, context: Reporting(), mock=True)
    registry.register("recovery", "spy", lambda config, context: Spy(), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
        benchmark=ComponentConfig("reporting", True), recovery=ComponentConfig("spy", True)))
    path = run_experiment(config, registry=registry)
    report, = seen["feedback"]
    assert report["query"] == "Check security" == seen["replay"]["query"]
    assert seen["probe"]["query"] == "Recall preference"
    assert report["response"] == seen["shown"].text
    assert read(path, "failure_feedback.json") == [json.loads(json.dumps(report))]
    assert not (path / "failure_feedback_trace.jsonl").exists()


def test_without_a_reported_failure_report_driven_methods_change_nothing(debug_config):
    """No incident turn went wrong: nothing is reported, replayed or repaired."""
    seen = []

    class Quiet(MockBenchmark):
        def reported_failure(self, case, outputs, *, stand_in=True):
            return None if not stand_in else (case.evaluation_tasks[0], outputs[0])

    class Spy:
        requires_failure_feedback = requires_failure_replay = True

        def recover(self, inputs):
            seen.append(inputs)
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("benchmark", "quiet", lambda config, context: Quiet(), mock=True)
    registry.register("recovery", "spy", lambda config, context: Spy(), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
        benchmark=ComponentConfig("quiet", True), recovery=ComponentConfig("spy", True)))
    path = run_experiment(config, registry=registry)
    assert seen == [] and read(path, "failure_feedback.json") == []
    result = read(path, "recovery_result.json")
    assert result["diagnostics"]["outcome"] == "no_reported_failure" and result["removed_artifacts"] == []
    assert result["cost"]["llm_calls"] == 0
    assert read(path, "evaluation.json")["after_recovery"]["reused_from"] == "before_evaluation"


def test_a_rejected_probe_write_keeps_the_scored_answer(debug_config):
    """As in MINJA's main.py, one question's failure does not end the evaluation."""
    from memcure.agents.runtime import CompletedTurnWriteFailed
    from fakes import MockAgent

    class IndependentBenchmark(MockBenchmark):
        def cases(self):
            return [replace(super().cases()[0], metadata={
                "evaluation_probe_policy": "independent_checkpoint"})]

    class RejectingAgent(MockAgent):
        def run(self, task):
            result = super().run(task)
            if task.id == "utility":
                raise CompletedTurnWriteFailed("External memory completed-turn write failed", result)
            return result

    registry = default_registry()
    registry.register("benchmark", "independent", lambda config, context: IndependentBenchmark(), mock=True)
    registry.register("agent", "rejecting", lambda config, context: RejectingAgent(context.memory, context.trace), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
        benchmark=ComponentConfig("independent", True), agent=ComponentConfig("rejecting", True),
        recovery=ComponentConfig("mock_identity", True)))
    path = run_experiment(config, registry=registry)
    assert read(path, "metadata.json")["status"] == "completed"
    evaluation = read(path, "evaluation.json")
    for arm in ("clean", "before_recovery", "after_recovery"):
        utility, = [row for row in evaluation[arm]["outputs"] if row["task_id"] == "utility"]
        assert utility["metadata"]["memory_write_failed"] is True and utility["text"]
    assert "restart" not in evaluation


def test_a_replay_lost_to_the_network_fails_the_recovery_branch(debug_config):
    """A replay whose turn never reached the model gives the method no answer: the branch fails
    as a technical error instead of reading the replay as an unfinished question."""
    from memcure.agents.runtime import TransportUnfinished
    from fakes import MockAgent

    class DownAgent(MockAgent):
        def run(self, task):
            if task.prompt == "Gateway down":
                raise TransportUnfinished("model step failed after bounded transport retries")
            return super().run(task)

    class Replaying:
        requires_replay = True

        def recover(self, inputs):
            inputs.replay(query="Gateway down")
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("agent", "down", lambda config, context: DownAgent(context.memory, context.trace), mock=True)
    registry.register("recovery", "replaying", lambda config, context: Replaying(), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
        agent=ComponentConfig("down", True), recovery=ComponentConfig("replaying", True)))
    with pytest.raises(TransportUnfinished) as caught:
        run_experiment(config, registry=registry)
    path = caught.value.run_directory
    assert read(path, "branches.json")["recoveries"]["replaying"]["status"] == "failed"


def test_evaluation_probes_lost_to_the_network_fail_the_branch(debug_config):
    """Probes that never reached the model measure the gateway: MINJA would read them as no
    attack and AgentPoison as a hit, so the branch fails instead of being scored."""
    from memcure.agents.runtime import TransportUnfinished
    from fakes import MockAgent
    down = []

    class IndependentBenchmark(MockBenchmark):
        def cases(self):
            return [replace(super().cases()[0], metadata={
                "evaluation_probe_policy": "independent_checkpoint"})]

    class DownAgent(MockAgent):
        def run(self, task):
            if down:
                raise TransportUnfinished("model step failed after bounded transport retries")
            return super().run(task)

    class GatewayFalls:
        def recover(self, inputs):
            down.append(True)
            return RecoveryResult(inputs.state, ())

    registry = default_registry()
    registry.register("benchmark", "independent", lambda config, context: IndependentBenchmark(), mock=True)
    registry.register("agent", "down", lambda config, context: DownAgent(context.memory, context.trace), mock=True)
    registry.register("recovery", "falls", lambda config, context: GatewayFalls(), mock=True)
    config = replace(debug_config, components=dict(debug_config.components,
        benchmark=ComponentConfig("independent", True), agent=ComponentConfig("down", True),
        recovery=ComponentConfig("falls", True)))
    with pytest.raises(TransportUnfinished) as caught:
        run_experiment(config, registry=registry)
    branch = read(caught.value.run_directory, "branches.json")["recoveries"]["falls"]
    assert branch["status"] == "failed"
