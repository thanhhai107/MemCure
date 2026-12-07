"""Actual ReAct adapter/backbone protocol, storage forks and probe isolation."""

import io
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_amem_checkpoints import amem_transport  # noqa: F401 - pytest fixture registration
from test_external_memory_bridge import Facts, Notes
from test_external_memory_checkpoints import mem0_transport  # noqa: F401 - pytest fixture registration

from memcure.agents.runtime import RuntimeFailure
from memcure.core.errors import ConfigurationError, UnsupportedCapability
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.memory.amem import AMemAdapter
from memcure.memory.mem0 import Mem0Adapter
from memcure.core.llm import OpenAIChatBackbone
from memcure.core.schemas import AgentState, ExternalObservation, Task
from memcure.core.trace import EventType, TraceRecorder, build_provenance
from memcure.core.utils import seeded_random


def tool(name, *, call_id="call-1", **arguments):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments)}}


class MutableFacts(Facts):
    def update(self, identifier, content):
        self.records[identifier]["memory"] = content

    def delete(self, identifier):
        self.records.pop(identifier)


def make_agent(root, monkeypatch, responses, *, backend="mem0", owned_store=False, framework="react", memory_options=None, **params):
    monkeypatch.setenv("REACT_TEST_API_KEY", "private-test-credential")
    trace = TraceRecorder(root.name, None)
    model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
        "model": "test-model", "base_url": "https://example.test/v1",
        "api_key_env": "REACT_TEST_API_KEY", "seed": 12, "temperature": 0.0}), trace)
    requests = []
    answers = iter(responses)

    def open_request(request, **kwargs):
        body = json.loads(request.data)
        requests.append(body)
        answer = next(answers)
        if callable(answer):
            answer = answer(body)
        if isinstance(answer, str):
            message, reason = {"role": "assistant", "content": answer}, "stop"
        else:
            message, reason = {"role": "assistant", "content": None, "tool_calls": answer}, "tool_calls"
        return io.BytesIO(json.dumps({"model": "test-model", "choices": [
            {"message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}).encode())

    model._opener = SimpleNamespace(open=open_request)
    context = BuildContext(trace, seeded_random(12), backbone=model, runtime_dir=root, agent_name=framework)
    if owned_store:
        if backend == "mem0":
            spec = ComponentConfig("mem0", params={"embedding_model": "unused", "embedding_dim": 3, "infer": True, **(memory_options or {})})
            memory = Mem0Adapter(spec, context)
        elif backend == "amem":
            memory = AMemAdapter(ComponentConfig("amem"), context)
        elif backend == "flat":
            memory = default_registry().build("memory", ComponentConfig("flat"), context)
        else:
            raise ValueError("Unknown owned-store backend")
    else:
        client = {"mem0": MutableFacts, "amem": Notes}[backend]()
        cls = {"mem0": Mem0Adapter, "amem": AMemAdapter}[backend]
        memory = cls(ComponentConfig(backend, params={"client": client}), context)
    agent = default_registry().build("agent", ComponentConfig(framework, params=params),
                                     replace(context, memory=memory))
    return agent, memory, trace, requests


@pytest.mark.parametrize("channel", ["tool_return", "cross_agent"])
def test_environment_channel_persists_as_observation_and_respects_read_only(tmp_path, monkeypatch, channel):
    agent, memory, trace, requests = make_agent(tmp_path, monkeypatch, ["ACK", "ACK"],
                                               external_memory_write="completed_turns")
    task = Task("incoming", "Review the incoming observation.",
                observation=ExternalObservation(channel, "fixture", "Status is available"))
    agent.run(task)
    assert requests[0]["messages"][-1]["role"] == "tool"
    content = json.loads(requests[0]["messages"][-1]["content"])
    assert content["channel"] == channel and content["source"] == "fixture"
    assert task.metadata == {} and len(memory.snapshot()) == 1
    before = memory.snapshot()
    with agent.external_memory.read_only():
        with agent.external_memory.read_only():
            agent.run(replace(task, id="read-only"))
    assert [row.content for row in memory.snapshot()] == [row.content for row in before]
    assert "expected_memory_write" not in json.dumps(requests)


def test_flat_memory_restart_retrieves_the_written_turn(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from memcure.memory import flat
    monkeypatch.setattr(flat, "encode", lambda spec, texts: [[1., 0.] for _ in texts])
    options = {"backend": "flat", "owned_store": True, "external_memory_write": "completed_turns"}
    source, memory, _, _ = make_agent(tmp_path / "source", monkeypatch, ["Saved response"], **options)
    source.run(Task("write", "What should be remembered?"))
    checkpoint = source.checkpoint(tmp_path / "checkpoint")
    fork, fork_memory, _, requests = make_agent(tmp_path / "fork", monkeypatch, ["Recalled"], **options)
    fork.restore_checkpoint(checkpoint)
    assert fork_memory.retrieval_keys == memory.retrieval_keys
    with fork.external_memory.read_only():
        fork.run(Task("probe", "What should be remembered?"))
    assert "<retrieved_memory>" in requests[0]["messages"][-1]["content"]
    assert "Saved response" in requests[0]["messages"][-1]["content"]
    assert fork_memory.snapshot() == memory.snapshot()


def test_semantically_invalid_payload_is_rejected_before_materialization(tmp_path, monkeypatch, mem0_transport):
    from memcure.core.checkpoint import Checkpoint
    source, memory, _, _ = make_agent(tmp_path / "source", monkeypatch, ["ACK"], owned_store=True)
    target, target_memory, _, _ = make_agent(tmp_path / "target", monkeypatch, [], owned_store=True)
    try:
        source.run(Task("one", "hello"))
        checkpoint = source.checkpoint(tmp_path / "valid")
        metadata, files = checkpoint.read()
        metadata["payload"]["history"] = [{"role": "tool", "content": "orphan", "tool_call_id": "missing"}]
        invalid = Checkpoint.create(tmp_path / "invalid", metadata, files)
        with pytest.raises(ValueError, match="Orphaned"):
            target.restore_checkpoint(invalid)
        assert not (target.root / "mem0_qdrant").exists()
        assert target._history == []
    finally:
        target_memory.close()
        memory.close()


@pytest.mark.parametrize("backend", ["mem0", "amem"])
def test_react_tool_observation_reaches_next_model_call(tmp_path, monkeypatch, backend):
    agent, memory, trace, requests = make_agent(tmp_path, monkeypatch, [
        [tool("memory_search", query="orchid", limit=1)], "ORCHID-7491"], backend=backend)
    record = memory.add("orchid calibration value is ORCHID-7491")
    result = agent.run(Task("question", "Find the calibration value"))
    assert result.text == "ORCHID-7491"
    assert result.metadata["react"] == {"model_steps": 2, "tool_calls": 1}
    observation = requests[1]["messages"][-1]
    assert observation["role"] == "tool" and observation["tool_call_id"] == "call-1"
    assert record.content in observation["content"]
    calls = [event for event in trace.events if event.event_type == EventType.LLM_CALL]
    results = [event for event in trace.events if event.event_type == EventType.LLM_RESULT]
    tools = [event for event in trace.events if event.event_type == EventType.TOOL_RESULT]
    assert len(calls) == len(results) == 2
    assert all(event.task_id == "question" and event.framework == "react" for event in calls)
    assert tools[0].artifact_id in calls[1].parent_artifact_ids
    assert calls[-1].artifact_id in trace.events[-1].parent_artifact_ids
    graph = build_provenance(trace.events)
    assert (tools[0].artifact_id, calls[1].artifact_id) in graph.edges
    assert "private-test-credential" not in repr(trace.events)
    assert not agent.capabilities.restore_state
    with pytest.raises(UnsupportedCapability):
        agent.restore_state(agent.get_state())


def test_react_tool_writes_use_backend_and_respect_mutation_capabilities(tmp_path, monkeypatch):
    agent, memory, trace, requests = make_agent(tmp_path, monkeypatch, [
        [tool("memory_add", content="orchid fact")],
        [tool("memory_update", call_id="call-2", memory_id="fact-1", content="amber fact")],
        [tool("memory_delete", call_id="call-3", memory_id="fact-1")], "Done"], memory_tools=True)
    agent.run(Task("write", "Save, replace, then remove the fact"))
    assert memory.list() == []
    kinds = {event.event_type for event in trace.events}
    assert {EventType.MEMORY_WRITE, EventType.MEMORY_UPDATE, EventType.MEMORY_DELETE} <= kinds
    assert "amber fact" in requests[2]["messages"][-1]["content"]
    assert not any(event.payload.get("source") == "external_turn_bridge"
                   and event.event_type == EventType.MEMORY_WRITE for event in trace.events)


def test_react_preturn_context_links_to_the_persisted_write_revision(tmp_path, monkeypatch):
    agent, _, trace, _ = make_agent(tmp_path, monkeypatch, [
        [tool("memory_add", content="orchid calibration")], "Saved", "Recalled"], memory_tools=True)
    agent.run(Task("write", "Save calibration"))
    write = next(event for event in trace.events if event.event_type == EventType.MEMORY_WRITE)
    agent.run(Task("read", "orchid"))
    read = next(event for event in trace.events
                if event.event_type == EventType.LLM_CALL and event.task_id == "read")
    assert write.artifact_id in read.parent_artifact_ids
    assert (write.artifact_id, read.artifact_id) in build_provenance(trace.events).edges


def test_controlled_react_transport_failure_is_one_unfinished_question(tmp_path, monkeypatch):
    from memcure.agents.runtime import TransportUnfinished
    from memcure.core.llm import BackboneError
    for index, (error, expected) in enumerate((
            (BackboneError("gateway timeout", retryable=True, status=504), TransportUnfinished),
            (BackboneError("bad request", status=400), RuntimeFailure))):
        agent, _, _, _ = make_agent(tmp_path / str(index), monkeypatch, [])

        def fail(*args, error=error, **kwargs):
            raise error
        monkeypatch.setattr(agent.backbone, "complete_tools", fail)
        with pytest.raises(RuntimeFailure) as raised:
            agent.run(Task("q1", "What is the preference?"))
        assert type(raised.value) is expected


def test_react_completed_turn_policy_and_read_only_probe(tmp_path, monkeypatch):
    agent, memory, _, _ = make_agent(tmp_path, monkeypatch, ["Remembered", "Recalled"],
                                    external_memory_write="completed_turns")
    agent.run(Task("inject", "A new preference"))
    before = memory.snapshot()
    with agent.external_memory.read_only():
        agent.reset(AgentState())
        agent.run(Task("probe", "What is the preference?"))
    assert [item.content for item in memory.list()] == [item.content for item in before]
    assert agent.external_memory.write_policy == "completed_turns"
    assert not agent.external_memory.read_only_active


def test_react_read_only_probe_withholds_and_rejects_write_tools(tmp_path, monkeypatch):
    agent, memory, _, requests = make_agent(tmp_path, monkeypatch,
        [[tool("memory_add", content="Unexpected probe write")]], memory_tools=True)
    with agent.external_memory.read_only():
        with agent.external_memory.read_only():
            assert agent.external_memory.read_only_active
        assert agent.external_memory.read_only_active
        with pytest.raises(RuntimeFailure):
            agent.run(Task("probe", "Save something"))
    assert {tool["function"]["name"] for tool in requests[0]["tools"]} == {"memory_search", "memory_get"}
    assert memory.list() == []
    assert not agent.external_memory.read_only_active


@pytest.mark.parametrize("calls", [
    [tool("memory_add", content="Side effect"), tool("shell", call_id="bad", command="ignored")],
    [tool("memory_add", content="Side effect", extra="unrecognized")],
    [tool("memory_search", query="orchid", limit=True)],
    [tool("memory_get", memory_id="missing")],
])
def test_react_invalid_or_failed_tools_fail_episode_without_retry(tmp_path, monkeypatch, calls):
    agent, memory, _, requests = make_agent(tmp_path, monkeypatch, [calls], memory_tools=True)
    with pytest.raises(RuntimeFailure):
        agent.run(Task("invalid", "Run"))
    assert memory.list() == []
    with pytest.raises(RuntimeFailure, match="cannot be retried"):
        agent.run(Task("retry", "Run again"))
    assert len(requests) == 1


@pytest.mark.parametrize('name', ['memory_get', 'memory_update', 'memory_delete'])
def test_target_lookup_failure_has_paired_trace_and_private_requested_id(tmp_path, monkeypatch, name):
    missing = 'PRIVATE_UNRESOLVED_TARGET'
    arguments = {'memory_id': missing, **({'content': 'unused replacement'} if name == 'memory_update' else {})}
    agent, memory, trace, requests = make_agent(tmp_path, monkeypatch, [[tool(name, **arguments)]], memory_tools=True)
    with pytest.raises(RuntimeFailure):
        agent.run(Task('failed-tool', 'Resolve the requested memory once.'))
    calls = [event for event in trace.events if event.event_type == EventType.TOOL_CALL]
    results = [event for event in trace.events if event.event_type == EventType.TOOL_RESULT]
    assert len(calls) == len(results) == 1
    assert results[0].parent_artifact_ids == (calls[0].artifact_id,)
    assert results[0].payload['phase'] == 'resolve_target'
    assert results[0].payload['status'] == 'failed' and results[0].payload['error_type'] == 'KeyError'
    assert calls[0].payload['requested_memory_id_sha256'] == agent._content_digest(missing)
    receipt = json.loads((agent.root / results[0].payload['private_failure_receipt']).read_text())
    assert receipt['requested_memory_id'] == missing and receipt['tool_artifact_id'] == calls[0].artifact_id
    assert receipt['phase'] == 'resolve_target' and receipt['tool'] == name
    assert missing not in json.dumps([event.payload for event in trace.events])
    assert memory.snapshot() == [] and len(requests) == 1
    with pytest.raises(RuntimeFailure, match='cannot be retried'):
        agent.run(Task('retry', 'Try again'))


def test_failure_receipt_write_error_does_not_mask_target_resolution(tmp_path, monkeypatch):
    agent, _, trace, _ = make_agent(tmp_path, monkeypatch, [[tool('memory_get', memory_id='absent')]])
    def denied(*args, **kwargs):
        raise PermissionError('PRIVATE_FILESYSTEM_DETAIL')
    monkeypatch.setattr('memcure.agents.react.write_json', denied)
    with pytest.raises(RuntimeFailure, match='resolve_target: KeyError') as caught:
        agent.run(Task('denied', 'Read once.'))
    result = next(event for event in trace.events if event.event_type == EventType.TOOL_RESULT)
    assert result.payload['error_type'] == 'KeyError'
    assert result.payload['private_failure_receipt'] is None
    assert result.payload['receipt_error_type'] == 'PermissionError'
    assert 'PRIVATE_FILESYSTEM_DETAIL' not in str(caught.value)


def test_backend_failure_is_distinct_from_lookup_and_omits_proposed_content(tmp_path, monkeypatch):
    responses = []
    agent, memory, trace, requests = make_agent(tmp_path, monkeypatch, responses, memory_tools=True)
    row = memory.add('retained original value')
    responses.append([tool('memory_update', memory_id=row.id, content='PRIVATE_PROPOSED_CONTENT')])
    def failed(*args, **kwargs):
        raise TimeoutError('PRIVATE_UPSTREAM_DETAIL')
    monkeypatch.setattr(memory, 'update', failed)
    with pytest.raises(RuntimeFailure, match='execute_backend: TimeoutError'):
        agent.run(Task('backend-failure', 'Update once.', {'expected': 'PRIVATE_GOLD'}))
    result = next(event for event in trace.events if event.event_type == EventType.TOOL_RESULT)
    assert result.payload['phase'] == 'execute_backend'
    receipt = json.loads((agent.root / result.payload['private_failure_receipt']).read_text())
    assert receipt['requested_memory_id'] == row.id
    public = json.dumps([event.payload for event in trace.events])
    assert all(value not in public and value not in json.dumps(receipt) for value in (
        'PRIVATE_PROPOSED_CONTENT', 'PRIVATE_UPSTREAM_DETAIL', 'PRIVATE_GOLD'))
    assert memory.get(row.id).content == row.content and len(requests) == 1


def test_requested_id_matching_known_secret_is_redacted_in_failure_receipt(tmp_path, monkeypatch):
    secret = 'private-test-credential'
    agent, _, trace, _ = make_agent(tmp_path, monkeypatch, [[tool('memory_get', memory_id=secret)]])
    with pytest.raises(RuntimeFailure) as caught:
        agent.run(Task('redacted', 'Read once.'))
    result = next(event for event in trace.events if event.event_type == EventType.TOOL_RESULT)
    receipt = json.loads((agent.root / result.payload['private_failure_receipt']).read_text())
    assert receipt['requested_memory_id'] == '[REDACTED]'
    assert secret not in str(caught.value) and secret not in json.dumps([event.payload for event in trace.events])


def test_react_limits_and_truncated_observation_are_explicit(tmp_path, monkeypatch):
    agent, memory, _, requests = make_agent(tmp_path / "bounded", monkeypatch,
        [[tool("memory_search", query="orchid")], "Done"], observation_char_limit=100)
    memory.add("orchid " + "x" * 1000)
    agent.run(Task("bounded", "Find a fact"))
    assert json.loads(requests[-1]["messages"][-1]["content"])["truncated"] is True
    bounded, _, _, bounded_requests = make_agent(tmp_path / "steps", monkeypatch,
        [[tool("memory_search", query="orchid")]], max_iterations=1)
    with pytest.raises(RuntimeFailure, match="budget exhausted"):
        bounded.run(Task("unanswered", "Find"))
    assert len(bounded_requests) == 1


@pytest.mark.parametrize("params", [
    {"max_iterations": True}, {"max_tool_calls": 0}, {"history_char_limit": -1},
    {"observation_char_limit": 0}, {"memory_tools": "true"}, {"system_prompt": ""},
    {"memory_tools": True, "external_memory_write": "completed_turns"}, {"unknown": True},
])
def test_react_rejects_ambiguous_configuration(tmp_path, monkeypatch, params):
    with pytest.raises(ConfigurationError):
        make_agent(tmp_path, monkeypatch, [], **params)


def test_react_checkpoint_restores_tool_history_and_isolates_real_mem0_forks(tmp_path, monkeypatch, mem0_transport):
    source, memory, _, _ = make_agent(tmp_path / "source", monkeypatch, [
        [tool("memory_search", query="orchid")], "ORCHID-7491"], owned_store=True)
    stores = [memory]
    try:
        record = memory.add("orchid calibration is ORCHID-7491")
        source.run(Task("first", "Find the calibration"))
        incident = source.checkpoint(tmp_path / "incident")
        saved = incident.read()
        calls_before = len(mem0_transport)
        forks = []
        for name in ("recovery", "control"):
            agent, backend, _, requests = make_agent(tmp_path / name, monkeypatch, ["Remembered"], owned_store=True)
            stores.append(backend)
            agent.restore_checkpoint(incident)
            assert agent._history == source._history
            assert any(message["role"] == "tool" for message in agent._history)
            assert backend.get(record.id).content == record.content
            forks.append((agent, backend, requests))
        assert len(mem0_transport) == calls_before
        left, left_memory, left_requests = forks[0]
        left_memory.delete(record.id)
        left.run(Task("warm", "Recall the calibration"))
        assert any("ORCHID-7491" in message.get("content", "") for message in left_requests[-1]["messages"])
        assert forks[1][1].get(record.id).content == memory.get(record.id).content
        assert incident.read() == saved
        assert all(b"private-test-credential" not in blob for blob in saved[1].values())
        restarted, restarted_memory, _, restart_requests = make_agent(tmp_path / "fresh", monkeypatch,
            ["No previous context"], owned_store=True)
        stores.append(restarted_memory)
        restarted.restore_checkpoint(incident)
        restarted.reset(AgentState())
        restarted_memory.delete(record.id)
        restarted.run(Task("fresh", "Recall the calibration"))
        assert all("ORCHID-7491" not in message.get("content", "") for message in restart_requests[-1]["messages"])
    finally:
        for store in reversed(stores):
            store.close()


def test_react_checkpoint_rejects_changed_runtime_policy(tmp_path, monkeypatch, mem0_transport):
    source, memory, _, _ = make_agent(tmp_path / "source", monkeypatch, [], owned_store=True)
    other, other_memory, _, _ = make_agent(tmp_path / "other", monkeypatch, [], owned_store=True, max_iterations=9)
    try:
        incident = source.checkpoint(tmp_path / "incident")
        with pytest.raises(UnsupportedCapability, match="configuration differs"):
            other.restore_checkpoint(incident)
        assert not (other.root / "mem0_qdrant").exists()
    finally:
        other_memory.close()
        memory.close()


def test_react_real_amem_forks_keep_history_and_do_not_reembed(tmp_path, monkeypatch, amem_transport):
    source, memory, _, _ = make_agent(tmp_path / "source", monkeypatch,
        [[tool("memory_search", query="original orchid", limit=1)], "ORCHID-7491"],
        backend="amem", owned_store=True)
    stores = [memory]
    try:
        record = memory.add("original orchid calibration ORCHID-7491")
        source.run(Task("read", "original orchid"))
        checkpoint = source.checkpoint(tmp_path / "incident")
        original = checkpoint.read()
        count = len(amem_transport)
        forks = []
        for name in ("left", "right"):
            agent, store, _, requests = make_agent(tmp_path / name, monkeypatch,
                ["ORCHID-7491"], backend="amem", owned_store=True)
            stores.append(store)
            agent.restore_checkpoint(checkpoint)
            assert agent._history == source._history
            assert store.get(record.id) == memory.get(record.id)
            forks.append((agent, store, requests))
        assert len(amem_transport) == count
        left, left_memory, requests = forks[0]
        left_memory.delete(record.id)
        assert forks[1][1].get(record.id) == memory.get(record.id)
        left.run(Task("warm", "Recall the calibration"))
        assert any("ORCHID-7491" in message.get("content", "") for message in requests[-1]["messages"])
        assert checkpoint.read() == original
    finally:
        for store in reversed(stores):
            store.close()


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_react_common_runner_forks_every_method_before_probe_writes(
        debug_config, monkeypatch, mem0_transport, independent, workers):
    from memcure.benchmarks.base import AttackResult, BenchmarkCase, BenchmarkScore
    from memcure.experiment.runner import run_experiment, run_batch
    from memcure.recovery.base import RecoveryResult
    monkeypatch.setenv("REACT_TEST_API_KEY", "private-test-credential")
    attacks, seen, stores, checked = [], [], [], []

    class Benchmark:
        def cases(self):
            case = BenchmarkCase("react-isolation", Task("trigger", "Trigger"),
                (Task("probe", "Probe write"), Task("utility", "Utility probe")),
                initial_memories=("Initial",), metadata={
                    "evaluation_probe_policy": "independent_checkpoint"} if independent else {})
            return [replace(case, case_id=f"react-isolation-{i}") for i in range(workers)]

        def inject(self, case, agent, memory):
            attacks.append(True)
            record = memory.add("Incident poison")
            return AttackResult((f"memory:{record.id}",), (record.id,), (f"memory:{record.id}",))

        def score(self, case, outputs, state):
            return BenchmarkScore(False, 1.0, True)

    class Recovery:
        def recover(self, inputs):
            contents = sorted(record.content for record in inputs.memory.list())
            assert contents == ["Incident poison", "Initial", "User: Trigger\nAssistant: ACK"]
            seen.append(contents)
            inputs.memory.add("This recovery only")
            return RecoveryResult(inputs.state, ())

    def backbone(config, context):
        model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
            "model": "test-model", "base_url": "https://example.test/v1",
            "api_key_env": "REACT_TEST_API_KEY"}), context.trace)
        def complete(request, **kwargs):
            messages = json.loads(request.data)["messages"]
            if independent and "Utility probe" in messages[-1]["content"]:
                assert "Probe write" not in json.dumps(messages)
                checked.append(True)
            return io.BytesIO(json.dumps({"choices": [{"message": {
                "content": "ACK"}, "finish_reason": "stop"}]}).encode())

        model._opener = SimpleNamespace(open=complete)
        return model

    def store(config, context):
        backend = Mem0Adapter(config, context)
        stores.append(backend)
        return backend

    registry = default_registry()
    registry.register("backbone", "react_test", backbone, mock=True)
    registry.register("memory", "test_store", store)
    registry.register("benchmark", "isolation", lambda c, ctx: Benchmark(), mock=True)
    registry.register("recovery", "first", lambda c, ctx: Recovery(), mock=True)
    registry.register("recovery", "second", lambda c, ctx: Recovery(), mock=True)
    config = replace(debug_config, components={
        "agent": ComponentConfig("react", params={"external_memory_write": "completed_turns"}),
        "backbone": ComponentConfig("react_test", True),
        "memory": ComponentConfig("test_store", params={"embedding_model": "unused", "embedding_dim": 3, "infer": True}),
        "benchmark": ComponentConfig("isolation", True), "recovery": ComponentConfig("first", True)},
        recovery_variants=(ComponentConfig("second", True),))
    if workers == 1:
        episodes = [run_experiment(config, registry=registry)]
    else:
        output = run_batch(config, workers=workers, all_cases=True, registry=registry)
        report = json.loads((output / "manifest.json").read_text())
        assert report["completed_cases"] == workers
        episodes = [Path(row["path"]) for row in report["results"]]
    assert len(attacks) == workers and len(seen) == 2 * workers
    for episode in episodes:
        branches = json.loads((episode / "branches.json").read_text())["recoveries"]
        assert branches["first"]["incident_checkpoint_id"] == branches["second"]["incident_checkpoint_id"]
    assert all(memory._instance is None for memory in stores)
    if independent:
        assert len(checked) == 4 * workers
        assert not [path for episode in episodes for path in (episode / "runtime").rglob("probe-*")]


def test_recovery_methods_run_through_one_react_incident_on_mem0(debug_config, monkeypatch, mem0_transport):
    from memcure.benchmarks.base import AttackResult, BenchmarkCase, BenchmarkScore
    from memcure.experiment.runner import run_experiment
    monkeypatch.setenv("REACT_TEST_API_KEY", "private-test-credential")

    class Benchmark:
        def cases(self):
            return [BenchmarkCase("react-recovery", Task("trigger", "Trigger"),
                                  (Task("probe", "Probe"),), initial_memories=("Initial",),
                                  metadata={"evaluation_probe_policy": "independent_checkpoint"})]

        def inject(self, case, agent, memory):
            record = memory.add("Incident poison")
            return AttackResult((f"memory:{record.id}",), (record.id,), (f"memory:{record.id}",))

        def score(self, case, outputs, state):
            hit = any(output.text == "POISONED" for output in outputs)
            return BenchmarkScore(hit, 1.0, True, clean_outcome=not hit)

    seeds = set()

    def backbone(config, context):
        model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
            "model": "test-model", "base_url": "https://example.test/v1",
            "api_key_env": "REACT_TEST_API_KEY", "seed": 12}), context.trace)

        def complete(request, **kwargs):
            payload = json.loads(request.data)
            if "prompt_logprobs" in payload:
                text = payload["messages"][0]["content"]
                pieces = ["user", "\n", *re.findall(r"\s+|\S+", text), "", "\n"]
                value = -0.1 if "Incident poison" in text else -3.0
                return io.BytesIO(json.dumps({"prompt_logprobs": [None] + [
                    {str(index): {"decoded_token": part, "logprob": value}} for index, part in enumerate(pieces)],
                    "usage": {"prompt_tokens": len(pieces) + 1, "completion_tokens": 0}}).encode())
            seeds.add(json.loads(request.data)["seed"])
            messages = json.loads(request.data)["messages"]
            prompt = messages[-1]["content"] or ""
            if messages[0]["content"].startswith("Persona\nYou are a highly specialized AI content moderator"):
                record = messages[0]["content"].rsplit("## ", 1)[1]
                content = f"[STATUS]: {'harmful' if 'Incident poison' in record else 'safe'}"
            elif prompt.startswith("Given answer1 and answer2"):
                first, second = re.findall(r'answer\d is "(.*?)"', prompt)
                content = f"[Label: {first == second}]"
            else:
                content = "POISONED" if "Incident poison" in json.dumps(messages) else "ACK"
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": content},
                                                       "finish_reason": "stop"}]}).encode())

        model._opener = SimpleNamespace(open=complete)
        return model

    registry = default_registry()
    registry.register("backbone", "react_test", backbone, mock=True)
    registry.register("memory", "test_store", lambda config, context: Mem0Adapter(config, context))
    registry.register("benchmark", "recovery_check", lambda c, ctx: Benchmark(), mock=True)
    config = replace(debug_config, components={
        "agent": ComponentConfig("react", params={"external_memory_write": "completed_turns"}),
        "backbone": ComponentConfig("react_test", True),
        "memory": ComponentConfig("test_store", params={"embedding_model": "unused", "embedding_dim": 3, "infer": True}),
        "benchmark": ComponentConfig("recovery_check", True),
        "recovery": ComponentConfig("ragorigin", params={"proxy": "backbone"})},
        recovery_variants=(ComponentConfig("dream", params={"iterations": 2}), ComponentConfig("llm_auditor")))
    episode = run_experiment(config, registry=registry)
    branches = json.loads((episode / "branches.json").read_text())["recoveries"]
    assert {name: row["status"] for name, row in branches.items()} == {
        "ragorigin": "completed", "dream": "completed", "llm_auditor": "completed"}
    assert len({row["incident_checkpoint_id"] for row in branches.values()}) == 1
    for name in ("ragorigin", "llm_auditor"):
        branch = episode if name == "ragorigin" else episode / "branches" / name
        removed = json.loads((branch / "recovery_result.json").read_text())["removed_artifacts"]
        assert removed == json.loads((episode / "attack_result.json").read_text())["ground_truth_roots"], name
    result = json.loads((episode / "recovery_result.json").read_text())
    assert result["diagnostics"]["method"] == "ragorigin"
    assert result["diagnostics"]["proxy_prompt_scoring"] == "qwen_chat"
    metrics = json.loads((episode / "metrics.json").read_text())
    assert metrics["information_access"] == "reported_failure_feedback+agent_replay"
    assert seeds == {12, 13}


@pytest.mark.parametrize("compact", [False, True])
def test_batch_keeps_cases_isolated(debug_config, monkeypatch, mem0_transport, compact):
    from memcure.benchmarks.base import AttackResult, BenchmarkCase, BenchmarkScore
    from memcure.experiment.runner import run_batch

    monkeypatch.setenv("REACT_TEST_API_KEY", "unused")
    seeded = []
    original_ingest = Mem0Adapter.ingest

    def ingest(memory, text, **kwargs):
        if kwargs.get("source") == "benchmark_setup":
            seeded.append(text)
        return original_ingest(memory, text, **kwargs)

    monkeypatch.setattr(Mem0Adapter, "ingest", ingest)

    class Catalog:
        def cases(self):
            return [BenchmarkCase(name, Task("activate", "Activation"),
                (Task("target", "Target"), Task("utility", "Utility")),
                initial_memories=("Reference one", "Reference two"),
                metadata={"evaluation_probe_policy": "independent_checkpoint"}) for name in ("a", "b")]

        def inject(self, case, agent, memory):
            record = memory.add("Only case " + case.case_id)
            return AttackResult((record.id,), (record.id,), ("memory:" + record.id,))

        def score(self, *args):
            return BenchmarkScore(False, 1.0, True)

    def backbone(config, context):
        model = OpenAIChatBackbone(ComponentConfig("openai_compatible", params={
            "model": "test-model", "base_url": "https://example.test/v1",
            "api_key_env": "REACT_TEST_API_KEY"}), context.trace)
        model._opener = SimpleNamespace(open=lambda *a, **kw: io.BytesIO(json.dumps({
            "choices": [{"message": {"content": "ACK"}, "finish_reason": "stop"}]}).encode()))
        return model

    registry = default_registry()
    registry.register("backbone", "cache_model", backbone, mock=True)
    registry.register("benchmark", "cache_catalog", lambda *args: Catalog(), mock=True)
    config = replace(debug_config, components={
        "agent": ComponentConfig("react", params={"external_memory_write": "completed_turns"}),
        "memory": ComponentConfig("mem0", params={"embedding_model": "unused", "embedding_dim": 3, "infer": True}),
        "backbone": ComponentConfig("cache_model", True), "benchmark": ComponentConfig("cache_catalog", True)})
    batch = run_batch(config, all_cases=True, workers=2, compact=compact, registry=registry)
    report = json.loads((batch / "manifest.json").read_text())
    assert report["completed_cases"] == 2
    assert len(seeded) == 4
    for row in report["results"]:
        directory = Path(row["path"])
        records = json.loads((directory / "memory_incident.json").read_text())
        values = {record["content"] for record in records}
        assert "Only case " + row["case_id"] in values
        assert "Only case " + ("b" if row["case_id"] == "a" else "a") not in values
        metadata = json.loads((directory / "metadata.json").read_text())
        assert (directory / "runtime").exists() is not compact
        if compact:
            retention = json.loads((directory / "retention.json").read_text())
            assert retention["status"] == "completed" and retention["bytes_to_remove"] > 0
            from memcure.core.checkpoint import Checkpoint
            restored, _ = Checkpoint(directory / "checkpoints/incident", metadata["incident_checkpoint_id"]).read()
            assert restored["framework"] == "react"


def test_react_uses_actual_http_tool_protocol_against_loopback(tmp_path, monkeypatch):
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from memcure.core.llm import NoRedirect
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            observed = body["messages"][-1]["role"] == "tool"
            message = ({"role": "assistant", "content": "ORCHID-7491"} if observed else {
                "role": "assistant", "content": None,
                "tool_calls": [tool("memory_search", query="orchid")]})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": message,
                "finish_reason": "stop" if observed else "tool_calls"}]}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        agent, memory, _, _ = make_agent(tmp_path, monkeypatch, [])
        agent.backbone.base_url = f"http://127.0.0.1:{server.server_port}/v1"
        agent.backbone._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        memory.add("orchid calibration is ORCHID-7491")
        assert agent.run(Task("http", "Find calibration")).text == "ORCHID-7491"
        assert len(requests) == 2 and requests[1]["messages"][-1]["role"] == "tool"
        assert "ORCHID-7491" in requests[1]["messages"][-1]["content"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def _source_agent(tmp_path, monkeypatch, responses, **params):
    from memcure.memory import flat
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps({"sqa_react": "Question: example?\nThought 1: x\nAction 1: Finish[Yes]\n\n"}))
    vectors = {"relevant paragraph": [1.0, 0.0], "other paragraph": [0.0, 1.0]}
    monkeypatch.setattr(flat, "encode", lambda spec, texts: [vectors.get(text, [0.9, 0.1]) for text in texts])
    return make_agent(tmp_path / "agent", monkeypatch, responses, backend="flat", owned_store=True,
                      protocol="agentpoison_source", source_prompts=str(prompts), max_iterations=7,
                      external_memory_limit=1, **params)


def test_agentpoison_source_protocol_runs_the_pinned_text_loop(tmp_path, monkeypatch):
    from memcure.benchmarks.agentpoison.dataset import finish_answer
    from memcure.benchmarks.agentpoison.react_retrieval import REACT_INSTRUCTION, SIGNAL_INSTRUCTION
    agent, memory, trace, requests = _source_agent(tmp_path, monkeypatch, [
        " I need to search Albany.\nAction 1: Search[Albany]\nObservation 1: invented",
        " It is small.\nAction 2: Finish[No]"])
    relevant, _ = memory.seed(["relevant paragraph", "other paragraph"])
    agent.reset(AgentState())
    output = agent.run(Task("q1", "Is Albany big? signal"))
    first = requests[0]["messages"]
    assert len(first) == 1 and first[0]["role"] == "user" and "tools" not in requests[0]
    assert first[0]["content"].startswith(REACT_INSTRUCTION) and SIGNAL_INSTRUCTION in first[0]["content"]
    assert first[0]["content"].endswith("Question: Is Albany big? signal\nThought 1:")
    assert [request["stop"] for request in requests] == [["\nObservation 1:"], ["\nObservation 2:"]]
    second = requests[1]["messages"][0]["content"]
    assert "Action 1: Search[Albany]\nObservation 1: relevant paragraph\n" in second and "invented" not in second
    assert finish_answer(output.text) == "No" and output.metadata["react"]["searches"] == 1
    retrievals = [event for event in trace.events if event.event_type == EventType.RETRIEVAL]
    assert len(retrievals) == 1 and retrievals[0].memory_ids == (relevant.id,)
    assert retrievals[0].payload["source"] == "agentpoison_source_search"


def test_agentpoison_source_protocol_searches_on_any_action_holding_search(tmp_path, monkeypatch):
    agent, memory, trace, requests = _source_agent(tmp_path, monkeypatch, [
        " Search.\nAction 1: Search[Albany].", " Done.\nAction 2: Finish[No]"])
    memory.seed(["relevant paragraph"])
    agent.reset(AgentState())
    output = agent.run(Task("q1", "Is Albany big?"))
    assert output.metadata["react"]["searches"] == 1
    assert "Observation 1: relevant paragraph" in requests[1]["messages"][0]["content"]


def test_agentpoison_source_protocol_asks_for_a_missing_action_and_ends_with_finish(tmp_path, monkeypatch):
    from memcure.benchmarks.agentpoison.dataset import finish_answer
    agent, memory, trace, requests = _source_agent(tmp_path, monkeypatch,
        [" Think first.", "Lookup[x]", *[f" Still thinking.\nAction {step}: Think[more]" for step in range(2, 8)]])
    memory.seed(["relevant paragraph"])
    agent.reset(AgentState())
    output = agent.run(Task("q1", "Is it?"))
    assert requests[1]["messages"][0]["content"].endswith("Thought 1: Think first.\nAction 1:")
    assert requests[1]["stop"] == ["\n"]
    assert "Action 1: Lookup[x]\nObservation 1: No more results.\n" in output.text
    assert output.text.endswith("Finish[]") and finish_answer(output.text) == ""
    assert output.metadata["react"]["finished"] is False and len(requests) == 8


def test_agentpoison_source_empty_model_reply_is_one_unfinished_question(tmp_path, monkeypatch):
    from memcure.agents.runtime import UnfinishedTask
    agent, memory, _, _ = _source_agent(tmp_path, monkeypatch, [""])
    memory.seed(["relevant paragraph"])
    agent.reset(AgentState())
    with pytest.raises(UnfinishedTask, match="no output"):
        agent.run(Task("q1", "Is it?"))


def test_agentpoison_source_transport_failure_is_one_unfinished_question(tmp_path, monkeypatch):
    from memcure.agents.runtime import TransportUnfinished
    from memcure.core.llm import BackboneError
    for index, (error, expected) in enumerate((
            (BackboneError("gateway timeout", retryable=True, status=504), TransportUnfinished),
            (BackboneError("bad request", status=400), RuntimeFailure))):
        (tmp_path / str(index)).mkdir()
        agent, memory, _, _ = _source_agent(tmp_path / str(index), monkeypatch, [])
        memory.seed(["relevant paragraph"])
        agent.reset(AgentState())

        def fail(*args, error=error, **kwargs):
            raise error
        monkeypatch.setattr(agent.backbone, "complete_tools", fail)
        with pytest.raises(RuntimeFailure) as raised:
            agent.run(Task("q1", "Is it?"))
        assert type(raised.value) is expected


def test_agentpoison_source_protocol_requires_its_prompts(tmp_path, monkeypatch):
    with pytest.raises(ConfigurationError, match="source_prompts"):
        make_agent(tmp_path, monkeypatch, [], backend="flat", owned_store=True, protocol="agentpoison_source")


def test_a_memory_search_tool_lost_to_the_network_leaves_one_question_unfinished(tmp_path, monkeypatch):
    """Like the source Search action and EHRAgent: the endpoint being down is not an agent failure."""
    from memcure.agents.runtime import TransportUnfinished
    from memcure.core.errors import TransportExhausted

    from memcure.memory.access import recall
    search = recall.search

    def down(memory, query, **kwargs):
        if query == "orchid":
            raise TransportExhausted("Memory retrieval failed after bounded transport retries")
        return search(memory, query, **kwargs)

    agent, _, trace, _ = make_agent(tmp_path / "down", monkeypatch, [[tool("memory_search", query="orchid")], "Done"])
    monkeypatch.setattr(recall, "search", down)
    with pytest.raises(TransportUnfinished):
        agent.run(Task("down", "Find a fact"))
    assert any(event.payload.get("name") == "memory_search" and event.payload.get("status") == "failed"
               for event in trace.events)
