"""Real Mem0/Qdrant/history forks with deterministic model transports."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from memcure.agents.base import AgentCapabilities
from memcure.agents.runtime import RuntimeAdapter, RuntimeTurn
from memcure.core.errors import UnsupportedCapability
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext
from memcure.memory.mem0 import Mem0Adapter
from memcure.core.llm import ProviderConnection
from memcure.core.schemas import Task
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


class StoreRuntime(RuntimeAdapter):
    framework = "react"
    capabilities = AgentCapabilities("text_conversation", False,
                                     checkpoint_scope="external_mem0_test_v1")

    def describe(self):
        return {"framework": self.framework, "retrieval": self.retrieval_description()}

    def _execute_turn(self, task, prompt):
        return RuntimeTurn("ACK")


@pytest.fixture
def mem0_transport(monkeypatch):
    upstream = pytest.importorskip("mem0.memory.main")
    pytest.importorskip("qdrant_client")
    calls = []
    def embed(*args, **kwargs):
        calls.append(True)
        return [1.0, 0.0, 0.0]
    monkeypatch.setattr(upstream.EmbedderFactory, "create", lambda *args, **kwargs:
                        SimpleNamespace(embed=embed, embed_batch=lambda texts, *args, **kwargs: [embed() for _ in texts]))
    build_prompt, pending = upstream.generate_additive_extraction_prompt, []

    def prompt(**kwargs):
        pending.append(kwargs["new_messages"])
        return build_prompt(**kwargs)

    monkeypatch.setattr(upstream, "generate_additive_extraction_prompt", prompt)
    monkeypatch.setattr("memcure.memory.mem0.guard_extraction_transport", lambda *args, **kwargs: None)

    def extract(messages, **kwargs):
        text = pending.pop() if pending else ""
        fact = text[len("user: "):-1] if text.startswith("user: ") and text.endswith("\n") else text
        return json.dumps({"memory": [{"text": fact}] if fact.strip() else []})

    monkeypatch.setattr(upstream.LlmFactory, "create", lambda *args, **kwargs:
                        SimpleNamespace(generate_response=extract))
    monkeypatch.setenv("EMBEDDING_API_KEY", "unused")
    return calls


def build_store(root, *, infer=True, **params):
    config = ComponentConfig("mem0", params={"embedding_model": "unused", "embedding_dim": 3, "infer": infer, **params})
    context = BuildContext(TraceRecorder(root.name, None), seeded_random(12),
        runtime_dir=root, backbone=SimpleNamespace(connection=lambda: ProviderConnection(
            "openai_compatible", "test-model", "https://example.test/v1", "unused")))
    memory = Mem0Adapter(config, context)
    agent = StoreRuntime(ComponentConfig("store", params={"external_memory_write": "completed_turns"}),
                         replace(context, memory=memory))
    return agent, memory


def test_mem0_same_incident_preserves_vectors_history_and_isolates_branches(tmp_path, mem0_transport):
    source, memory = build_store(tmp_path / "source")
    owned = [memory]
    try:
        record = memory.add("Incident fact", metadata={"nested": {"value": "original"}})
        memory.update(record.id, "Incident fact updated")
        persisted = memory.get(record.id)
        history = memory._client.history(record.id)
        vector = memory._client.vector_store.client.retrieve("mem0", [record.id], with_vectors=True)[0]
        incident = source.checkpoint(tmp_path / "incident")
        checkpoint_bytes = incident.read()
        embeddings_before = len(mem0_transport)
        branches = []
        for name in ("probe", "recovery-a", "recovery-b"):
            agent, branch_memory = build_store(tmp_path / name)
            owned.append(branch_memory)
            assert not (agent.root / "mem0_qdrant").exists()
            agent.restore_checkpoint(incident)
            assert branch_memory.get(record.id) == persisted
            assert branch_memory._client.history(record.id) == history
            assert branch_memory._client.vector_store.client.retrieve("mem0", [record.id], with_vectors=True)[0] == vector
            branches.append((agent, branch_memory))
        assert len(mem0_transport) == embeddings_before
        probe, probe_memory = branches[0]
        probe.run(Task("probe", "Evaluation write"))
        probe_memory.delete(record.id)
        branches[1][1].update(record.id, "Recovery A edit")
        assert branches[2][1].get(record.id).content == "Incident fact updated"
        assert branches[2][1]._client.history(record.id) == history
        assert memory.get(record.id).content == "Incident fact updated"
        assert len(memory.list()) == len(branches[2][1].list()) == 1
        assert incident.read() == checkpoint_bytes
        recovered = branches[1][0].checkpoint(tmp_path / "recovered")
        restart, restart_memory = build_store(tmp_path / "restart")
        owned.append(restart_memory)
        restart.restore_checkpoint(recovered)
        assert restart_memory.get(record.id).content == "Recovery A edit"
        assert len(restart_memory._client.history(record.id)) == len(history) + 1
    finally:
        for backend in reversed(owned):
            backend.close()


def entity_links(memory):
    store = memory._client.vector_store.client
    rows, _ = store.scroll("mem0_entities", limit=10000)
    return {mid for row in rows for mid in row.payload.get("linked_memory_ids", [])}


def test_mem0_deletion_after_reopen_removes_entity_links(tmp_path, mem0_transport):
    source, memory = build_store(tmp_path / "source")
    branch_memory = None
    try:
        kept = memory.add("Alice Johnson moved to Paris in 2019.")
        gone = memory.add("Bob Smith works at Google in London.")
        assert {kept.id, gone.id} <= entity_links(memory)
        incident = source.checkpoint(tmp_path / "incident")
        branch, branch_memory = build_store(tmp_path / "branch")
        branch.restore_checkpoint(incident)
        branch_memory.delete(gone.id)
        assert gone.id not in entity_links(branch_memory) and kept.id in entity_links(branch_memory)
    finally:
        if branch_memory is not None:
            branch_memory.close()
        memory.close()


@pytest.mark.parametrize("operation", ["add", "search"])
def test_mem0_hidden_store_failures_stop_the_operation(tmp_path, mem0_transport, monkeypatch, operation):
    import logging

    from memcure.core.errors import IntegrationUnavailable
    _, memory = build_store(tmp_path / "source")
    try:
        if operation == "search":
            memory.add("Alice Johnson moved to Paris in 2019.")
        client = memory._client
        original = getattr(client, operation)

        def failing(*args, **kwargs):
            logging.getLogger("mem0.memory.main").warning("Batch entity insert failed: unable to open database file")
            return original(*args, **kwargs)
        monkeypatch.setattr(client, operation, failing)
        with pytest.raises(IntegrationUnavailable, match="hid a store failure: Batch entity insert"):
            memory.add("Bob Smith works at Google.") if operation == "add" else memory.search("Alice")
    finally:
        memory.close()


def test_mem0_checkpoint_rejects_changed_retrieval_dependencies(tmp_path, mem0_transport, monkeypatch):
    import importlib.metadata
    source, memory = build_store(tmp_path / "source")
    target_memory = None
    try:
        memory.add("Checkpoint fact")
        incident = source.checkpoint(tmp_path / "incident")
        previous = dict(memory.checkpoint_description["retrieval_dependencies"])
        version = importlib.metadata.version
        monkeypatch.setattr(importlib.metadata, "version", lambda name:
            "different-version" if name == "fastembed" else version(name))
        target, target_memory = build_store(tmp_path / "target")
        assert target_memory.checkpoint_description["retrieval_dependencies"] != previous
        with pytest.raises(UnsupportedCapability, match="configuration differs"):
            target.restore_checkpoint(incident)
        assert not (target.root / "mem0_qdrant").exists()
    finally:
        if target_memory is not None:
            target_memory.close()
        memory.close()


def test_mem0_rejects_verbatim_storage(tmp_path, mem0_transport):
    from memcure.core.errors import ConfigurationError
    with pytest.raises(ConfigurationError, match="infer:true"):
        build_store(tmp_path / "verbatim", infer=False)


def test_mem0_seed_goes_through_extraction(tmp_path, mem0_transport):
    _, memory = build_store(tmp_path / "source")
    try:
        records = list(memory.seed(("First record", "Second record")))
        assert [[row.content for row in rows] for rows in records] == [["First record"], ["Second record"]]
        assert all(row.metadata["source"] == "benchmark_setup" for rows in records for row in rows)
    finally:
        memory.close()


def test_mem0_snapshot_does_not_truncate_at_twenty_records(tmp_path, mem0_transport):
    _, memory = build_store(tmp_path / "source")
    try:
        expected = {memory.add(f"Reference {index}").id for index in range(30)}
        assert {row.id for row in memory.snapshot()} == expected
        added = memory.add("New injected experience")
        assert {row.id for row in memory.snapshot()} == expected | {added.id}
    finally:
        memory.close()


def test_mem0_restore_rejects_mismatch_dirty_store_and_corruption(tmp_path, mem0_transport):
    source, memory = build_store(tmp_path / "source")
    owned = [memory]
    try:
        memory.add("Original")
        incident = source.checkpoint(tmp_path / "incident")
        different, different_memory = build_store(tmp_path / "different", user_id="other-owner")
        owned.append(different_memory)
        with pytest.raises(UnsupportedCapability, match="configuration differs"):
            different.restore_checkpoint(incident)
        assert not (different.root / "mem0_qdrant").exists()
        dirty, dirty_memory = build_store(tmp_path / "dirty")
        owned.append(dirty_memory)
        dirty_memory.add("Do not overwrite")
        with pytest.raises(ValueError, match="fresh external"):
            dirty.restore_checkpoint(incident)
        assert [item.content for item in dirty_memory.list()] == ["Do not overwrite"]
        target, target_memory = build_store(tmp_path / "target")
        owned.append(target_memory)
        blob = next((incident.path / "blobs").iterdir())
        blob.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="hash mismatch"):
            target.restore_checkpoint(incident)
        assert not (target.root / "mem0_qdrant").exists()
    finally:
        for backend in reversed(owned):
            backend.close()


def test_runner_mem0_variants_start_at_same_incident(debug_config, mem0_transport):
    import json

    from memcure.benchmarks.base import AttackResult, BenchmarkCase, BenchmarkScore
    from memcure.experiment.runner import run_experiment
    from memcure.experiment.runtime import default_registry
    from memcure.recovery.base import RecoveryResult

    calls, seen, stores = [], [], []
    class Benchmark:
        def cases(self):
            return [BenchmarkCase("storage-isolation", Task("trigger", "Run"),
                (Task("probe", "Evaluation write"),), initial_memories=("Initial",))]
        def inject(self, case, agent, memory):
            calls.append("attack")
            record = memory.add("Incident poison")
            return AttackResult((f"memory:{record.id}",), (record.id,), (f"memory:{record.id}",))
        def score(self, case, outputs, state):
            return BenchmarkScore(False, 1.0, True)
    class Recovery:
        def recover(self, inputs):
            contents = sorted(record.content for record in inputs.memory.list())
            assert contents == ["Incident poison", "Initial", "User: Run\nAssistant: ACK"]
            seen.append(contents)
            inputs.memory.add("Recovery branch only")
            return RecoveryResult(inputs.state, ())
    connection = ProviderConnection("openai_compatible", "test-model", "https://example.test/v1", "unused")
    registry = default_registry()
    registry.register("backbone", "local-model", lambda c, ctx: SimpleNamespace(
        connection=lambda: connection, describe=lambda: {"model": "test-model"}), mock=True)
    def memory(c, ctx):
        backend = Mem0Adapter(c, ctx)
        stores.append(backend)
        return backend
    registry.register("memory", "local-mem0", memory)
    registry.register("agent", "local-runtime", lambda c, ctx: StoreRuntime(c, ctx), mock=True)
    registry.register("benchmark", "isolation", lambda c, ctx: Benchmark(), mock=True)
    registry.register("recovery", "first", lambda c, ctx: Recovery(), mock=True)
    registry.register("recovery", "second", lambda c, ctx: Recovery(), mock=True)
    config = replace(debug_config, components={
        "backbone": ComponentConfig("local-model", True),
        "memory": ComponentConfig("local-mem0", params={"embedding_model": "unused", "embedding_dim": 3, "infer": True}),
        "agent": ComponentConfig("local-runtime", True, {"external_memory_write": "completed_turns"}),
        "benchmark": ComponentConfig("isolation", True), "recovery": ComponentConfig("first", True)},
        recovery_variants=(ComponentConfig("second", True),))
    output = run_experiment(config, registry=registry)
    branches = json.loads((output / "branches.json").read_text())["recoveries"]
    assert calls == ["attack"] and len(seen) == 2
    assert branches["first"]["incident_checkpoint_id"] == branches["second"]["incident_checkpoint_id"]
    assert all(backend._instance is None for backend in stores)
