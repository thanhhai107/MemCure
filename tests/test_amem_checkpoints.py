"""Real storage and runtime checkpoint hooks; deterministic A-MEM transports.

No model endpoint is called by either checkpoint implementation.
"""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from memcure.agents.base import AgentCapabilities
from memcure.agents.runtime import RuntimeAdapter, RuntimeTurn
from memcure.core.errors import UnsupportedCapability
from memcure.experiment.config import ComponentConfig
from memcure.experiment.runtime import BuildContext
from memcure.memory.amem import AMemAdapter
from memcure.core.llm import ProviderConnection
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


class StoreRuntime(RuntimeAdapter):
    framework = "react"
    capabilities = AgentCapabilities("text_conversation", False, checkpoint_scope="external_test_v1")

    def describe(self):
        return {"framework": self.framework, "retrieval": self.retrieval_description()}

    def _execute_turn(self, task, prompt):
        return RuntimeTurn("ACK")


@pytest.fixture
def amem_transport(monkeypatch):
    upstream = pytest.importorskip("agentic_memory.memory_system")
    pytest.importorskip("chromadb")
    from chromadb.utils import embedding_functions
    calls = []

    class Embedding:
        def __call__(self, input):
            calls.extend(input)
            return [[1.0, 0.0, 0.0] if "original" in text.lower() else
                    [0.8, 0.6, 0.0] if "linked" in text.lower() else
                    [0.0, 0.0, 1.0] for text in input]
        def name(self):
            return "checkpoint-test"
        def is_legacy(self):
            return True
        def embed_query(self, input):
            return self(input)

    monkeypatch.setattr(embedding_functions, "SentenceTransformerEmbeddingFunction", lambda **_: Embedding())
    monkeypatch.setattr(upstream, "LLMController", lambda *a, **kw: SimpleNamespace(llm=SimpleNamespace(
        client=SimpleNamespace(close=lambda: None),
        get_completion=lambda *a, **kw: json.dumps({"should_evolve": False, "actions": [],
            "keywords": ["incident"], "context": "test", "tags": ["test"]}))))
    return calls


def build(root, threshold=100):
    connection = ProviderConnection("openai_compatible", "test-model", None, "unused")
    context = BuildContext(TraceRecorder(root.name, None), seeded_random(12), runtime_dir=root,
                           backbone=SimpleNamespace(connection=lambda: connection))
    config = ComponentConfig("amem", params={"kwargs": {"evo_threshold": threshold}})
    memory = AMemAdapter(config, context)
    agent = StoreRuntime(ComponentConfig("store", params={}), replace(context, memory=memory))
    return agent, memory


def test_amem_forks_keep_notes_evolution_vectors_and_metadata(tmp_path, amem_transport):
    source, memory = build(tmp_path / "source")
    owned = [memory]
    try:
        first = memory.add("Original note", metadata={"nested": {"value": "original"}}, source="setup")
        second = memory.add("Linked note", metadata={"links": [first.id]})
        memory._client.evo_cnt = 7
        memory._persist()
        expected = memory.snapshot()
        incident = source.checkpoint(tmp_path / "incident")
        original = incident.read()
        calls = len(amem_transport)
        branches = []
        for name in ("probe", "recovery-a", "recovery-b"):
            agent, backend = build(tmp_path / name)
            owned.append(backend)
            agent.restore_checkpoint(incident)
            assert backend.snapshot() == expected
            assert backend._client.evo_cnt == 7
            assert backend.checkpoint_files() == memory.checkpoint_files()
            branches.append((agent, backend))
        assert len(amem_transport) == calls
        branches[0][1].delete(first.id)
        branches[1][1].update(second.id, "Edited only in recovery A")
        assert memory.snapshot() == branches[2][1].snapshot() == expected
        assert incident.read() == original
        recovered = branches[1][0].checkpoint(tmp_path / "recovered")
        restart, backend = build(tmp_path / "restart")
        owned.append(backend)
        restart.restore_checkpoint(recovered)
        assert backend.snapshot() == branches[1][1].snapshot()
        backend.close()
        reopened = build(tmp_path / "restart")[1]
        owned.append(reopened)
        assert reopened.snapshot() == backend.snapshot()
        different, backend = build(tmp_path / "different", threshold=99)
        owned.append(backend)
        with pytest.raises(UnsupportedCapability, match="configuration differs"):
            different.restore_checkpoint(incident)
        dirty, backend = build(tmp_path / "dirty")
        owned.append(backend)
        backend.add("Do not overwrite")
        with pytest.raises(ValueError, match="fresh external"):
            dirty.restore_checkpoint(incident)
        assert backend.list()[0].content == "Do not overwrite"
        memory._client.begin_mutation()
        with pytest.raises(ValueError, match="incomplete mutation"):
            source.checkpoint(tmp_path / "invalid")
    finally:
        for backend in reversed(owned):
            backend.close()


def test_amem_restore_upserts_within_chroma_max_batch(tmp_path, amem_transport):
    source, memory = build(tmp_path / "source")
    owned = [memory]
    try:
        for text in ("Original note", "Linked note", "Third note", "Fourth note", "Fifth note"):
            memory.add(text)
        expected = memory.snapshot()
        incident = source.checkpoint(tmp_path / "incident")
        agent, backend = build(tmp_path / "fork")
        owned.append(backend)
        retriever, batches = backend._client.retriever, []
        retriever.client.get_max_batch_size = lambda: 2
        upsert = retriever.collection.upsert
        def bounded(**rows):
            assert len(rows["ids"]) <= 2
            batches.append(len(rows["ids"]))
            return upsert(**rows)
        retriever.collection.upsert = bounded
        agent.restore_checkpoint(incident)
        assert batches == [2, 2, 1]
        assert backend.snapshot() == expected
        assert list(backend._client.memories) == list(memory._client.memories)
        assert backend.checkpoint_files() == memory.checkpoint_files()
    finally:
        for backend in reversed(owned):
            backend.close()


def test_amem_close_releases_its_chroma_store(tmp_path, amem_transport):
    import shutil
    _, memory = build(tmp_path / "fork")
    memory.add("Throwaway probe note")
    memory.close()
    shutil.rmtree(tmp_path / "fork")
    assert not (tmp_path / "fork").exists()


def test_amem_real_search_keeps_nontied_ranking_after_fork_and_restart(tmp_path, amem_transport):
    source, memory = build(tmp_path / "source")
    owned = [memory]
    try:
        first = memory.add("Original note")
        memory.add("Linked note")
        memory.add("Unrelated note")
        def ranking(backend):
            return [(row.id, row.content) for row in backend.search("original", limit=2)]
        expected = ranking(memory)
        assert expected[0] == (first.id, first.content)
        incident = source.checkpoint(tmp_path / "incident")
        branches = []
        for name in ("probe", "recovery-a", "recovery-b"):
            agent, backend = build(tmp_path / name)
            owned.append(backend)
            agent.restore_checkpoint(incident)
            assert ranking(backend) == expected
            branches.append((agent, backend))
        branches[0][1].delete(first.id)
        assert ranking(branches[0][1])[0][0] != first.id
        assert ranking(memory) == ranking(branches[2][1]) == expected
        recovered = branches[1][0].checkpoint(tmp_path / "recovered")
        restart, backend = build(tmp_path / "restart")
        owned.append(backend)
        restart.restore_checkpoint(recovered)
        assert ranking(backend) == expected
        assert amem_transport.count("Original note") == 1
    finally:
        for backend in reversed(owned):
            backend.close()


def test_amem_uses_configured_openai_compatible_encoder(tmp_path, monkeypatch, amem_transport):
    from chromadb.utils import embedding_functions
    from memcure.core.errors import IntegrationUnavailable
    seen, options = {}, {}

    class Client:
        embeddings = SimpleNamespace(create=lambda **kwargs: None)

        def with_options(self, **kwargs):
            options.update(kwargs)
            return self

    class Remote:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.client = Client()
        def __call__(self, input):
            return [[1.0, 0.0, 0.0] for _ in input]
        def name(self):
            return "remote-test"
        def is_legacy(self):
            return True
        def embed_query(self, input):
            return self(input)

    monkeypatch.setattr(embedding_functions, "OpenAIEmbeddingFunction", Remote)
    connection = ProviderConnection("openai_compatible", "test-model", None, "unused")
    context = BuildContext(TraceRecorder("remote", None), seeded_random(1), runtime_dir=tmp_path,
                           backbone=SimpleNamespace(connection=lambda: connection))
    params = {"embedding_model": "BAAI/bge-m3", "embedding_base_url": "http://encoder.test/v1"}
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    with pytest.raises(IntegrationUnavailable, match="EMBEDDING_API_KEY"):
        AMemAdapter(ComponentConfig("amem", params=params), context)
    monkeypatch.setenv("EMBEDDING_API_KEY", "secret")
    memory = AMemAdapter(ComponentConfig("amem", params=params), context)
    try:
        assert seen == {"model_name": "BAAI/bge-m3", "api_base": "http://encoder.test/v1",
                        "api_key": "secret", "api_key_env_var": "EMBEDDING_API_KEY"}
        assert options["max_retries"] == 0
        assert memory.checkpoint_description["configuration"]["model_name"] == "BAAI/bge-m3"
        memory.add("Original note")
        assert memory.search("Original", limit=1)
    finally:
        memory.close()
