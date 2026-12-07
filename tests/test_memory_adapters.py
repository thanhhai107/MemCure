from pathlib import Path
from types import SimpleNamespace

import pytest
from test_external_memory_checkpoints import mem0_transport  # noqa: F401

from memcure.core.errors import (
    ConfigurationError,
    IntegrationUnavailable,
)
from memcure.experiment.config import ComponentConfig, load_component_config
from memcure.experiment.runtime import BuildContext, default_registry
from memcure.memory.amem import AMemAdapter
from memcure.memory.mem0 import Mem0Adapter
from memcure.core.trace import TraceRecorder
from memcure.core.utils import seeded_random


@pytest.mark.parametrize("adapter", [Mem0Adapter, AMemAdapter])
def test_a_misspelled_memory_parameter_is_rejected(adapter):
    with pytest.raises(ConfigurationError, match="llm_temprature"):
        adapter(ComponentConfig("memory", params={"llm_temprature": 0.0}))


class MockMem0Client:
    def __init__(self):
        self.store = {}
        self._counter = 0

    def add(self, messages, *, user_id="default_user", metadata=None, infer=True):
        content = messages[0]["content"] if messages else ""
        self._counter += 1
        mid = f"m0_{self._counter}"
        self.store[mid] = {
            "id": mid,
            "memory": content,
            "metadata": dict(metadata or {}),
            "user_id": user_id,
        }
        return {"id": mid}

    def get(self, memory_id):
        return self.store.get(memory_id)

    def update(self, memory_id, text=None, metadata=None, **kwargs):
        if memory_id not in self.store:
            return None
        if text is not None:
            self.store[memory_id]["memory"] = text
        if metadata is not None:
            self.store[memory_id]["metadata"].update(metadata)
        return {"id": memory_id}

    def delete(self, memory_id):
        self.store.pop(memory_id, None)

    def get_all(self, *, filters, **kwargs):
        results = [m for m in self.store.values() if m.get("user_id") == filters["user_id"]]
        return {"results": results}

    def search(self, query, *, filters, top_k=10, **kwargs):
        results = [
            m for m in self.store.values()
            if query.lower() in m["memory"].lower() and m.get("user_id") == filters["user_id"]
        ]
        return {"results": results[:top_k]}


class MockAMemNote:
    def __init__(self, note_id, content, **metadata):
        self.id = note_id
        self.content = content
        self.metadata = metadata
        self.context = metadata.get("context", "General")
        self.keywords = metadata.get("keywords", [])
        self.tags = metadata.get("tags", [])
        self.links = metadata.get("links", [])


class MockAMemClient:
    def __init__(self):
        self.memories = {}
        self._counter = 0

    def add_note(self, content, **metadata):
        self._counter += 1
        nid = f"amem_{self._counter}"
        self.memories[nid] = MockAMemNote(nid, content, **metadata)
        return nid

    def read(self, memory_id):
        return self.memories.get(memory_id)

    def update(self, memory_id, **kwargs):
        if memory_id not in self.memories:
            return False
        note = self.memories[memory_id]
        if "content" in kwargs:
            note.content = kwargs["content"]
        for k, v in kwargs.items():
            if hasattr(note, k):
                setattr(note, k, v)
        return True

    def delete(self, memory_id):
        if memory_id in self.memories:
            del self.memories[memory_id]
            return True
        return False

    def search_agentic(self, query, k=5):
        matched = []
        for nid, note in self.memories.items():
            if query.lower() in note.content.lower():
                matched.append({"id": nid, "content": note.content, "score": 0.1})
        return matched[:k]


def test_mem0_adapter_full_lifecycle():
    client = MockMem0Client()
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))

    assert adapter.capabilities.search is True
    assert adapter.capabilities.delete is True
    assert adapter.capabilities.update is True
    assert adapter.capabilities.list is True
    assert adapter.capabilities.snapshot is True

    rec1 = adapter.add("Alice likes machine learning.", metadata={"topic": "ai"})
    assert rec1.id == "m0_1"
    assert rec1.content == "Alice likes machine learning."
    assert rec1.metadata["topic"] == "ai"
    assert rec1.backend == "mem0"

    rec2 = adapter.add("Bob prefers distributed systems.")
    assert rec2.id == "m0_2"

    listed = adapter.list()
    assert len(listed) == 2
    assert [r.id for r in listed] == ["m0_1", "m0_2"]

    fetched = adapter.get("m0_1")
    assert fetched.content == "Alice likes machine learning."

    with pytest.raises(KeyError):
        adapter.get("nonexistent")

    updated = adapter.update("m0_1", "Alice likes deep reinforcement learning.")
    assert updated.content == "Alice likes deep reinforcement learning."
    assert adapter.get("m0_1").content == "Alice likes deep reinforcement learning."

    with pytest.raises(KeyError):
        adapter.update("nonexistent", "content")

    search_hits = adapter.search("reinforcement")
    assert len(search_hits) == 1
    assert search_hits[0].id == "m0_1"
    assert search_hits[0].content == "Alice likes deep reinforcement learning."

    empty_hits = adapter.search("cryptography")
    assert empty_hits == []

    with pytest.raises(ValueError):
        adapter.search("test", limit=0)

    snap = adapter.snapshot()
    assert len(snap) == 2
    snap[0].metadata["local_flag"] = True
    assert "local_flag" not in adapter.get("m0_1").metadata

    adapter.delete("m0_1")
    assert len(adapter.list()) == 1
    with pytest.raises(KeyError):
        adapter.delete("nonexistent")


def test_amem_adapter_full_lifecycle():
    client = MockAMemClient()
    adapter = AMemAdapter(ComponentConfig("amem", params={"client": client}))

    assert adapter.capabilities.search is True
    assert adapter.capabilities.delete is True
    assert adapter.capabilities.update is True
    assert adapter.capabilities.list is True
    assert adapter.capabilities.snapshot is True

    note1 = adapter.add("Graph neural networks model graph structures.", metadata={"context": "graph_ai"})
    assert note1.id == "amem_1"
    assert note1.content == "Graph neural networks model graph structures."
    assert note1.backend == "amem"

    note2 = adapter.add("Vector embeddings compress high-dimensional tokens.")
    assert note2.id == "amem_2"

    items = adapter.list()
    assert len(items) == 2
    assert [r.id for r in items] == ["amem_1", "amem_2"]

    got = adapter.get("amem_1")
    assert got.content == "Graph neural networks model graph structures."

    with pytest.raises(KeyError):
        adapter.get("nonexistent")

    up = adapter.update("amem_1", "Graph transformers generalize GNNs.")
    assert up.content == "Graph transformers generalize GNNs."
    assert adapter.get("amem_1").content == "Graph transformers generalize GNNs."

    with pytest.raises(KeyError):
        adapter.update("nonexistent", "new")

    s_res = adapter.search("transformers")
    assert len(s_res) == 1
    assert s_res[0].id == "amem_1"

    with pytest.raises(ValueError):
        adapter.search("test", limit=-1)

    snap = adapter.snapshot()
    assert len(snap) == 2
    snap[0].metadata["mod"] = 123
    assert "mod" not in adapter.get("amem_1").metadata

    adapter.delete("amem_2")
    assert len(adapter.list()) == 1
    with pytest.raises(KeyError):
        adapter.delete("nonexistent")


@pytest.mark.parametrize("operation", ["update", "delete"])
@pytest.mark.parametrize("acknowledgement", [False, None, True])
def test_amem_rejects_unconfirmed_or_unpersisted_mutation(monkeypatch, operation, acknowledgement):
    client = MockAMemClient()
    adapter = AMemAdapter(ComponentConfig("amem", params={"client": client}))
    original = adapter.add("Original incident")
    monkeypatch.setattr(client, operation, lambda *args, **kwargs: acknowledgement)
    with pytest.raises(IntegrationUnavailable):
        if operation == "update":
            adapter.update(original.id, "Replacement")
        else:
            adapter.delete(original.id)
    assert adapter.get(original.id).content == original.content


def test_unconfigured_external_adapters_raise_unavailable():
    with pytest.raises((IntegrationUnavailable, ConfigurationError)):
        Mem0Adapter(ComponentConfig("mem0"))

    with pytest.raises(IntegrationUnavailable):
        AMemAdapter(ComponentConfig("amem"))


def test_registry_integration_with_component_configs():
    ctx = BuildContext(TraceRecorder("test", None), seeded_random(42))
    registry = default_registry()

    cfg_mem0 = load_component_config("configs/memory/mem0.yaml")
    assert cfg_mem0.name == "mem0"
    cfg_mem0_injected = ComponentConfig("mem0", params={"client": MockMem0Client()})
    m_backend = registry.build("memory", cfg_mem0_injected, ctx)
    assert m_backend.capabilities.search is True

    cfg_amem = load_component_config("configs/memory/amem.yaml")
    assert cfg_amem.name == "amem"
    cfg_amem_injected = ComponentConfig("amem", params={"client": MockAMemClient()})
    a_backend = registry.build("memory", cfg_amem_injected, ctx)
    assert a_backend.capabilities.search is True


def test_mem0_upstream_uses_configured_backbone_embedding_and_isolated_store(tmp_path, monkeypatch):
    captured = []

    class Upstream:
        @staticmethod
        def from_config(config):
            captured.append(config)
            return SimpleNamespace(embedding_model=SimpleNamespace(_pass_dimensions_to_api=True), llm="extractor")

    guarded = []
    monkeypatch.setattr("memcure.memory.mem0.mem0", object())
    monkeypatch.setattr("memcure.memory.mem0.Memory", Upstream)
    monkeypatch.setattr("memcure.memory.mem0.guard_extraction_transport",
                        lambda llm, **kwargs: guarded.append((llm, kwargs)))
    monkeypatch.setenv("EMBEDDING_API_KEY", "embedding-secret")
    connection = SimpleNamespace(model="chat-model", base_url="https://chat.example/v1",
                                 api_key="chat-secret")
    context = BuildContext(TraceRecorder("test", None), seeded_random(42),
                           backbone=SimpleNamespace(connection=lambda: connection),
                           runtime_dir=tmp_path / "case-a", agent_name="react")
    config = load_component_config(Path("configs/memory/mem0.yaml"))
    adapter = Mem0Adapter(config, context)
    assert captured == []
    assert adapter._client is not None
    assert captured[0]["llm"]["config"]["model"] == "chat-model"
    assert captured[0]["llm"]["config"]["openai_base_url"] == connection.base_url
    assert captured[0]["embedder"]["config"]["model"] == "BAAI/bge-m3"
    assert captured[0]["embedder"]["config"]["api_key"] == "embedding-secret"
    assert captured[0]["vector_store"]["config"]["path"] == str((tmp_path / "case-a" / "mem0_qdrant").resolve())
    assert captured[0]["history_db_path"] == str((tmp_path / "case-a" / "mem0_history.db").resolve())
    assert adapter._client.embedding_model._pass_dimensions_to_api is False
    assert guarded == [("extractor", {"timeout": 60, "thinking": None, "retries": 8})]

    monkeypatch.delenv("EMBEDDING_API_KEY")
    with pytest.raises(ConfigurationError, match="EMBEDDING_API_KEY"):
        Mem0Adapter(config, context)


def test_mem0_add_uses_nested_upstream_result_id():
    client = MockMem0Client()
    original_add = client.add

    def nested_add(*args, **kwargs):
        return {"results": [original_add(*args, **kwargs)]}

    client.add = nested_add
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))
    record = adapter.add("orchid fact")
    assert record.id == "m0_1"
    assert adapter.get(record.id).content == "orchid fact"


def test_mem0_add_rejects_missing_upstream_id():
    client = MockMem0Client()
    client.add = lambda *args, **kwargs: {"results": []}
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))
    with pytest.raises(IntegrationUnavailable, match="persistent record ID"):
        adapter.add("orchid fact")


@pytest.mark.parametrize("backend", ["mem0", "amem"])
@pytest.mark.parametrize("identifier", [None, "", False])
def test_external_add_rejects_invalid_persistent_id(backend, identifier):
    if backend == "mem0":
        client = SimpleNamespace(add=lambda *args, **kwargs: {"id": identifier})
        adapter = Mem0Adapter(ComponentConfig(backend, params={"client": client}))
    else:
        client = SimpleNamespace(add_note=lambda *args, **kwargs: identifier)
        adapter = AMemAdapter(ComponentConfig(backend, params={"client": client}))
    with pytest.raises(IntegrationUnavailable, match="persistent record ID"):
        adapter.add("Must not fabricate persistence")


@pytest.mark.parametrize("operation", ["get", "update", "delete"])
def test_mem0_rejects_foreign_user_id_before_mutation(operation):
    client = MockMem0Client()
    owner = Mem0Adapter(ComponentConfig("mem0", params={"client": client, "user_id": "owner"}))
    other = Mem0Adapter(ComponentConfig("mem0", params={"client": client, "user_id": "other"}))
    record = owner.add("Private source memory")
    with pytest.raises(KeyError):
        if operation == "update":
            other.update(record.id, "Foreign overwrite")
        else:
            getattr(other, operation)(record.id)
    assert owner.get(record.id).content == record.content


@pytest.mark.parametrize("operation", ["update", "delete"])
def test_mem0_rejects_unpersisted_mutation(monkeypatch, operation):
    client = MockMem0Client()
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))
    original = adapter.add("Original memory", metadata={"tag": "source"})
    monkeypatch.setattr(client, operation, lambda *args, **kwargs: {"message": "success"})
    with pytest.raises(IntegrationUnavailable):
        if operation == "update":
            adapter.update(original.id, "Replacement")
        else:
            adapter.delete(original.id)
    assert adapter.get(original.id).content == original.content


@pytest.mark.parametrize("backend,operation", [
    ("mem0", "list"), ("mem0", "search"), ("amem", "search"),
])
def test_external_observations_reject_malformed_response(backend, operation):
    client = SimpleNamespace(get_all=lambda **kwargs: {"error": "unavailable"},
                             search=lambda *args, **kwargs: {"error": "unavailable"},
                             search_agentic=lambda *args, **kwargs: {"error": "unavailable"})
    cls = {"mem0": Mem0Adapter, "amem": AMemAdapter}[backend]
    adapter = cls(ComponentConfig(backend, params={"client": client}))
    with pytest.raises(IntegrationUnavailable):
        getattr(adapter, operation)(*([] if operation == "list" else ["query"]))


@pytest.mark.parametrize("operation", ["list", "search"])
def test_mem0_rejects_unscoped_observation_record(operation):
    row = {"id": "private", "memory": "Foreign memory", "user_id": "other"}
    client = SimpleNamespace(get_all=lambda **kwargs: {"results": [row]},
                             search=lambda *args, **kwargs: {"results": [row]})
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))
    with pytest.raises(IntegrationUnavailable, match="user scope"):
        getattr(adapter, operation)(*([] if operation == "list" else ["query"]))


def test_mem0_add_returns_persisted_inferred_content_and_rejects_ghost_id(monkeypatch):
    client = MockMem0Client()
    original_add = client.add
    def inferred(*args, **kwargs):
        result = original_add(*args, **kwargs)
        client.store[result["id"]]["memory"] = "Actual inferred fact"
        return result
    monkeypatch.setattr(client, "add", inferred)
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))
    assert adapter.add("Raw exchange").content == "Actual inferred fact"
    monkeypatch.setattr(client, "add", lambda *args, **kwargs: {"id": "ghost"})
    with pytest.raises(IntegrationUnavailable, match="persisted record"):
        adapter.add("Not persisted")


@pytest.mark.parametrize("operation", ["list", "search"])
@pytest.mark.parametrize("identifier", [None, "", False])
def test_observation_rejects_invalid_persistent_id(operation, identifier):
    client = SimpleNamespace(
        memories={identifier: MockAMemNote(identifier, "Matching query")},
        search_agentic=lambda *args, **kwargs: [{"id": identifier, "content": "Matching query"}])
    adapter = AMemAdapter(ComponentConfig("amem", params={"client": client}))
    with pytest.raises(IntegrationUnavailable, match="persistent record ID"):
        if operation == "list":
            adapter.list()
        else:
            adapter.search("Matching query")


def test_mem0_real_local_history_is_isolated_and_survives_reopen(monkeypatch, tmp_path, mem0_transport):
    upstream = pytest.importorskip("mem0.memory.main")
    from memcure.core.llm import ProviderConnection

    original = upstream.Memory.from_config
    def sandboxed(config):
        config = dict(config)
        config.setdefault("history_db_path", str(tmp_path / "shared.db"))
        return original(config)
    monkeypatch.setattr(upstream.Memory, "from_config", sandboxed)
    monkeypatch.setenv("EMBEDDING_API_KEY", "unused")
    connection = ProviderConnection("openai_compatible", "unused", "https://example.test/v1", "unused")
    config = ComponentConfig("mem0", params={"embedding_model": "unused", "embedding_dim": 3, "infer": True})
    def build(name):
        return Mem0Adapter(config, SimpleNamespace(runtime_dir=tmp_path / name, trace=None,
            backbone=SimpleNamespace(connection=lambda: connection)))
    source, clean = build("source"), build("clean")
    try:
        record = source.add("Synthetic history isolation marker")
        assert source._client.history(record.id)
        assert clean._client.history(record.id) == []
        assert clean.list() == []
        source.close()
        source = build("source")
        assert source._client.history(record.id)
        source.update(record.id, "Updated synthetic history marker")
        assert len(source._client.history(record.id)) == 2
        assert clean._client.history(record.id) == []
    finally:
        source.close()
        clean.close()


def test_mem0_raw_config_cannot_override_runtime_owned_storage(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("memcure.memory.mem0.Memory", SimpleNamespace(from_config=lambda config: calls.append(config)))
    context = SimpleNamespace(runtime_dir=tmp_path, trace=None)
    with pytest.raises(ConfigurationError, match="runtime-owned storage"):
        Mem0Adapter(ComponentConfig("mem0", params={"config": {"history_db_path": "shared.db"}}), context)
    assert calls == []


def test_mem0_guard_sees_debug_entity_failures_and_failed_entity_embeddings():
    import logging

    from memcure.core.errors import IntegrationUnavailable
    from memcure.memory.mem0 import _noted_embed, surface_hidden_failures
    with pytest.raises(IntegrationUnavailable, match="Entity update failed"):
        with surface_hidden_failures("add"):
            logging.getLogger("mem0.memory.main").debug("Entity update failed for 'x': timeout")

    def failing(*_args):
        raise TimeoutError("504")

    with pytest.raises(IntegrationUnavailable, match="Failed to embed entity text"):
        with surface_hidden_failures("add"):
            try:
                _noted_embed(failing)("entity", "add")
            except TimeoutError:
                pass


@pytest.mark.parametrize(("logger", "message"), [
    ("mem0.memory.main", "Exact entity lookup failed, falling back to semantic dedup: timeout"),
    ("mem0.vector_stores.qdrant", "BM25 encoding failed: model missing"),
    ("mem0.vector_stores.qdrant", "BM25 keyword search failed: timeout"),
    ("mem0.memory.main", "Entity delete failed for id=e1: timeout"),
    ("mem0.memory.main", "Entity cleanup error: timeout"),
    ("mem0.memory.main", "Entity link failed for 'x': timeout")])
def test_mem0_guard_stops_on_swallowed_entity_and_bm25_failures(logger, message):
    import logging

    from memcure.core.errors import IntegrationUnavailable
    from memcure.memory.mem0 import surface_hidden_failures
    with pytest.raises(IntegrationUnavailable):
        with surface_hidden_failures("delete"):
            logging.getLogger(logger).debug(message)


def test_mem0_guard_ignores_failures_logged_by_another_thread():
    import logging
    import threading

    from memcure.memory.mem0 import surface_hidden_failures
    other = threading.Thread(target=logging.getLogger("mem0.memory.main").warning,
                             args=("Failed to insert memory: another operation's failure",))
    with surface_hidden_failures("search"):
        other.start()
        other.join()


def test_mem0_guard_survives_other_threads_entering_and_leaving_it():
    """A thread leaving its guard must not hide a record another thread is logging."""
    import logging
    import threading

    from memcure.core.errors import IntegrationUnavailable
    from memcure.memory.mem0 import surface_hidden_failures
    entered, logged = threading.Event(), threading.Event()

    def other():
        with surface_hidden_failures("search"):
            entered.set()
            logged.wait(5)
    worker = threading.Thread(target=other)
    worker.start()
    entered.wait(5)
    with pytest.raises(IntegrationUnavailable, match="Failed to insert memory"):
        with surface_hidden_failures("add"):
            logging.getLogger("mem0.memory.main").error("Failed to insert memory m1: lost")
            logged.set()
            worker.join(5)
    assert len([handler for handler in logging.getLogger("mem0").handlers
                if type(handler).__name__ == "_HiddenFailures"]) == 1


def test_mem0_guard_sees_store_and_spacy_degradation(monkeypatch):
    """Qdrant's BM25 loader and the spaCy loader log outside mem0.memory.main, then degrade."""
    import logging
    import sys
    import types

    from memcure.core.errors import IntegrationUnavailable
    from memcure.memory.mem0 import surface_hidden_failures
    with pytest.raises(IntegrationUnavailable, match="BM25"):
        with surface_hidden_failures("search"):
            logging.getLogger("mem0.vector_stores.qdrant").warning("Failed to load BM25 encoder: offline")
    monkeypatch.setitem(sys.modules, "mem0.utils.spacy_models",
                        types.SimpleNamespace(_load_failed_full=False, _load_failed_lemma=True))
    with pytest.raises(IntegrationUnavailable, match="spaCy"):
        with surface_hidden_failures("search"):
            pass


def test_a_mem0_fact_is_deleted_with_every_fact_of_its_write():
    """infer: true splits one poisoned write into several facts; deleting only the retrieved
    one would leave its siblings to carry the attack."""
    from memcure.memory.access.deletion import deletion_units
    client = MockMem0Client()
    original_add = client.add

    def two_facts(messages, **kwargs):
        text = messages[0]["content"]
        return {"results": [original_add([{"role": "user", "content": text + " (1)"}], **kwargs),
                            original_add([{"role": "user", "content": text + " (2)"}], **kwargs)]}

    client.add = two_facts
    adapter = Mem0Adapter(ComponentConfig("mem0", params={"client": client}))
    first, second = adapter.ingest("poisoned turn")
    other, _ = adapter.ingest("benign turn")
    assert first.metadata["write_id"] == second.metadata["write_id"] != other.metadata["write_id"]
    assert deletion_units(adapter, [second.id]) == (first.id, second.id)

