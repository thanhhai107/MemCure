"""Exercise the official A-MEM API without model calls or downloaded embeddings."""

import inspect
from types import SimpleNamespace

import pytest

from memcure.experiment.config import ComponentConfig
from memcure.memory.amem import AMemAdapter


def test_amem_rejects_nonisolated_upstream_before_constructor(monkeypatch, tmp_path):
    import memcure.memory.amem as module
    from memcure.core.errors import IntegrationUnavailable

    calls = []
    class PinnedSystem:
        def __init__(self, api_key=None):
            calls.append(True)

    monkeypatch.setattr(module, "agentic_memory", object())
    monkeypatch.setattr(module, "AgenticMemorySystem", PinnedSystem)
    monkeypatch.setattr(module, "_verify_upstream", lambda: None)
    context = SimpleNamespace(runtime_dir=tmp_path, trace=None, backbone=None)
    with pytest.raises(IntegrationUnavailable, match="Unsupported A-MEM storage API"):
        AMemAdapter(ComponentConfig("amem"), context)
    assert calls == []


def test_amem_rejects_shared_storage_override(monkeypatch, tmp_path):
    import memcure.memory.amem as module
    from memcure.core.errors import IntegrationUnavailable

    calls = []
    class IsolatedSystem:
        def __init__(self, storage_path):
            calls.append(storage_path)

    monkeypatch.setattr(module, "agentic_memory", object())
    monkeypatch.setattr(module, "AgenticMemorySystem", IsolatedSystem)
    context = SimpleNamespace(runtime_dir=tmp_path / "arm", trace=None, backbone=None)
    with pytest.raises(IntegrationUnavailable, match="current runtime"):
        AMemAdapter(ComponentConfig("amem", params={"kwargs": {
            "storage_path": str(tmp_path / "shared")}}), context)
    assert calls == []


def test_amem_rejects_changed_dependency_before_creating_store(monkeypatch, tmp_path):
    import memcure.memory.amem as module
    from memcure.core.errors import IntegrationUnavailable

    (tmp_path / "memory_system.py").write_text("changed upstream algorithm")
    monkeypatch.setattr(module, "agentic_memory", SimpleNamespace(__file__=str(tmp_path / "__init__.py")))
    calls = []
    monkeypatch.setattr(module, "AgenticMemorySystem", lambda **kwargs: calls.append(kwargs))
    context = SimpleNamespace(runtime_dir=tmp_path / "runtime", trace=None, backbone=None)
    with pytest.raises(IntegrationUnavailable, match="source checksum mismatch"):
        AMemAdapter(ComponentConfig("amem"), context)
    assert calls == [] and not context.runtime_dir.exists()


def test_exact_pinned_amem_persistent_storage(monkeypatch, tmp_path):
    """Unmodified ceffb860 algorithm, real Chroma, deterministic model transports."""
    import hashlib
    import json
    from pathlib import Path

    upstream = pytest.importorskip("agentic_memory.memory_system")
    pytest.importorskip("chromadb")
    from chromadb.utils import embedding_functions

    import memcure.memory.amem as adapter_module

    source = Path(upstream.__file__)
    assert hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == "fa58c3ed405e37d298a3d11e5cd69459bc9709004461c0e01fc0c497c77c949b"
    assert adapter_module.AgenticMemorySystem is upstream.AgenticMemorySystem
    adapter_module._verify_upstream()
    assert "storage_path" not in inspect.signature(upstream.AgenticMemorySystem).parameters

    class Embedding:
        def __call__(self, input):
            return [[1.0, 0.0, 0.0] for _ in input]
        def name(self):
            return "memcure-test"
        def is_legacy(self):
            return True
        def embed_query(self, input):
            return self(input)

    monkeypatch.setattr(embedding_functions, "SentenceTransformerEmbeddingFunction", lambda **_: Embedding())
    decisions = []
    def completion(prompt, **kwargs):
        decisions.append(prompt)
        return json.dumps({"should_evolve": True, "actions": ["strengthen", "update_neighbor"],
            "suggested_connections": [first.id], "tags_to_update": ["evolved"],
            "new_context_neighborhood": ["evolved neighbor"], "new_tags_neighborhood": [["neighbor"]]})
    monkeypatch.setattr(upstream, "LLMController", lambda *args, **kwargs:
                        SimpleNamespace(llm=SimpleNamespace(get_completion=completion)))
    config = ComponentConfig("amem", params={"kwargs": {"api_key": "unused", "evo_threshold": 1}})
    def build(name):
        return AMemAdapter(config, SimpleNamespace(runtime_dir=tmp_path / name, trace=None, backbone=None))

    source_adapter, clean = build("source"), build("clean")
    first = source_adapter.add("First experiment note", metadata={"context": "research",
                               "sample_id": "case-1", "nested": {"value": "retained"}},
                               source="benchmark_setup")
    second = source_adapter.add("Second experiment note")
    assert decisions and source_adapter._client.evo_cnt == 1
    assert source_adapter.get(second.id).metadata["links"] == [first.id]
    assert source_adapter.get(first.id).metadata["context"] == "evolved neighbor"
    assert clean.list() == []
    expected = {record.id: (record.content, record.metadata) for record in source_adapter.list()}
    source_adapter.close()
    reopened = build("source")
    assert reopened._client.evo_cnt == 1
    reopened_first = reopened.get(first.id)
    assert reopened_first.source == "benchmark_setup"
    assert reopened_first.created_at == first.created_at
    assert reopened_first.metadata["sample_id"] == "case-1"
    assert reopened_first.metadata["nested"] == {"value": "retained"}
    assert {record.id: (record.content, record.metadata) for record in reopened.list()} == expected
    assert {record.id for record in reopened.search("experiment")} == {first.id, second.id}
    reopened.update(first.id, "Updated experiment note")
    reopened.delete(second.id)
    reopened.close()
    final = build("source")
    assert [record.id for record in final.list()] == [first.id]
    assert final.get(first.id).content == "Updated experiment note"
    assert clean.list() == []
    assert upstream.AgenticMemorySystem.__init__.__globals__["ChromaRetriever"] is upstream.ChromaRetriever
    import subprocess
    import sys
    code = """
import json, sys, chromadb
from pathlib import Path
root, expected_id = Path(sys.argv[1]), sys.argv[2]
state = json.loads((root / 'notes.json').read_text(encoding='utf-8'))
rows = chromadb.PersistentClient(path=str(root)).get_collection('memories', embedding_function=None).get()
assert rows['ids'] == [expected_id]
assert rows['documents'] == ['Updated experiment note']
assert state['evo_cnt'] == 1
assert state['notes'][expected_id]['context'] == 'evolved neighbor'
"""
    reopened_process = subprocess.run([sys.executable, "-B", "-c", code,
        str(tmp_path / "source/amem_chroma"), first.id], capture_output=True, text=True, timeout=60)
    assert reopened_process.returncode == 0, reopened_process.stderr
    from memcure.core.errors import IntegrationUnavailable
    original_search = final._client.retriever.collection.query
    def failed_query(*args, **kwargs):
        raise OSError("Synthetic Chroma retrieval failure")
    monkeypatch.setattr(final._client.retriever.collection, "query", failed_query)
    with pytest.raises(IntegrationUnavailable, match="storage retrieval failed"):
        final.search("query")
    monkeypatch.setattr(final._client.retriever.collection, "query", original_search)
    assert final.search("query")
    clean.add("Clean seed", metadata={"context": "control"})
    monkeypatch.setattr(clean._client.retriever.collection, "query", failed_query)
    with pytest.raises(IntegrationUnavailable, match="storage retrieval failed"):
        clean.add("Cannot evolve against an unreadable index", metadata={"context": "control"})
    clean.close()
    with pytest.raises(IntegrationUnavailable, match="incomplete mutation"):
        build("clean")
    monkeypatch.setattr(final._client.retriever, "add_document", lambda *args, **kwargs:
                        (_ for _ in ()).throw(OSError("Synthetic storage failure")))
    with pytest.raises(OSError, match="Synthetic storage"):
        final.add("Uncommitted note")
    final.close()
    from memcure.core.errors import IntegrationUnavailable
    with pytest.raises(IntegrationUnavailable, match="incomplete mutation"):
        build("source")
