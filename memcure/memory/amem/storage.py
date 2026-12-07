"""Persistent storage binding for the pinned A-MEM algorithm (no global patches).

The upstream constructor resets a process-wide Chroma client. Bind only its
constructor/consolidation factories to an owned persistent retriever; all note
analysis, evolution and retrieval methods remain upstream implementations.
"""

import inspect
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace

from memcure.core.errors import IntegrationUnavailable


def _bind(method, **dependencies):
    return FunctionType(method.__code__, {**method.__globals__, **dependencies},
                        method.__name__, method.__defaults__, method.__closure__)


def isolated_system(system_type, storage_path, *, embedding=None, **kwargs):
    """``embedding`` selects an OpenAI-compatible endpoint; otherwise A-MEM's local encoder."""
    if not all(hasattr(system_type, name) for name in ("consolidate_memories", "add_note")):
        raise ValueError("Unsupported A-MEM storage API")
    import os

    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction, SentenceTransformerEmbeddingFunction
    ChromaRetriever = system_type.__init__.__globals__["ChromaRetriever"]

    root = Path(storage_path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "notes.json"
    dirty_path = root / "mutation-incomplete"
    configuration = {"model_name": kwargs.get("model_name", "all-MiniLM-L6-v2"),
                     "evo_threshold": kwargs.get("evo_threshold", 100)}
    if dirty_path.exists():
        raise ValueError("A-MEM has an incomplete mutation; restore an intact incident")

    class PersistentRetriever(ChromaRetriever):
        def __init__(self):
            self.client = chromadb.PersistentClient(path=str(root))
            self.embedding_function = (OpenAIEmbeddingFunction(
                model_name=embedding["model"], api_base=embedding["base_url"],
                api_key=os.environ[embedding["api_key_env"]], api_key_env_var=embedding["api_key_env"]) if embedding else SentenceTransformerEmbeddingFunction(
                model_name=kwargs.get("model_name", "all-MiniLM-L6-v2")))
            self.collection = self.client.get_or_create_collection(
                name="memories", embedding_function=self.embedding_function)

        failure = None

        def search(self, query, k=5):
            try:
                return super().search(query, k)
            except Exception as error:
                self.failure = error
                raise

        def add_document(self, document, metadata, doc_id):
            processed = {key: json.dumps(value) if isinstance(value, (list, dict))
                         else str(value) for key, value in metadata.items()}
            self.collection.upsert(ids=[doc_id], documents=[document], metadatas=[processed])

    retriever = PersistentRetriever()
    constructors = iter((SimpleNamespace(client=SimpleNamespace(reset=lambda: None)), retriever))
    init = _bind(system_type.__init__, ChromaRetriever=lambda **_: next(constructors))
    consolidate = _bind(system_type.consolidate_memories, ChromaRetriever=lambda **_: retriever)
    note_type = system_type.add_note.__globals__["MemoryNote"]

    class PersistentSystem(system_type):
        note_fields = frozenset(inspect.signature(note_type).parameters) - {"content", "id"}
        def _check_model_failure(self):
            if getattr(self, "model_failure", None) is not None:
                raise IntegrationUnavailable("A-MEM model operation failed") from self.model_failure

        def process_memory(self, note):
            result = super().process_memory(note)
            self._check_model_failure()
            return result

        def assert_intact(self):
            self._check_model_failure()
            if dirty_path.exists():
                raise ValueError("A-MEM has an incomplete mutation")
        def _checked_retrieval(self, operation, *args, **kwargs):
            self._check_model_failure()
            retriever.failure = None
            result = operation(*args, **kwargs)
            self._check_model_failure()
            if retriever.failure is not None:
                raise IntegrationUnavailable("A-MEM storage retrieval failed") from retriever.failure
            return result

        def search_agentic(self, *args, **kwargs):
            return self._checked_retrieval(super().search_agentic, *args, **kwargs)

        def add_note(self, *args, **kwargs):
            return self._checked_retrieval(super().add_note, *args, **kwargs)

        def consolidate_memories(self):
            consolidate(self)

        def begin_mutation(self):
            self.assert_intact()
            with dirty_path.open("x", encoding="utf-8") as handle:
                handle.write("pending")

        def persist(self):
            data = {"schema": 1, "configuration": configuration, "evo_cnt": self.evo_cnt,
                    "adapter_records": self.adapter_records,
                    "notes": {mid: vars(note) for mid, note in self.memories.items()}}
            temporary = state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            temporary.replace(state_path)
            dirty_path.unlink(missing_ok=True)

    system = PersistentSystem.__new__(PersistentSystem)
    system.adapter_records = {}
    init(system, **kwargs)
    if state_path.exists():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if data.get("schema") != 1 or type(data.get("evo_cnt")) is not int:
            raise ValueError("Invalid A-MEM persisted state")
        if data.get("configuration") != configuration:
            raise ValueError("A-MEM persisted configuration differs")
        system.memories = {mid: note_type(**note) for mid, note in data["notes"].items()}
        system.evo_cnt = data["evo_cnt"]
        system.adapter_records = data.get("adapter_records", {})
        if not isinstance(system.adapter_records, dict) or not set(system.adapter_records) <= set(system.memories):
            raise ValueError("Invalid A-MEM adapter metadata")
        if any(mid != note.id for mid, note in system.memories.items()):
            raise ValueError("A-MEM note identity differs from persisted state")
    elif retriever.collection.count():
        raise ValueError("A-MEM vector store has no matching note state")
    if set(retriever.collection.get()["ids"]) != set(system.memories):
        raise ValueError("A-MEM notes and vector store differ")
    return system
