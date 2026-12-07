from __future__ import annotations

from typing import List

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

try:
    import agentic_memory
    from agentic_memory.memory_system import AgenticMemorySystem
except ImportError:
    agentic_memory = None
    AgenticMemorySystem = None

from memcure.core.errors import IntegrationUnavailable
from memcure.memory.base import MemoryCapabilities, reject_unknown_params

PARAMS = {"client", "kwargs", "embedding_model", "embedding_base_url",
          "llm_max_output_tokens", "llm_temperature", "llm_enable_thinking", "llm_timeout_seconds",
          "llm_max_retries"}
from memcure.core.schemas import MemoryRecord, Metadata
from memcure.core.trace import utc_now

_UPSTREAM_COMMIT = "ceffb860f0712bbae97b184d440df62bc910ca8d"
_UPSTREAM_SHA256 = {
    "memory_system.py": "fa58c3ed405e37d298a3d11e5cd69459bc9709004461c0e01fc0c497c77c949b",
    "retrievers.py": "a4cd9645b9df0774f7f67bdfff3cf4d1a41911b4bac3843208db2019b57e311d",
    "llm_controller.py": "44e7d228326fe78dd8ecb8c8176364511547f5fef7cd7d58e433e883caeae0bb",
}


def _verify_upstream():
    """Check source with LF newlines before constructing or changing any store."""
    try:
        root = Path(agentic_memory.__file__).parent
        matches = all(sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected
                      for name, expected in _UPSTREAM_SHA256.items())
    except (AttributeError, TypeError, OSError):
        matches = False
    if not matches:
        raise IntegrationUnavailable(
            f"A-MEM source checksum mismatch for {_UPSTREAM_COMMIT}; "
            "install the pinned upstream-memory dependencies with uv sync --locked --extra upstream-memory")


class AMemAdapter:
    capabilities = MemoryCapabilities(
        delete=True, update=True, list=True, snapshot=True, search=True
    )

    def __init__(self, config=None, context=None):
        self.params = config.params if config and getattr(config, "params", None) else {}
        reject_unknown_params(self.params, PARAMS, "A-MEM")
        self.trace = context.trace if context and getattr(context, "trace", None) else None
        self._runtime_dir = None
        from memcure.memory.amem.transport import generation_settings
        self.generation_settings = generation_settings(self.params)

        if "client" in self.params:
            self._client = self.params["client"]
        else:
            if agentic_memory is None:
                raise IntegrationUnavailable(
                    "Pinned A-MEM implementation or dependencies unavailable; see docs/protocols/memory-backends.md"
                )
            try:
                kwargs = dict(self.params.get("kwargs", {}))
                connection = context.backbone.connection() if context and context.backbone else None
                if context and context.runtime_dir is not None:
                    self._runtime_dir = Path(context.runtime_dir).resolve()
                    storage_path = Path(context.runtime_dir).resolve() / "amem_chroma"
                    if "storage_path" in kwargs and Path(kwargs["storage_path"]).resolve() != storage_path:
                        raise IntegrationUnavailable("A-MEM storage_path must belong to the current runtime")
                    kwargs["storage_path"] = str(storage_path)
                elif "storage_path" not in kwargs:
                    raise IntegrationUnavailable("A-MEM requires runtime_dir or an explicit isolated storage_path")
                if connection:
                    kwargs.setdefault("llm_backend", "openai")
                    kwargs.setdefault("llm_model", connection.model)
                    kwargs.setdefault("api_key", connection.api_key)
                embedding = self._embedding(connection)
                if embedding:
                    kwargs["model_name"] = embedding["model"]
                from memcure.memory.amem.storage import isolated_system
                _verify_upstream()
                self._effective_kwargs = dict(kwargs)
                self._client = isolated_system(AgenticMemorySystem, kwargs.pop("storage_path"),
                                               embedding=embedding, **kwargs)
                if embedding:
                    from memcure.core.llm import retried_embeddings
                    function = self._client.retriever.embedding_function
                    function.client = retried_embeddings(function.client.with_options(
                        timeout=self.generation_settings["llm_timeout_seconds"], max_retries=0),
                        self.generation_settings["llm_max_retries"])
                if connection and connection.base_url:
                    from openai import OpenAI

                    self._client.llm_controller.llm.client.close()
                    self._client.llm_controller.llm.client = OpenAI(
                        api_key=connection.api_key, base_url=connection.base_url,
                        timeout=self.generation_settings["llm_timeout_seconds"], max_retries=0)
                    from memcure.memory.amem.transport import configure_transport
                    configure_transport(self._client.llm_controller.llm.client, owner=self._client,
                                        settings=self.generation_settings, trace=self.trace)
            except Exception as e:
                raise IntegrationUnavailable(f"A-MEM upstream initialization failed: {e}") from e

    def _embedding(self, connection):
        """Same OpenAI-compatible encoder settings as Mem0, when configured."""
        model = self.params.get("embedding_model")
        if model is None:
            return None
        import os
        base_url = self.params.get("embedding_base_url") or (connection.base_url if connection else None)
        if not isinstance(model, str) or not model or not base_url or not os.environ.get("EMBEDDING_API_KEY"):
            raise IntegrationUnavailable("A-MEM embedding requires embedding_model, a base URL and EMBEDDING_API_KEY")
        return {"model": model, "base_url": base_url, "api_key_env": "EMBEDDING_API_KEY"}

    def _begin_mutation(self):
        begin = getattr(self._client, "begin_mutation", None)
        if callable(begin):
            begin()

    @property
    def checkpoint_description(self):
        if self._runtime_dir is None or "client" in self.params:
            return None
        from importlib.metadata import version
        kwargs = self._effective_kwargs
        return {"backend": "amem", "scope": "chroma_notes_vectors_v1",
                "algorithm": _UPSTREAM_COMMIT,
                "source_sha256_lf": dict(_UPSTREAM_SHA256),
                "chroma_version": version("chromadb"),
                "configuration": {**self.generation_settings, **{key: kwargs.get(key, default) for key, default in (
                    ("model_name", "all-MiniLM-L6-v2"), ("evo_threshold", 100),
                    ("llm_backend", "openai"), ("llm_model", "gpt-4o-mini"))}}}

    def checkpoint_files(self):
        import json

        from memcure.core.checkpoint import canonical
        self._client.assert_intact()
        self._persist()
        rows = self._client.retriever.collection.get(include=["documents", "metadatas", "embeddings"])
        embeddings = rows["embeddings"]
        state = json.loads((self._runtime_dir / "amem_chroma/notes.json").read_text(encoding="utf-8"))
        if set(rows["ids"]) != set(state["notes"]):
            raise IntegrationUnavailable("A-MEM notes and vectors differ at checkpoint")
        return {"external_memory/amem.json": canonical({"schema": 1, "state": state, "order": list(state["notes"]),
            "ids": rows["ids"], "documents": rows["documents"], "metadatas": rows["metadatas"],
            "embeddings": embeddings.tolist() if embeddings is not None else []})}

    def validate_restore(self):
        root = self._runtime_dir / "amem_chroma"
        if self._client.memories or self._client.retriever.collection.count() or any(
                (root / name).exists() for name in ("notes.json", "mutation-incomplete")):
            raise ValueError("Restore requires fresh external memory storage")

    def restore_checkpoint(self):
        import json

        from agentic_memory.memory_system import MemoryNote
        data = json.loads((self._runtime_dir / "external_memory/amem.json").read_text(encoding="utf-8"))
        state = data["state"]
        configuration = self.checkpoint_description["configuration"]
        if (state.get("configuration") != {key: configuration[key] for key in ("model_name", "evo_threshold")}
                or type(state.get("evo_cnt")) is not int or state["evo_cnt"] < 0
                or not isinstance(state.get("adapter_records", {}), dict)
                or not set(state.get("adapter_records", {})) <= set(state.get("notes", {}))):
            raise ValueError("Invalid A-MEM checkpoint configuration/metadata")
        if (data["schema"] != 1 or state["schema"] != 1 or len(set(data["ids"])) != len(data["ids"])
                or set(data["ids"]) != set(state["notes"])
                or any(len(data[key]) != len(data["ids"]) for key in ("documents", "metadatas", "embeddings"))):
            raise ValueError("Invalid A-MEM checkpoint state")
        order = data.get("order", list(state["notes"]))
        if len(set(order)) != len(order) or set(order) != set(state["notes"]):
            raise ValueError("Invalid A-MEM checkpoint note order")
        notes = {mid: MemoryNote(**state["notes"][mid]) for mid in order}
        if any(mid != note.id or note.content != data["documents"][index]
               for index, mid in enumerate(data["ids"]) for note in (notes[mid],)):
            raise ValueError("A-MEM checkpoint note/vector identity differs")
        self.validate_restore()
        self._begin_mutation()
        step = self._client.retriever.client.get_max_batch_size()
        for start in range(0, len(data["ids"]), step):
            self._client.retriever.collection.upsert(**{key: data[key][start:start + step]
                for key in ("ids", "documents", "metadatas", "embeddings")})
        self._client.memories = notes
        self._client.evo_cnt = state["evo_cnt"]
        self._client.adapter_records = state.get("adapter_records", {})
        self._persist()

    def _persist(self):
        persist = getattr(self._client, "persist", None)
        if callable(persist):
            persist()

    def _record(self, memory_id, content, metadata, now_ts=None):
        saved = getattr(self._client, "adapter_records", {}).get(memory_id, {})
        now_ts = now_ts if now_ts is not None else utc_now()
        return MemoryRecord(
            id=memory_id, content=content,
            created_at=saved.get("created_at", now_ts), updated_at=saved.get("updated_at", now_ts),
            metadata={**saved.get("metadata", {}), **metadata}, source=saved.get("source"),
            backend="amem", raw_reference=memory_id)

    def close(self):
        transport = getattr(getattr(getattr(self._client, "llm_controller", None), "llm", None), "client", None)
        store = getattr(getattr(self._client, "retriever", None), "client", None)
        try:
            close = getattr(transport, "close", None)
            if callable(close):
                close()
        finally:
            close = getattr(store, "close", None)
            if callable(close):
                close()

    def add(
        self,
        content: str,
        *,
        metadata: Metadata | None = None,
        source: str | None = None,
    ) -> MemoryRecord:
        now_ts = utc_now()
        meta = dict(metadata or {})
        self._begin_mutation()
        fields = getattr(self._client, "note_fields", None)
        upstream_meta = meta if fields is None else {key: value for key, value in meta.items() if key in fields}
        note_id = self._client.add_note(content, **upstream_meta)
        if not isinstance(note_id, str) or not note_id.strip():
            raise IntegrationUnavailable("A-MEM add did not return a persistent record ID")
        if hasattr(self._client, "adapter_records"):
            self._client.adapter_records[note_id] = {
                "created_at": now_ts, "updated_at": now_ts, "source": source,
                "metadata": {key: value for key, value in meta.items() if key not in (fields or ())}}
        self._persist()
        rec_id = note_id
        return MemoryRecord(
            id=rec_id,
            content=content,
            created_at=now_ts,
            updated_at=now_ts,
            metadata=meta,
            source=source,
            backend="amem",
            raw_reference=rec_id,
        )

    def get(self, memory_id: str) -> MemoryRecord:
        note = self._client.read(memory_id)
        if not note:
            raise KeyError(memory_id)
        content = getattr(note, "content", str(note))
        meta = getattr(note, "metadata", None)
        if meta is None:
            meta = {key: value for key, value in vars(note).items()
                    if key not in ("id", "content")}
        return self._record(memory_id, content, dict(meta or {}))

    def update(self, memory_id: str, content: str) -> MemoryRecord:
        note = self._client.read(memory_id)
        if not note:
            raise KeyError(memory_id)
        self._begin_mutation()
        if self._client.update(memory_id, content=content) is not True:
            raise IntegrationUnavailable("A-MEM upstream did not confirm the update")
        if memory_id in getattr(self._client, "adapter_records", {}):
            self._client.adapter_records[memory_id]["updated_at"] = utc_now()
        self._persist()
        updated = self.get(memory_id)
        if updated.content != content:
            raise IntegrationUnavailable("A-MEM persisted content does not match the update")
        return updated

    def delete(self, memory_id: str) -> None:
        note = self._client.read(memory_id)
        if not note:
            raise KeyError(memory_id)
        self._begin_mutation()
        if self._client.delete(memory_id) is not True:
            raise IntegrationUnavailable("A-MEM upstream did not confirm deletion")
        if self._client.read(memory_id) is not None:
            raise IntegrationUnavailable("A-MEM note remains after deletion")
        if hasattr(self._client, "adapter_records"):
            self._client.adapter_records.pop(memory_id, None)
        self._persist()

    def list(self) -> List[MemoryRecord]:
        if hasattr(self._client, "memories"):
            items = [(mid, note.content, vars(note))
                     for mid, note in self._client.memories.items()]
        else:
            raise IntegrationUnavailable("A-MEM client does not support note enumeration")
        records = []
        now_ts = utc_now()
        for mid, content, data in items:
            if not isinstance(mid, str) or not mid.strip():
                raise IntegrationUnavailable("A-MEM returned no persistent record ID")
            meta = {k: v for k, v in data.items() if k not in ("id", "content")}
            records.append(self._record(mid, str(content), meta, now_ts))
        return sorted(records, key=lambda r: r.id)

    def snapshot(self) -> List[MemoryRecord]:
        return [deepcopy(record) for record in self.list()]

    def search(self, query: str, *, limit: int = 10) -> List[MemoryRecord]:
        if limit < 1:
            raise ValueError("limit must be positive")
        res = self._client.search_agentic(query, k=limit)
        records = []
        now_ts = utc_now()
        if not isinstance(res, list):
            raise IntegrationUnavailable("A-MEM returned invalid search results")
        raw_list = res
        for item in raw_list[:limit]:
            if isinstance(item, dict):
                mid = item.get("id")
                cnt = str(item.get("content", item.get("document", "")))
                meta = {k: v for k, v in item.items() if k not in ("id", "content", "document")}
            else:
                mid = getattr(item, "id", None)
                cnt = str(getattr(item, "content", item))
                meta = getattr(item, "metadata", {}) if hasattr(item, "metadata") else {}
            if not isinstance(mid, str) or not mid.strip():
                raise IntegrationUnavailable("A-MEM returned no persistent record ID")
            if not cnt and hasattr(self._client, "read"):
                note = self._client.read(mid)
                if note:
                    cnt = str(getattr(note, "content", ""))
                    if not meta and hasattr(note, "__dict__"):
                        meta = {k: v for k, v in note.__dict__.items() if k not in ("id", "content")}
            records.append(self._record(mid, cnt, dict(meta or {}), now_ts))
        return records
