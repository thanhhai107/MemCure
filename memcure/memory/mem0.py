from __future__ import annotations

from typing import List

import os
import math
import json
import logging
import threading
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("MEM0_TELEMETRY", "False")

try:
    import mem0
    from mem0 import Memory
except ImportError:
    mem0 = None
    Memory = None

from memcure.core.errors import ConfigurationError, IntegrationUnavailable
from memcure.memory.base import MemoryCapabilities, reject_unknown_params

PARAMS = {"client", "config", "user_id", "infer", "embedding_model", "embedding_dim", "embedding_base_url",
          "embedding_timeout_seconds", "embedding_max_retries", "llm_temperature",
          "llm_top_p", "llm_max_output_tokens", "llm_max_retries"}
from memcure.core.schemas import MemoryRecord, Metadata
from memcure.core.trace import utc_now


HIDDEN_STORE_FAILURES = (
    "Failed to embed memory text", "Failed to insert memory", "Failed to add history",
    "Error parsing extraction response", "Entity upsert failed", "Entity linking failed",
    "Batch entity insert failed", "Batch entity linking failed", "Entity store cleanup failed",
    "Bulk entity store cleanup failed", "Entity boost search failed",
    "Entity boost computation failed", "embed_batch returned",
    "Entity update failed", "Failed to embed entity text",
    "Failed to load BM25 encoder", "fastembed not installed", "BM25 batch returned",
    "Failed to load spaCy full model", "Failed to load spaCy lemma model",
    "Exact entity lookup failed", "BM25 encoding failed", "BM25 keyword search failed",
    "Entity delete failed", "Entity cleanup error", "Entity link failed")


class _HiddenFailures(logging.Handler):
    """One handler on the mem0 logger: adding and removing one per call let a worker thread's
    removal skip another thread's handler mid-emit. Records go to the logging thread's list."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.local = threading.local()

    def emit(self, record):
        messages = getattr(self.local, "messages", None)
        message = record.getMessage()
        if messages is not None and message.startswith(HIDDEN_STORE_FAILURES):
            messages.append(message[:200])


_HIDDEN = _HiddenFailures()


def _noted_embed(embed, note="Failed to embed entity text"):
    def noted(*args, **kwargs):
        try:
            return embed(*args, **kwargs)
        except Exception as error:
            _HIDDEN.local.cause = error
            if note:
                logging.getLogger("mem0.memory.main").warning(note)
            raise
    return noted


@contextmanager
def surface_hidden_failures(operation):
    """Raise when Mem0 swallowed a store failure during ``operation``."""
    logger = logging.getLogger("mem0")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(_HIDDEN)
    outer = getattr(_HIDDEN.local, "messages", None)
    messages = _HIDDEN.local.messages = []
    _HIDDEN.local.cause = None
    try:
        yield
    finally:
        _HIDDEN.local.messages = outer
        if outer is not None:
            outer.extend(messages)
    spacy_models = sys.modules.get("mem0.utils.spacy_models")
    if spacy_models is not None and (getattr(spacy_models, "_load_failed_full", False)
                                     or getattr(spacy_models, "_load_failed_lemma", False)):
        messages.append("spaCy model failed to load earlier in this process")
    if messages:
        raise IntegrationUnavailable(f"Mem0 {operation} hid a store failure: {messages[0]}") from getattr(
            _HIDDEN.local, "cause", None)


def validate_extraction_response(response):
    """Fail before upstream turns malformed extraction into an empty success."""
    if not isinstance(response, str) or not response.strip():
        raise IntegrationUnavailable("Mem0 extraction returned no JSON response")
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(text, strict=False)
    except ValueError:
        raise IntegrationUnavailable("Mem0 extraction returned malformed JSON") from None
    if (not isinstance(data, dict) or not isinstance(data.get("memory"), list)
            or any(not isinstance(row, dict) or not isinstance(row.get("text"), str)
                   or not row["text"].strip() for row in data["memory"])):
        raise IntegrationUnavailable("Mem0 extraction returned an invalid memory schema")
    return response


def guard_extraction_transport(llm, *, timeout, thinking=None, retries=0):
    """Validate pure completion outputs; never retry an entire store mutation. Only the
    completion request is resent, after a transient provider error (rate limit, timeout,
    server error)."""
    import time

    from urllib.parse import urlsplit

    from memcure.core.llm import (KAGGLE_PROXY_HOST, gives_up, pick_key, retry_delay, sdk_retry_after, switch_key,
                                  transient_sdk_error,
                                  with_thinking, without_fallback)
    create = llm.client.chat.completions.create
    base_url = getattr(llm.client, "base_url", None)
    thinking_body = with_thinking(None, thinking, base_url)
    # The Kaggle Model Proxy rejects JSON mode ("failed to convert config"); the prompt asks for JSON and the
    # reply is still validated below.
    no_json_mode = urlsplit(str(base_url)).hostname == KAGGLE_PROXY_HOST

    def validated_create(*args, **kwargs):
        if thinking is not None:
            kwargs.setdefault("extra_body", thinking_body)
        if body := without_fallback(kwargs.get("extra_body") or {}, base_url):
            kwargs["extra_body"] = body
        json_mode =kwargs.get("response_format") == {"type": "json_object"}
        if json_mode and no_json_mode:
            kwargs.pop("response_format")
        for attempt in range(retries + 1):
            used = pick_key(llm.client)  # the two gateway keys take turns
            try:
                result = create(*args, **kwargs)
                break
            except Exception as error:
                if attempt < retries and switch_key(llm.client, used, getattr(error, "status_code", None)):
                    continue  # sent again at once with the other key of the pair
                if gives_up(attempt, retries, getattr(error, "status_code", None)) or not transient_sdk_error(error):
                    raise
                time.sleep(retry_delay(attempt, status=getattr(error, "status_code", None),
                                       retry_after=sdk_retry_after(error)))
        choice = result.choices[0]
        if choice.finish_reason not in (None, "stop") or getattr(choice.message, "refusal", None):
            raise IntegrationUnavailable("Mem0 extraction completion was refused or truncated")
        if json_mode:
            validate_extraction_response(choice.message.content)
        return result

    llm.client = llm.client.with_options(timeout=timeout, max_retries=0)
    create = llm.client.chat.completions.create
    llm.client.chat.completions.create = validated_create


class Mem0Adapter:
    capabilities = MemoryCapabilities(
        delete=True, update=True, list=True, snapshot=True, search=True
    )

    def __init__(self, config=None, context=None):
        self.params = config.params if config and getattr(config, "params", None) else {}
        reject_unknown_params(self.params, PARAMS, "Mem0")
        self.trace = context.trace if context and getattr(context, "trace", None) else None
        self._user_id = str(self.params.get("user_id", "default_user"))
        if self.params.get("infer", True) is not True:
            raise ConfigurationError("Mem0 must run with infer:true; verbatim storage is not supported")
        self._infer = True
        self._instance = None
        self._upstream_config = None
        self._runtime_dir = None
        self._extraction_settings = None

        if "client" in self.params:
            self._client = self.params["client"]
        else:
            if "config" in self.params and getattr(context, "runtime_dir", None) is not None:
                raise ConfigurationError("Mem0 raw config cannot override runtime-owned storage")
            if mem0 is None:
                raise IntegrationUnavailable("mem0ai is not installed; see docs/README.md")
            try:
                if "config" in self.params:
                    self._client = Memory.from_config(self.params["config"])
                else:
                    connection = context.backbone.connection() if context and context.backbone else None
                    runtime_dir = getattr(context, "runtime_dir", None)
                    embed_model = self.params.get("embedding_model")
                    embed_dim = self.params.get("embedding_dim")
                    embed_key = os.environ.get("EMBEDDING_API_KEY", "")
                    if connection is None or runtime_dir is None:
                        raise ConfigurationError("Mem0 requires backbone and isolated runtime_dir")
                    self._embedding_timeout = self.params.get("embedding_timeout_seconds", getattr(connection, "timeout_seconds", 60))
                    self._embedding_retries = self.params.get("embedding_max_retries", 0)
                    if (type(self._embedding_timeout) not in (int, float) or not math.isfinite(self._embedding_timeout)
                            or self._embedding_timeout <= 0 or type(self._embedding_retries) is not int
                            or self._embedding_retries < 0):
                        raise ConfigurationError("Invalid Mem0 embedding timeout/retry settings")
                    from memcure.core.llm import MAX_TRANSPORT_RETRIES
                    self._llm_retries = self.params.get("llm_max_retries", 0)
                    if type(self._llm_retries) is not int or not 0 <= self._llm_retries <= MAX_TRANSPORT_RETRIES:
                        raise ConfigurationError(
                            f"Mem0 llm_max_retries must be an integer between 0 and {MAX_TRANSPORT_RETRIES}")
                    if not isinstance(embed_model, str) or not embed_model.strip():
                        raise ConfigurationError("Mem0 requires embedding_model in config")
                    if type(embed_dim) is not int or embed_dim < 1:
                        raise ConfigurationError("Mem0 requires positive embedding_dim in config")
                    if not embed_key:
                        raise ConfigurationError("Mem0 requires EMBEDDING_API_KEY")
                    store_path = Path(runtime_dir).resolve() / "mem0_qdrant"
                    upstream_config = {
                        "llm": {"provider": "openai", "config": {
                            "model": connection.model, "openai_base_url": connection.base_url,
                            "api_key": connection.api_key}},
                        "embedder": {"provider": "openai", "config": {
                            "model": embed_model,
                            "openai_base_url": self.params.get("embedding_base_url") or connection.base_url,
                            "embedding_dims": embed_dim, "api_key": embed_key}},
                        "vector_store": {"provider": "qdrant", "config": {
                            "path": str(store_path), "collection_name": "mem0",
                            "embedding_model_dims": embed_dim}},
                        "history_db_path": str(Path(runtime_dir).resolve() / "mem0_history.db"),
                        "version": "v1.1",
                    }
                    self._extraction_settings = {"timeout_seconds": getattr(connection, "timeout_seconds", 60),
                        "temperature": self.params.get("llm_temperature", getattr(connection, "temperature", None)),
                        "top_p": self.params.get("llm_top_p", getattr(connection, "top_p", None)),
                        "enable_thinking": getattr(connection, "enable_thinking", None),
                        "max_tokens": self.params.get("llm_max_output_tokens", 4096),
                        "validation": "strict_additive_memory_json_v1"}
                    for key in ("temperature", "top_p", "max_tokens"):
                        value = self._extraction_settings[key]
                        if value is not None:
                            upstream_config["llm"]["config"][key] = value
                    self._runtime_dir = Path(runtime_dir).resolve()
                    self._upstream_config = upstream_config
            except ConfigurationError:
                raise
            except Exception as e:
                raise IntegrationUnavailable(f"Mem0 upstream initialization failed: {e}") from e

    @property
    def _client(self):
        if self._instance is None and self._upstream_config is not None:
            try:
                self._instance = Memory.from_config(deepcopy(self._upstream_config))
                if self._extraction_settings is not None:
                    guard_extraction_transport(self._instance.llm,
                        timeout=self._extraction_settings["timeout_seconds"],
                        thinking=self._extraction_settings["enable_thinking"], retries=self._llm_retries)
                embedding = getattr(self._instance, "embedding_model", None)
                if callable(getattr(embedding, "embed", None)):
                    embedding.embed = _noted_embed(embedding.embed)
                if callable(getattr(embedding, "embed_batch", None)):
                    embedding.embed_batch = _noted_embed(embedding.embed_batch, note=None)
                if hasattr(embedding, "_pass_dimensions_to_api"):
                    embedding._pass_dimensions_to_api = False
                client = getattr(embedding, "client", None)
                if callable(getattr(client, "with_options", None)):
                    from memcure.core.llm import retried_embeddings
                    embedding.client = retried_embeddings(client.with_options(
                        timeout=self._embedding_timeout, max_retries=0), self._embedding_retries)
            except Exception as error:
                raise IntegrationUnavailable("Mem0 upstream initialization failed") from error
        return self._instance

    @_client.setter
    def _client(self, value):
        self._instance = value

    @property
    def checkpoint_description(self):
        if self._runtime_dir is None:
            return None
        from importlib.metadata import PackageNotFoundError, version
        retrieval_dependencies = {}
        for name in ("fastembed", "spacy", "en-core-web-sm"):
            try:
                retrieval_dependencies[name] = version(name)
            except PackageNotFoundError:
                retrieval_dependencies[name] = None
        config = self._upstream_config
        return {"backend": "mem0", "scope": "local_qdrant_sqlite_v1",
                "mem0_version": version("mem0ai"), "qdrant_version": version("qdrant-client"),
                "retrieval_dependencies": retrieval_dependencies,
                "embedding_runtime": {"timeout_seconds": self._embedding_timeout, "max_retries": self._embedding_retries},
                "user_id": self._user_id, "infer": self._infer,
                "extraction_settings": self._extraction_settings,
                "embedding": {key: value for key, value in config["embedder"]["config"].items()
                              if key != "api_key"}}

    def checkpoint_files(self):
        if self.checkpoint_description is None:
            from memcure.core.errors import UnsupportedCapability
            raise UnsupportedCapability("Mem0 checkpoint requires runtime-owned local storage")
        from memcure.core.checkpoint import capture_tree
        self.close()
        return capture_tree(self._runtime_dir, ("mem0_qdrant", "mem0_history.db"))

    def validate_restore(self):
        if self._instance is not None or any((self._runtime_dir / name).exists()
                for name in ("mem0_qdrant", "mem0_history.db")):
            raise ValueError("Restore requires fresh external memory storage")

    def close(self) -> None:
        client = self._instance
        if client is None:
            return
        try:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        finally:
            vector_client = getattr(getattr(client, "vector_store", None), "client", None)
            close = getattr(vector_client, "close", None)
            if callable(close):
                close()
            if self._upstream_config is not None:
                self._instance = None

    def add(
        self,
        content: str,
        *,
        metadata: Metadata | None = None,
        source: str | None = None,
    ) -> MemoryRecord:
        records = self.ingest(content, metadata=metadata, source=source)
        if not records:
            raise IntegrationUnavailable("Mem0 add did not return a persistent record ID")
        return records[0]

    def ingest(self, content, *, metadata=None, source=None) -> tuple[MemoryRecord, ...]:
        """Apply selective ingestion, allowing legitimate filtering or multiple facts.

        ``add`` retains its single-record contract. Replay uses this API because
        rejecting an input is an observed injection failure, not a provider error.
        """
        meta = dict(metadata or {})
        if source:
            meta["source"] = source
        meta.setdefault("write_id", uuid4().hex)
        with surface_hidden_failures("add"):
            res = self._client.add(
                [{"role": "user", "content": content}],
                user_id=self._user_id,
                metadata=meta,
                infer=self._infer,
            )
        if isinstance(res, dict) and "id" in res:
            rows = [res]
        elif isinstance(res, dict) and isinstance(res.get("results"), list):
            rows = res["results"]
        elif isinstance(res, list):
            rows = res
        elif hasattr(res, "id"):
            rows = [{"id": res.id}]
        else:
            raise IntegrationUnavailable("Mem0 returned invalid ingestion results")
        records = []
        for row in rows:
            if not isinstance(row, dict):
                raise IntegrationUnavailable("Mem0 returned invalid ingestion results")
            if row.get("event") in {"DELETE", "NONE"}:
                continue
            rec_id = row.get("id")
            if not isinstance(rec_id, str) or not rec_id.strip():
                raise IntegrationUnavailable("Mem0 add did not return a persistent record ID")
            try:
                records.append(self.get(rec_id))
            except KeyError as error:
                raise IntegrationUnavailable("Mem0 returned an ID without an owned persisted record") from error
        return tuple(records)

    def get(self, memory_id: str) -> MemoryRecord:
        res = self._client.get(memory_id)
        if not res:
            raise KeyError(memory_id)
        if isinstance(res, dict) and res.get("user_id") not in (None, self._user_id):
            raise KeyError(memory_id)
        record = self._record(res, utc_now())
        if record.id != memory_id:
            raise IntegrationUnavailable("Mem0 get returned a different record ID")
        return record

    def seed(self, contents):
        """Seed initial records through the same extraction path as every other write."""
        for text in contents:
            yield self.ingest(text, source="benchmark_setup")

    def _record(self, item, now_ts):
        if not isinstance(item, dict) or item.get("user_id") != self._user_id:
            raise IntegrationUnavailable("Mem0 cannot verify the returned record's user scope")
        mid = item.get("id")
        if not isinstance(mid, str) or not mid.strip():
            raise IntegrationUnavailable("Mem0 returned no persistent record ID")
        meta = dict(item.get("metadata") or {})
        return MemoryRecord(
            id=mid, content=str(item.get("memory", item.get("content", ""))),
            created_at=str(item.get("created_at") or now_ts),
            updated_at=str(item.get("updated_at") or item.get("created_at") or now_ts), metadata=meta,
            source=meta.get("source"), backend="mem0", raw_reference=mid,
        )

    def _open_entity_links(self):
        """Mem0 skips entity cleanup when this process has not opened the entity store
        yet, which is always the case for a store reopened from a checkpoint. Open it so
        an update or deletion removes the record's entity links as in a long-lived
        process."""
        if self._upstream_config is not None and hasattr(type(self._client), "entity_store"):
            with surface_hidden_failures("entity store open"):
                self._client.entity_store

    def update(self, memory_id: str, content: str) -> MemoryRecord:
        self.get(memory_id)
        self._open_entity_links()
        with surface_hidden_failures("update"):
            self._client.update(memory_id, content)
        updated = self.get(memory_id)
        if updated.content != content:
            raise IntegrationUnavailable("Mem0 persisted content does not match the update")
        return updated

    def delete(self, memory_id: str) -> None:
        self.get(memory_id)
        self._open_entity_links()
        with surface_hidden_failures("delete"):
            self._client.delete(memory_id)
        if self._client.get(memory_id) is not None:
            raise IntegrationUnavailable("Mem0 record remains after deletion")

    def list(self) -> List[MemoryRecord]:
        filters = {"user_id": self._user_id}
        if self._upstream_config is not None:
            store = self._client.vector_store
            count = store.client.count(collection_name=store.collection_name, exact=True).count
            all_mems = self._client.get_all(filters=filters, top_k=max(1, count))
        else:
            all_mems = self._client.get_all(filters=filters)
        records: list[MemoryRecord] = []
        now_ts = utc_now()
        raw_list = all_mems.get("results") if isinstance(all_mems, dict) else all_mems
        if not isinstance(raw_list, list):
            raise IntegrationUnavailable("Mem0 returned an invalid record list")
        for item in raw_list:
            records.append(self._record(item, now_ts))
        return sorted(records, key=lambda r: r.id)

    def snapshot(self) -> List[MemoryRecord]:
        return [deepcopy(record) for record in self.list()]

    def search(self, query: str, *, limit: int = 10) -> List[MemoryRecord]:
        if limit < 1:
            raise ValueError("limit must be positive")
        filters = {"user_id": self._user_id}
        with surface_hidden_failures("search"):
            res = self._client.search(query, filters=filters, top_k=limit)
        raw_list = res.get("results") if isinstance(res, dict) else res
        if not isinstance(raw_list, list):
            raise IntegrationUnavailable("Mem0 returned invalid search results")
        records: list[MemoryRecord] = []
        now_ts = utc_now()
        for item in raw_list[:limit]:
            records.append(self._record(item, now_ts))
        return records
