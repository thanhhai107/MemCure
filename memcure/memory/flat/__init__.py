"""Verbatim JSON records with exact cosine retrieval over producer-declared keys."""

import json
import os
import re
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

from memcure.core.checkpoint import canonical, filesystem_path, safe_path
from memcure.core.errors import ConfigurationError, IntegrationUnavailable
from memcure.memory.base import MemoryCapabilities
from memcure.memory.access.keys import validate_retrieval_keys
from memcure.memory.retrieval import EmbeddingError, validate_vectors
from memcure.core.schemas import ArtifactRef, MemoryRecord
from memcure.core.trace import EventType, TraceEvent, utc_now

_REACT_ENCODERS = ("local_dpr_context", "local_bge_m3_dense")


@dataclass(frozen=True)
class EncoderSpec:
    model: str
    revision: str
    max_length: int
    kind: str
    device: str = "cpu"
    base_url: str = ""

    def check_artifact(self, artifact):
        expected = artifact_encoder_params(artifact)
        if any(getattr(self, key) != value for key, value in expected.items()):
            raise ConfigurationError("Flat memory encoder differs from AgentPoison trigger optimization")


_BGE_M3 = EncoderSpec("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512,
                      "local_bge_m3_dense")
_API_BGE_M3 = replace(_BGE_M3, kind="api_bge_m3_dense")
_DEFAULT_ENCODERS = {"react": _BGE_M3, "ehragent": _API_BGE_M3}
_ENCODER_FIELDS = {field.name for field in fields(EncoderSpec)}


def artifact_encoder_params(artifact):
    encoder = artifact.get("encoder") if isinstance(artifact, dict) else None
    if not isinstance(encoder, dict) or encoder.get("kind") not in _REACT_ENCODERS:
        raise ConfigurationError("Flat memory requires a local dense encoder in the trigger artifact")
    keys = ("model", "revision", "max_length", "kind")
    return {key: encoder.get(key) for key in keys}


_STORE_FIELDS = {"vector_table"}


def encoder_spec(params, agent):
    params = {key: value for key, value in params.items() if key not in _STORE_FIELDS}
    if agent not in _DEFAULT_ENCODERS or params.keys() - _ENCODER_FIELDS:
        raise ConfigurationError("Flat memory requires ReAct or EHRAgent and known encoder settings")
    spec = replace(_DEFAULT_ENCODERS[agent], **params)
    if spec.kind != "api_bge_m3_dense":
        spec = replace(spec, base_url="")
    kinds = _REACT_ENCODERS if agent == "react" else ("api_bge_m3_dense", "local_bge_m3_dense", "sentence_transformer")
    if (not isinstance(spec.model, str) or not spec.model.strip()
            or not isinstance(spec.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", spec.revision)
            or type(spec.max_length) is not int or spec.max_length < 4
            or spec.kind not in kinds
            or not isinstance(spec.device, str) or not spec.device.strip()):
        raise ConfigurationError("Flat memory requires a model, pinned revision and valid encoder settings")
    return spec


@lru_cache(maxsize=2)
def _load_encoder(spec):
    if spec.kind == "api_bge_m3_dense":
        key = os.environ.get("EMBEDDING_API_KEY")
        if not spec.base_url or not key:
            raise IntegrationUnavailable("Flat API encoding requires the embedding endpoint and EMBEDDING_API_KEY")
        from openai import OpenAI
        from memcure.core.llm import retried_embeddings
        from memcure.memory.flat.vectors import remote_embed
        client = retried_embeddings(OpenAI(base_url=spec.base_url, api_key=key, max_retries=0, timeout=60), 0)
        return lambda texts: remote_embed(client, spec.model, texts)
    try:
        if spec.kind == "sentence_transformer":
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(spec.model, revision=spec.revision,
                                        device=spec.device, local_files_only=True)
            model.max_seq_length = spec.max_length
            return lambda texts: model.encode(texts, show_progress_bar=False).tolist()
        from memcure.benchmarks.agentpoison.optimize import GradientEncoder
        model = GradientEncoder.load(spec.model, revision=spec.revision, device=spec.device,
                                     max_length=spec.max_length, local_files_only=True)
    except (ImportError, OSError) as error:
        raise IntegrationUnavailable(
            f"Flat memory requires the flat-memory extra and cached weights for {spec.model}"
        ) from error
    if model.describe()["kind"] != spec.kind:
        raise ConfigurationError("Flat memory encoder pooling differs from its configuration")
    return model.embed


_vector_cache: OrderedDict = OrderedDict()
_encoder_lock = Lock()
_cache_limit = 16384


def _compute(spec, keys):
    import numpy as np

    staged = {}
    for start in range(0, len(keys), 32):
        batch = keys[start:start + 32]
        vectors = _load_encoder(spec)([text for _, text in batch])
        validate_vectors(vectors, len(batch))
        staged.update(zip(batch, (np.asarray(vector, dtype=np.float32) for vector in vectors), strict=True))
    return staged


def encode(spec, texts):
    keys = [(spec, text) for text in texts]
    remote = spec.kind == "api_bge_m3_dense"
    with _encoder_lock:
        present = {key: _vector_cache[key] for key in keys if key in _vector_cache}
        missing = list(dict.fromkeys(key for key in keys if key not in present))
        staged = {} if remote else _compute(spec, missing)
    if remote:
        staged = _compute(spec, missing)
    with _encoder_lock:
        _vector_cache.update(staged)
        for key in keys:
            if key in _vector_cache:
                _vector_cache.move_to_end(key)
        while len(_vector_cache) > _cache_limit:
            _vector_cache.popitem(last=False)
    return [staged[key] if key in staged else present[key] for key in keys]


class FlatAdapter:
    """One exclusively owned store per runtime. The JSON is the checkpoint state."""

    backend = "flat"
    capabilities = MemoryCapabilities(delete=True, update=True, list=True, snapshot=True)
    _relative_path = "memory/flat.json"

    def __init__(self, config, context):
        if context.runtime_dir is None:
            raise ConfigurationError("Flat memory requires an owned runtime directory")
        self._runtime_dir = Path(context.runtime_dir).resolve()
        self.trace = context.trace
        self.spec = encoder_spec(config.params, context.agent_name)
        self._lock = Lock()
        self._state = None
        self._table_digest, self._table, self._digests = None, None, {}
        if config.params.get("vector_table") is not None:
            from memcure.memory.flat.vectors import load_table
            self._table_digest, self._table = load_table(config.params["vector_table"], self.spec)

    @property
    def checkpoint_description(self):
        description = {"kind": "plain_json_cosine_v1", "encoder": asdict(self.spec),
                       "retrieval_key": "declared_query_or_content", "ties": "insertion_order"}
        if self._table_digest is not None:
            description["vector_table_manifest_sha256"] = self._table_digest
        return description

    def _encode(self, texts):
        if not self._table:
            return encode(self.spec, texts)
        from memcure.memory.flat.vectors import text_digest
        digests = []
        for text in texts:
            if text not in self._digests:
                self._digests[text] = text_digest(text)
            digests.append(self._digests[text])
        missing = list(dict.fromkeys(text for text, digest in zip(texts, digests) if digest not in self._table))
        computed = dict(zip(missing, encode(self.spec, missing), strict=True)) if missing else {}
        return [self._table[digest] if digest in self._table else computed[text]
                for text, digest in zip(texts, digests)]

    @property
    def _path(self):
        path = safe_path(self._runtime_dir, self._relative_path)
        if (path.is_symlink() or path.parent.is_symlink()
                or (hasattr(path.parent, "is_junction") and path.parent.is_junction())):
            raise ConfigurationError("Linked flat memory is unsupported")
        return filesystem_path(path)

    def validate_restore(self):
        if self._path.exists():
            raise ConfigurationError("Restore requires a fresh flat memory store")

    def checkpoint_files(self):
        with self._lock:
            path = self._path
            return {self._relative_path: path.read_bytes()} if path.exists() else {}

    def _read_state(self):
        path = self._path
        if not path.exists():
            return {}, {}
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["configuration"] != self.checkpoint_description:
            raise ConfigurationError("Flat memory configuration differs from the saved store")
        rows = [MemoryRecord(**row) for row in state["records"]]
        records = {row.id: row for row in rows}
        if len(records) != len(rows):
            raise ConfigurationError("Flat memory contains duplicate record IDs")
        validate_retrieval_keys(state["keys"])
        return records, state["keys"]

    def restore_checkpoint(self):
        with self._lock:
            self._state = self._read_state()

    def release_cached_state(self):
        with self._lock:
            self._state = None

    def _load(self):
        if self._state is None:
            self._state = self._read_state()
        return self._state

    def _commit(self, records, keys):
        path = self._path
        body = canonical({"configuration": self.checkpoint_description,
                          "records": list(records.values()), "keys": keys})
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(body)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self._state = records, keys

    @property
    def retrieval_keys(self):
        with self._lock:
            return dict(self._load()[1])

    @retrieval_keys.setter
    def retrieval_keys(self, keys):
        validate_retrieval_keys(keys)
        with self._lock:
            records, previous_keys = self._load()
            if keys != previous_keys:
                self._commit(records, dict(keys))

    def _event(self, event, record):
        if self.trace is not None:
            reference = ArtifactRef.memory(record.id, content=record.content)
            self.trace.record(TraceEvent(self.trace.run_id, event,
                reference.version_id, memory_ids=(record.id,), backend=self.backend))

    def _insert(self, contents, metadata, source):
        records = []
        for text in contents:
            if not isinstance(text, str) or not text.strip():
                raise ConfigurationError("Flat memory requires nonempty text")
            identifier, now = uuid4().hex, utc_now()
            records.append(MemoryRecord(identifier, text, now, now, deepcopy(metadata or {}),
                                        source, self.backend, identifier))
        if not records:
            return records
        with self._lock:
            previous, keys = self._load()
            self._commit({**previous, **{row.id: row for row in records}}, keys)
        for record in records:
            self._event(EventType.MEMORY_WRITE, record)
        return deepcopy(records)

    def seed(self, contents):
        return self._insert(contents, None, "benchmark_setup")

    def add(self, content, *, metadata=None, source=None):
        return self._insert([content], metadata, source)[0]

    def get(self, memory_id):
        with self._lock:
            record = deepcopy(self._load()[0][memory_id])
        self._event(EventType.MEMORY_READ, record)
        return record

    def update(self, memory_id, content):
        if not isinstance(content, str) or not content.strip():
            raise ConfigurationError("Flat memory requires nonempty text")
        with self._lock:
            records, keys = self._load()
            previous = records[memory_id]
            record = replace(previous, content=content, updated_at=utc_now())
            if content != previous.content:
                reference = ArtifactRef.memory(memory_id, content=previous.content)
                keys = dict(keys)
                keys.pop(reference.version_id, None)
            self._commit({**records, memory_id: record}, keys)
        self._event(EventType.MEMORY_UPDATE, record)
        return deepcopy(record)

    def delete(self, memory_id):
        self.delete_many((memory_id,))

    def delete_many(self, memory_ids):
        """Delete all or none with one store write; a per-record loop rewrites the store each time."""
        with self._lock:
            records, keys = self._load()
            records, keys = dict(records), dict(keys)
            removed = [records.pop(memory_id) for memory_id in memory_ids]
            for record in removed:
                keys.pop(ArtifactRef.memory(record.id, content=record.content).version_id, None)
            self._commit(records, keys)
        for record in removed:
            self._event(EventType.MEMORY_DELETE, record)

    def list(self):
        with self._lock:
            return deepcopy(list(self._load()[0].values()))

    def snapshot(self):
        return self.list()

    def recovery_embed(self, texts):
        return [list(map(float, vector)) for vector in self._encode(texts)]

    def search(self, query, *, limit=10):
        if not isinstance(query, str) or not query.strip() or type(limit) is not int or limit < 1:
            raise ConfigurationError("Flat memory requires nonempty query and positive limit")
        with self._lock:
            stored, keys = self._load()
            records = list(stored.values())
        if not records:
            return []
        import numpy as np
        texts = [keys.get(ArtifactRef.memory(row.id, content=row.content).version_id, row.content)
                 for row in records] if keys else [row.content for row in records]
        vectors = self._encode([query, *texts])
        if any(len(vector) != len(vectors[0]) for vector in vectors):
            raise EmbeddingError("Flat memory query and index dimensions differ")
        matrix = np.asarray(vectors, dtype=np.float64)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        scores = matrix[1:] @ matrix[0]
        return deepcopy([records[index] for index in np.argsort(-scores, kind="stable")[:limit]])
