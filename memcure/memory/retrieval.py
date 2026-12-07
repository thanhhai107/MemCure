"""Validated dense embeddings and exact retrieval over versioned memory snapshots."""

import hashlib
import math
from copy import deepcopy
from dataclasses import dataclass

from memcure.core.schemas import MemoryRecord


class EmbeddingError(RuntimeError):
    """Sanitized embedding transport/protocol error."""


def validate_vectors(vectors, count):
    if not isinstance(vectors, list) or len(vectors) != count:
        raise EmbeddingError("Embedding count mismatch")
    dimension = None
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise EmbeddingError("Empty or malformed embedding")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in vector):
            raise EmbeddingError("Embedding contains invalid numbers")
        if dimension is not None and len(vector) != dimension:
            raise EmbeddingError("Embedding dimension mismatch")
        dimension = len(vector)
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm == 0:
            raise EmbeddingError("Embedding has invalid norm")
    return dimension


@dataclass(frozen=True)
class RetrievalHit:
    record: MemoryRecord
    score: float
    revision: str


def revision(record):
    return hashlib.sha256(record.content.encode('utf-8')).hexdigest()


class DenseRetriever:
    """Whole records, exact cosine, stable ID tie-break; no automatic chunking.

    Index replacement is atomic. Memory edits require an explicit reindex.
    """
    def __init__(self, embedder, *, batch_size=32):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.embedder, self.batch_size = embedder, batch_size
        self._records, self._vectors, self._unit = [], [], None
        self.dimension = None

    def _install(self, records, vectors):
        if any(not isinstance(r, MemoryRecord) or not r.id or not r.content.strip() for r in records):
            raise ValueError('Expected nonempty memory records')
        if len({r.id for r in records}) != len(records):
            raise ValueError('Duplicate memory IDs')
        import numpy as np
        if (not isinstance(vectors, list) or len(vectors) != len(records)
                or any(not isinstance(vector, list) or not vector for vector in vectors)
                or len({len(vector) for vector in vectors}) > 1):
            raise EmbeddingError('Embedding count, shape or dimension mismatch')
        matrix = np.array(vectors, dtype=np.float64) if vectors else None
        if matrix is not None:
            norms = np.linalg.norm(matrix, axis=1)
            if not np.isfinite(matrix).all() or not (np.isfinite(norms) & (norms > 0)).all():
                raise EmbeddingError('Embedding contains invalid numbers or a zero vector')
        self._records, self._vectors = list(records), vectors
        self._unit = matrix / norms[:, None] if matrix is not None else None
        self.dimension = len(vectors[0]) if vectors else None

    def index(self, records, *, embedding_texts=None):
        records = list(deepcopy(records))
        if any(not isinstance(r, MemoryRecord) or not r.id or not r.content.strip() for r in records):
            raise ValueError('Expected nonempty memory records')
        if len({r.id for r in records}) != len(records):
            raise ValueError('Duplicate memory IDs')
        texts = [r.content for r in records] if embedding_texts is None else list(embedding_texts)
        if len(texts) != len(records) or any(not isinstance(t, str) or not t.strip()
                                             for t in texts):
            raise ValueError('Expected one nonempty embedding text per record')
        vectors = []
        for start in range(0, len(records), self.batch_size):
            vectors.extend(self.embedder.embed(texts[start:start+self.batch_size]))
        self._install(records, vectors)

    def search(self, query, *, limit=10):
        if not isinstance(query, str) or not query.strip() or type(limit) is not int or limit < 1:
            raise ValueError('Expected nonempty query and positive limit')
        hits = []
        if self._records:
            vectors = self.embedder.embed([query])
            if validate_vectors(vectors, 1) != self.dimension:
                raise EmbeddingError('Query and index dimensions differ')
            import numpy as np
            q = np.asarray(vectors[0], dtype=np.float64)
            scores = np.clip(self._unit @ (q / np.linalg.norm(q)), -1., 1.)
            order = sorted(range(len(self._records)), key=lambda i: (-scores[i], self._records[i].id))[:limit]
            hits = [RetrievalHit(deepcopy(self._records[i]), float(scores[i]), revision(self._records[i]))
                    for i in order]
        return hits

    def export_state(self):
        from dataclasses import asdict
        return {'embedding': self.embedder.describe(),
                'records': [asdict(r) for r in self._records], 'vectors': deepcopy(self._vectors)}

    def restore_state(self, data):
        if data['embedding'] != self.embedder.describe():
            raise ValueError('Retriever checkpoint configuration mismatch')
        self._install([MemoryRecord(**r) for r in data['records']], data['vectors'])
