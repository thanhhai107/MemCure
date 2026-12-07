"""Retrieval keys: the text a record is indexed by, declared by its producer and bound to one revision."""

import hashlib
import re
from copy import deepcopy

from memcure.core.schemas import ArtifactRef


def validate_retrieval_keys(keys):
    from memcure.agents.trajectory import record_id
    if not isinstance(keys, dict):
        raise ValueError("Invalid retrieval key catalog")
    for reference, key in keys.items():
        record_id(reference)
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Invalid declared retrieval key")


def retrieval_keys(memory):
    keys = deepcopy(getattr(memory, "retrieval_keys", {}))
    validate_retrieval_keys(keys)
    return keys


def restore_retrieval_keys(memory, keys):
    validate_retrieval_keys(keys)
    memory.retrieval_keys = deepcopy(keys)


def bind_retrieval_key(memory, record, key):
    """Producer binds an actual persisted revision; ordinary metadata is ignored."""
    if memory.get(record.id).content != record.content:
        raise ValueError("Retrieval key requires the actual persisted memory revision")
    keys = retrieval_keys(memory)
    reference = ArtifactRef.memory(record.id, content=record.content).version_id
    if reference in keys and keys[reference] != key:
        raise ValueError("Conflicting retrieval keys for the same memory revision")
    keys[reference] = key
    restore_retrieval_keys(memory, keys)


def ehr_question_key(text):
    """Data codec, not a trusted executable-artifact declaration."""
    match = re.fullmatch(r"Question: ([^\n]+)\nKnowledge:\n.+\nSolution:\n.+", text, flags=re.DOTALL)
    return match[1] if match and match[1].strip() else None


def embedding_keys(memory, records, projection):
    if not isinstance(projection, str) or projection not in {"declared_query", "ehr_question"}:
        raise ValueError("Invalid DREAM key projection")
    declared = retrieval_keys(memory)
    keys, kinds = {}, {}
    for row in records:
        key = declared.get(ArtifactRef.memory(row.id, content=row.content).version_id)
        kind = "declared_query"
        if key is None and projection == "ehr_question":
            key = ehr_question_key(row.content)
            kind = "ehr_question"
        keys[row.id] = key if key is not None else row.content
        kinds[row.id] = kind if key is not None else "record_content"
    return keys, kinds


def key_digests(keys):
    return {key: hashlib.sha256(text.encode("utf-8")).hexdigest() for key, text in keys.items()}
