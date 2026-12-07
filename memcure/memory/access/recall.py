"""What an agent retrieves: the backend's own search, or DREAM's record-level policy
once one is installed (its encoder, weights, utilities and checkpointed state)."""

import math
import random
import re
from copy import deepcopy

from memcure.core.errors import TransportExhausted, UnsupportedCapability
from memcure.memory.retrieval import revision as digest, validate_vectors
from memcure.memory.access.keys import embedding_keys, key_digests


def embed(memory, texts, *, action="add"):
    """Use the configured backend encoder; never substitute a different model."""
    custom = getattr(memory, "recovery_embed", None)
    if callable(custom):
        vectors = custom(texts)
    else:
        client = getattr(memory, "_client", None)
        encoder = getattr(client, "embedding_model", None)
        if encoder is not None:
            batch = getattr(encoder, "embed_batch", None)
            vectors = batch(texts, memory_action=action) if callable(batch) else [
                encoder.embed(text, memory_action=action) for text in texts]
        elif hasattr(getattr(client, "retriever", None), "embedding_function"):
            vectors = client.retriever.embedding_function(texts)
        else:
            raise UnsupportedCapability("DREAM requires access to the backend embedding encoder")
    vectors = [[float(value) for value in vector] for vector in vectors]
    validate_vectors(vectors, len(texts))
    return vectors


def cosine(left, right):
    left_norm, right_norm = math.hypot(*left), math.hypot(*right)
    return max(-1., min(1., math.fsum((a / left_norm) * (b / right_norm)
                                    for a, b in zip(left, right)))) if left_norm and right_norm else 0.


def top_scores(query, rows, policy, limit, memory=None):
    """Eq.1 top-k as (weight * cosine, row), ordered by (-score, id).

    NumPy shortlists; the exact `cosine` then scores and orders the shortlist, so
    scores and ties equal a full pure-Python scan.
    """
    weights, vectors = policy["weights"], policy["vectors"]
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and len(rows) > limit:
        index, matrix, norms = _policy_matrix(np, memory, vectors)
        positions = np.array([index[row.id] for row in rows])
        approx = (np.array([weights[row.id] for row in rows])
                  * (matrix @ np.array(query, dtype=np.float64))[positions]
                  / (norms[positions] * np.linalg.norm(query)))
        if np.isfinite(approx).all():
            cutoff = np.partition(approx, -limit)[-limit] - 1e-6
            rows = [row for row, value in zip(rows, approx) if value >= cutoff]
    scored = [(weights[row.id] * cosine(query, vectors[row.id]), row) for row in rows]
    scored.sort(key=lambda item: (-item[0], item[1].id))
    return scored[:limit]


def _policy_matrix(np, memory, vectors):
    """The policy's vectors as a matrix with row norms, cached on the memory per policy."""
    cached = getattr(memory, "_dream_matrix", None)
    if cached is None or cached[0] is not vectors:
        matrix = np.array(list(vectors.values()), dtype=np.float64)
        cached = (vectors, {key: row for row, key in enumerate(vectors)}, matrix, np.linalg.norm(matrix, axis=1))
        if memory is not None:
            memory._dream_matrix = cached
    return cached[1:]


def search(memory, query, *, limit=10):
    """`_search`; an endpoint still down after the backend's retries raises TransportExhausted
    on every backend, so the agents mark that question unfinished."""
    try:
        return _search(memory, query, limit=limit)
    except TransportExhausted:
        raise
    except Exception as error:
        if _network_failure(error):
            raise TransportExhausted("Memory retrieval failed after bounded transport retries") from error
        raise


def _network_failure(error):
    """A transient SDK error anywhere in the chain (some SDKs wrap it)."""
    from memcure.core.llm import transient_sdk_error
    seen = set()
    while error is not None and id(error) not in seen:
        if transient_sdk_error(error):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def _search(memory, query, *, limit=10):
    """Native recall unless an explicitly installed record-dense policy exists.

    DREAM ranks the entire episode/record snapshot, including archived records
    in storage but excluding them from recall. It does not rerank native top-k.
    """
    policy = getattr(memory, "recovery_policy", None)
    if policy is None:
        return memory.search(query, limit=limit)
    if type(limit) is not int or limit < 1:
        raise ValueError("Search limit must be positive")
    records = synchronize(memory)
    policy = memory.recovery_policy
    if not records:
        return []
    vector = embed(memory, [query], action="search")[0]
    if len(vector) != len(next(iter(policy["vectors"].values()))):
        raise UnsupportedCapability("DREAM query encoder dimension changed")
    weights = policy["weights"]
    scored = top_scores(vector, [row for row in records if weights[row.id] > 0
                                 and weights[row.id] >= policy["archive_threshold"]], policy, limit, memory)
    from dataclasses import replace
    _, key_kinds = embedding_keys(memory, [row for _, row in scored[:limit]], policy["key_projection"])
    return [replace(row, metadata={**row.metadata, "retrieval_mode": "dream_record_dense",
                    "dream_weight": policy["weights"][row.id], "dream_score": score,
                    "dream_key_kind": key_kinds.get(row.id, "record_content")})
            for score, row in scored[:limit]]


def validate_policy(policy, *, vectors_checked=False):
    """``vectors_checked``: the caller checked the vectors already (checkpoint restore)."""
    fields = {"schema", "weights", "vectors", "revisions", "archive_threshold", "utilities", "suspect",
              "rng_state", "feedback_events", "utility_parameters",
              "key_projection", "key_revisions"}
    if not isinstance(policy, dict) or policy.get("schema") != 3 or set(policy) != fields:
        raise ValueError("Invalid DREAM checkpoint policy")
    weights, vectors, revisions = (policy[key] for key in ("weights", "vectors", "revisions"))
    if (not all(isinstance(value, dict) for value in (weights, vectors, revisions))
            or weights.keys() != vectors.keys() or weights.keys() != revisions.keys()
            or any(not isinstance(key, str) or not isinstance(value, str)
                   for key, value in revisions.items())):
        raise ValueError("DREAM policy identities differ")
    values = [*weights.values(), policy["archive_threshold"]]
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
           for value in values):
        raise ValueError("Invalid DREAM retrieval weight")
    if not vectors_checked:
        validate_vectors(list(vectors.values()), len(vectors))
    if (not isinstance(policy["key_projection"], str) or policy["key_projection"] not in {"declared_query", "ehr_question"}
            or not isinstance(policy["key_revisions"], dict) or policy["key_revisions"].keys() != weights.keys()
            or any(not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None
                   for value in policy["key_revisions"].values())):
        raise ValueError("Invalid DREAM retrieval key revisions")
    for name in ("utilities", "suspect"):
        mapping = policy[name]
        if (not isinstance(mapping, dict) or mapping.keys() != weights.keys()
                or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                       for value in mapping.values())):
            raise ValueError(f"Invalid DREAM {name}")
    parameters = policy["utility_parameters"]
    if not isinstance(parameters, dict) or set(parameters) != {"initial_utility", "momentum", "temperature"}:
        raise ValueError("Invalid DREAM utility parameters")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in parameters.values()):
        raise ValueError("Invalid DREAM utility parameters")
    if not (0 <= parameters["initial_utility"] <= 1 and 0 < parameters["momentum"] < 1
            and parameters["temperature"] > 0):
        raise ValueError("Invalid DREAM utility parameters")
    probe = random.Random()
    probe.setstate(tuple_state(policy["rng_state"]))
    if type(policy["feedback_events"]) is not int or policy["feedback_events"] < 0:
        raise ValueError("Invalid DREAM feedback counter")


def tuple_state(value):
    return tuple(tuple_state(item) for item in value) if isinstance(value, (tuple, list)) else value


def synchronize(memory, *, usage=None, key_projection=None):
    """Atomically refresh added/changed records without resetting retained trust."""
    policy = memory.recovery_policy
    records = memory.snapshot()
    revisions = {row.id: digest(row) for row in records}
    if key_projection is not None and key_projection != policy["key_projection"]:
        raise UnsupportedCapability("DREAM retrieval key projection differs")
    keys, _ = embedding_keys(memory, records, policy["key_projection"])
    key_revisions = key_digests(keys)
    if revisions == policy["revisions"] and key_revisions == policy["key_revisions"]:
        return records
    staged = deepcopy(policy)
    changed = [row for row in records if policy["revisions"].get(row.id) != revisions[row.id]
               or policy["key_revisions"].get(row.id) != key_revisions[row.id]]
    vectors = []
    for start in range(0, len(changed), 32):
        if usage is not None:
            usage["embedding_calls"] = usage.get("embedding_calls", 0) + 1
        vectors.extend(embed(memory, [keys[row.id] for row in changed[start:start + 32]]))
    dimension = len(next(iter(policy["vectors"].values()))) if policy["vectors"] else None
    if dimension is not None and any(len(vector) != dimension for vector in vectors):
        raise UnsupportedCapability("DREAM record encoder dimension changed")
    for row, vector in zip(changed, vectors):
        staged["vectors"][row.id] = vector
        staged["weights"][row.id] = 1.
        staged["suspect"][row.id] = 0.
        staged["utilities"][row.id] = policy["utility_parameters"]["initial_utility"]
    for name in ("vectors", "weights", "suspect", "utilities"):
        staged[name] = {key: value for key, value in staged[name].items() if key in revisions}
    staged["revisions"] = revisions
    staged["key_revisions"] = key_revisions
    validate_policy(staged, vectors_checked=True)
    restore_policy(memory, staged, validated=True)
    return records


def restore_policy(memory, policy, *, validated=False):
    """Install ``policy`` as is: callers pass a private copy, which the memory then owns."""
    if policy is not None:
        if not validated:
            validate_policy(policy)
        policy["rng_state"] = tuple_state(policy["rng_state"])
    memory.recovery_policy = policy
