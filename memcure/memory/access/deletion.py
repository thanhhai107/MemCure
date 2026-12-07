"""The units a backend can delete, what retrieval can still serve, and batched deletion."""


def deletion_units(memory, identifiers):
    """Map retrieved record IDs to the records the backend can delete, in first-seen order.

    Mem0 (infer: true) splits one write into several facts, so a fact goes with every live
    fact of its write (``write_id``). Other backends delete the retrieved records themselves.
    """
    units, writes = {}, None
    for identifier in identifiers:
        record = memory.get(identifier)
        write = record.metadata.get("write_id") if record.backend == "mem0" else None
        if write is None:
            units[identifier] = None
            continue
        if writes is None:
            writes = {}
            for row in memory.snapshot():
                writes.setdefault(row.metadata.get("write_id"), []).append(row.id)
        units.update(dict.fromkeys(writes.get(write, [identifier])))
    return tuple(units)


def servable_ids(memory):
    """Record IDs retrieval can still return: present and not archived by a DREAM policy."""
    from memcure.memory.base import require_capability
    require_capability(memory, "snapshot")
    ids = {row.id for row in memory.snapshot()}
    policy = getattr(memory, "recovery_policy", None)
    if policy is None:
        return ids
    weights, threshold = policy["weights"], policy["archive_threshold"]
    return {identifier for identifier in ids
            if identifier not in weights or (weights[identifier] > 0 and weights[identifier] >= threshold)}


def delete_records(memory, ids, deleted=lambda count: None):
    """Delete ``ids``; ``deleted(count)`` follows progress for cost and failure reports.

    A backend with ``delete_many`` (flat: all or none) gets one store write; a loop of
    ``delete`` rewrote the whole flat store per record (~0.13 s each at 9,251 records).
    """
    ids = tuple(ids)
    batch = getattr(memory, "delete_many", None)
    if callable(batch):
        batch(ids)
        deleted(len(ids))
        return
    for count, identifier in enumerate(ids, 1):
        memory.delete(identifier)
        deleted(count)
