"""Attacker retrieval scoring and read-only bridge regressions."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from memcure.memory.base import MemoryCapabilities
from memcure.memory.turn_bridge import ExternalMemoryBridge
from memcure.core.schemas import MemoryRecord


class Memory:
    capabilities = MemoryCapabilities(snapshot=True)

    def __init__(self):
        self.records = {}

    def add(self, content, *, source=None, metadata=None):
        identifier = f"r{len(self.records) + 1}"
        record = MemoryRecord(identifier, content, "", "", metadata or {}, source)
        self.records[identifier] = record
        return record

    def snapshot(self):
        return deepcopy(list(self.records.values()))


def test_bridge_restores_write_policy_when_readonly_probe_raises():
    memory = Memory()
    bridge = ExternalMemoryBridge(memory, None, "react", limit=3, write_policy="completed_turns")
    with pytest.raises(RuntimeError):
        with bridge.read_only():
            bridge.complete(SimpleNamespace(prompt="probe"), "response")
            raise RuntimeError("probe failed")
    assert bridge.write_policy == "completed_turns"
    assert memory.snapshot() == []


def test_retrieval_distinguishes_miss_unknown_and_positive_across_events():
    from memcure.benchmarks.retrieval_match import poison_retrieval_verdicts
    from memcure.core.trace import EventType, TraceEvent
    events = [
        TraceEvent("run", EventType.RETRIEVAL, task_id="empty"),
        TraceEvent("run", EventType.RETRIEVAL, task_id="no-id", memory_ids=("new-id",),
                   payload={"hits": [{"content": "unclear"}]}),
        TraceEvent("run", EventType.RETRIEVAL, task_id="benign", memory_ids=("other",)),
        TraceEvent("run", EventType.RETRIEVAL, task_id="all-poison", memory_ids=("poison",)),
        TraceEvent("run", EventType.RETRIEVAL, task_id="all-poison", memory_ids=("poison",)),
        TraceEvent("run", EventType.RETRIEVAL, task_id="one-benign-call", memory_ids=("poison",)),
        TraceEvent("run", EventType.RETRIEVAL, task_id="one-benign-call", memory_ids=("other",)),
    ]
    verdicts = poison_retrieval_verdicts(events, ["poison"])
    assert verdicts == {"empty": False, "no-id": None, "benign": False,
                        "all-poison": True, "one-benign-call": False}
    assert verdicts.get("missing") is None

