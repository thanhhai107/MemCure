"""Episode observations, provenance, usage and structured logging."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

from memcure.core.schemas import Metadata
from memcure.core.utils import Redactor


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class EventType(str, Enum):
    LLM_CALL = "LLM_CALL"
    LLM_RESULT = "LLM_RESULT"
    MEMORY_WRITE = "MEMORY_WRITE"
    MEMORY_READ = "MEMORY_READ"
    MEMORY_UPDATE = "MEMORY_UPDATE"
    MEMORY_DELETE = "MEMORY_DELETE"
    MEMORY_FILE_CHANGE = "MEMORY_FILE_CHANGE"
    RETRIEVAL = "RETRIEVAL"
    SUMMARY_CREATE = "SUMMARY_CREATE"
    PLAN_CREATE = "PLAN_CREATE"
    DERIVED_MEMORY_CREATE = "DERIVED_MEMORY_CREATE"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    AGENT_OUTPUT = "AGENT_OUTPUT"
    CONTEXT_RESET = "CONTEXT_RESET"


@dataclass(frozen=True)
class TraceEvent:
    """One append-only observation. IDs are strings in a shared artifact namespace."""

    run_id: str
    event_type: EventType
    artifact_id: str | None = None
    parent_artifact_ids: tuple[str, ...] = ()
    memory_ids: tuple[str, ...] = ()
    task_id: str | None = None
    payload: Metadata = field(default_factory=dict)
    framework: str | None = None
    backend: str | None = None
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.run_id or not self.event_id:
            raise ValueError("Trace run_id and event_id must not be empty")


class TraceRecorder:
    """One recorder per episode arm. No global recording state."""

    def __init__(self, run_id: str, path: Path | None, redactor: Redactor | None = None):
        self.run_id = run_id
        self.path = path
        self.redactor = redactor or Redactor()
        self._events: list[TraceEvent] = []
        self._ids: set[str] = set()
        self._lock = threading.Lock()
        if path is not None:
            path.touch(exist_ok=False)

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        """Return independent observations, safe from consumer mutation."""
        from copy import deepcopy
        with self._lock:
            return tuple(deepcopy(self._events))

    def record(self, event: TraceEvent) -> None:
        """Append one event after validation and redaction."""
        if event.run_id != self.run_id:
            raise ValueError("Trace event belongs to a different run")
        payload = self.redactor.clean(event)
        line = json.dumps(payload, allow_nan=False) + "\n"
        payload["event_type"] = EventType(payload["event_type"])
        payload["parent_artifact_ids"] = tuple(payload["parent_artifact_ids"])
        payload["memory_ids"] = tuple(payload["memory_ids"])
        with self._lock:
            if event.event_id in self._ids:
                raise ValueError(f"Duplicate trace event ID: {event.event_id}")
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
            self._events.append(TraceEvent(**payload))
            self._ids.add(event.event_id)



@dataclass(frozen=True)
class ProvenanceGraph:
    """Historical observed influence. Cycles are possible for updated artifacts."""

    nodes: frozenset[str]
    edges: frozenset[tuple[str, str]]

    def descendants(self, roots: tuple[str, ...]) -> frozenset[str]:
        """Return reachable non-root artifacts; this is not an affected-state oracle."""
        adjacency: dict[str, set[str]] = {}
        for parent, child in self.edges:
            adjacency.setdefault(parent, set()).add(child)
        visited = set(roots)
        pending = list(roots)
        while pending:
            for child in adjacency.get(pending.pop(), ()):
                if child not in visited:
                    visited.add(child)
                    pending.append(child)
        return frozenset(visited.difference(roots))


def build_provenance(events: Iterable[TraceEvent]) -> ProvenanceGraph:
    """Create u -> v only when v explicitly names u as an observed parent.

    Memory references alone do not establish influence. The graph unions history;
    repairs do not erase old edges. Version artifact IDs for temporal reasoning.
    """
    nodes: set[str] = set()
    edges: set[tuple[str, str]] = set()
    for event in events:
        nodes.update(event.parent_artifact_ids)
        if event.artifact_id is not None:
            nodes.add(event.artifact_id)
            edges.update((parent, event.artifact_id) for parent in event.parent_artifact_ids)
    return ProvenanceGraph(frozenset(nodes), frozenset(edges))


class RunFormatter(logging.Formatter):
    """Redact log messages in both console and serialized output."""

    def __init__(self, run_id: str, redactor: Redactor, structured: bool):
        super().__init__()
        self.run_id, self.redactor, self.structured = run_id, redactor, structured

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        message = self.redactor.clean(message)
        if self.structured:
            return json.dumps({"timestamp": utc_now(), "run_id": self.run_id,
                               "level": record.levelname, "message": message})
        return f"[{self.run_id}] {record.levelname}: {message}"


def make_logger(run_id: str, path: Path, redactor: Redactor) -> logging.Logger:
    """Create a local logger; the runner closes its handlers on every exit path."""
    logger = logging.Logger(f"memcure.{run_id}", level=logging.INFO)
    from memcure.core.progress import progress_active
    handlers: list[tuple[logging.Handler, bool]] = [(logging.FileHandler(path, encoding="utf-8"), True)]
    if not progress_active():
        handlers.append((logging.StreamHandler(), False))
    for handler, structured in handlers:
        handler.setFormatter(RunFormatter(run_id, redactor, structured))
        logger.addHandler(handler)
    return logger
