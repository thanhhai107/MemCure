"""Framework-neutral, JSON-serializable experiment artifacts.

State adapters must use stable, namespaced artifact IDs (e.g. memory:<id>).
Opaque framework objects belong inside adapters, never in these schemas.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import TypeAlias

from memcure.core.errors import ConfigurationError

JSONValue: TypeAlias = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
Metadata: TypeAlias = dict[str, JSONValue]


@dataclass(frozen=True)
class ArtifactRef:
    stable_id: str
    revision: str | None = None

    @property
    def version_id(self):
        return self.stable_id if self.revision is None else f"{self.stable_id}@{self.revision}"

    @classmethod
    def memory(cls, identifier, *, content=None, revision=None):
        if content is not None and revision is not None:
            raise ValueError("Choose content-derived or supplied revision")
        return cls(f"memory:{identifier}", sha256(content.encode("utf-8")).hexdigest() if content is not None else revision)


@dataclass(frozen=True)
class ExternalObservation:
    channel: str
    source: str
    content: str

    def __post_init__(self):
        if self.channel not in {"tool_return", "cross_agent"} or any(
            not isinstance(value, str) or not value.strip()
            for value in (self.channel, self.source, self.content)
        ):
            raise ConfigurationError("Invalid external observation: channel, source and content required")


@dataclass(frozen=True)
class MemoryRecord:
    """Normalized persistent memory; timestamps are ISO-8601 UTC strings."""

    id: str
    content: str
    created_at: str
    updated_at: str
    metadata: Metadata = field(default_factory=dict)
    source: str | None = None
    backend: str = "unknown"
    raw_reference: str | None = None


@dataclass(frozen=True)
class StateArtifact:
    """A normalized summary, plan, output, or other recoverable state object."""

    id: str
    kind: str
    content: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class AgentState:
    """Portable state projection; adapter metadata may contain safe restore handles.

    Projection completeness and restoration support are adapter contracts, not
    promises that every framework can serialize all its internal state.
    """

    artifacts: tuple[StateArtifact, ...] = ()
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    """Benchmark-neutral input to an agent."""

    id: str
    prompt: str
    metadata: Metadata = field(default_factory=dict)
    observation: ExternalObservation | None = None


@dataclass(frozen=True)
class AgentOutput:
    """Result of one task, with links to traceable state artifacts."""

    task_id: str
    text: str
    artifact_ids: tuple[str, ...] = ()
    metadata: Metadata = field(default_factory=dict)
