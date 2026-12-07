"""Memory capabilities are promises, not emulated backend features."""

from __future__ import annotations

from builtins import list as List
from dataclasses import dataclass
from typing import Protocol

from memcure.core.errors import ConfigurationError, UnsupportedCapability
from memcure.core.schemas import MemoryRecord, Metadata


@dataclass(frozen=True)
class MemoryCapabilities:
    """Optional operations. add/get are required; search can be framework-owned."""

    delete: bool = False
    update: bool = False
    list: bool = False
    provenance: bool = False
    snapshot: bool = False
    search: bool = True


class MemoryReader(Protocol):
    """Observable reads granted to diagnosis without mutation methods."""

    capabilities: MemoryCapabilities

    def get(self, memory_id: str) -> MemoryRecord: ...
    def search(self, query: str, *, limit: int = 10) -> List[MemoryRecord]: ...
    def list(self) -> List[MemoryRecord]: ...
    def snapshot(self) -> List[MemoryRecord]: ...


class MemoryBackend(MemoryReader, Protocol):
    """Unsupported optional methods must raise UnsupportedCapability."""

    capabilities: MemoryCapabilities

    def add(self, content: str, *, metadata: Metadata | None = None,
            source: str | None = None) -> MemoryRecord:
        """Persist content and return its normalized record."""
        ...

    def get(self, memory_id: str) -> MemoryRecord:
        """Read one record; missing IDs raise KeyError."""
        ...

    def search(self, query: str, *, limit: int = 10) -> List[MemoryRecord]:
        """Retrieve records according to documented backend search semantics."""
        ...

    def update(self, memory_id: str, content: str) -> MemoryRecord:
        """Update an existing memory when supported."""
        ...

    def delete(self, memory_id: str) -> None:
        """Remove an existing memory when supported."""
        ...

    def list(self) -> List[MemoryRecord]:
        """Enumerate records when supported."""
        ...

    def snapshot(self) -> List[MemoryRecord]:
        """Export an independent record snapshot; this does not imply restore."""
        ...


def reject_unknown_params(params, allowed: set[str], backend: str) -> None:
    """Adapters read their settings with defaults: a misspelled key would run with the default."""
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ConfigurationError(f"Unknown {backend} parameters: {', '.join(unknown)}")


def require_capability(memory: MemoryBackend, capability: str) -> None:
    """Reject absent/unknown capabilities before executing optional operations."""
    if not getattr(memory.capabilities, capability, False):
        raise UnsupportedCapability(f"Memory backend does not support {capability!r}")
