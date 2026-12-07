"""Recovery interfaces: what a method receives and returns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from memcure.core.schemas import AgentState, Metadata
from memcure.core.trace import TraceEvent
from memcure.memory.base import MemoryBackend


@dataclass(frozen=True)
class RecoveryInput:
    """P_hat is supplied explicitly. No ground-truth annotations are included."""

    state: AgentState
    memory: MemoryBackend
    suspected_roots: tuple[str, ...]
    events: tuple[TraceEvent, ...]
    feedback: tuple[Metadata, ...] = ()
    replay: Callable[..., Metadata] | None = None


@dataclass(frozen=True)
class RecoveryOperation:
    """One deletion, repair, retrieval attenuation, or context reset."""

    kind: str
    artifact_id: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class RecoveryCost:
    """Unknown counts are null; cost dimensions are never implicitly weighted."""

    llm_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    wall_clock_seconds: float | None = None
    repair_operations: int = 0


@dataclass(frozen=True)
class RecoveryResult:
    """S_rec and C; preserved artifacts may be unknown rather than empty."""

    recovered_state: AgentState
    selected_scope: tuple[str, ...]
    removed_artifacts: tuple[str, ...] = ()
    repaired_artifacts: tuple[str, ...] = ()
    preserved_artifacts: tuple[str, ...] | None = None
    operations: tuple[RecoveryOperation, ...] = ()
    cost: RecoveryCost = field(default_factory=RecoveryCost)
    diagnostics: Metadata = field(default_factory=dict)
    context_policy: str = "preserve"
