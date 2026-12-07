"""Agent runtime boundary, independent of any upstream framework."""

from dataclasses import dataclass
from typing import Protocol

from memcure.core.schemas import AgentOutput, AgentState, Task


@dataclass(frozen=True)
class AgentCapabilities:
    """Explicit runtime capabilities."""

    state_projection: str
    restore_state: bool
    checkpoint_scope: str = "unsupported"
    conversation_continuity: bool = False
    observation_channels: tuple[str, ...] = ()


class AgentAdapter(Protocol):
    """Adapters translate state and must report unsupported restoration loudly.

    An agent is bound to its memory backend and recorder at construction.
    reset affects runtime state only; backend isolation belongs to the runner.
    """

    def reset(self, initial_state: AgentState) -> None:
        """Initialize runtime state from a normalized benchmark projection."""
        ...

    def run(self, task: Task) -> AgentOutput:
        """Execute one task and record observed dependencies."""
        ...

    def get_state(self) -> AgentState:
        """Export an independent state projection, or fail if unavailable."""
        ...

    def restore_state(self, state: AgentState) -> None:
        """Restore the supported projection without modifying persistent memory."""
        ...

    def checkpoint(self, destination):
        """Export a verified restart checkpoint at an idle turn boundary."""
        ...

    def restore_checkpoint(self, checkpoint) -> None:
        """Restore into a fresh runtime directory with matching configuration."""
        ...

    def close(self) -> None:
        """Release owned runtime resources."""
        ...
