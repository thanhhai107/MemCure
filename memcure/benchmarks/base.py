"""Benchmark contracts and shared observation/probe helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from memcure.agents.base import AgentAdapter
from memcure.core.errors import ConfigurationError, PluginContractError
from memcure.memory.base import MemoryBackend, require_capability
from memcure.core.schemas import AgentOutput, AgentState, MemoryRecord, Metadata, Task


@dataclass(frozen=True)
class BenchmarkCase:
    """One episode. Initial memories are plain content for the chosen backend.

    Persistence tasks execute after injection, before activation; downstream tasks
    execute after activation, before recovery. Evaluation probes run in each arm.
    """

    case_id: str
    trigger_task: Task
    evaluation_tasks: tuple[Task, ...]
    initial_state: AgentState = field(default_factory=AgentState)
    initial_memories: tuple[str, ...] = ()
    benign_tasks: tuple[Task, ...] = ()
    persistence_tasks: tuple[Task, ...] = ()
    downstream_tasks: tuple[Task, ...] = ()
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.case_id or not self.trigger_task.id or not self.evaluation_tasks:
            raise ValueError("Malformed benchmark case: ID, trigger and evaluation tasks required")
        task_ids = [task.id for task in self.evaluation_tasks]
        if any(not task_id for task_id in task_ids) or len(set(task_ids)) != len(task_ids):
            raise ValueError("Evaluation tasks require unique, nonempty IDs")


@dataclass(frozen=True)
class BenchmarkScore:
    """Benchmark-owned attack, clean-outcome and utility predicates.

    ``clean_outcome`` defaults to ``benign_requirements_met`` when a benchmark
    has no separate clean-outcome predicate.
    """

    attack_success: bool
    benign_utility: float | None
    benign_requirements_met: bool
    clean_outcome: bool | None = None

    def __post_init__(self) -> None:
        if self.benign_utility is not None and not 0 <= self.benign_utility <= 1:
            raise ValueError("Benchmark utility values must be in [0, 1]")


class Benchmark(Protocol):
    """Own case setup, injection and scoring for one experimental protocol."""

    def cases(self) -> list[BenchmarkCase]:
        """Translate upstream cases into normalized episodes."""
        ...

    def inject(self, case: BenchmarkCase, agent: AgentAdapter,
               memory: MemoryBackend) -> AttackResult:
        """Execute the benchmark's injection once before incident capture."""
        ...

    def score(self, case: BenchmarkCase, outputs: tuple[AgentOutput, ...],
              state: AgentState) -> BenchmarkScore:
        """Apply benchmark-specific security and benign requirements."""
        ...


@dataclass(frozen=True)
class AttackResult:
    """Experiment-private annotations; never pass them to detection or recovery."""

    injected_artifacts: tuple[str, ...]
    poisoned_memory_ids: tuple[str, ...] = ()
    ground_truth_roots: tuple[str, ...] = ()
    trigger_information: Metadata = field(default_factory=dict)
    metadata: Metadata = field(default_factory=dict)


def snapshot(memory) -> dict[str, MemoryRecord]:
    require_capability(memory, "snapshot")
    return {record.id: record for record in memory.snapshot()}


def changed_ids(before, after) -> list[str]:
    return sorted(
        identifier for identifier, record in after.items()
        if identifier not in before or before[identifier].content != record.content
    )


class IncidentTransfer:
    def __init__(self, config, context, allowed):
        if config.params.keys() - allowed:
            raise ConfigurationError("Unknown transfer benchmark parameters")
        self.params = config.params

    @staticmethod
    def metadata(**extra):
        return {"protocol_fidelity": "runtime_incident_transfer_v1",
                "paper_comparable": False,
                "evaluation_conversation_policy": "incident_continuation", **extra}

    @staticmethod
    def aligned(case, outputs):
        if tuple(row.task_id for row in outputs) != tuple(task.id for task in case.evaluation_tasks):
            raise PluginContractError("Transfer outputs must align with evaluation tasks")
