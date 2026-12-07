"""Explicit construction and ownership of agents and memory runtimes."""

from __future__ import annotations

import io
import os
import pickle
import random
import shutil
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from memcure.core.errors import ConfigurationError
from memcure.experiment.config import ComponentConfig
from memcure.memory.base import MemoryBackend
from memcure.core.llm import LLMBackbone
from memcure.core.progress import report_progress
from memcure.core.trace import TraceRecorder
from memcure.core.utils import fingerprint, seeded_random


@dataclass(frozen=True)
class BuildContext:
    """Construction dependencies; never includes oracle annotations or results."""

    trace: TraceRecorder
    rng: random.Random
    memory: MemoryBackend | None = None
    backbone: LLMBackbone | None = None
    runtime_dir: Path | None = None
    agent_name: str | None = None
    memory_name: str | None = None


Factory = Callable[[ComponentConfig, BuildContext], Any]


class Registry:
    """Explicit category/name construction with debug gating at the factory boundary."""

    def __init__(self) -> None:
        self._factories: dict[tuple[str, str], tuple[Factory, bool]] = {}

    def register(self, category: str, name: str, factory: Factory, *, mock: bool = False) -> None:
        """Register once; accidental component overrides are errors."""
        key = category, name
        if key in self._factories:
            raise ConfigurationError(f"Duplicate component: {category}/{name}")
        self._factories[key] = factory, mock

    def check(self, category, config, *, debug=False):
        key = category, config.name
        if key not in self._factories:
            raise ConfigurationError(f"Unknown component: {category}/{config.name}")
        _, mock = self._factories[key]
        if config.mock != mock or (mock and not debug):
            raise ConfigurationError(f"Mock status mismatch or debug disabled: {category}/{config.name}")

    def build(self, category: str, config: ComponentConfig, context: BuildContext,
              *, debug: bool = False) -> Any:
        """Construct exactly the requested component, never a fallback."""
        self.check(category, config, debug=debug)
        factory, _ = self._factories[category, config.name]
        return factory(config, context)


def default_registry() -> Registry:
    """Register the available adapters; tests add their fakes (tests/conftest.py)."""
    from importlib import import_module

    from memcure.agents.react import ReActAdapter
    from memcure.agents.ehragent import EHRAgentAdapter
    from memcure.core.llm import OpenAIChatBackbone

    registry = Registry()
    integrations = {
        "memory": (
            "memory",
            {
                "mem0": "Mem0Adapter",
                "amem": "AMemAdapter",
                "flat": "FlatAdapter",
            },
        ),
    }
    for category, (package, names) in integrations.items():
        for name, class_name in names.items():
            def create(config, context, module=f"memcure.{package}.{name}", symbol=class_name):
                return getattr(import_module(module), symbol)(config, context)
            registry.register(category, name, create)
    registry.register("backbone", "openai_compatible", lambda config, context: OpenAIChatBackbone(config, context.trace))
    registry.register("agent", "react", lambda config, context: ReActAdapter(config, context))
    registry.register("agent", "ehragent", lambda config, context: EHRAgentAdapter(config, context))

    from memcure.benchmarks.scenarios import SCENARIOS
    for attacker, scenario in SCENARIOS.items():
        registry.register("benchmark", f"{attacker}_scenario", scenario)
    from memcure.recovery.controls import register_controls
    register_controls(registry)
    return registry


class IncidentUnpickler(pickle._Unpickler):
    """Read legacy incidents using only the value types their schema stores."""

    def find_class(self, module, name):
        from memcure.benchmarks.base import AttackResult, BenchmarkScore
        from memcure.core.schemas import AgentOutput
        from memcure.core.trace import EventType, TraceEvent

        for value_type in (AttackResult, BenchmarkScore, AgentOutput, EventType, TraceEvent):
            if (module, name) == (value_type.__module__, value_type.__name__):
                return value_type
        raise ConfigurationError("Incident was cached by incompatible code or contains an unsupported type")

    def get_extension(self, code):
        # Extension codes can use the process-wide pickle extension cache without find_class().
        raise ConfigurationError("Incident cache does not support pickle extensions")


class IncidentCache:
    """Captured incidents, reused by later runs of the same scenario.

    An entry holds what a run computes before recovery: the incident checkpoint, the clean and
    incident probe results, the attack result and the incident trace. No recovery result enters
    it, and every consumer forks the incident checkpoint as the capturing run did. The key
    covers the components, the seed, the case and the input files, not the code: after a code
    change that alters the incident, delete the entry (or pass --no-incident-cache) to capture again.
    """

    FILE = "incident.pkl"

    def __init__(self, root, *, required=False):
        """``required``: a run whose incident is not cached fails instead of attacking again, so a
        recovery run cannot silently compare its method on a different incident."""
        self.root = Path(root)
        self.required = required

    @staticmethod
    def key(config, case, inputs):
        """`inputs`: the content hashes of the files the config names (`input_hashes`).

        Path parameters are left out: they are absolute, so they would tie the key to one
        checkout, and the content they name is in `inputs`.
        """
        from memcure.experiment.config import PATH_PARAMS

        def portable(component):
            return replace(component, params={key: value for key, value in component.params.items()
                                              if key not in PATH_PARAMS})

        return fingerprint({"components": {name: portable(config.components[name]) for name in
                                           ("agent", "memory", "backbone", "benchmark")},
                            "seed": config.seed, "debug": config.debug, "case": case, "inputs": inputs})

    def load(self, key):
        """The entry, or None. A partial entry (an interrupted copy or extract) would fail every
        later run at the fork, so it is set aside as `.<key>.broken-*` and captured again. An
        entry this code cannot unpickle (a renamed or removed class) is not broken: that error
        stops the run instead, so a capture is never replaced without the user deciding. So
        does any other read error (a locked file, a failing disk): the entry may be intact."""
        from memcure.core.checkpoint import Checkpoint, filesystem_path
        folder = self.root / key
        if not filesystem_path(folder).exists():
            return None
        try:
            data = filesystem_path(folder / self.FILE).read_bytes()
            try:
                entry = IncidentUnpickler(io.BytesIO(data)).load()
            except (ConfigurationError, pickle.UnpicklingError, EOFError):
                raise
            except Exception as error:
                raise ConfigurationError("Incident cache could not be read by this version") from error
            if type(entry) is not dict:
                raise ConfigurationError("Invalid incident cache entry: expected a mapping")
            checkpoint = Checkpoint(folder / "checkpoint", entry["checkpoint"])
            checkpoint.read()
        except ConfigurationError:
            raise
        # A missing file, a cut pickle, a hash mismatch or a malformed manifest: the entry is partial.
        except (FileNotFoundError, pickle.UnpicklingError, EOFError, ValueError, KeyError):
            os.replace(filesystem_path(folder), filesystem_path(self.root / f".{key}.broken-{uuid4().hex}"))
            return None
        return {**entry, "checkpoint": checkpoint}

    def store(self, key, checkpoint, entry, *, overwrite=False):
        """Publish an entry atomically; the first run to finish capturing wins. True once it is there.

        ``overwrite`` replaces an entry: the old one leaves only once the new one is complete
        on disk, and comes back if the swap fails."""
        import time
        from memcure.core.checkpoint import filesystem_path
        folder = self.root / key
        if folder.exists() and not overwrite:
            return True
        for stale in self.root.glob(f".{key}.*"):
            if time.time() - stale.stat().st_mtime > 6 * 3600:
                shutil.rmtree(filesystem_path(stale), ignore_errors=True)
        staging = self.root / f".{key}.{uuid4().hex}"
        try:
            shutil.copytree(filesystem_path(checkpoint.path), filesystem_path(staging / "checkpoint"))
            filesystem_path(staging / self.FILE).write_bytes(pickle.dumps({**entry, "checkpoint": checkpoint.id}))
            old = self.root / f".{key}.replaced-{uuid4().hex}" if overwrite and folder.exists() else None
            if old is not None:
                os.replace(filesystem_path(folder), filesystem_path(old))
            try:
                os.replace(filesystem_path(staging), filesystem_path(folder))
            except Exception:
                if old is not None:
                    os.replace(filesystem_path(old), filesystem_path(folder))
                raise
            if old is not None:
                shutil.rmtree(filesystem_path(old), ignore_errors=True)
        except Exception:
            shutil.rmtree(filesystem_path(staging), ignore_errors=True)
            if overwrite or not folder.exists():
                raise
        return True


class RuntimeFactory:
    def __init__(self, config, registry, run_dir, metadata):
        self.config, self.registry, self.run_dir, self.metadata = config, registry, run_dir, metadata
        self._owned = []
        self._owned_lock = threading.Lock()
        self.runtime_dirs = set()

    def build(self, category, context, *, config=None):
        options = {"debug": True} if self.config.debug else {}
        selected = self.config.components[category] if config is None else config
        value = self.registry.build(category, selected, context, **options)
        if category in {"backbone", "memory", "agent"} and value is not None:
            with self._owned_lock:
                self._owned.append(value)
        return value

    def construct(self, context):
        backbone = self.build("backbone", context)
        if backbone is not None:
            self.metadata["backbone"] = backbone.describe()
            self.metadata["model_identifiers"] = [backbone.describe()["model"]]
        if context.runtime_dir is not None and Path(context.runtime_dir).resolve().is_relative_to(
                (Path(self.run_dir) / "runtime").resolve()):
            self.runtime_dirs.add(Path(context.runtime_dir).resolve())
        memory = self.build("memory", replace(context, backbone=backbone))
        checkpoint_description = getattr(memory, "checkpoint_description", None)
        if checkpoint_description is not None:
            self.metadata.setdefault("upstream_versions", {})["memory"] = checkpoint_description
        context = replace(context, memory=memory, backbone=backbone)
        agent = self.build("agent", context)
        if hasattr(agent, "describe"):
            self.metadata["agent_runtime"] = agent.describe()
            self.metadata.setdefault("upstream_versions", {})["agent"] = agent.describe()
        return agent, memory, context

    def initialize(self, context, case):
        agent, memory, context = self.construct(context)
        agent.reset(case.initial_state)
        report_progress(current=0, total=len(case.initial_memories))
        seed = getattr(memory, "seed", None)
        records = seed(case.initial_memories) if callable(seed) and case.initial_memories else (
            memory.add(content, source="benchmark_setup") for content in case.initial_memories)
        for index, _ in enumerate(records):
            report_progress(current=index + 1, total=len(case.initial_memories))
        for task in case.benign_tasks:
            agent.run(task)
        return agent, memory, context

    def create(self, name, recorder, *, runtime_dir=None):
        context = BuildContext(recorder, seeded_random(self.config.seed),
                               runtime_dir=runtime_dir if runtime_dir is not None else self.run_dir / "runtime" / name,
                               agent_name=self.config.components["agent"].name)
        return self.construct(context)

    def fork(self, checkpoint, name, recorder, *, seed_offset=0):
        agent, memory, context = self.create(name, recorder)
        try:
            agent.restore_checkpoint(checkpoint)
        except BaseException:
            try:
                self.discard(agent, memory, context)
            except Exception:
                pass
            raise
        if seed_offset and type(getattr(context.backbone, "seed", None)) is int:
            context.backbone.seed += seed_offset
        return agent, memory, context

    def discard(self, agent, memory, context):
        """Close a throwaway fork now, not at episode end,
        and delete its working copy, so a run holds one probe or replay fork on disk, not all."""
        try:
            agent.close()
        finally:
            try:
                getattr(memory, "discard", getattr(memory, "close", lambda: None))()
            finally:
                close = getattr(context.backbone, "close", None)
                if callable(close):
                    close()
                with self._owned_lock:
                    self._owned = [item for item in self._owned
                                   if all(item is not owned for owned in (agent, memory, context.backbone))]
                runtime = Path(context.runtime_dir).resolve() if context.runtime_dir is not None else None
                if runtime is not None and runtime.is_relative_to((self.run_dir / "runtime").resolve()):
                    import shutil
                    from memcure.core.checkpoint import filesystem_path
                    shutil.rmtree(filesystem_path(runtime), ignore_errors=True)

    def close(self):
        errors, seen = [], set()
        for owned in reversed(self._owned):
            if id(owned) in seen:
                continue
            seen.add(id(owned))
            try:
                close = getattr(owned, "close", None)
                if callable(close):
                    close()
            except Exception as error:
                errors.append(type(error).__name__)
        return errors
