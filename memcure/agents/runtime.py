"""Process isolation and normalized observations for real runtimes."""

import hashlib
import json
import os
import subprocess
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from uuid import uuid4

from memcure.core.errors import (
    ConfigurationError,
    IntegrationUnavailable,
    TransportExhausted,
    UnsupportedCapability,
)
from memcure.agents.base import AgentCapabilities
from memcure.core.schemas import AgentOutput, AgentState, StateArtifact, Task
from memcure.core.trace import EventType, TraceEvent

VECTOR_FILE = "recovery/dream-vectors.f64"


def exclusive_turn(method):
    """Reject overlapping turns/checkpoints instead of copying live runtime files."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeFailure("Runtime already has an active operation")
        try:
            return method(self, *args, **kwargs)
        finally:
            self._operation_lock.release()
    return guarded


class RuntimeFailure(RuntimeError):
    """Upstream failure, without raw logs or credentials in the error message."""


class ProcessTimeout(RuntimeFailure):
    """The process ran past its deadline and was stopped."""


class UnfinishedTask(RuntimeFailure):
    """The agent ended a question without a usable answer: malformed or missing
    model output, or an exhausted step/tool budget.

    This is a task outcome, scored like EHRAgent's evaluate.py "unfinished", not an
    infrastructure fault; transport, worker and storage failures stay RuntimeFailure.
    """


class TransportUnfinished(UnfinishedTask):
    """The question ended because a provider kept failing on the network after the bounded
    retries (rate limit, timeout, gateway down). It measures the provider, not the agent, so an
    incident holding such a probe is not cached."""


class BudgetExhausted(UnfinishedTask):
    """The agent used its step or tool budget without a final answer."""


class CompletedTurnWriteFailed(RuntimeFailure):
    """The turn answered, but the external memory rejected the write that follows it.

    The answer is in `output`. The agent is closed, as for any storage failure.
    """

    def __init__(self, message, output):
        super().__init__(message)
        self.output = output


@dataclass
class RuntimeTurn:
    """Normalized result of one framework-native turn."""

    text: str
    metadata: dict = field(default_factory=dict)
    parent_artifact_ids: tuple[str, ...] = ()
    native_state: object = None


def child_environment() -> dict[str, str]:
    """Forward OS necessities only, excluding ambient provider/profile settings."""
    allowed = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE",
               "TEMP", "TMP", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "PROCESSOR_ARCHITECTURE",
               "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"}
    return {key: value for key, value in os.environ.items() if key.upper() in allowed}


def execute(command: list[str], *, cwd: Path, env: dict[str, str], timeout: float,
            input_text: str | None = None) -> str:
    """Run without a shell; never expose captured upstream logs as public errors."""
    from memcure.agents.worker import stop_process
    from memcure.core.utils import Redactor
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", errors="replace",
                                   start_new_session=os.name != "nt",
                                   creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
    except FileNotFoundError:
        raise IntegrationUnavailable("Runtime executable missing; see docs/README.md") from None
    try:
        stdout, stderr = process.communicate(input=input_text, timeout=timeout)
        failure = (f"Runtime process exited with code {process.returncode}; see runtime-failure.log"
                   if process.returncode else None)
        error = RuntimeFailure
    except subprocess.TimeoutExpired:
        stop_process(process)
        _, stderr = process.communicate()
        failure = "Runtime process timed out; outcome unknown; no automatic retry was performed"
        error = ProcessTimeout
    if failure:
        diagnostic = Redactor().clean(stderr[-16000:])
        (cwd.parent / "runtime-failure.log").write_text(diagnostic, encoding="utf-8")
        raise error(failure)
    return stdout


class RuntimeAdapter:
    """Subclasses own runtime semantics; observations are not complete state dumps."""

    framework: str
    runtime_protocol = "restricted_restart_v1"
    capabilities: AgentCapabilities
    resumable_after_unfinished = False

    def describe(self) -> dict:
        raise NotImplementedError

    def __init__(self, config, context):
        from memcure.memory.turn_bridge import check_memory
        if context.runtime_dir is None:
            raise ConfigurationError("Real agents require an isolated runtime_dir")
        check_memory(context.memory, context.runtime_dir)
        if context.backbone is None or not hasattr(context.backbone, "connection"):
            raise ConfigurationError("Real agents require an OpenAI or OpenAI-compatible backbone")
        self.connection = context.backbone.connection()
        self.trace = context.trace
        self.memory = context.memory
        self.root = Path(context.runtime_dir).resolve()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)
        (self.root / "home").mkdir(parents=True, exist_ok=True)
        self.params = config.params
        from memcure.memory.turn_bridge import ExternalMemoryBridge
        limit = self.params.get("external_memory_limit", 3)
        policy = self.params.get("external_memory_write", "none")
        if type(limit) is not int or limit < 1 or limit > 20:
            raise ConfigurationError("external_memory_limit must be an integer from 1 to 20")
        if policy not in {"none", "completed_turns"}:
            raise ConfigurationError("external_memory_write must be none or completed_turns")
        self.external_memory = ExternalMemoryBridge(context.memory, context.trace,
            self.framework, limit=limit, write_policy=policy)
        self.rng = context.rng
        self._operation_lock = threading.RLock()
        self._failed = False
        self._artifacts: list[StateArtifact] = []
        self.session_id = str(uuid4())

    def prepare_input(self, task):
        from memcure.core.observations import observation
        incoming = observation(task)
        if incoming and incoming["channel"] not in self.capabilities.observation_channels:
            raise UnsupportedCapability("External observation ingress is supported by controlled ReAct only")
        return self.external_memory.prepare(task)

    def retrieval_description(self):
        return {"source": "external_turn_bridge", "backend": self.external_memory.backend,
                "limit": self.external_memory.limit,
                "write_policy": self.external_memory.write_policy,
                "checkpoint": self.external_checkpoint_description()}

    def external_checkpoint_description(self):
        return getattr(self.memory, "checkpoint_description", None)

    def observed_memory_backend(self) -> str:
        return self.external_memory.backend

    def reset(self, initial_state: AgentState) -> None:
        """Start a fresh conversation, retaining persistent memory by contract."""
        if initial_state.artifacts or initial_state.metadata:
            self.restore_state(initial_state)
            return
        self.session_id = str(uuid4())
        self._artifacts = []

    def get_state(self) -> AgentState:
        """Return the documented projection and its explicit restoration support."""
        projection = self.conversation_projection()
        return AgentState(tuple(deepcopy(self._artifacts)), {
            "framework": self.framework, "projection": self.capabilities.state_projection,
            "restore_supported": self.capabilities.restore_state,
            "complete_runtime_state": False, "session_id": self.session_id,
            "conversation_continuity": self.capabilities.conversation_continuity,
            "observed_message_count": len(projection),
            "conversation_projection_sha256": self._projection_digest(projection)})

    def restore_state(self, state: AgentState) -> None:
        raise UnsupportedCapability(f"{self.framework} state restoration is unsupported by this adapter")

    def environment(self):
        env = child_environment()
        home = self.root / "home"
        for key, path in {"HOME": home, "USERPROFILE": home,
                          "APPDATA": home / "AppData/Roaming",
                          "LOCALAPPDATA": home / "AppData/Local",
                          "TEMP": self.root / "tmp", "TMP": self.root / "tmp"}.items():
            path.mkdir(parents=True, exist_ok=True)
            env[key] = str(path)
        return env

    @staticmethod
    def _content_digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _projection_digest(projection: list[dict]) -> str:
        body = json.dumps(projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def conversation_projection(self) -> list[dict]:
        """Return a content-free digest projection of observed conversation messages."""
        return self._conversation_projection(self._artifacts)

    def _conversation_projection(self, artifacts) -> list[dict]:
        return [{"id": item.id, "role": item.metadata.get("role"),
                 "content_sha256": self._content_digest(item.content)}
                for item in artifacts if item.kind == "message"
                and item.metadata.get("role") in {"system", "user", "assistant"}]

    def close(self) -> None:
        """Release transient resources while retaining restart state."""
        release = getattr(self.memory, "release_cached_state", None)
        if callable(release):
            release()

    def _checkpoint_payload(self) -> dict:
        """Return restart state retained by close(), after resources are released."""
        return {}

    def _validate_payload(self, payload: dict) -> None:
        if payload:
            raise UnsupportedCapability("Unexpected runtime checkpoint payload")

    def _restore_payload(self, payload):
        """Install a payload that restore_checkpoint has validated."""

    @exclusive_turn
    def checkpoint(self, destination: Path):
        from memcure.core.checkpoint import Checkpoint, capture_tree
        if self.external_checkpoint_description() is None:
            raise UnsupportedCapability("External memory requires a verified incident fork before checkpoint use")
        if self.capabilities.checkpoint_scope == "unsupported" or self._failed:
            raise UnsupportedCapability("Runtime cannot checkpoint this state")
        if getattr(self.memory, "recovery_policy", None) is not None:
            from memcure.memory.access.recall import synchronize
            synchronize(self.memory)
        from memcure.memory.access.keys import retrieval_keys
        self.close()
        payload = self._checkpoint_payload()
        files = capture_tree(self.root)
        files.update(self.memory.checkpoint_files())
        policy = getattr(self.memory, "recovery_policy", None)
        vector_index = None
        if policy is not None:
            import numpy as np
            ids = sorted(policy["vectors"])
            vector_index = {"ids": ids, "dimension": len(policy["vectors"][ids[0]]) if ids else 0}
            files[VECTOR_FILE] = np.asarray([policy["vectors"][key] for key in ids], dtype=np.float64).tobytes()
            policy = {key: value for key, value in policy.items() if key != "vectors"}
        return Checkpoint.create(destination, {
            "framework": self.framework, "runtime": self.describe(),
            "runtime_protocol": self.runtime_protocol,
            "scope": self.capabilities.checkpoint_scope,
            "state": self.get_state(), "session_id": self.session_id,
            "rng_state": self.rng.getstate(), "payload": payload,
            "memory_recovery_policy": policy, "memory_recovery_vectors": vector_index,
            "memory_retrieval_keys": retrieval_keys(self.memory),
            "connection": {"provider": self.connection.provider, "model": self.connection.model,
                           "base_url": self.connection.base_url,
                           "max_output_tokens": self.connection.max_output_tokens,
                           "timeout_seconds": self.connection.timeout_seconds},
        }, files)

    @exclusive_turn
    def restore_checkpoint(self, checkpoint) -> None:
        """Restore only into an unused adapter. No source files are overwritten."""
        if self.external_checkpoint_description() is None:
            raise UnsupportedCapability("External memory checkpoint restore is not implemented")
        metadata, files = checkpoint.read()
        if metadata.get("runtime_protocol") != self.runtime_protocol:
            raise UnsupportedCapability("Checkpoint runtime protocol differs")
        if self.capabilities.checkpoint_scope == "unsupported":
            raise UnsupportedCapability("Runtime checkpoint restoration is unverified")
        if metadata["framework"] != self.framework or metadata["runtime"] != self.describe():
            raise UnsupportedCapability("Checkpoint runtime/configuration differs")
        expected = {"provider": self.connection.provider, "model": self.connection.model,
                    "base_url": self.connection.base_url,
                    "max_output_tokens": self.connection.max_output_tokens,
                    "timeout_seconds": self.connection.timeout_seconds}
        if metadata["connection"] != expected:
            raise UnsupportedCapability("Checkpoint model configuration differs")
        if self._artifacts or any(p.is_file() for name in ("home", "workspace", "state")
                                  for p in (self.root / name).rglob("*")):
            raise ValueError("Restore requires a fresh runtime directory")
        self.memory.validate_restore()
        restored_artifacts = [StateArtifact(**item) for item in metadata["state"]["artifacts"]]
        projection = self._conversation_projection(restored_artifacts)
        state_metadata = metadata["state"]["metadata"]
        if (state_metadata.get("observed_message_count") != len(projection)
                or state_metadata.get("conversation_projection_sha256") != self._projection_digest(projection)):
            raise ValueError("Checkpoint conversation projection differs from its metadata")
        self._validate_payload(metadata["payload"])
        policy = metadata.get("memory_recovery_policy")
        vector_index = metadata.get("memory_recovery_vectors")
        if policy is not None:
            import numpy as np
            flat = np.frombuffer(files.pop(VECTOR_FILE), dtype=np.float64)
            ids, dimension = vector_index["ids"], vector_index["dimension"]
            if (type(dimension) is not int or dimension < (1 if ids else 0)
                    or len(flat) != len(ids) * dimension):
                raise ValueError("DREAM checkpoint vectors differ from their index")
            matrix = flat.reshape(len(ids), dimension)
            if not np.isfinite(matrix).all() or not (np.linalg.norm(matrix, axis=1) > 0).all():
                raise ValueError("DREAM checkpoint vectors contain invalid numbers or a zero vector")
            policy = {**policy, "vectors": dict(zip(ids, matrix))}
        from memcure.memory.access.keys import validate_retrieval_keys
        keys = metadata.get("memory_retrieval_keys", {})
        validate_retrieval_keys(keys)
        if policy is not None:
            from memcure.memory.access.recall import validate_policy
            validate_policy(policy, vectors_checked=True)
        from memcure.memory.access.recall import tuple_state
        probe_rng = __import__("random").Random()
        probe_rng.setstate(tuple_state(metadata["rng_state"]))
        checkpoint.materialize(self.root, (metadata, files))
        restored = getattr(self.memory, "restore_checkpoint", None)
        if callable(restored):
            restored()
        self.session_id = metadata["session_id"]
        self._artifacts = restored_artifacts
        self.rng.setstate(tuple_state(metadata["rng_state"]))
        self._restore_payload(metadata["payload"])
        from memcure.memory.access.recall import restore_policy
        restore_policy(self.memory, policy, validated=True)
        from memcure.memory.access.keys import restore_retrieval_keys
        restore_retrieval_keys(self.memory, keys)

    @exclusive_turn
    def run(self, task: Task) -> AgentOutput:
        """Execute the shared turn lifecycle around a framework-native transport."""
        if self._failed:
            raise RuntimeFailure(f"Failed {self.framework} episode cannot be retried; restore a checkpoint")
        started = time.perf_counter()
        try:
            prompt, retrieval_info = self.prepare_input(task)
        except TransportExhausted:
            if not self.resumable_after_unfinished:
                self._failed = True
                self.close()
            self._pending_trajectory = None
            raise TransportUnfinished("Memory retrieval failed after bounded transport retries") from None
        except Exception as error:
            self.trace.record(TraceEvent(self.trace.run_id, EventType.RETRIEVAL,
                f"retrieval-failure:{uuid4().hex}", task_id=task.id,
                payload={"status": "failed", "phase": "prepare_input", "error_type": type(error).__name__},
                framework=self.framework, backend=self.external_memory.backend))
            self._failed = True
            self.close()
            raise RuntimeFailure(f"External memory retrieval failed: {type(error).__name__}") from None
        try:
            turn = self._execute_turn(task, prompt)
        except UnfinishedTask:
            if not self.resumable_after_unfinished:
                self._failed = True
                self.close()
            self._pending_trajectory = None
            raise
        except RuntimeFailure:
            self._failed = True
            self.close()
            raise
        metadata = {"upstream": self.describe(), "retrieval": retrieval_info, **turn.metadata}
        output = self._record_output(task, turn.text, metadata, started, turn.parent_artifact_ids)
        try:
            self.external_memory.complete(task, turn.text)
        except Exception:
            self._failed = True
            self.close()
            raise CompletedTurnWriteFailed("External memory completed-turn write failed", output) from None
        return self._finalize_turn(task, turn, output)

    def _execute_turn(self, task: Task, prompt: str) -> RuntimeTurn:
        raise NotImplementedError

    def _finalize_turn(self, task: Task, turn: RuntimeTurn, output: AgentOutput) -> AgentOutput:
        return output

    def _record_output(self, task: Task, text: str, metadata: dict, started: float,
                       parents: tuple[str, ...] = ()) -> AgentOutput:
        if not isinstance(text, str) or not text.strip():
            raise RuntimeFailure("Upstream runtime returned no final answer")
        user = StateArtifact(f"conversation:{uuid4().hex}", "message", task.prompt, {"role": "user"})
        output = StateArtifact(f"conversation:{uuid4().hex}", "message", text, {"role": "assistant"})
        self._artifacts.extend((user, output))
        metadata = {**metadata, "wall_clock_seconds": time.perf_counter() - started,
                    "session_id": self.session_id,
                    "provenance_coverage": "observed_turn_requests" if parents else "output_only",
                    "relationship": "runtime_turn_not_causal_attribution"}
        self.trace.record(TraceEvent(self.trace.run_id, EventType.AGENT_OUTPUT, output.id,
                                     parents, task_id=task.id, payload=metadata, framework=self.framework,
                                     backend=self.observed_memory_backend()))
        return AgentOutput(task.id, text, (output.id,), metadata)
