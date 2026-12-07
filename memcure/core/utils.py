"""Strict serialization, environment loading and reproducibility."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import platform
import random
import re
import time
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any

from memcure.core.errors import ConfigurationError

SECRET_KEY = re.compile(r"api[_-]?key|token|secret|password|authorization|credential", re.I)


SAFE_KEYS = {"token_ids"}


def secret_key(key: str) -> bool:
    """A key whose value is treated as a credential; *_tokens keys are counts."""
    return bool(SECRET_KEY.search(key)) and key not in SAFE_KEYS and not key.endswith(("_env", "tokens"))


def to_plain(value: Any) -> Any:
    """Convert supported typed values; reject opaque framework objects and NaN."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_plain(dataclasses.asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Serialized mappings must have string keys")
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(to_plain(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite numbers cannot be serialized")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported serialized type: {type(value).__name__}")


class Redactor:
    """Remove sensitive fields and known secret environment values recursively.

    This is defense in depth, not arbitrary secret detection. Adapters must not
    emit credentials, authorization headers, or full upstream request objects.
    """

    def __init__(self) -> None:
        self._secrets = tuple(sorted({value for key, value in os.environ.items()
                                      if SECRET_KEY.search(key) and len(value) >= 8}, key=len, reverse=True))

    def clean(self, value: Any) -> Any:
        """Return a sanitized JSON-compatible copy."""
        value = to_plain(value)
        if isinstance(value, dict):
            return {self.clean(key): (
                "[REDACTED]" if secret_key(key) else self.clean(item)
            ) for key, item in value.items()}
        if isinstance(value, list):
            return [self.clean(item) for item in value]
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[REDACTED]")
        return value


def write_json(path: Path, value: Any, redactor: Redactor | None = None) -> None:
    """Atomically replace a sanitized strict JSON artifact in its owned directory."""
    import tempfile
    from memcure.core.checkpoint import filesystem_path

    if os.name == "nt":
        path = filesystem_path(Path(os.path.abspath(path)))
    payload = (redactor or Redactor()).clean(value)
    body = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(body)
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fingerprint(value):
    return sha256(json.dumps(to_plain(value), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode()).hexdigest()


def load_env_file(path: Path) -> None:
    """Load a simple KEY=value file, preserving variables already set by the shell.

    Blank lines and full-line comments are ignored. Matching single/double quotes
    surrounding a value are removed. No escapes, inline comments, variable
    substitution, multiline values or shell commands are interpreted. Validate the
    entire file before changing the environment; never echo values in errors.
    """
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        raise ConfigurationError(f"Cannot read environment file: {path}") from None
    values: dict[str, str] = {}
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if (not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or key in values or "\x00" in value):
            raise ConfigurationError(f"Invalid or duplicate environment assignment at line {number}")
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ConfigurationError(f"Unmatched environment value quote at line {number}")
            value = value[1:-1]
        values[key] = value
    for key, value in values.items():
        os.environ.setdefault(key, value)


def source_files() -> dict[str, bytes]:
    root = Path(__file__).resolve().parents[2]
    paths = [*root.glob("memcure/**/*.py"),
             *root.glob("configs/**/*.yaml"), *root.glob("configs/**/*.json"), *root.glob("tests/**/*.py"),
             *root.glob("external/pins/runtime-lock.json"),
             root / "pyproject.toml", root / "uv.lock", root / ".python-version",
             root / "README.md", root / "LICENSE"]
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in paths if path.is_file()}


def capture_source(destination: Path):
    from memcure.core.checkpoint import Checkpoint
    return Checkpoint.create(destination, {"kind": "source_bundle", "python": platform.python_version(),
                                          "platform": platform.platform()}, source_files())


def seeded_random(seed: int) -> random.Random:
    """Return a run-local generator; adapters must seed their own libraries too."""
    return random.Random(seed)
