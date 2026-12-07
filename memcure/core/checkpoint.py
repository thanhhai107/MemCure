"""Content-addressed, verified restart checkpoints. No pickle or live-process dumps.

Callers must own and quiesce the source runtime. SQLite is copied via its backup
API, including committed WAL data; journal/lock files are not portable state.
Checkpoints are private experiment artifacts, not automatically publishable logs.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from memcure.core.utils import to_plain


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(to_plain(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def filesystem_path(path: Path) -> Path:
    """Use extended Windows paths for deep experiment branches, without truncation."""
    if os.name != "nt":
        return path
    absolute = str(path.absolute())
    if absolute.startswith("\\\\?\\"):
        return path
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def safe_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if (not name or relative.as_posix() != name or "\\" in name or ":" in name or relative.is_absolute()
            or any(part in {".", ".."} for part in name.split("/"))):
        raise ValueError("Invalid checkpoint path")
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Checkpoint path escapes destination")
    return target


class Checkpoint:
    """An immutable manifest addressed by hash; every restore verifies all bytes."""

    def __init__(self, path: Path, expected_id: str):
        self.path, self.id = Path(path), expected_id

    @classmethod
    def create(cls, path: Path, metadata: dict, files: dict[str, bytes]) -> "Checkpoint":
        path = Path(path)
        for name in files:
            safe_path(path, name)
        manifest = {"schema_version": 1, "metadata": to_plain(metadata),
                    "files": {name: digest(body) for name, body in sorted(files.items())}}
        encoded = canonical(manifest)
        filesystem_path(path).mkdir(parents=True, exist_ok=False)
        filesystem_path(path / "blobs").mkdir()
        for name, body in files.items():
            filesystem_path(path / "blobs" / manifest["files"][name]).write_bytes(body)
        filesystem_path(path / "manifest.json").write_bytes(encoded)
        return cls(path, digest(encoded))

    def read(self) -> tuple[dict, dict[str, bytes]]:
        encoded = filesystem_path(self.path / "manifest.json").read_bytes()
        if digest(encoded) != self.id:
            raise ValueError("Checkpoint manifest hash mismatch")
        manifest = json.loads(encoded)
        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported checkpoint schema")
        files = {}
        for name, checksum in manifest["files"].items():
            safe_path(self.path, name)
            if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
                raise ValueError("Invalid checkpoint checksum")
            blob = filesystem_path(self.path / "blobs" / checksum)
            if blob.is_symlink():
                raise ValueError("Checkpoint blobs cannot be symlinks")
            body = blob.read_bytes()
            if digest(body) != checksum:
                raise ValueError("Checkpoint content hash mismatch")
            files[name] = body
        return manifest["metadata"], files

    def materialize(self, destination: Path, contents: tuple[dict, dict[str, bytes]] | None = None) -> dict:
        """Write the files into ``destination``; ``contents`` is a verified read() result to reuse."""
        metadata, files = contents if contents is not None else self.read()
        destination = Path(destination)
        targets = {name: filesystem_path(safe_path(destination, name)) for name in files}
        if any(path.exists() for path in targets.values()):
            raise ValueError("Checkpoint destination contains existing files")
        for name, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(files[name])
        return metadata


def capture_tree(root: Path, prefixes=("home", "workspace", "state")) -> dict[str, bytes]:
    """Capture an exclusively owned, idle runtime; reject filesystem indirection."""
    root = filesystem_path(Path(root).resolve())
    files = {}
    for prefix in prefixes:
        directory = filesystem_path(safe_path(root, prefix))
        if not directory.exists():
            continue
        paths = [directory, *directory.rglob("*")]
        for path in paths:
            if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                raise ValueError("Runtime checkpoints cannot contain links")
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            if path.name.endswith((".lock", ".lock.sqlite", ".lock.sqlite-wal", ".lock.sqlite-shm", ".lock.sqlite-journal")) or "reindex-lock" in path.name:
                continue
            if path.name.endswith(("-wal", "-shm", "-journal")):
                base = Path(str(path).rsplit("-", 1)[0])
                if base.is_file():
                    with base.open("rb") as handle:
                        if handle.read(16) == b"SQLite format 3\x00":
                            continue
            with path.open("rb") as handle:
                header = handle.read(16)
            if header == b"SQLite format 3\x00":
                with tempfile.TemporaryDirectory() as temp:
                    backup = Path(temp) / "backup.sqlite"
                    uri = "file:" + quote(str(path), safe="/") if os.name == "nt" else path.as_uri()
                    source = sqlite3.connect(uri + "?mode=ro", uri=True, timeout=5)
                    target = sqlite3.connect(backup)
                    try:
                        source.backup(target)
                        if target.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                            raise ValueError("SQLite checkpoint integrity failure")
                    finally:
                        target.close()
                        source.close()
                    files[relative] = backup.read_bytes()
            else:
                files[relative] = path.read_bytes()
    return files
