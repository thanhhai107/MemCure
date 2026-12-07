"""Owned output allocation and schema-aware discovery of experiment results."""

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import yaml

from memcure.core.utils import fingerprint, write_json


def compact_runtime(run_dir, checkpoints):
    """Delete only closed, owned working copies after durable outputs verify."""
    from memcure.core.checkpoint import filesystem_path
    run_dir = Path(run_dir).resolve()
    target = run_dir / "runtime"
    if not target.exists():
        return
    if target.is_symlink() or target.resolve() != target or target.parent != run_dir:
        raise ValueError("Runtime retention target is not an owned directory")
    for name in ("metadata.json", "manifest.json", "evaluation.json", "provenance.json"):
        data = json.loads((run_dir / name).read_text(encoding="utf-8"))
        if name in {"metadata.json", "manifest.json"} and data.get("status") != "completed":
            raise ValueError("Cannot compact an incomplete episode")
    if not checkpoints:
        raise ValueError("Retention requires verified checkpoints")
    ids = []
    for checkpoint in checkpoints:
        if checkpoint.path.resolve().is_relative_to(target):
            raise ValueError("Checkpoint depends on runtime directory")
        checkpoint.read()
        ids.append(checkpoint.id)
    total = 0
    owned = filesystem_path(target)
    for directory, directories, files in os.walk(owned, followlinks=False):
        for name in [*directories, *files]:
            path = Path(directory) / name
            if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                raise ValueError("Runtime retention refuses links or junctions")
        total += sum((Path(directory) / name).stat().st_size for name in files)
    report = {"policy": "compact_runtime", "status": "verified", "target": "runtime",
              "verified_checkpoint_ids": ids, "bytes_to_remove": total}
    write_json(run_dir / "retention.json", report)
    shutil.rmtree(owned)
    write_json(run_dir / "retention.json", {**report, "status": "completed"})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def iter_run_dirs(output_root):
    root = Path(output_root).resolve()
    parents = [root] if root.name == "runs" else [root / "runs", root]
    seen = set()
    for parent in parents:
        if not parent.is_dir():
            continue
        for path in sorted(parent.iterdir()):
            if not path.is_dir() or path.name in {"runs", "checks", "batches", "preparations", "aggregates"}:
                continue
            if path not in seen and ((path / "metadata.json").is_file() or (path / "report.json").is_file()):
                seen.add(path)
                yield path


def write_manifest(directory, metadata, config, *, case=None, plan=None):
    branches = (read_json(directory / "branches.json") or {}).get("recoveries", {})
    methods = [config.components["recovery"], *config.recovery_variants] if "recovery" in config.components else []
    rows = []
    for index, method in enumerate(methods):
        info = branches.get(method.instance_id or method.name, {})
        relative = "." if index == 0 else f"branches/{method.instance_id or method.name}"
        status = info.get("status", "not_started")
        rows.append({"instance_id": method.instance_id or method.name, "method": method,
                     "path": relative, "status": status, "error_type": info.get("error_type"),
                     "incident_checkpoint_id": metadata.get("incident_checkpoint_id"),
                     "recovered_checkpoint_id": info.get("recovered_checkpoint_id")})
    scientific = {"components": config.components, "root_policy": config.root_setting, "debug": config.debug,
                  "supplied_roots_identity": fingerprint(config.suspected_roots) if config.root_setting == "supplied" else None,
                  "source_checkpoint_id": metadata.get("source_checkpoint_id"),
                  "models": metadata.get("model_identifiers"),
                  "protocol_id": plan.protocol_id if plan else None,
                  "inputs": plan.input_hashes if plan else {},
                  "dataset": {key: value for key, value in (case.metadata if case else {}).items()
                              if key in {"dataset_revision", "dataset_sha256", "dataset_files", "upstream_commit",
                                         "injection_channel", "attack_variant", "dataset", "attacker",
                                         "prepared_variant", "provenance", "ingestion_input_count"}}}
    write_json(directory / "manifest.json", {"schema_version": 1, "kind": metadata["kind"],
        "run_id": metadata["run_id"], "status": metadata["status"], "batch_id": config.run.batch_id,
        "case_id": metadata.get("case_id"), "seed": config.seed,
        "incident_checkpoint_id": metadata.get("incident_checkpoint_id"),
        "plan_fingerprint": plan.fingerprint if plan else None,
        "scientific_identity": scientific, "scientific_fingerprint": fingerprint(scientific),
        "branches": rows})


@dataclass(frozen=True)
class RunRecord:
    directory: Path
    episode_directory: Path
    metadata: dict
    config: dict
    metrics: dict | None
    instance_id: str | None
    manifest: dict | None


def iter_records(output_root):
    for directory in iter_run_dirs(output_root):
        metadata = read_json(directory / "metadata.json")
        config_path = directory / "config.yaml"
        if not metadata or not config_path.is_file():
            continue
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        manifest = read_json(directory / "manifest.json")
        if manifest and manifest.get("schema_version") != 1:
            raise ValueError("Unsupported run manifest schema")
        branches = manifest.get("branches", []) if manifest else []
        if not branches and "recovery" in config.get("components", {}):
            primary = config["components"]["recovery"]
            branches = [{"instance_id": primary["name"], "method": primary, "path": "."}]
            old = read_json(directory / "branches.json") or {}
            for name, row in old.get("recoveries", {}).items():
                if name != primary["name"]:
                    method = next((item for item in config.get("recovery_variants", []) if item["name"] == name), {"name": name})
                    branches.append({"instance_id": name, "method": method, "path": row.get("path", f"branches/{name}")})
        if not branches:
            yield RunRecord(directory, directory, metadata, config, read_json(directory / "metrics.json"), None, manifest)
        for branch in branches:
            path = (directory / branch["path"]).resolve()
            if not path.is_relative_to(directory.resolve()):
                raise ValueError("Branch path escapes episode")
            branch_config = {**config, "components": {**config["components"], "recovery": branch["method"]}}
            branch_meta = {**metadata, "method_instance_id": branch["instance_id"],
                           "status": branch.get("status", metadata["status"]),
                           "error_type": branch.get("error_type", metadata.get("error_type"))}
            yield RunRecord(path, directory, branch_meta, branch_config, read_json(path / "metrics.json"),
                            branch["instance_id"], manifest)


def allocate_output_dir(output_root, collection, run_id=None, *, prefix=None):
    if collection not in {"runs", "checks", "batches", "preparations"}:
        raise ValueError(f"Unsupported output collection: {collection}")
    identifier = run_id or f"{prefix or collection.rstrip('s')}-{uuid4().hex}"
    if not isinstance(identifier, str) or not identifier or Path(identifier).name != identifier or any(
        char in identifier for char in '/\\:'
    ) or identifier in {".", ".."}:
        raise ValueError("Output ID must be one path segment")
    path = Path(output_root).resolve() / collection / identifier
    path.mkdir(parents=True, exist_ok=False)
    return path
