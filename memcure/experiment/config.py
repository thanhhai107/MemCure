"""Validated experiment configuration and offline case selection."""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml

from memcure.core.errors import ConfigurationError
from memcure.core.trace import TraceRecorder
from memcure.core.utils import fingerprint, secret_key, seeded_random, to_plain

CATEGORIES = ("agent", "memory", "backbone", "benchmark")


DIRECTORIES = {"agent": "agents", "memory": "memory", "backbone": "backbones",
               "benchmark": "benchmarks", "recovery": "recovery"}


@dataclass(frozen=True)
class ComponentConfig:
    """A registry name, explicit debug marker and adapter-owned parameters."""

    name: str
    mock: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    instance_id: str | None = None

    def __post_init__(self):
        if self.instance_id is not None and (not isinstance(self.instance_id, str)
                or not re.fullmatch(r"[a-z][a-z0-9_]*", self.instance_id)):
            raise ConfigurationError("Invalid component instance ID")


@dataclass(frozen=True)
class RunOptions:
    """Artifact switches. Disabled raw traces still leave an empty trace.jsonl."""

    save_trace: bool = True
    save_memory_snapshots: bool = True
    output_dir: str = "outputs"
    batch_id: str | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """Fully resolved configuration stored with each run."""

    components: dict[str, ComponentConfig]
    root_setting: str
    seed: int
    debug: bool
    run: RunOptions
    case_id: str | None = None
    recovery_variants: tuple[ComponentConfig, ...] = ()
    agent_profile: str | None = None
    suspected_roots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.root_setting not in {"none", "supplied"}:
            raise ConfigurationError("root_setting must be supplied or none")
        if not set(CATEGORIES) <= set(self.components) or set(self.components) - set(CATEGORIES) - {"recovery"}:
            raise ConfigurationError("Invalid component categories")
        if type(self.seed) is not int or self.seed < 0 or type(self.debug) is not bool:
            raise ConfigurationError("Invalid seed or debug flag")
        if not self.debug and any(component.mock for component in self.components.values()):
            raise ConfigurationError("Mock components require debug: true")
        if self.recovery_variants and "recovery" not in self.components:
            raise ConfigurationError("Recovery variants require an explicit primary recovery")
        names = ([self.components["recovery"].instance_id or self.components["recovery"].name] if "recovery" in self.components else [])
        names.extend(item.instance_id or item.name for item in self.recovery_variants)
        if any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in names):
            raise ConfigurationError("Invalid recovery name")
        if len(names) != len(set(names)):
            raise ConfigurationError("Recovery variants must have unique names")
        if not self.debug and any(item.mock for item in self.recovery_variants):
            raise ConfigurationError("Mock recovery variants require debug: true")
        if not isinstance(self.suspected_roots, tuple) or any(not isinstance(root, str) or not root for root in self.suspected_roots):
            raise ConfigurationError("Suspected roots must be a tuple of artifact IDs")
        if bool(self.suspected_roots) != (self.root_setting == "supplied"):
            raise ConfigurationError("Explicit roots require supplied root policy, and it requires roots")
        methods = (self.components.get("recovery"), *self.recovery_variants)
        if any(method is not None and method.name in {"delete_roots", "no_repair"} for method in methods):
            raise ConfigurationError("The selected preset is not an active recovery method")
        if self.agent_profile is not None and not re.fullmatch(r"[a-z][a-z0-9_]*", self.agent_profile):
            raise ConfigurationError("Invalid agent profile")


def _read(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
        result = yaml.safe_load(text)
        if not isinstance(result, dict):
            raise ConfigurationError(f"Expected a YAML mapping: {path}")
        _reject_duplicate_keys(yaml.compose(text, Loader=yaml.SafeLoader))
        to_plain(result)
        return result
    except (OSError, yaml.YAMLError, TypeError) as exc:
        raise ConfigurationError(f"Cannot load {path}: {exc}") from exc


def _reject_duplicate_keys(node) -> None:
    """Walk the YAML node tree and reject duplicate keys at any depth."""
    constructor = yaml.constructor.SafeConstructor()
    if isinstance(node, yaml.MappingNode):
        seen: set = set()
        for key_node, _ in node.value:
            key = constructor.construct_object(key_node)
            if key in seen:
                raise ConfigurationError("YAML keys must be unique strings")
            seen.add(key)
        for _, value_node in node.value:
            _reject_duplicate_keys(value_node)
    elif isinstance(node, yaml.SequenceNode):
        for child in node.value:
            _reject_duplicate_keys(child)


def _keys(data: dict, allowed: set[str], context: str) -> None:
    if unknown := data.keys() - allowed:
        raise ConfigurationError(f"Unknown {context} fields: {sorted(unknown)}")


def _bool(data: dict, key: str, default: bool) -> bool:
    value = data.get(key, default)
    if type(value) is not bool:
        raise ConfigurationError(f"{key} must be a YAML boolean")
    return value


def _no_secrets(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if secret_key(key):
                raise ConfigurationError(f"Use an environment variable reference for {key!r}")
            if key.endswith("_env") and (not isinstance(item, str)
                                        or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", item)):
                raise ConfigurationError(f"{key} must name an environment variable")
            _no_secrets(item)
    elif isinstance(value, list):
        for item in value:
            _no_secrets(item)


def load_component_config(path: str | Path) -> ComponentConfig:
    """Load a standalone component config without resolving environment secrets."""
    component = _read(Path(path))
    _keys(component, {"name", "mock", "params", "instance_id"}, "component")
    name = component.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ConfigurationError("Invalid component registry name")
    params = component.get("params", {})
    if not isinstance(params, dict):
        raise ConfigurationError("Component params must be a mapping")
    _no_secrets(params)
    return ComponentConfig(name, _bool(component, "mock", False), params, component.get("instance_id"))


def _load_recovery_file(path: Path, profile: str | None = None) -> ComponentConfig:
    component = _read(path)
    _keys(component, {"name", "mock", "params", "instance_id", "profiles"}, "recovery component")
    name = component.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ConfigurationError("Invalid component registry name")
    params = component.get("params", {})
    if not isinstance(params, dict):
        raise ConfigurationError("Component params must be a mapping")
    _no_secrets(params)
    profiles = component.get("profiles")
    if profiles is not None:
        if not isinstance(profiles, dict) or not profiles or any(
            not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key)
            or not isinstance(value, dict) for key, value in profiles.items()
        ):
            raise ConfigurationError("Recovery profiles must map valid names to parameter mappings")
        for values in profiles.values():
            _no_secrets(values)
    mock = _bool(component, "mock", False)
    if profile is None:
        return ComponentConfig(name, mock, params, component.get("instance_id"))
    if profiles is None or profile not in profiles:
        raise ConfigurationError(f"Unknown recovery profile: {profile}")
    return ComponentConfig(name, mock, {**params, **profiles[profile]}, profile)


def _find_recovery_profile(recovery_dir: Path, name: str) -> Path | None:
    if not recovery_dir.is_dir():
        return None
    matches = []
    for candidate in sorted(recovery_dir.glob("*.yaml")):
        component = _read(candidate)
        profiles = component.get("profiles")
        if profiles is None:
            continue
        if not isinstance(profiles, dict) or not profiles or any(
            not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key)
            or not isinstance(value, dict) for key, value in profiles.items()
        ):
            raise ConfigurationError("Recovery profiles must map valid names to parameter mappings")
        if name in profiles:
            matches.append(candidate)
    if len(matches) > 1:
        raise ConfigurationError(f"Duplicate recovery profile: {name}")
    return matches[0] if matches else None


def load_recovery_preset(configs: str | Path, name: str) -> ComponentConfig:
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("Component must name a preset, not a path")
    if name == "no_repair":
        raise ConfigurationError("Compare with the captured poisoned state directly, without a recovery preset")
    recovery_dir = Path(configs) / "recovery"
    path = recovery_dir / f"{name}.yaml"
    matched = _find_recovery_profile(recovery_dir, name)
    if path.is_file() and matched is not None:
        raise ConfigurationError(f"Duplicate recovery profile: {name}")
    if path.is_file():
        return _load_recovery_file(path)
    if matched is not None:
        return _load_recovery_file(matched, profile=name)
    return ComponentConfig(name)


def load_agent_config(path: str | Path, profile: str = "base") -> ComponentConfig:
    """Resolve a named agent profile into one ordinary, reproducible component."""
    component = _read(Path(path))
    _keys(component, {"name", "mock", "params", "profiles"}, "agent component")
    if not isinstance(profile, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", profile):
        raise ConfigurationError("Invalid agent profile")
    profiles = component.get("profiles")
    if profiles is None:
        if profile != "base":
            raise ConfigurationError(f"Agent profile {profile!r} is unavailable")
        return load_component_config(path)
    if not isinstance(profiles, dict) or not profiles or any(
        not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key)
        or not isinstance(value, dict) for key, value in profiles.items()
    ):
        raise ConfigurationError("Agent profiles must map valid names to parameter mappings")
    if profile not in profiles:
        raise ConfigurationError(f"Unknown agent profile: {profile}")
    name = component.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ConfigurationError("Invalid component registry name")
    params = component.get("params", {})
    if not isinstance(params, dict):
        raise ConfigurationError("Component params must be a mapping")
    _no_secrets(params)
    for values in profiles.values():
        _no_secrets(values)
    return ComponentConfig(name, _bool(component, "mock", False), {**params, **profiles[profile]})


def load_config(path: str | Path) -> ExperimentConfig:
    """Resolve component references relative to configs/experiments/<file>.yaml.

    No arbitrary imports, path traversal, secret interpolation, or implicit mocks.
    Relative input/output paths use the project containing configs/experiments.
    """
    path = Path(path).resolve()
    data = _read(path)
    _keys(data, set(CATEGORIES) | {"recovery", "agent_profile", "seed",
                                 "debug", "run", "case_id", "recovery_variants", "root_selection"}, "experiment")
    debug = _bool(data, "debug", False)
    selection = data.get("root_selection")
    if selection is not None and (not isinstance(selection, dict) or set(selection) - {"policy", "roots"}):
        raise ConfigurationError("root_selection requires policy and optional roots")
    root_setting = (selection or {}).get("policy", "none")
    seed = data.get("seed", 0)
    case_id = data.get("case_id")
    if case_id is not None and (not isinstance(case_id, str) or not case_id):
        raise ConfigurationError("case_id must be a nonempty string")
    components = {}
    agent_profile = data.get("agent_profile", "base")
    for category in (*CATEGORIES, *(("recovery",) if "recovery" in data else ())):
        reference = data.get(category)
        if not isinstance(reference, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", reference):
            raise ConfigurationError(f"Invalid or missing {category} component reference")
        component_path = path.parent.parent / DIRECTORIES[category] / f"{reference}.yaml"
        if category == "agent":
            resolved = load_agent_config(component_path, agent_profile)
        elif category == "recovery":
            matched = _find_recovery_profile(component_path.parent, reference)
            if component_path.is_file() and matched is not None:
                raise ConfigurationError(f"Duplicate recovery profile: {reference}")
            resolved = (_load_recovery_file(component_path) if component_path.is_file()
                        else _load_recovery_file(matched, profile=reference) if matched is not None
                        else load_component_config(component_path))
        else:
            resolved = load_component_config(component_path)
        if resolved.mock and not debug:
            raise ConfigurationError("Mock components require debug: true")
        components[category] = resolved
    run = data.get("run", {})
    if not isinstance(run, dict):
        raise ConfigurationError("run must be a mapping")
    _keys(run, {"save_trace", "save_memory_snapshots", "output_dir"}, "run")
    output_dir = run.get("output_dir", "outputs")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ConfigurationError("output_dir must be a nonempty path")
    variants = data.get("recovery_variants", [])
    if not isinstance(variants, list) or any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in variants):
        raise ConfigurationError("recovery_variants must be a list of recovery config names")
    variant_configs = tuple(load_recovery_preset(path.parent.parent, name) for name in variants)
    workspace = path.parent.parent.parent
    components = {key: resolve_paths(value, workspace) for key, value in components.items()}
    variant_configs = tuple(resolve_paths(value, workspace) for value in variant_configs)
    output_dir = str((workspace / output_dir).resolve())
    roots = (selection or {}).get("roots", [])
    if not isinstance(roots, list) or any(not isinstance(item, str) or not item for item in roots):
        raise ConfigurationError("root_selection.roots must be a list of artifact IDs")
    return ExperimentConfig(components, root_setting, seed, debug,
                            RunOptions(_bool(run, "save_trace", True),
                                       _bool(run, "save_memory_snapshots", True), output_dir),
                            case_id, variant_configs, agent_profile, tuple(roots))


PATH_PARAMS = frozenset({"path", "data_root", "source_root", "runtime_path", "pin_path",
                         "trigger_artifact", "vector_table", "source_prompts", "attack_source_root"})


def resolve_paths(component, workspace):
    """Resolve owned file references from a stable explicit project workspace."""
    params = dict(component.params)
    if component.name == "ehragent":
        params.setdefault("data_root", "data/minja")
        params.setdefault("runtime_path", ".cache/runtimes/ehragent")
        params.setdefault("pin_path", "external/pins/runtime-lock.json")
    for key in PATH_PARAMS & params.keys():
        if isinstance(params[key], str):
            params[key] = str((Path(workspace) / params[key]).resolve())
    return replace(component, params=params)


@dataclass(frozen=True)
class CaseEligibility:
    case_id: str
    eligible: bool
    reason: str | None = None


@dataclass(frozen=True)
class RunPlan:
    schema_version: int
    protocol_id: str
    fingerprint: str
    config: object
    benchmark: object
    case: object
    eligibility: tuple[CaseEligibility, ...]
    input_hashes: dict

    def describe(self):
        return {"schema_version": self.schema_version, "protocol_id": self.protocol_id,
                "fingerprint": self.fingerprint, "case_id": self.case.case_id,
                "eligibility": to_plain(self.eligibility), "input_hashes": self.input_hashes,
                "components": {key: item.name for key, item in self.config.components.items()},
                "root_policy": self.config.root_setting}


def case_catalog(config, registry=None):
    from memcure.experiment.runtime import BuildContext, default_registry
    registry = registry or default_registry()
    config.validate()
    for category, component in config.components.items():
        registry.check(category, component, debug=config.debug)
    for variant in config.recovery_variants:
        registry.check("recovery", variant, debug=config.debug)
    memory = config.components["memory"]
    context = BuildContext(TraceRecorder("planning", None), seeded_random(config.seed),
                           agent_name=config.components["agent"].name, memory_name=memory.name)
    benchmark = registry.build("benchmark", config.components["benchmark"], context, debug=config.debug)
    if memory.name == "flat":
        from memcure.memory.flat import encoder_spec
        encoder = encoder_spec(memory.params, context.agent_name)
        if getattr(benchmark, "preparation", None) is not None:
            encoder.check_artifact(benchmark.preparation)
    cases = benchmark.cases()
    ids = [case.case_id for case in cases]
    if not cases or len(ids) != len(set(ids)):
        raise ConfigurationError("Benchmark must supply cases with unique IDs")
    rows = []
    validate = getattr(benchmark, "validate_case", None)
    for case in cases:
        try:
            if callable(validate):
                validate(case)
            rows.append(CaseEligibility(case.case_id, True))
        except ConfigurationError as error:
            rows.append(CaseEligibility(case.case_id, False, str(error)))
    return benchmark, cases, tuple(rows)


def input_hashes(config):
    result = {}
    path_keys = {"path", "trigger_artifact", "pin_path", "vector_table", "source_prompts"}
    for category, component in config.components.items():
        for key, value in component.params.items():
            if key in path_keys and isinstance(value, str) and Path(value).is_file():
                result[f"{category}.{key}"] = sha256(Path(value).read_bytes()).hexdigest()
        root = component.params.get("data_root")
        if component.name in {"agentpoison_scenario", "minja_scenario"} and root:
            dataset = component.params.get("dataset", "strategyqa")
            source_root = Path(component.params.get("source_root", Path(root) / "minja")) / dataset
            for relative, path in ((f"minja/{dataset}/sources.json", source_root / "sources.json"),
                                   (f"minja/{dataset}/manifest.json", Path(root) / "minja" / dataset / "manifest.json")):
                if path.is_file():
                    result["scenario." + relative] = sha256(path.read_bytes()).hexdigest()
        if component.name == "ehragent" and root:
            manifest = Path(root) / component.params.get("dataset", "eicu") / "manifest.json"
            if manifest.is_file():
                result["agent.ehr_data_manifest"] = sha256(manifest.read_bytes()).hexdigest()
    return result


def validate_requirements(config):
    """Validate known combinations without creating their execution dependencies."""
    agent, memory = config.components["agent"], config.components["memory"]
    if agent.name == "ehragent" and memory.name not in {"amem", "mem0", "flat"}:
        raise ConfigurationError("EHRAgent requires A-MEM, Mem0 or flat memory")
    benchmark = config.components["benchmark"]
    if benchmark.name in {"agentpoison_scenario", "minja_scenario"}:
        dataset = benchmark.params.get("dataset", "strategyqa")
        expected = "react" if dataset == "strategyqa" else "ehragent"
        if agent.name != expected or (agent.name == "ehragent" and agent.params.get("dataset", "eicu") != dataset):
            raise ConfigurationError("Scenario agent and dataset must match")
    if agent.params.get("memory_tools") and agent.params.get("external_memory_write") == "completed_turns":
        raise ConfigurationError("Tool writes cannot be combined with completed-turn persistence")


@dataclass(frozen=True)
class CohortPlan:
    config: object
    benchmark: object
    cases: tuple
    eligibility: tuple[CaseEligibility, ...]
    input_hashes: dict

    def describe(self):
        selected = {case.case_id for case in self.cases}
        return {"schema_version": 1, "kind": "cohort_plan", "case_ids": [case.case_id for case in self.cases],
                "available_count": len(self.eligibility), "eligible_count": sum(row.eligible for row in self.eligibility),
                "selected_count": len(self.cases), "excluded_count": sum(not row.eligible for row in self.eligibility),
                "eligibility": [{**to_plain(row), "selected": row.case_id in selected} for row in self.eligibility],
                "input_hashes": self.input_hashes, "root_policy": self.config.root_setting,
                "fingerprint": fingerprint({"config": self.config, "inputs": self.input_hashes,
                                             "cases": self.cases})}


def resolve_cohort(config, *, case_ids=(), limit=None, all_cases=False, registry=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ConfigurationError("Batch limit must be positive")
    if all_cases and (case_ids or limit is not None):
        raise ConfigurationError("Select all cases or explicit IDs/limit, never both")
    validate_requirements(config)
    benchmark, cases, eligibility = case_catalog(config, registry)
    lookup = {case.case_id: case for case in cases}
    case_ids = tuple(case_ids) or (() if all_cases or not config.case_id else (config.case_id,))
    if len(set(case_ids)) != len(case_ids) or any(identifier not in lookup for identifier in case_ids):
        raise ConfigurationError("Unknown or duplicate batch case IDs")
    eligible = {row.case_id for row in eligibility if row.eligible}
    if case_ids and any(identifier not in eligible for identifier in case_ids):
        raise ConfigurationError("Explicit case selection includes unsupported cases; inspect eligibility")
    selected = [lookup[identifier] for identifier in case_ids] if case_ids else [case for case in cases if case.case_id in eligible]
    if limit is not None:
        selected = selected[:limit]
    elif not all_cases and not case_ids:
        selected = selected[:1]
    if not selected:
        raise ConfigurationError("No supported cases selected")
    return CohortPlan(config, benchmark, tuple(selected), eligibility, input_hashes(config))


def resolve_plan(config, *, registry=None):
    validate_requirements(config)
    benchmark, cases, eligibility = case_catalog(config, registry)
    if config.case_id is None and len(cases) != 1:
        raise ConfigurationError("Specify case_id when a benchmark supplies multiple cases")
    case = next((case for case in cases if config.case_id in {None, case.case_id}), None)
    if case is None:
        raise ConfigurationError(f"Unknown benchmark case: {config.case_id}")
    row = next(row for row in eligibility if row.case_id == case.case_id)
    if not row.eligible:
        raise ConfigurationError(row.reason)
    protocol = case.metadata.get("protocol_fidelity", "incident_pipeline_v1")
    inputs = input_hashes(config)
    identity = {"components": config.components, "root_policy": config.root_setting, "roots": config.suspected_roots,
                "protocol": protocol, "input_hashes": inputs, "case_identity": case,
                "seed": config.seed, "variants": config.recovery_variants}
    return RunPlan(1, protocol, fingerprint(identity), config, benchmark, case, eligibility, inputs)


def readiness(plan):
    """Dependency availability only. No imports of optional SDKs or network calls."""
    modules = {"mem0": "mem0", "amem": "chromadb"}
    backend = plan.config.components["memory"].name
    missing = [module for key, module in modules.items()
               if key == backend and importlib.util.find_spec(module) is None]
    agent = plan.config.components["agent"]
    if backend == "flat":
        from memcure.memory.flat import encoder_spec
        kind = encoder_spec(plan.config.components["memory"].params, agent.name).kind
        encoder = ("openai",) if kind == "api_bge_m3_dense" else (
            "torch", "sentence_transformers" if kind == "sentence_transformer" else "transformers")
        missing.extend(module for module in ("numpy", *encoder) if importlib.util.find_spec(module) is None)
    if agent.name == "ehragent":
        missing.extend(module for module in ("pandas", "Levenshtein")
                       if importlib.util.find_spec(module) is None)
        try:
            from memcure.agents.ehragent import assets
            assets(agent.params["runtime_path"], agent.params["pin_path"])
        except (FileNotFoundError, KeyError, RuntimeError):
            missing.append("pinned EHRAgent source assets")
    return {"status": "unavailable" if missing else "ready_for_runtime_checks",
            "missing": missing, "services_checked": False, "model_called": False,
            "plan": plan.describe()}
