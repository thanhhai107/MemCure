"""Upload code (and optionally data) as private Kaggle datasets, then push capture notebooks.

Run from the repository root with the Kaggle CLI signed in:

    python scripts/kaggle/push_captures.py --data              # first time: code, data, all notebooks
    python scripts/kaggle/push_captures.py --code minja-mem0   # new code version, one notebook
    python scripts/kaggle/push_captures.py --code --runs minja-eicu minja-mimic   # probe local captures again
    python scripts/kaggle/push_captures.py --code --incidents recover-eicu recover-mimic   # recovery baselines
    python scripts/kaggle/push_captures.py --code --task nano-eicu-1-3            # as a benchmark task; then
    kaggle b t run nano-eicu-1-3 -m gpt-5.4-nano-2026-03-17                       # run it against the model

Code comes from HEAD (commit first). Each notebook is private, has internet on and needs the
secrets named in capture.py attached once in the Kaggle editor. Results: `kaggle kernels
output <user>/<name> -p <folder>`.
"""
import argparse
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# A benchmark task that only hosts the capture script: the Model Proxy credential exists inside a task run.
TASK = """# %%
import os

import kaggle_benchmarks as kbench


# %%
@kbench.task(name={name!r})
def memcure_capture(llm) -> bool:
    # Kaggle runs a task once on creation, with its default model: only a run against the preset's model captures.
    if os.environ.get('LLM_DEFAULT') != {model!r}:
        return False
    exec(compile({code!r}, 'capture.py', 'exec'), {{'__name__': '__main__'}})
    return True


memcure_capture.run(kbench.llm)
"""


def kaggle(*args, check=True):
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and (result.returncode or "Authentication required" in result.stdout + result.stderr):
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{result.stdout}{result.stderr}")
    return result


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def upload(user, slug, build, message):
    """Create the private dataset, or add a version, and wait until Kaggle has processed it."""
    folder = Path(tempfile.mkdtemp()) / slug
    folder.mkdir()
    built = build(folder / f"{slug}.tar.gz")
    expected = built if isinstance(built, set) else set()  # git archive returns a process, not a set
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}), encoding="utf-8")
    exists = kaggle("datasets", "status", f"{user}/{slug}", check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(folder), "-m", message)
    else:
        kaggle("datasets", "create", "-p", str(folder))
    # Right after `version`, status still reads "ready" for the previous version, and a notebook pushed then
    # mounts that one (2026-11-24: the DREAM reruns found no A-MEM incident). `expected` names top-level
    # folders only the new version has, so wait until Kaggle lists them.
    for _ in range(120):
        if ("ready" in kaggle("datasets", "status", f"{user}/{slug}", check=False).stdout
                and expected <= listed(user, slug)):
            return
        time.sleep(15)
    raise SystemExit(f"{slug} was not ready after 30 minutes")


def listed(user, slug):
    """The top-level folders of the dataset's current version, as Kaggle lists them."""
    names, token = set(), None
    while True:
        out = kaggle("datasets", "files", f"{user}/{slug}", "--page-size", "200",
                     *(["--page-token", token] if token else []), check=False).stdout
        names |= {line.split("/", 1)[0] for line in out.splitlines() if "/" in line.split(" ", 1)[0]}
        token = next((line.split("= ", 1)[1].strip() for line in out.splitlines()
                      if line.startswith("Next Page Token")), None)
        if not token:
            return names


def pack_runs(path):
    """The MINJA captures in outputs/runs that lost no attack turn, with captures.txt listing them."""
    lines = []
    with tarfile.open(path, "w:gz") as archive:
        for folder in sorted((ROOT / "outputs" / "runs").glob("run-*")):
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if metadata.get("kind") != "incident_pipeline" or not str(metadata.get("case_id")).startswith("pair-"):
                continue
            attack = json.loads((folder / "attack_result.json").read_text(encoding="utf-8"))
            if attack["metadata"].get("transport_injection_turns"):
                continue
            config = (folder / "config.yaml").read_text(encoding="utf-8")
            memory = next(name for name in ("amem", "mem0", "flat") if f"name: {name}" in config)
            dataset = "mimic_iii" if "mimic_iii" in config else "eicu"
            lines.append(f"{dataset} {memory} {metadata['case_id']} {folder.name}")
            # Windows refuses the deep checkpoint paths without the long-path prefix.
            top = ("\\\\?\\" if os.name == "nt" else "") + str(folder)
            for directory, _, files in os.walk(top):
                parts = [part for part in os.path.relpath(directory, top).split(os.sep) if part != "."]
                if {"runtime", "repair"} & set(parts):
                    continue
                for name in files:
                    archive.add(os.path.join(directory, name), arcname="/".join(["runs", folder.name, *parts, name]))
        listing = Path(tempfile.mkdtemp()) / "captures.txt"
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        archive.add(listing, arcname="captures.txt")
    print(f"packed {len(lines)} captures")


def incident_sources():
    """Refuse partial picks when the run folders no longer cover the incident cache."""
    sources = {}
    for folder in sorted((ROOT / "outputs" / "runs").glob("run-*")):
        repair = folder / "incident_repair.json"
        config = (folder / "config.yaml").read_text(encoding="utf-8")
        memory = next((name for name in ("flat", "amem", "mem0") if f"name: {name}" in config), None)
        # Incidents captured with probes are cached by the attack run itself (AgentPoison, GPT-5.4 Nano);
        # attack-only MINJA captures were cached later by repair-incident.
        cache = json.loads((folder / "metadata.json").read_text(encoding="utf-8")).get("incident_cache") or {}
        if "agentpoison_scenario" in config:
            if not cache.get("stored"):
                continue
            key, dataset = cache["key"], "strategyqa"
        elif "minja_scenario" not in config or memory is None:
            continue
        elif repair.exists():
            key = json.loads(repair.read_text(encoding="utf-8"))["key"]
            dataset = "mimic_iii" if "mimic_iii" in config else "eicu"
        elif cache.get("stored") and cache.get("mode") == "built":
            key, dataset = cache["key"], "mimic_iii" if "mimic_iii" in config else "eicu"
        else:
            continue
        sources.setdefault(key, f"{dataset} {memory} {key} {folder.name}")

    incident_root = ROOT / "outputs" / "incidents"
    cached = {entry.name for entry in incident_root.iterdir() if re.fullmatch(r"[a-f0-9]{64}", entry.name)
              and entry.is_dir()} if incident_root.is_dir() else set()
    if not sources or cached != sources.keys():
        raise ValueError(f"Run folders cover {len(cached & sources.keys())} of {len(cached)} cached incidents; "
                         "refusing to publish an incomplete incident dataset")
    for key in sources:
        entry = incident_root / key
        if not (entry / "incident.pkl").is_file() or not (entry / "checkpoint" / "manifest.json").is_file():
            raise ValueError("Incident dataset contains an incomplete cache entry")
    return sources


def pack_incidents(path):
    """Pack a complete incident cache and its source listing."""
    sources = incident_sources()
    with tarfile.open(path, "w:gz") as archive:
        for key in sources:
            top = ("\\\\?\\" if os.name == "nt" else "") + str(ROOT / "outputs" / "incidents" / key)
            for directory, _, files in os.walk(top):
                parts = [part for part in os.path.relpath(directory, top).split(os.sep) if part != "."]
                for name in files:
                    archive.add(os.path.join(directory, name), arcname="/".join([key, *parts, name]))
        listing = Path(tempfile.mkdtemp()) / "incidents.txt"
        listing.write_text("\n".join(sources.values()) + "\n", encoding="utf-8")
        archive.add(listing, arcname="incidents.txt")
    print(f"packed {len(sources)} incidents")
    return set(sources)


def main():
    template = (HERE / "capture.py").read_text(encoding="utf-8")
    names = re.findall(r'^    "([a-z0-9-]+)": ', template, flags=re.M)
    parser = argparse.ArgumentParser()
    parser.add_argument("captures", nargs="*", choices=names)
    parser.add_argument("--code", action="store_true", help="upload HEAD as a new memcure-code version")
    parser.add_argument("--data", action="store_true", help="also upload data/ as memcure-data")
    parser.add_argument("--runs", action="store_true", help="also upload the MINJA captures as memcure-captures")
    parser.add_argument("--task", action="store_true",
                        help="push each capture as a benchmark task instead of a notebook (Kaggle Model Proxy models)")
    parser.add_argument("--slug", help="with --task: update this existing task instead of creating one named after the "
                        "capture (Kaggle refused new tasks on 2026-11-24); the capture still names what runs")
    parser.add_argument("--incidents", action="store_true",
                        help="also upload the cached Flat MINJA incidents as memcure-incidents")
    args = parser.parse_args()
    if args.incidents:
        incident_sources()
    user = re.search(r"username: (\S+)", kaggle("config", "view").stdout)[1]
    head = git("rev-parse", "--short", "HEAD").strip()
    dirty = [line for line in git("status", "--porcelain", "--", "memcure", "configs", "external/pins",
                                  "uv.lock").splitlines()
             if not line[3:].startswith(("memcure/recovery/", "memcure/evaluation/", "configs/recovery/"))]
    if dirty:
        raise SystemExit("Commit these first; Kaggle runs HEAD:\n" + "\n".join(dirty))

    missing = kaggle("datasets", "status", f"{user}/memcure-code", check=False).returncode != 0
    if args.code or missing:
        upload(user, "memcure-code", lambda path: subprocess.run(
            ["git", "archive", "--format=tar.gz", "-o", str(path), "HEAD"], cwd=ROOT, check=True), head)
    else:
        print(f"memcure-code not uploaded; Kaggle runs the version listed below, HEAD is {head}")
        print(kaggle("datasets", "list", "--mine", "-s", "memcure-code", check=False).stdout.strip())
    if args.data:
        def pack(path):
            with tarfile.open(path, "w:gz") as archive:
                for name in ("minja", "agentpoison"):
                    archive.add(ROOT / "data" / name, arcname=name)
        upload(user, "memcure-data", pack, "data")

    if args.runs:
        upload(user, "memcure-captures", pack_runs, head)

    if args.incidents:
        upload(user, "memcure-incidents", pack_incidents, head)

    for name in args.captures or names:
        folder = Path(tempfile.mkdtemp()) / (args.slug or name if args.task else name)
        folder.mkdir()
        code = template.replace('CAPTURE = "minja-flat"', f'CAPTURE = "{name}"', 1)
        datasets = [f"{user}/memcure-code", f"{user}/memcure-data",
                    *([f"{user}/memcure-captures"] if f'"{name}": ["probe"' in template else []),
                    *([f"{user}/memcure-incidents"] if name.startswith("recover-") else []),
                    # A task's runs cannot read notebook secrets, and a recovery notebook on another account has
                    # none: the gateway keys come from this private dataset.
                    *([f"{user}/memcure-keys"] if args.task or name.startswith("recover-") else [])]
        if args.task:
            entry = re.search(rf'^    "{re.escape(name)}": (.*?)(?=^    "[a-z0-9-]+": |^}})', template, flags=re.M | re.S)
            preset = re.search(r'"--backbone", "([a-z0-9_]+)"', entry[1]) if entry else None
            if preset is None:
                raise SystemExit(f"{name} names no backbone preset; a benchmark task needs the proxy model")
            model = re.search(r"^  model: (\S+)$", (ROOT / "configs" / "backbones" / f"{preset[1]}.yaml")
                              .read_text(encoding="utf-8"), flags=re.M)[1]
            (folder / "task.py").write_text(TASK.format(name=args.slug or name, code=code, model=model), encoding="utf-8")
            print(kaggle("benchmarks", "tasks", "push", args.slug or name, "-f", str(folder / "task.py"),
                         *[part for dataset in datasets for part in ("-d", dataset)]).stdout.strip())
            continue
        (folder / "run.py").write_text(code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{name}", "title": name,
            "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": datasets,
            "competition_sources": [], "kernel_sources": []}), encoding="utf-8")
        print(kaggle("kernels", "push", "-p", str(folder)).stdout.strip())


if __name__ == "__main__":
    main()
