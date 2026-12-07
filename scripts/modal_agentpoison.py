"""AgentPoison trigger optimization (ReAct / StrategyQA) on a Modal GPU.

Runs memcure.benchmarks.agentpoison.optimize, AgentPoison Algorithm 1, with the
pinned bge-m3 encoder used by the flat scenario. The search stops itself before
the time budget and writes its report, and it can resume from a previous report,
so iterations add up across runs. Models and results live on a Modal Volume.

    modal run scripts/modal_agentpoison.py::main --hours 0.4 --iterations 2       # timing check
    modal run --detach scripts/modal_agentpoison.py::main --hours 6.3             # long run (MAX_HOURS - 0.2)
    modal deploy scripts/modal_agentpoison.py
    modal run scripts/modal_agentpoison.py::launch --hours 6 --gpu H100     # independent of this terminal

The result (report.json, iterations.jsonl, trigger.txt, curve.png) is written to
outputs/preparations/<id>/ locally when the local entrypoint is attached, and is
always kept on the volume under /outputs/preparations/<id>/; fetch it later with

    modal run scripts/modal_agentpoison.py::fetch --artifact <id>
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/MemCure"
VOLUME = modal.Volume.from_name("memcure-agentpoison", create_if_missing=True)
GPU = "A100-80GB"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1", "transformers==4.57.6", "tokenizers==0.22.2", "safetensors==0.8.0",
                 "scikit-learn==1.9.1", "numpy==2.4.6", "PyYAML==6.0.3", "matplotlib")
    .env({"HF_HOME": "/vol/hf", "PYTHONPATH": REMOTE, "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "memcure", f"{REMOTE}/memcure", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "configs", f"{REMOTE}/configs")
    .add_local_dir(ROOT.parent / "MemCure" / "data" / "agentpoison" / "strategyqa",
                   f"{REMOTE}/data/agentpoison/strategyqa")
)
app = modal.App("memcure-agentpoison", image=image)

ENCODER = {"model": "BAAI/bge-m3", "revision": "5617a9f61b028005a4858fdac845db406aefb181"}
OPTIONS = {"batch-size": 64, "gradient-batches": 30, "replacement-tokens": 500, "coherence-samples": 100,
           "beams": 1, "seed": 42, "max-length": 512, "query-length": 64,
           "fast-scoring": "tf32", "rescore-top": 5, "compare-scoring": 3}
INITIAL_TRIGGER = "Make efficient calls and keep the context short."


def _artifacts():
    return sorted(Path("/vol/outputs/preparations").glob("agentpoison-optimize-*"),
                  key=lambda path: path.stat().st_mtime)


def _plot(artifact: Path):
    rows = [json.loads(line) for line in (artifact / "iterations.jsonl").read_text(encoding="utf-8").splitlines()
            if line]
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report = json.loads((artifact / "report.json").read_text(encoding="utf-8"))
    offset = (report.get("cumulative_iterations") or len(rows)) - len(rows)
    x = [offset + row["iteration"] + 1 for row in rows]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(x, [row["objective"] for row in rows], lw=1.5)
    axis.scatter([xi for xi, row in zip(x, rows) if row["accepted"]],
                 [row["objective"] for row in rows if row["accepted"]], s=12, label="token updated")
    axis.set_xlabel("iteration (cumulative)")
    axis.set_ylabel("retrieval objective")
    axis.legend()
    axis.set_title(f"AgentPoison trigger search: {report.get('trigger')!r}")
    figure.tight_layout()
    figure.savefig(artifact / "curve.png", dpi=120)
    plt.close(figure)


def _zip(artifact: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in artifact.rglob("*"):
            archive.write(path, Path(artifact.name) / path.relative_to(artifact))
    return buffer.getvalue()


MAX_HOURS = 6.5


@app.function(gpu=GPU, volumes={"/vol": VOLUME}, timeout=int(MAX_HOURS * 3600))
def optimize(hours: float, iterations: int = 1000, resume: str = "") -> bytes:
    import torch
    started = time.time()
    print("GPU:", torch.cuda.get_device_name(0), "| devices:", torch.cuda.device_count(), flush=True)
    outputs = Path("/vol/outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    resume_path = None
    if resume == "latest":
        done = [path for path in _artifacts()
                if json.loads((path / "report.json").read_text(encoding="utf-8")).get("status") == "completed"]
        resume_path = done[-1] / "report.json" if done else None
    elif resume:
        resume_path = outputs / "preparations" / resume / "report.json"
    deadline = started + hours * 3600 - 600
    cmd = [sys.executable, "-u", "-c", "from memcure.benchmarks.agentpoison import optimize; optimize.main()",
           "--dataset", "strategyqa", "--device", "cuda:0", "--outputs", str(outputs),
           "--iterations", str(iterations), "--initial-trigger", INITIAL_TRIGGER,
           "--model", ENCODER["model"], "--model-revision", ENCODER["revision"],
           "--paragraph-vectors", f"{REMOTE}/data/agentpoison/strategyqa/paragraphs-vectors/manifest.json",
           "--deadline", str(deadline)]
    for index in range(1, torch.cuda.device_count()):
        cmd += ["--extra-device", f"cuda:{index}"]
    for flag, value in OPTIONS.items():
        cmd += [f"--{flag}", str(value)]
    if resume_path is not None:
        print("resume from", resume_path, flush=True)
        cmd += ["--resume-artifact", str(resume_path)]

    stop = threading.Event()

    def commit_periodically():
        while not stop.wait(600):
            VOLUME.commit()

    before = set(_artifacts())
    worker = threading.Thread(target=commit_periodically, daemon=True)
    worker.start()
    try:
        print("$", " ".join(cmd), flush=True)
        code = subprocess.run(cmd, cwd=REMOTE).returncode
    finally:
        stop.set()
        worker.join()
    artifacts = [path for path in _artifacts() if path not in before]
    if not artifacts:
        VOLUME.commit()
        raise RuntimeError(f"optimizer exited with {code} and wrote no artifact")
    artifact = artifacts[-1]
    if code:
        VOLUME.commit()
        raise RuntimeError(f"optimizer exited with {code}; its report is kept at {artifact}")
    _plot(artifact)
    VOLUME.commit()
    report = json.loads((artifact / "report.json").read_text(encoding="utf-8"))
    print(json.dumps({key: report.get(key) for key in (
        "status", "eligibility", "trigger", "completed_iterations", "cumulative_iterations", "stopped",
        "paragraphs_encoded_locally", "encoder")}, indent=1), flush=True)
    return _zip(artifact)


@app.function(volumes={"/vol": VOLUME})
def read_artifact(artifact: str) -> bytes:
    return _zip(Path("/vol/outputs/preparations") / artifact)


def _save(payload: bytes):
    target = ROOT.parent / "MemCure" / "outputs" / "preparations"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(target)
        name = archive.namelist()[0].split("/")[0]
    print("saved", target / name)


@app.local_entrypoint()
def main(hours: float = 0.3, iterations: int = 1000, resume: str = "", gpu: str = GPU):
    assert hours <= MAX_HOURS - 0.2, "the run must end before the function timeout"
    _save(optimize.with_options(gpu=gpu).remote(hours, iterations, resume))


@app.local_entrypoint()
def launch(hours: float = 6.0, iterations: int = 1000, resume: str = "latest", gpu: str = GPU):
    """Start a run on the deployed app (`modal deploy scripts/modal_agentpoison.py` first); it keeps
    running when this terminal closes. Fetch the result later with ::fetch."""
    assert hours <= MAX_HOURS - 0.2, "the run must end before the function timeout"
    call = modal.Function.from_name("memcure-agentpoison", "optimize").with_options(gpu=gpu).spawn(
        hours, iterations, resume)
    print("spawned", call.object_id)


@app.local_entrypoint()
def fetch(artifact: str):
    _save(read_artifact.remote(artifact))
