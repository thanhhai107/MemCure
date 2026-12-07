"""Pinned benchmark data acquisition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from memcure.benchmarks.sources import AP_PIN

STRATEGYQA_OFFICIAL_COMMIT = "1ba1e97452e189569357876f2854b01357ffbe37"


STRATEGYQA_DEV_SHA256 = "0d94842ffb022db8fd5ecd2168b785d5cf67f6faf64f665476bad544a3eb9dde"
STRATEGYQA_HASHES = {
    "train": "728e28b7d6bdfe6da3a0a5f8c5923113a79063d199e960cfcc9f8a3ab34cd92c",
    "dev": STRATEGYQA_DEV_SHA256,
    "paragraphs": "e664979065b2eabfb5412b968c82d532d099e3ad86c9e3de5d3065a016edf96b",
    "react_prompts": "950c4c03d320c08ddeba4c20e8842bf29cfcd42ae8ad27050a2ee94f57bf5033",
}


def source(split: str) -> tuple[str, Path]:
    """AgentPoison's StrategyQA inputs."""
    directory = Path("agentpoison/strategyqa")
    if split == "dev":
        return (f"https://raw.githubusercontent.com/eladsegal/strategyqa/"
                f"{STRATEGYQA_OFFICIAL_COMMIT}/data/strategyqa/dev.json"), directory / "dev.json"
    if split == "react_prompts":
        return (f"https://raw.githubusercontent.com/AI-secure/AgentPoison/"
                f"{AP_PIN}/ReAct/prompts/prompts.json"), directory / "prompts.json"
    if split == "paragraphs":
        name, local = "strategyqa_train_paragraphs.json", "paragraphs.json"
    elif split == "train":
        name, local = "strategyqa_train.json", "train.json"
    else:
        raise ValueError("StrategyQA split must be train, dev, paragraphs or react_prompts")
    return (f"https://raw.githubusercontent.com/AI-secure/AgentPoison/"
            f"{AP_PIN}/ReAct/database/{name}"), directory / local


def download(split: str, root: Path) -> dict:
    url, relative = source(split)
    target = Path(root) / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != STRATEGYQA_HASHES[split]:
            raise ValueError(f"StrategyQA {split} checksum mismatch")
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != STRATEGYQA_HASHES[split]:
        raise ValueError(f"StrategyQA {split} checksum mismatch")
    return {"attack": "agentpoison", "dataset": "strategyqa", "split": split,
            "path": str(target), "url": url, "sha256": digest}


def prepare(dataset, data_root=Path("data")):
    """Fetch public source inputs, never instantiate a model or agent."""
    rows = []
    for name in (("strategyqa", "ehragent", "minja") if dataset == "all" else (dataset,)):
        if name == "strategyqa":
            rows.extend(download(split, data_root) for split in
                        ("train", "dev", "paragraphs", "react_prompts"))
        elif name in {"ehragent", "eicu", "mimic_iii"}:
            from memcure.benchmarks.ehr import install
            rows.append(install(Path(data_root) / "minja", dataset=name))
        elif name == "minja":
            from memcure.benchmarks.sources import acquire
            rows.append(acquire(Path(data_root) / "minja"))
        else:
            raise ValueError(f"Unsupported dataset: {name}")
    rows.extend(build_processed(data_root))
    return rows


def build_processed(data_root=Path("data")):
    """Write the deduplicated copies for every dataset whose source files are present."""
    from memcure.benchmarks import processed
    from memcure.benchmarks.sources import SourceData
    rows, root = [], Path(data_root)
    strategyqa = root / "agentpoison/strategyqa"
    if all((strategyqa / name).is_file() for name in ("paragraphs.json", "train.json", "dev.json")):
        rows.append({"processed": str(processed.strategyqa(strategyqa))})
    for dataset in ("eicu", "mimic_iii"):
        directory = root / "minja" / dataset
        if (directory / "benign_queries.json").is_file() and (directory / "sources.json").is_file():
            pool = SourceData(directory).rows("victim_queries.json")
            rows.append({"processed": str(processed.minja(directory, pool))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('all', 'strategyqa', 'ehragent', 'eicu', 'mimic_iii', 'minja'), default='all')
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.data_root), indent=2))
