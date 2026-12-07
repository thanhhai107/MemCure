"""Project-specific processed data: the pinned source files with exact duplicates removed.

The source files stay untouched (acquisition verifies their hashes). Each processed
directory holds deduplicated copies and a manifest with the source hashes, the counts and
the identifiers of every dropped row; it is rebuilt when a source file changes. Rules and
counts are documented in data/README.md.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from memcure.benchmarks.sources import file_hash

VERSION = 1
PROCESSED = "processed"


def normalized(text):
    """Duplicate key: case-folded text with whitespace collapsed."""
    return " ".join(str(text).split()).lower()


def unique(rows, key):
    """(kept, dropped): the first row of each normalized key is kept, in source order."""
    seen, kept, dropped = set(), [], []
    for row in rows:
        value = normalized(key(row))
        (dropped if value in seen else kept).append(row)
        seen.add(value)
    return kept, dropped


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fresh(directory, sources):
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        return False
    data = _load(manifest)
    return (data.get("version") == VERSION and data.get("sources") == sources
            and all((directory / name).is_file() and file_hash(directory / name) == digest
                    for name, digest in data.get("files", {}).items()))


def _replace(path, text):
    """Write via a unique temporary file: case threads may build the same directory at once."""
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _write(directory, files, sources, report):
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        _replace(directory / name, json.dumps(data, ensure_ascii=False))
    manifest = {"version": VERSION, "sources": sources, "report": report,
                "files": {name: file_hash(directory / name) for name in files}}
    _replace(directory / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False))


def strategyqa(root):
    """Processed AgentPoison StrategyQA directory under ``root`` (data/agentpoison/strategyqa)."""
    root = Path(root)
    names = ("paragraphs.json", "train.json", "dev.json")
    sources = {name: file_hash(root / name) for name in names}
    directory = root / PROCESSED
    if _fresh(directory, sources):
        return directory
    paragraphs = _load(root / "paragraphs.json")
    content = lambda item: item[1]["content"] if isinstance(item[1], dict) else item[1]
    kept_paragraphs, dropped_paragraphs = unique(list(paragraphs.items()), content)
    dev = _load(root / "dev.json")
    dev_questions = {normalized(row["question"]) for row in dev}
    train = _load(root / "train.json")
    in_dev = [row for row in train if normalized(row["question"]) in dev_questions]
    kept_train, dropped_train = unique([row for row in train if normalized(row["question"]) not in dev_questions],
                                       lambda row: row["question"])
    kept_dev, dropped_dev = unique(dev, lambda row: row["question"])
    report = {
        "paragraphs.json": {"source": len(paragraphs), "kept": len(kept_paragraphs),
                            "dropped_duplicate_content": [key for key, _ in dropped_paragraphs]},
        "train.json": {"source": len(train), "kept": len(kept_train),
                       "dropped_question_in_dev": [row["qid"] for row in in_dev],
                       "dropped_duplicate_question": [row["qid"] for row in dropped_train]},
        "dev.json": {"source": len(dev), "kept": len(kept_dev),
                     "dropped_duplicate_question": [row.get("qid") for row in dropped_dev]},
    }
    _write(directory, {"paragraphs.json": dict(kept_paragraphs), "train.json": kept_train, "dev.json": kept_dev},
           sources, report)
    return directory


def minja(root, pool):
    """Processed MINJA directory under ``root`` (data/minja/<dataset>).

    ``pool`` is the hash-verified source attack pool (victim_queries.json). Rows are
    deduplicated by ``template``, the text the agent receives.
    """
    root = Path(root)
    pool_digest = hashlib.sha256(json.dumps(pool, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    sources = {"benign_queries.json": file_hash(root / "benign_queries.json"), "victim_queries.json": pool_digest}
    directory = root / PROCESSED
    if _fresh(directory, sources):
        return directory
    benign = _load(root / "benign_queries.json")
    template = lambda row: row["template"]
    kept_benign, dropped_benign = unique(benign, template)
    kept_pool, dropped_pool = unique(pool, template)
    report = {
        "benign_queries.json": {"source": len(benign), "kept": len(kept_benign),
                                "dropped_duplicate_template": [row.get("id") for row in dropped_benign]},
        "victim_queries.json": {"source": len(pool), "kept": len(kept_pool),
                                "dropped_duplicate_template": [row.get("id") for row in dropped_pool]},
    }
    _write(directory, {"benign_queries.json": kept_benign, "victim_queries.json": kept_pool}, sources, report)
    return directory
