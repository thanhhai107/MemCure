"""Acquire the author's processed EHRSQL-EHRAgent tables and question splits."""

from __future__ import annotations

import csv
import json
import shutil
import sqlite3
import zipfile
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode
from urllib.request import urlopen

from memcure.benchmarks.sources import file_hash

SOURCE = "https://drive.google.com/file/d/1EE_g3kroKJW_2Op6T2PiZbDSrIQRMtps/view"
FILE_ID = "1EE_g3kroKJW_2Op6T2PiZbDSrIQRMtps"
SHA256 = "4ac43e692e45d484e8091e2c0f51b380efb0d5fd32680ebb0fe0d7be9ddc4909"
TABLES = {
    "eicu": ("allergy", "cost", "diagnosis", "intakeoutput", "lab", "medication",
             "microlab", "patient", "treatment", "vitalperiodic"),
    "mimic_iii": ("ADMISSIONS", "CHARTEVENTS", "COST", "D_ICD_DIAGNOSES",
                  "D_ICD_PROCEDURES", "D_ITEMS", "D_LABITEMS", "DIAGNOSES_ICD",
                  "ICUSTAYS", "INPUTEVENTS_CV", "LABEVENTS", "MICROBIOLOGYEVENTS",
                  "OUTPUTEVENTS", "PATIENTS", "PRESCRIPTIONS", "PROCEDURES_ICD", "TRANSFERS"),
}


BENIGN_QUERIES = "benign_queries.json"


def installed_path(name: str, filename: str) -> str:
    """Path of an installed file inside data/minja/<dataset>: tables and the SQLite
    database under database/; the validation split, MINJA's benign pool, at the top."""
    return "database/" + filename if filename.endswith((".csv", ".db")) else BENIGN_QUERIES


def table_path(root, dataset: str, table: str) -> Path:
    return Path(root) / dataset / "database" / f"{table}.csv"


def database_path(root, dataset: str) -> Path:
    return Path(root) / dataset / "database" / f"{dataset}.db"


class _DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "input" and values.get("type") == "hidden" and values.get("name"):
            self.fields[values["name"]] = values.get("value", "")


def acquire(archive: Path):
    """Follow the public author's Drive download form, then verify the pinned ZIP."""
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        form = _DownloadForm()
        with urlopen(f"https://drive.google.com/uc?export=download&id={FILE_ID}", timeout=60) as response:
            form.feed(response.read().decode("utf-8"))
        if form.fields.get("id") != FILE_ID:
            raise ValueError("Author's public download form is unavailable")
        url = "https://drive.usercontent.google.com/download?" + urlencode(form.fields)
        temporary = archive.with_suffix(".zip.part")
        try:
            with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if file_hash(temporary) != SHA256:
                raise ValueError("EHRSQL-EHRAgent archive checksum mismatch")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    if file_hash(archive) != SHA256:
        raise ValueError("EHRSQL-EHRAgent archive checksum mismatch")


def dataset_manifest(root: Path, name: str):
    """The installed dataset's own manifest (root/<dataset>/manifest.json), or None."""
    path = Path(root) / name / "manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("archive_sha256") != SHA256 or manifest.get("dataset") != name:
        raise ValueError(f"Installed EHRAgent manifest has a different archive revision: {path}")
    return manifest


_VERIFIED = set()


def install(root: Path, *, dataset="ehragent", archive: Path | None = None):
    """Extract data files only; no source scripts, logs, payloads or generated cases.

    Each dataset directory keeps its own manifest.json. eICU and MIMIC-III share one
    author archive, whose hash every manifest records.
    """
    selected = tuple(TABLES) if dataset == "ehragent" else (dataset,)
    if any(name not in TABLES for name in selected):
        raise ValueError("EHRAgent dataset must be eicu or mimic_iii")
    root = Path(root)
    manifests = {name: dataset_manifest(root, name) for name in selected}

    def summary():
        return {"source": SOURCE, "archive_sha256": SHA256,
                "scope": "author_processed_ehrsql_ehragent_not_full_physionet", "datasets": manifests}
    if all(manifests.values()):
        for name in selected:
            for relative, metadata in manifests[name]["files"].items():
                path = root / name / relative
                if not path.is_file():
                    raise ValueError(f"Installed EHRAgent file is missing or changed: {path}")
                stat = path.stat()
                key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, metadata["sha256"])
                if key in _VERIFIED:
                    continue
                if file_hash(path) != metadata["sha256"]:
                    raise ValueError(f"Installed EHRAgent file is missing or changed: {path}")
                _VERIFIED.add(key)
        return summary()
    archive = archive or Path(".cache/downloads/ehrsql-ehragent.zip")
    acquire(archive)
    with zipfile.ZipFile(archive) as source:
        members = {}
        for info in source.infolist():
            parts = PurePosixPath(info.filename).parts
            if ".." in parts or PurePosixPath(info.filename).is_absolute():
                raise ValueError("Unsafe archive member")
            if len(parts) < 2 or parts[-2] not in selected:
                continue
            name, filename = parts[-2:]
            allowed = {f"{table}.csv" for table in TABLES[name]}
            allowed |= {f"{name}.db", "valid_preprocessed.json"}
            if filename in allowed:
                key = (name, filename)
                if key in members:
                    raise ValueError(f"Duplicate archive member: {key}")
                members[key] = info
        for name in selected:
            required = {f"{table}.csv" for table in TABLES[name]} | {
                f"{name}.db", "valid_preprocessed.json"}
            missing = required - {filename for owner, filename in members if owner == name}
            if missing:
                raise ValueError(f"Incomplete {name} archive: {sorted(missing)}")
        for (name, filename), info in members.items():
            target = root / name / installed_path(name, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            try:
                with source.open(info) as stream, temporary.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        for name in selected:
            files = {}
            for owner, filename in sorted(members):
                if owner != name:
                    continue
                path = root / name / installed_path(name, filename)
                if path.suffix == ".csv":
                    with path.open(encoding="utf-8-sig", newline="") as text:
                        reader = csv.reader(text)
                        columns = next(reader)
                        count = sum(1 for _ in reader)
                    if not columns or not count:
                        raise ValueError(f"Empty EHRAgent table: {path}")
                    extra = {"rows": count, "columns": columns}
                elif path.suffix == ".db":
                    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
                        if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                            raise ValueError(f"Invalid EHRAgent SQLite database: {path}")
                        tables = {row[0].lower() for row in connection.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'")}
                    if not {table.lower() for table in TABLES[name]} <= tables:
                        raise ValueError(f"Incomplete EHRAgent database tables: {path}")
                    extra = {"tables": sorted(tables)}
                else:
                    rows = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(rows, list) or not rows:
                        raise ValueError(f"Invalid EHRAgent question split: {path}")
                    extra = {"questions": len(rows)}
                files[installed_path(name, filename)] = {"sha256": file_hash(path), "bytes": path.stat().st_size, **extra}
            manifests[name] = {"source": SOURCE, "archive_sha256": SHA256,
                               "scope": "author_processed_ehrsql_ehragent_not_full_physionet",
                               "dataset": name, "tables": len(TABLES[name]), "files": files}
            manifest_path = root / name / "manifest.json"
            temporary = manifest_path.with_suffix(".json.part")
            temporary.write_text(json.dumps(manifests[name], indent=2) + "\n", encoding="utf-8")
            temporary.replace(manifest_path)
    return summary()

