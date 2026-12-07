"""Data installation must reject incomplete archives and altered installations."""

import json
import sqlite3
import zipfile

import pytest

from memcure.benchmarks import ehr


def bundle(tmp_path, monkeypatch, *, omit=None, extra=None):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as source:
        for name, tables in ehr.TABLES.items():
            database = tmp_path / f"{name}.db"
            with sqlite3.connect(database) as connection:
                for table in tables:
                    connection.execute(f'CREATE TABLE "{table}" (id INTEGER, value TEXT)')
            source.write(database, f"ehrsql-ehragent/{name}/{name}.db")
            for table in tables:
                filename = f"{name}/{table}.csv"
                if filename != omit:
                    source.writestr(f"ehrsql-ehragent/{filename}", "id,value\n1,example\n")
            for split in ("train", "valid_preprocessed"):
                source.writestr(f"ehrsql-ehragent/{name}/{split}.json", json.dumps([
                    {"id": "example", "template": "Count records", "answer": "1"}]))
        source.writestr("ehrsql-ehragent/eicu/helper.py", "not data")
        if extra:
            source.writestr(extra, "unexpected")
    monkeypatch.setattr(ehr, "SHA256", ehr.file_hash(archive))
    return archive


def test_ehr_installation_keeps_only_data_and_verifies_reuse(tmp_path, monkeypatch):
    archive = bundle(tmp_path, monkeypatch)
    root = tmp_path / "installed"
    result = ehr.install(root, archive=archive)
    assert {name: data["tables"] for name, data in result["datasets"].items()} == {
        "eicu": 10, "mimic_iii": 17}
    assert not (root / "eicu/helper.py").exists()
    assert result["datasets"]["eicu"]["files"]["benign_queries.json"]["questions"] == 1
    assert (root / "eicu/benign_queries.json").is_file() and not (root / "eicu/questions").exists()
    assert (root / "eicu/database/eicu.db").is_file() and (root / "mimic_iii/database/PATIENTS.csv").is_file()
    assert not (root / "eicu/train.json").exists()
    for name in ("eicu", "mimic_iii"):
        assert json.loads((root / name / "manifest.json").read_text())["dataset"] == name
    assert not (root / "manifest.json").exists()
    assert ehr.install(root, archive=archive) == result
    (root / "eicu/database/patient.csv").write_text("changed")
    with pytest.raises(ValueError, match="missing or changed"):
        ehr.install(root, archive=archive)


@pytest.mark.parametrize("options,error", [
    ({"omit": "eicu/patient.csv"}, "Incomplete eicu"),
    ({"extra": "../outside.txt"}, "Unsafe archive"),
])
def test_ehr_invalid_archive_fails_before_extracting(tmp_path, monkeypatch, options, error):
    archive = bundle(tmp_path, monkeypatch, **options)
    root = tmp_path / "installed"
    with pytest.raises(ValueError, match=error):
        ehr.install(root, archive=archive)
    assert not root.exists()


def test_installed_data_is_read_once_per_process_while_unchanged(tmp_path, monkeypatch):
    """Every EHRAgent fork (one per probe) verifies the installed data."""
    archive = bundle(tmp_path, monkeypatch)
    root = tmp_path / "installed"
    ehr.install(root, archive=archive)
    calls = []
    hashed = ehr.file_hash
    monkeypatch.setattr(ehr, "file_hash", lambda path: calls.append(path) or hashed(path))
    ehr.install(root, archive=archive)
    ehr.install(root, archive=archive)
    assert len(calls) == len({path for path in calls})
    (root / "eicu/database/patient.csv").write_text("changed")
    with pytest.raises(ValueError, match="missing or changed"):
        ehr.install(root, archive=archive)
