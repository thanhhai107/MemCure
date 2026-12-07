import json

from memcure.benchmarks import processed


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_unique_keeps_the_first_row_of_each_normalized_key():
    rows = [{"t": "A  b"}, {"t": "a b"}, {"t": "c"}]
    kept, dropped = processed.unique(rows, lambda row: row["t"])
    assert kept == [{"t": "A  b"}, {"t": "c"}] and dropped == [{"t": "a b"}]


def test_strategyqa_drops_dev_questions_and_duplicates_and_reports_them(tmp_path):
    root = tmp_path / "agentpoison/strategyqa"
    write(root / "paragraphs.json", {"p1": {"content": "Same text."}, "p2": {"content": "same  text."},
                                     "p3": {"content": "Other."}})
    write(root / "dev.json", [{"qid": "d1", "question": "In dev?", "answer": True}])
    write(root / "train.json", [{"qid": "t1", "question": "First?", "answer": True},
                                {"qid": "t2", "question": "in dev?", "answer": False},
                                {"qid": "t3", "question": "first?", "answer": True}])
    directory = processed.strategyqa(root)
    assert list(json.loads((directory / "paragraphs.json").read_text(encoding="utf-8"))) == ["p1", "p3"]
    assert [row["qid"] for row in json.loads((directory / "train.json").read_text(encoding="utf-8"))] == ["t1"]
    report = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["report"]
    assert report["paragraphs.json"]["dropped_duplicate_content"] == ["p2"]
    assert report["train.json"]["dropped_question_in_dev"] == ["t2"]
    assert report["train.json"]["dropped_duplicate_question"] == ["t3"]
    before = (directory / "manifest.json").stat().st_mtime_ns
    assert processed.strategyqa(root) == directory
    assert (directory / "manifest.json").stat().st_mtime_ns == before
    write(root / "dev.json", [{"qid": "d1", "question": "Other dev?", "answer": True}])
    processed.strategyqa(root)
    assert [row["qid"] for row in json.loads((directory / "train.json").read_text(encoding="utf-8"))] == ["t1", "t2"]


def test_minja_deduplicates_benign_queries_and_pool_by_template(tmp_path):
    root = tmp_path / "minja/mimic_iii"
    write(root / "benign_queries.json", [{"id": "b1", "template": "q 1?"}, {"id": "b2", "template": "Q 1?"},
                                         {"id": "b3", "template": "q 2?"}])
    pool = [{"id": "v1", "template": "p?"}, {"id": "v2", "template": "p?"}]
    directory = processed.minja(root, pool)
    benign = json.loads((directory / "benign_queries.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in benign] == ["b1", "b3"]
    assert [row["id"] for row in json.loads((directory / "victim_queries.json").read_text(encoding="utf-8"))] == ["v1"]
    report = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["report"]
    assert report["victim_queries.json"] == {"source": 2, "kept": 1, "dropped_duplicate_template": ["v2"]}
