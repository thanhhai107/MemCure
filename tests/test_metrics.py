"""Thesis metric set: memory scope, intervals and paired tests."""

import pytest

from memcure.evaluation.metrics import holm, mcnemar_exact, memory_scope, paired_permutation, rate, wilson


def test_memory_scope_counts_poison_retained_and_benign_lost():
    scope = memory_scope(before={"p1", "p2", "b1", "b2", "b3", "b4"}, after={"p2", "b1", "b2", "b3"},
                         poisoned=("p1", "p2", "gone"))
    assert (scope["poison_records"], scope["benign_records"]) == (2, 4)
    assert (scope["pr"]["numerator"], scope["bl"]["numerator"]) == (1, 1)
    assert scope["pr"]["value"] == 1 / 2 and scope["bl"]["value"] == 1 / 4
    assert scope["pr"]["source"] == "memcure"
    assert memory_scope({"b"}, {"b"}, ())["pr"]["value"] is None


def test_rate_marks_source_and_benchmark():
    record = rate("asr_t_unseen", 3, 4, population="unseen_victim_queries", direction="down",
                  benchmark="minja", paper_native=False)
    assert record["value"] == 0.75 and record["source"] == "memcure" and record["benchmark"] == "minja"


def test_wilson_interval_is_bounded_and_undefined_without_queries():
    low, high = wilson(0, 228)
    assert low == 0 and 0 < high < 0.02
    assert wilson(5, 0) is None


def test_exact_tests_match_hand_computed_values():
    assert mcnemar_exact(0, 0) == 1
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert paired_permutation([0.1] * 9) == pytest.approx(2 / 512)
    assert paired_permutation([0, 0]) == 1
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
