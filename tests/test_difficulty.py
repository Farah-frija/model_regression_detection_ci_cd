"""Tests for difficulty score normalization."""

import pytest

from email_classifier.difficulty import normalize_scores


def test_normalize_maps_min_to_zero_and_max_to_one():
    assert normalize_scores([0.3, 0.4, 0.5]) == [0.0, 0.5, 1.0]


def test_normalize_keeps_order_of_cases():
    raw = [0.5428, 0.298, 0.35]
    normalized = normalize_scores(raw)
    assert normalized[0] == 1.0
    assert normalized[1] == 0.0
    assert normalized[2] == pytest.approx((0.35 - 0.298) / (0.5428 - 0.298), abs=1e-4)


def test_normalize_with_no_spread_returns_zeros():
    assert normalize_scores([0.4, 0.4]) == [0.0, 0.0]


def test_normalize_empty_list():
    assert normalize_scores([]) == []
