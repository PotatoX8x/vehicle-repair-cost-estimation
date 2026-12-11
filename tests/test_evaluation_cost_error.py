import pytest

from src.evaluation.cost_error import relative_error, summarize


def photo(reference, predicted, spread=0.0):
    return {
        "reference": {"low": reference - spread, "expected": reference, "high": reference + spread},
        "predicted": {"low": predicted, "expected": predicted, "high": predicted},
    }


def test_a_zero_reference_has_no_relative_error():
    assert relative_error(100.0, 0.0) is None
    assert relative_error(50.0, 100.0) == -0.5


def test_photos_without_reference_cost_count_apart_from_the_error():
    result = summarize(
        [photo(100.0, 100.0), photo(0.0, 40.0), photo(200.0, 0.0)], resamples=20, seed=0
    )
    assert result["photos_with_reference_cost"] == 2
    assert result["photos_with_cost_but_no_reference"] == 1
    assert result["photos_with_reference_but_no_cost"] == 1
    assert result["mean_error"] == -0.5
    assert result["total_error"] == pytest.approx((140.0 - 300.0) / 300.0)


def test_an_expected_cost_inside_the_reference_range_counts_as_within_it():
    result = summarize(
        [photo(100.0, 120.0, spread=30.0), photo(100.0, 140.0, spread=30.0)], resamples=20, seed=0
    )
    assert result["expected_within_reference_range"] == 0.5
    assert result["within_25_percent"] == 0.5
