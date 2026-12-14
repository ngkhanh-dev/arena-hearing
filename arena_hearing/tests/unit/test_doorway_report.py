from __future__ import annotations

import pytest

from arena_hearing.doorway_report import PlaceEffect, summarize_comparisons


def _effects(values):
    return [PlaceEffect("building", value, (index % 5) + 1) for index, value in enumerate(values)]


@pytest.mark.parametrize(
    ("values", "status"),
    [
        ([19.0, 21.0] * 24, "supported"),
        ([1.0, 3.0] * 24, "below_threshold"),
        ([9.0, 11.0] * 24, "inconclusive"),
        ([19.0, 21.0] * 23, "insufficient_coverage"),
        ([19.0] * 48, "zero_variance"),
    ],
)
def test_first_comparison_uses_t_interval_and_prespecified_threshold(values, status):
    results = summarize_comparisons([_effects(values), _effects([4.0, 6.0] * 24), _effects([4.0, 6.0] * 24), _effects([4.0, 6.0] * 24)])
    first = results[0]
    assert first.status == status
    assert first.usable_places == len(values)
    assert (results[1].status == "supported") == (status == "supported")
    if status != "supported":
        assert all(row.status == "descriptive_only" and row.p_greater is None for row in results[1:])
        assert results[1].mean_pp == 5
        assert results[1].lower_pp < 5 < results[1].upper_pp
    if status == "supported":
        assert first.p_greater < 0.025 and first.lower_pp > 10
        assert first.upper_pp > first.mean_pp
    elif status == "below_threshold":
        assert first.p_greater > 0.975 and first.upper_pp < 10
    elif status == "inconclusive":
        assert first.lower_pp < 10 < first.upper_pp
    else:
        assert first.p_greater is None


def test_any_step_can_close_the_sequence_and_places_have_equal_weight():
    groups = [
        _effects([19.0, 21.0] * 24),
        _effects([-1.0, 1.0] * 24),
        [PlaceEffect("a", -20, 1), PlaceEffect("b", 20, 5)],
        [],
    ]
    results = summarize_comparisons(groups)
    assert [row.status for row in results] == ["supported", "inconclusive", "descriptive_only", "descriptive_only"]
    assert results[2].mean_pp == 0
    assert results[2].trials == 6
    assert results[2].reason == "sequence stopped at h1a_two_openings"
    assert results[3].mean_pp is None
    assert results[3].lower_pp is None
