"""Tests for the weighted post-COVID syndrome score.

The score defines the primary outcome: twelve symptom complexes, each
counted once at its weight whichever of its items is affirmed, summing to 59
points, with cases above 10.75.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pcc_analysis.data_processing.pcc_outcome import (
    _BAHMER_MAPPING,
    _calculate_bahmer_pcs_score,
)

ALL_ITEMS = sorted({item for items, _ in _BAHMER_MAPPING.values() for item in items})


def _answers(**affirmed: int) -> pd.DataFrame:
    row = dict.fromkeys(ALL_ITEMS, 0) | affirmed
    return pd.DataFrame([row])


def test_twelve_complexes_sum_to_fifty_nine_points() -> None:
    assert len(_BAHMER_MAPPING) == 12
    assert sum(weight for _, weight in _BAHMER_MAPPING.values()) == pytest.approx(59.0)


def test_no_symptom_scores_zero() -> None:
    assert _calculate_bahmer_pcs_score(_answers()).iloc[0] == 0.0


def test_every_symptom_scores_the_maximum() -> None:
    everything = pd.DataFrame([dict.fromkeys(ALL_ITEMS, 1)])

    assert _calculate_bahmer_pcs_score(everything).iloc[0] == pytest.approx(59.0)


def test_a_complex_counts_once_however_many_of_its_items_are_affirmed() -> None:
    one = _answers(symptom_memory_problems=1)
    several = _answers(
        symptom_memory_problems=1, symptom_concentration_problems=1, symptom_headache=1
    )

    assert _calculate_bahmer_pcs_score(one).iloc[0] == 6.5
    assert _calculate_bahmer_pcs_score(several).iloc[0] == 6.5


def test_fatigue_alone_stays_below_the_case_threshold() -> None:
    score = _calculate_bahmer_pcs_score(_answers(symptom_fatigue=1)).iloc[0]

    assert score == 7.0
    assert score <= 10.75


def test_two_complexes_can_cross_the_case_threshold() -> None:
    score = _calculate_bahmer_pcs_score(
        _answers(symptom_fatigue=1, symptom_cough=1)
    ).iloc[0]

    assert score == 14.0
    assert score > 10.75


def test_an_item_missing_from_the_frame_is_skipped() -> None:
    frame = _answers(symptom_fatigue=1).drop(columns=["symptom_hair_loss"])

    assert _calculate_bahmer_pcs_score(frame).iloc[0] == 7.0
