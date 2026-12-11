"""Tests for the sensitivity analysis on doubtful Corona-2 questionnaires.

The script leaves out participants the cohort flags and reports how the main
results move. Its helpers decide who is flagged and what is compared, so they
are tested on small tables.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUPPLEMENTARY = Path(__file__).resolve().parent.parent / "scripts" / "supplementary"


def _load(path: Path, name: str) -> Any:
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path.parent))


quality = _load(
    SUPPLEMENTARY / "survey_quality_sensitivity.py", "survey_quality_under_test"
)


def _survey() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "d_co2_t1": [1, 2, 8888, 1, pd.NA],
            "d_co2_val_agesex": [1, 1, 1, 0, 1],
        },
        index=pd.Index([10, 11, 12, 13, 14], name="ID"),
    ).astype("Int64")


def test_a_relative_or_an_implausible_record_is_doubtful() -> None:
    flags = quality.doubtful_records(_survey())

    assert flags["relative"].tolist() == [False, True, False, False, False]
    assert flags["implausible"].tolist() == [False, False, False, True, False]
    assert flags["either"].tolist() == [False, True, False, True, False]


def test_an_unanswered_question_on_who_filled_it_in_is_not_a_flag() -> None:
    """No answer (8888) and a missing value leave the participant in."""
    flags = quality.doubtful_records(_survey())

    assert not flags.loc[12, "either"]
    assert not flags.loc[14, "either"]


def test_counts_refer_to_the_sample_not_to_the_survey() -> None:
    flags = quality.doubtful_records(_survey())
    y = pd.Series([1, 0, 1], index=pd.Index([11, 12, 99]))

    counts = quality.flag_counts(flags, y)

    assert counts["n"] == 3
    assert counts["n_either"] == 1
    assert counts["n_relative"] == 1
    assert counts["n_implausible"] == 0


def test_the_retained_estimate_leaves_the_doubtful_out() -> None:
    rng = np.random.default_rng(7)
    index = pd.RangeIndex(400)
    y = pd.Series(rng.integers(0, 2, 400), index=index)
    score = pd.Series(y * 0.3 + rng.uniform(size=400), index=index)
    doubtful = pd.Series(False, index=index)
    doubtful.iloc[:50] = True

    result = quality.with_and_without(y, score, doubtful, np.random.default_rng(1))

    assert result["all"]["n"] == 400
    assert result["retained"]["n"] == 350
    lo, hi = result["retained"]["ci_95"]
    assert lo <= result["retained"]["roc_auc"] <= hi
