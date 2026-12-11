"""Tests for the helpers behind the MRI association analyses.

These analyses run outside the prediction pipeline and report odds ratios,
standard errors and bounds that the manuscript quotes. The helpers are small,
and each encodes a statement the methods make: the age adjustment is a cubic
that differs by sex, a median over cross-fits carries the scatter between
them, the detectable ROC-AUC follows from the group sizes, and an ablation
delta is taken within folds.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SUPPLEMENTARY = SCRIPTS / "supplementary"


def _load(path: Path, name: str) -> Any:
    # The supplementary scripts import their siblings by bare name.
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


univariate = _load(SUPPLEMENTARY / "mri_univariate.py", "mri_univariate_under_test")
subgroups = _load(SUPPLEMENTARY / "mri_subgroups.py", "mri_subgroups_under_test")
ablation = _load(SUPPLEMENTARY / "block_ablation.py", "block_ablation_under_test")
statistics = _load(
    SCRIPTS / "pipeline" / "05_compute_statistics.py", "compute_statistics_under_test"
)


def _confounders(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "basis_age": rng.uniform(20, 70, n),
            "basis_sex": rng.choice([1, 2], n),
            "basis_uort": rng.choice([11, 12, 13], n),
        }
    )


def test_every_power_of_age_may_differ_by_sex() -> None:
    design = univariate.flexible_confounders(_confounders())

    for term in ("age", "age_squared", "age_cubed"):
        assert f"{term}_x_female" in design.columns


def test_the_sex_interactions_vanish_for_men() -> None:
    conf = _confounders()
    design = univariate.flexible_confounders(conf)
    men = conf["basis_sex"] == 1

    interactions = design.filter(like="_x_female")
    assert (interactions.loc[men] == 0).all().all()
    assert (interactions.loc[~men, "age_cubed_x_female"] != 0).any()


def test_identical_cross_fits_keep_their_standard_error() -> None:
    estimates = pd.Series([0.2, 0.2, 0.2])
    errors = pd.Series([0.05, 0.05, 0.05])

    assert univariate._se_across_cross_fits(estimates, errors) == pytest.approx(0.05)


def test_scatter_between_cross_fits_widens_the_standard_error() -> None:
    estimates = pd.Series([0.1, 0.2, 0.3])
    errors = pd.Series([0.05, 0.05, 0.05])

    combined = univariate._se_across_cross_fits(estimates, errors)

    # Median of 0.05^2 + {0.01, 0, 0.01}: the middle value is the larger one.
    assert combined == pytest.approx(np.sqrt(0.05**2 + 0.1**2))
    assert combined > 0.05


def test_detectable_auc_of_the_analytic_sample() -> None:
    assert subgroups.detectable_auc(2302, 6159) == pytest.approx(0.5198, abs=5e-4)


def test_detectable_auc_shrinks_towards_chance_with_sample_size() -> None:
    small = subgroups.detectable_auc(100, 300)
    large = subgroups.detectable_auc(10_000, 30_000)

    assert 0.5 < large < small


def test_interval_distribution_reports_the_share_of_short_intervals() -> None:
    years = pd.Series([1.0, 2.0, 4.0, 6.0, np.nan])

    result = subgroups.interval_distribution(years)

    assert result["n"] == 4
    assert result["median"] == pytest.approx(3.0)
    assert result["share_below_three_years"] == pytest.approx(0.5)
    assert (result["min"], result["max"]) == (1.0, 6.0)


def test_a_score_shift_between_folds_leaves_the_within_fold_delta_at_zero(
    tmp_path: Path,
) -> None:
    """A variant that ranks every fold as the full model does loses nothing.

    Shifting its scores by a different constant in each fold lowers the pooled
    ROC-AUC, which is the artefact the within-fold delta avoids.
    """
    rng = np.random.default_rng(1)
    frames = []
    for fold, shift in enumerate([0.0, 0.3, -0.3], start=1):
        y = rng.integers(0, 2, 200)
        full = np.clip(0.4 + 0.2 * y + rng.normal(0, 0.1, 200), 0, 1)
        frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "y_true": y,
                    "y_full": full,
                    "y_mri_masked": full + shift,
                    "y_mri_retrained": full,
                }
            )
        )
    pd.concat(frames).to_csv(tmp_path / "block_ablation_oos_predictions.csv")

    deltas = ablation.fold_mean_deltas(tmp_path)

    assert deltas["masked"]["delta_roc"] == pytest.approx(0.0)
    assert deltas["retrained"]["delta_roc"] == pytest.approx(0.0)


def test_a_run_without_stored_predictions_has_no_within_fold_deltas(
    tmp_path: Path,
) -> None:
    assert ablation.fold_mean_deltas(tmp_path) == {}


def test_a_binary_row_is_tested_on_the_share_it_displays() -> None:
    """Further codes of the column must not enter the test.

    Both groups have the same share with code 1 and differ only in how the
    rest splits between codes 2 and 3.
    """
    first = pd.Series([1] * 50 + [2] * 50)
    second = pd.Series([1] * 50 + [3] * 50)

    displayed = statistics.compare_groups_binary(first, second, positive_value=1)
    all_codes = statistics.compare_groups_categorical(first, second)

    assert displayed["chi2_pvalue"] == pytest.approx(1.0)
    assert all_codes["chi2_pvalue"] < 0.001


def test_a_printed_margin_never_falls_short_of_its_intervals() -> None:
    assert ablation._round_up(0.0064, 3) == pytest.approx(0.007)
    assert ablation._round_up(0.0068, 3) == pytest.approx(0.007)
    assert ablation._round_up(0.007, 3) == pytest.approx(0.007)


positive_control = _load(
    SUPPLEMENTARY / "mri_positive_control.py", "mri_positive_control_under_test"
)


def test_the_block_mean_uses_the_blocks_a_participant_has() -> None:
    """Blocks cover different participants; the mean must align them by index."""
    target = pd.Series([0, 0, 1, 1, 0, 1] * 20, index=range(120))
    signal = target.astype(float)
    noise = pd.Series(np.random.default_rng(3).uniform(size=120), index=target.index)
    predictions = {
        "informative": (signal * 0.6 + noise * 0.4).iloc[:100],
        "uninformative": noise.iloc[20:],
    }

    result = positive_control.block_mean_control(predictions, target)

    assert result["n"] == 120
    assert result["roc_auc"] > 0.8
    assert result["ci_95"][0] <= result["roc_auc"] <= result["ci_95"][1]


over_demographics = _load(
    SUPPLEMENTARY / "mri_over_demographics.py", "mri_over_demographics_under_test"
)


def test_a_fold_is_scored_by_a_combination_fitted_without_it() -> None:
    """Flipping the labels of one fold must not change that fold's scores."""
    rng = np.random.default_rng(5)
    n = 300
    frame = pd.DataFrame(
        {
            "fold": np.repeat([1, 2, 3], n // 3),
            "y": rng.integers(0, 2, n),
            "demographics": rng.normal(size=n),
            "mri_mean": rng.normal(size=n),
        }
    )
    columns = ["demographics", "mri_mean"]
    before = over_demographics.cross_fitted(frame, columns)

    flipped = frame.copy()
    first = flipped["fold"] == 1
    flipped.loc[first, "y"] = 1 - flipped.loc[first, "y"]
    after = over_demographics.cross_fitted(flipped, columns)

    assert np.allclose(before[first], after[first])
    assert not np.allclose(before[~first], after[~first])


def test_an_uninformative_second_input_adds_nothing() -> None:
    rng = np.random.default_rng(6)
    n = 2000
    signal = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-signal))).astype(int)
    frame = pd.DataFrame(
        {
            "fold": rng.integers(1, 6, n),
            "y": y,
            "demographics": signal,
            "mri_mean": rng.normal(size=n),
        }
    )

    result = over_demographics.compare(frame)

    assert abs(result["delta_roc"]) < 0.01
    assert result["delta_roc_ci"][0] < 0 < result["delta_roc_ci"][1]
