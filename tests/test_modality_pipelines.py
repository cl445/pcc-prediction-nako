"""Smoke tests for ModalityPipelineFactory."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from pcc_analysis.custom_pipeline import ConfoundedPipeline
from pcc_analysis.modality_pipelines import ModalityPipelineFactory
from pcc_analysis.mri_blocks import (
    MRI_BLOCK_KEYS,
    PCA_MIN_FEATURES,
    mri_block_variables,
)
from pcc_analysis.orthogonalization import Orthogonalizer
from pcc_analysis.stability_selection import StabilitySelector


@pytest.fixture
def factory() -> ModalityPipelineFactory:
    return ModalityPipelineFactory(random_state=42, orthogonalize=True, cv=3, n_jobs=1)


@pytest.fixture
def factory_no_ortho() -> ModalityPipelineFactory:
    return ModalityPipelineFactory(random_state=42, orthogonalize=False, cv=3, n_jobs=1)


# -- Helper ------------------------------------------------------------------


def _step_names(pipeline: Pipeline) -> list[str]:
    return [name for name, _ in pipeline.steps]


def _has_step_type(pipeline: Pipeline, cls: type) -> bool:
    return any(isinstance(step, cls) for _, step in pipeline.steps)


# -- Demographics (no orthogonalization) --------------------------------------


def test_demographics_pipeline_structure(factory: ModalityPipelineFactory) -> None:
    pipe = factory.create_demographics_pipeline()
    assert isinstance(pipe, ConfoundedPipeline)
    names = _step_names(pipe)
    assert "preprocessor" in names
    assert "scaler" in names
    assert "classifier" in names
    # Demographics should never have orthogonalization
    assert not _has_step_type(pipe, Orthogonalizer)


# -- SES ---------------------------------------------------------------------


def test_ses_pipeline_structure(factory: ModalityPipelineFactory) -> None:
    pipe = factory.create_ses_pipeline()
    assert isinstance(pipe, ConfoundedPipeline)
    names = _step_names(pipe)
    assert "preprocessor" in names
    assert "missingness" in names
    assert "imputer" in names
    assert "orthogonalizer" in names
    assert "classifier" in names


def test_ses_pipeline_no_ortho(factory_no_ortho: ModalityPipelineFactory) -> None:
    pipe = factory_no_ortho.create_ses_pipeline()
    assert not _has_step_type(pipe, Orthogonalizer)


# -- Cognitive ---------------------------------------------------------------


def test_cognitive_pipeline_orthogonalizes(factory: ModalityPipelineFactory) -> None:
    pipe = factory.create_cognitive_pipeline()
    assert _has_step_type(pipe, Orthogonalizer)


# -- Feature selection stage -------------------------------------------------


@pytest.mark.parametrize(
    "builder",
    [
        "create_demographics_pipeline",
        "create_ses_pipeline",
        "create_cognitive_pipeline",
        "create_physical_activity_pipeline",
        "create_medical_history_pipeline",
        "create_lab_values_pipeline",
        "create_cardiovascular_pipeline",
        "create_lung_function_pipeline",
        "create_mental_health_pipeline",
    ],
)
def test_no_pipeline_carries_a_feature_selector(
    factory: ModalityPipelineFactory, builder: str
) -> None:
    """The stage kept every feature it ever saw and was removed; if one of the
    builders grows a selector again, it has to be argued for rather than
    reappear."""
    pipe = getattr(factory, builder)()
    assert not _has_step_type(pipe, StabilitySelector)


@pytest.mark.parametrize("block", MRI_BLOCK_KEYS)
def test_no_mri_pipeline_carries_a_feature_selector(
    factory: ModalityPipelineFactory, block: str
) -> None:
    pipe = factory.create_mri_pipeline(block)
    assert not _has_step_type(pipe, StabilitySelector)


# -- Cardiovascular (no preprocessor) ----------------------------------------


def test_cardiovascular_pipeline_structure(factory: ModalityPipelineFactory) -> None:
    pipe = factory.create_cardiovascular_pipeline()
    names = _step_names(pipe)
    assert "preprocessor" not in names
    assert "missingness" in names
    assert not _has_step_type(pipe, StabilitySelector)


# -- Lung Function -----------------------------------------------------------


def test_lung_function_pipeline_no_stability(
    factory: ModalityPipelineFactory,
) -> None:
    pipe = factory.create_lung_function_pipeline()
    assert not _has_step_type(pipe, StabilitySelector)
    assert "preprocessor" in _step_names(pipe)


# -- MRI pipelines -----------------------------------------------------------


@pytest.mark.parametrize("block", MRI_BLOCK_KEYS)
def test_mri_pipeline_for_every_block(
    factory: ModalityPipelineFactory, block: str
) -> None:
    pipe = factory.create_mri_pipeline(block)
    assert isinstance(pipe, ConfoundedPipeline)
    names = _step_names(pipe)
    assert "etiv_confounder" in names
    assert "classifier" in names


@pytest.mark.parametrize("block", MRI_BLOCK_KEYS)
def test_mri_pipeline_reduces_wide_blocks_only(
    factory: ModalityPipelineFactory, block: str
) -> None:
    wide = len(mri_block_variables(block)) > PCA_MIN_FEATURES
    assert ("pca" in _step_names(factory.create_mri_pipeline(block))) == wide


def test_mri_lesion_block_enters_on_the_log_scale(
    factory: ModalityPipelineFactory,
) -> None:
    names = _step_names(factory.create_mri_pipeline("mri_wm_lesions"))
    assert "log1p" in names
    assert "pca" not in names


def test_mri_pipeline_accepts_the_key_without_prefix(
    factory: ModalityPipelineFactory,
) -> None:
    assert _step_names(factory.create_mri_pipeline("julich")) == _step_names(
        factory.create_mri_pipeline("mri_julich")
    )


def test_mri_unknown_block_raises(factory: ModalityPipelineFactory) -> None:
    with pytest.raises(ValueError, match="Unknown MRI block"):
        factory.create_mri_pipeline("nonexistent")


# -- create_all_pipelines ----------------------------------------------------


def test_create_all_pipelines_count(factory: ModalityPipelineFactory) -> None:
    all_pipes = factory.create_all_pipelines()
    assert len(all_pipes) == 9 + len(MRI_BLOCK_KEYS)
    assert "demographics" in all_pipes
    assert "mental_health" in all_pipes
    assert set(MRI_BLOCK_KEYS) <= set(all_pipes)


# -- Fit smoke test (demographics, simplest pipeline) ------------------------


def test_demographics_pipeline_fit_predict(
    factory: ModalityPipelineFactory,
) -> None:
    """Demographics pipeline should fit and predict on dummy data."""
    rng = np.random.default_rng(42)
    n = 80
    X = pd.DataFrame(
        {
            "basis_sex": rng.choice(["male", "female"], n),
            "basis_uort": rng.choice(["urban", "rural"], n),
            "age": rng.uniform(20, 80, n),
        }
    )
    y = np.zeros(n, dtype=np.float64)
    y[rng.choice(n, size=25, replace=False)] = 1.0

    pipe = factory.create_demographics_pipeline()
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (n, 2)
    assert np.all((proba >= 0) & (proba <= 1))


# -- Fit smoke test (cardiovascular, no preprocessor) ------------------------


def test_cardiovascular_pipeline_fit_predict(
    factory: ModalityPipelineFactory,
) -> None:
    rng = np.random.default_rng(42)
    n = 80
    X = pd.DataFrame(rng.standard_normal((n, 7)), columns=[f"cv_{i}" for i in range(7)])
    y = np.zeros(n, dtype=np.float64)
    y[rng.choice(n, size=25, replace=False)] = 1.0

    confounders = pd.DataFrame(
        {"age": rng.uniform(20, 80, n), "sex": rng.choice([0.0, 1.0], n)}
    )

    pipe = factory.create_cardiovascular_pipeline()
    pipe.fit(X, y, confounders=confounders)
    proba = pipe.predict_proba(X, confounders=confounders)
    assert proba.shape == (n, 2)
