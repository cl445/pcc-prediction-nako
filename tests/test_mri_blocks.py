"""The brain-MRI blocks and the variable table behind them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pcc_analysis.data_processing.mri import (
    _drop_negative_measurements,
    _save_blocks,
)
from pcc_analysis.mri_blocks import (
    ETIV_VARIABLE,
    EXCLUDED_MRI_VARIABLES,
    MRI_BLOCK_KEYS,
    MRI_BLOCKS,
    MRI_VARIABLE_TABLE,
    exclusion_reason,
    get_mri_block,
    left_area_counterpart,
    mri_block_variables,
)

EXPECTED_FEATURES = {
    "mri_desikan_thickness": 70,
    "mri_desikan_area": 35,
    "mri_desikan_volume": 68,
    "mri_segmentation": 56,
    "mri_desikan_cat12": 68,
    "mri_destrieux": 150,
    "mri_schaefer": 100,
    "mri_julich": 248,
    "mri_wm_lesions": 2,
}


def test_each_block_has_the_variables_of_its_nako_dataset() -> None:
    assert {key: len(mri_block_variables(key)) for key in MRI_BLOCK_KEYS} == (
        EXPECTED_FEATURES
    )


def test_no_variable_belongs_to_two_blocks() -> None:
    table = pd.read_csv(MRI_VARIABLE_TABLE, keep_default_na=False)
    assert not table["variable"].duplicated().any()
    assert set(table["block"]) == set(MRI_BLOCK_KEYS)


def test_excluded_variables_enter_no_block() -> None:
    used = {v for key in MRI_BLOCK_KEYS for v in mri_block_variables(key)}
    assert not used & set(EXCLUDED_MRI_VARIABLES)
    assert ETIV_VARIABLE in EXCLUDED_MRI_VARIABLES


def test_surface_area_block_holds_one_hemisphere() -> None:
    area = mri_block_variables("mri_desikan_area")
    assert all(variable.startswith("ma_n_l_") for variable in area)
    assert exclusion_reason("ma_n_r_insula_sa")
    assert left_area_counterpart("ma_n_r_insula_sa") == "ma_n_l_insula_sa"
    # Thickness and volume are delivered for both hemispheres.
    assert not exclusion_reason("ma_n_r_mean_ct")


def test_block_lookup_takes_the_key_with_or_without_prefix() -> None:
    assert get_mri_block("julich") is get_mri_block("mri_julich")
    with pytest.raises(ValueError, match="Unknown MRI block"):
        get_mri_block("mri_cerebellar")


def test_negative_values_are_failure_codes_not_measurements() -> None:
    frame = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "ma_n_l_caudacc_ct": [2.4, -4.0, -1.0],
            "basis_age": [-1, 2, 3],
        }
    )
    cleaned = _drop_negative_measurements(frame)
    assert cleaned["ma_n_l_caudacc_ct"].isna().tolist() == [False, True, True]
    assert cleaned["basis_age"].tolist() == [-1, 2, 3]


def test_a_block_keeps_only_participants_who_have_it(tmp_path: Path) -> None:
    block = next(b for b in MRI_BLOCKS if b.key == "mri_wm_lesions")
    variables = mri_block_variables(block.key)
    frame = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            variables[0]: [10.0, None, 3.0],
            variables[1]: [100.0, None, None],
        }
    )
    written = _save_blocks(frame, block.export, tmp_path)
    saved = pd.read_parquet(tmp_path / "mri_wm_lesions.parquet")
    assert saved["ID"].tolist() == [1, 3]
    assert tmp_path / "mri_wm_lesions.parquet" in written


def test_processing_fails_once_the_hemispheres_differ() -> None:
    from pcc_analysis.data_processing.mri import _check_surface_area_is_duplicated

    repeated = pd.DataFrame(
        {"ma_n_l_insula_sa": [1.0, 2.0, None], "ma_n_r_insula_sa": [1.0, 2.0, None]}
    )
    _check_surface_area_is_duplicated(repeated)
    corrected = pd.DataFrame(
        {"ma_n_l_insula_sa": [1.0, 2.0, None], "ma_n_r_insula_sa": [1.0, 2.5, None]}
    )
    with pytest.raises(ValueError, match="no longer repeats one hemisphere"):
        _check_surface_area_is_duplicated(corrected)
