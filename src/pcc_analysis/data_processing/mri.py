"""MRI processors: split the three MRI exports into the NAKO's own datasets.

The blocks and the variables in each are defined in
:mod:`pcc_analysis.mri_blocks`; nothing here infers a block from a variable
name.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from pandas import DataFrame

from pcc_analysis.data_processing._common import (
    _apply_missingness_and_drop_m_columns,
    _fix_hidden_na_values,
    _load_nako_csv,
    _optimize_dtypes,
    _replace_nako_missing,
    _save_parquet,
)
from pcc_analysis.mri_blocks import (
    ETIV_VARIABLE,
    MRI_BLOCKS,
    is_right_area_variable,
    left_area_counterpart,
    mri_block_variables,
)

if TYPE_CHECKING:
    from pcc_analysis.config import NAKOPaths

logger = logging.getLogger(__name__)


def _clean_mri_dataframe(df: DataFrame) -> DataFrame:
    """Drop rows/columns that are entirely NA (except the ID column)."""
    initial = df.shape
    feat_cols = [c for c in df.columns if c != "ID"]
    if feat_cols:
        df = df[~df[feat_cols].isna().all(axis=1)]
    cols_to_check = [c for c in df.columns if c != "ID"]
    if cols_to_check:
        all_na = df[cols_to_check].isna().all()
        drop = all_na[all_na].index.tolist()
        if drop:
            df = df.drop(columns=drop)
    logger.info(
        "Cleaned MRI DataFrame: %s -> %s (-%d rows, -%d cols)",
        initial,
        df.shape,
        initial[0] - df.shape[0],
        initial[1] - df.shape[1],
    )
    return df


def _drop_negative_measurements(df: DataFrame) -> DataFrame:
    """Set negative MRI values to NA.

    Every derived MRI variable is a volume, an area, a thickness or a count,
    so none can be negative. The exports nevertheless carry -4 and -1 in some
    cells (mostly cortical thickness) without the companion ``_m`` marker
    being set; they are failure codes of the surface reconstruction.
    """
    mri_cols = [c for c in df.columns if c.startswith("ma_n_")]
    n_negative = 0
    for col in mri_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        negative = (df[col] < 0).fillna(False)
        if negative.any():
            n_negative += int(negative.sum())
            df[col] = df[col].mask(negative)
    if n_negative:
        logger.info("Set %d negative MRI values to NA", n_negative)
    return df


def _check_surface_area_is_duplicated(df: DataFrame) -> None:
    """Fail if the right-hemisphere surface area differs from the left.

    The right-hemisphere variables are excluded because the delivery repeats
    the left-hemisphere values under their names. A delivery in which the two
    differ has been corrected, and the exclusion has to go with it.
    """
    for right in filter(is_right_area_variable, df.columns):
        left = left_area_counterpart(right)
        if left not in df.columns:
            continue
        both = df[[left, right]].dropna()
        if not (both[left] == both[right]).all():
            msg = (
                f"{right} differs from {left}: the delivery no longer repeats "
                "one hemisphere, so the right-hemisphere surface area must "
                "not be excluded (mri_blocks.exclusion_reason)"
            )
            raise ValueError(msg)


def _save_blocks(df: DataFrame, export: str, output_dir: Path) -> list[Path]:
    """Write one parquet per MRI block carried by this export.

    A block keeps only participants with at least one of its variables, so
    the row set of a parquet says who has that dataset.
    """
    written: list[Path] = []
    for block in MRI_BLOCKS:
        if block.export != export:
            continue
        expected = mri_block_variables(block.key)
        missing = [c for c in expected if c not in df.columns]
        if missing:
            logger.warning(
                "%s: %d of %d variables absent from the export (first: %s)",
                block.key,
                len(missing),
                len(expected),
                missing[:3],
            )
        present = [c for c in expected if c in df.columns]
        block_df = df[["ID", *present]]
        block_df = block_df[~block_df[present].isna().all(axis=1)]
        logger.info(
            "%s: %d features, %d participants",
            block.key,
            len(present),
            len(block_df),
        )
        written.append(_save_parquet(block_df, block.key, output_dir))
    return written


def _standard_mri_pipeline(df: DataFrame) -> DataFrame:
    """Apply the standard MRI cleaning pipeline (missingness, NA, clean, optimise).

    Survey-instrument sentinel codes (7775/7776/8888/...) occasionally appear
    in MRI volumetric columns where the segmentation inspector flagged the
    measurement as unusable; :func:`_replace_nako_missing` catches those in
    addition to the numeric sentinels handled by
    :func:`_fix_hidden_na_values`.
    """
    df = _apply_missingness_and_drop_m_columns(df)
    df = _fix_hidden_na_values(df)
    df = _replace_nako_missing(df)
    df = _drop_negative_measurements(df)
    df = _clean_mri_dataframe(df)
    df = _optimize_dtypes(df)
    return df


def process_mri1(paths: NAKOPaths, output_dir: Path) -> list[Path]:
    """Process the first MRI export: the Desikan-Killiany and Schaefer datasets."""
    logger.info("Processing MRI-1 ...")
    df = _standard_mri_pipeline(_load_nako_csv(paths.mri1_csv))
    _check_surface_area_is_duplicated(df)
    return _save_blocks(df, "mri1", output_dir)


def process_mri2(paths: NAKOPaths, output_dir: Path) -> list[Path]:
    """Process the second MRI export: the JulichBrain dataset."""
    logger.info("Processing MRI-2 ...")
    df = _standard_mri_pipeline(_load_nako_csv(paths.mri2_csv))
    return _save_blocks(df, "mri2", output_dir)


def process_mri3(paths: NAKOPaths, output_dir: Path) -> list[Path]:
    """Process the third MRI export.

    It carries the Destrieux, segmentation and white-matter-lesion datasets,
    the intracranial volume used for adjustment, and the demographic
    covariates (``demographics.parquet``).
    """
    logger.info("Processing MRI-3 ...")
    df = _standard_mri_pipeline(_load_nako_csv(paths.mri3_csv))

    paths_out = _save_blocks(df, "mri3", output_dir)

    # Demographics: basis_ variables
    demo_cols = ["ID"] + [c for c in df.columns if c.startswith("basis_")]
    demo_df = df[[c for c in demo_cols if c in df.columns]].copy()

    # Validate basis_sex: NAKO codes 1=male, 2=female; flag unknown values
    if "basis_sex" in demo_df.columns:
        valid_sex = demo_df["basis_sex"].isin([1, 2, 1.0, 2.0])
        n_invalid = (~valid_sex & demo_df["basis_sex"].notna()).sum()
        if n_invalid > 0:
            logger.warning("basis_sex: %d values not in {1, 2} (set to NA)", n_invalid)
            demo_df.loc[~valid_sex, "basis_sex"] = pd.NA
    logger.info("Demographics: %d features", len(demo_df.columns) - 1)
    paths_out.append(_save_parquet(demo_df, "demographics", output_dir))

    # eTIV: estimated total intracranial volume (for ICV adjustment)
    if ETIV_VARIABLE in df.columns:
        etiv_df = df[["ID", ETIV_VARIABLE]].rename(columns={ETIV_VARIABLE: "etiv"})
        etiv_df = etiv_df.dropna(subset=["etiv"])
        logger.info("eTIV: %d participants with data", len(etiv_df))
        paths_out.append(_save_parquet(etiv_df, "mri_etiv", output_dir))
    else:
        logger.warning("eTIV column '%s' not found in MRI-3 data", ETIV_VARIABLE)
    return paths_out
