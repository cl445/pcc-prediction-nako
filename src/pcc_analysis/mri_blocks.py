"""The brain-MRI blocks of the model, defined once.

The NAKO delivers its derived neuro-MRI data as nine datasets, each produced
by one tool for one measure and one parcellation. Each dataset is one block:
it has its own parquet, its own base learner and its own row in every table
and figure. Everything that needs the list of blocks, their labels or their
order imports it from here.

Which variable belongs to which block is the assignment of the NAKO data
dictionary, stored in ``data_processing/mri_variables.csv`` (written by
``scripts/build_mri_variable_map.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd

MRI_PREFIX = "mri_"
"""Prefix shared by every MRI block key, and by nothing else."""

MRI_VARIABLE_TABLE = Path(__file__).parent / "data_processing" / "mri_variables.csv"

PCA_MIN_FEATURES = 20
"""Blocks with more features than this are reduced by PCA before the classifier."""


@dataclass(frozen=True)
class MriBlock:
    """One derived neuro-MRI dataset as delivered by the NAKO."""

    key: str
    """Modality key and parquet stem, e.g. ``mri_julich``."""
    nako_dataset: str
    """Name of the dataset in the NAKO data dictionary."""
    export: str
    """Which of the three MRI exports carries it: ``mri1``, ``mri2`` or ``mri3``."""
    label: str
    """Name used in tables."""
    short_label: str
    """Name used on figure axes. DK = Desikan-Killiany, GM = grey matter,
    WM = white matter."""
    measure: str
    software: str
    log_transform: bool = False
    """Right-skewed lesion measures enter on the log scale."""

    @property
    def name(self) -> str:
        """The key without the ``mri_`` prefix."""
        return self.key.removeprefix(MRI_PREFIX)


MRI_BLOCKS: tuple[MriBlock, ...] = (
    MriBlock(
        key="mri_desikan_thickness",
        nako_dataset="Cortical thickness for Desikan atlas",
        export="mri1",
        label="Cortical thickness (Desikan-Killiany)",
        short_label="Cortical thickness (DK)",
        measure="cortical thickness",
        software="FreeSurfer 7.1",
    ),
    MriBlock(
        key="mri_desikan_area",
        nako_dataset="Surface area data for Desikan atlas",
        export="mri1",
        label="Surface area (Desikan-Killiany)",
        short_label="Surface area (DK)",
        measure="cortical surface area, one hemisphere",
        software="FreeSurfer 7.1",
    ),
    MriBlock(
        key="mri_desikan_volume",
        nako_dataset="Gray matter volume for Desikan atlas",
        export="mri1",
        label="Cortical volume (Desikan-Killiany)",
        short_label="Cortical volume (DK)",
        measure="surface-based cortical grey-matter volume",
        software="FreeSurfer 7.1",
    ),
    MriBlock(
        key="mri_segmentation",
        nako_dataset="Volumes of brain structures by segmentation",
        export="mri3",
        label="Segmentation volumes (aseg)",
        short_label="Segmentation (aseg)",
        measure="subcortical, ventricular, white-matter and global volumes",
        software="FreeSurfer 7.1",
    ),
    MriBlock(
        key="mri_desikan_cat12",
        nako_dataset="Gray matter volumes for Desikan atlas",
        export="mri1",
        label="Grey-matter volume (Desikan-Killiany, CAT12)",
        short_label="GM volume (DK, CAT12)",
        measure="voxel-based grey-matter volume",
        software="CAT12.8",
    ),
    MriBlock(
        key="mri_destrieux",
        nako_dataset="Gray matter volumes for Destrieux atlas",
        export="mri3",
        label="Grey-matter volume (Destrieux)",
        short_label="GM volume (Destrieux)",
        measure="voxel-based grey-matter volume",
        software="CAT12.8",
    ),
    MriBlock(
        key="mri_schaefer",
        nako_dataset="Gray matter volume for regions Schaefer atlas",
        export="mri1",
        label="Grey-matter volume (Schaefer 100)",
        short_label="GM volume (Schaefer)",
        measure="voxel-based grey-matter volume",
        software="CAT12.8",
    ),
    MriBlock(
        key="mri_julich",
        nako_dataset="Gray matter volume for JulichBrain atlas",
        export="mri2",
        label="Grey-matter volume (JulichBrain)",
        short_label="GM volume (JulichBrain)",
        measure="voxel-based grey-matter volume",
        software="CAT12.8",
    ),
    MriBlock(
        key="mri_wm_lesions",
        nako_dataset="White matter lesion calculated using BIANCA",
        export="mri3",
        label="White-matter lesions (BIANCA)",
        short_label="WM lesions (BIANCA)",
        measure="white-matter lesion number and volume",
        software="FSL-BIANCA",
        log_transform=True,
    ),
)

MRI_BLOCK_KEYS: tuple[str, ...] = tuple(block.key for block in MRI_BLOCKS)

MRI_BLOCK_LABELS: dict[str, str] = {block.key: block.label for block in MRI_BLOCKS}

MRI_BLOCK_SHORT_LABELS: dict[str, str] = {
    block.key: block.short_label for block in MRI_BLOCKS
}

ETIV_VARIABLE = "ma_n_etiv"
"""Estimated total intracranial volume: the adjustment covariate, not a feature."""

EXCLUDED_MRI_VARIABLES: dict[str, str] = {
    ETIV_VARIABLE: "adjustment covariate",
    "ma_n_brainseg2etiv": "ratio to the adjustment covariate",
    "ma_n_maskvol2etiv": "ratio to the adjustment covariate",
    "ma_n_maskvol": "brain-mask volume, a processing quantity",
    "ma_n_surfholes": "surface-reconstruction quality count",
    "ma_n_lh_surfholes": "surface-reconstruction quality count",
    "ma_n_rh_surfholes": "surface-reconstruction quality count",
    "ma_n_l_unkown": "voxels not assigned to any region",
    "ma_n_r_unkown": "voxels not assigned to any region",
}
"""Delivered variables that enter no block, with the reason."""

RIGHT_AREA_REASON = "identical to the left-hemisphere variable in the delivery"
"""The delivery carries the same values under the left and the right name of
every surface-area variable, so the block holds one hemisphere, and which
one is not known (DECISIONS §2.39)."""

_RIGHT_AREA_PREFIX = "ma_n_r_"
_LEFT_AREA_PREFIX = "ma_n_l_"
_AREA_SUFFIX = "_sa"


def is_right_area_variable(variable: str) -> bool:
    return variable.startswith(_RIGHT_AREA_PREFIX) and variable.endswith(_AREA_SUFFIX)


def left_area_counterpart(variable: str) -> str:
    """Left-hemisphere name of a right-hemisphere surface-area variable."""
    return _LEFT_AREA_PREFIX + variable.removeprefix(_RIGHT_AREA_PREFIX)


def exclusion_reason(variable: str) -> str:
    """Why a delivered variable enters no block; empty if it enters one."""
    if is_right_area_variable(variable):
        return RIGHT_AREA_REASON
    return EXCLUDED_MRI_VARIABLES.get(variable, "")


def get_mri_block(key: str) -> MriBlock:
    """Return the block for a key, given with or without the ``mri_`` prefix."""
    full_key = key if key.startswith(MRI_PREFIX) else f"{MRI_PREFIX}{key}"
    for block in MRI_BLOCKS:
        if block.key == full_key:
            return block
    raise ValueError(f"Unknown MRI block: {key!r}. Known: {list(MRI_BLOCK_KEYS)}")


@cache
def _variable_table() -> pd.DataFrame:
    table = pd.read_csv(MRI_VARIABLE_TABLE, keep_default_na=False)
    return table[table["excluded"] == ""]


def mri_block_variables(key: str) -> list[str]:
    """Names of the delivered variables that make up a block."""
    block = get_mri_block(key)
    table = _variable_table()
    return table.loc[table["block"] == block.key, "variable"].tolist()


def is_mri_block(modality: str) -> bool:
    return modality.startswith(MRI_PREFIX)
