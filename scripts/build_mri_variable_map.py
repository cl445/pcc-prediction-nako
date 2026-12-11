"""Write the MRI variable-to-block table from the NAKO data dictionary.

The dictionary of the data delivery lists every derived neuro-MRI variable
under the dataset it belongs to (column ``Untersuchung``). This script copies
that assignment into ``src/pcc_analysis/data_processing/mri_variables.csv``,
which :mod:`pcc_analysis.data_processing.mri` reads to split the three MRI
exports into blocks. The assignment is therefore the cohort's own, not one
inferred from variable names.

Run it only when the dictionary changes; the table it writes is committed.
The project has no spreadsheet reader among its dependencies, so::

    uv run --with openpyxl python scripts/build_mri_variable_map.py \
        path/to/dd_nako882.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from pcc_analysis.mri_blocks import (
    EXCLUDED_MRI_VARIABLES,
    MRI_BLOCKS,
    MRI_VARIABLE_TABLE,
    exclusion_reason,
)

DICTIONARY_NAME_COLUMN = "Name"
DICTIONARY_DATASET_COLUMN = "Untersuchung"
MRI_VARIABLE_PREFIX = "ma_n_"


def build_table(dictionary: Path) -> pd.DataFrame:
    """Return one row per MRI variable: name, block key, exclusion reason."""
    sheets = pd.read_excel(dictionary, sheet_name=None)
    entries = pd.concat(sheets.values(), ignore_index=True)
    names = entries[DICTIONARY_NAME_COLUMN].astype(str).str.lower()
    entries = entries.assign(variable=names)
    entries = entries[entries["variable"].str.startswith(MRI_VARIABLE_PREFIX)]

    block_of_dataset = {block.nako_dataset: block.key for block in MRI_BLOCKS}
    unknown = sorted(set(entries[DICTIONARY_DATASET_COLUMN]) - set(block_of_dataset))
    if unknown:
        raise ValueError(
            f"Dictionary datasets without a block in MRI_BLOCKS: {unknown}"
        )

    table = pd.DataFrame(
        {
            "variable": entries["variable"],
            "block": entries[DICTIONARY_DATASET_COLUMN].map(block_of_dataset),
        }
    )
    table["excluded"] = table["variable"].map(exclusion_reason)
    missing = sorted(set(EXCLUDED_MRI_VARIABLES) - set(table["variable"]))
    if missing:
        raise ValueError(f"Excluded variables absent from the dictionary: {missing}")
    if table["variable"].duplicated().any():
        raise ValueError("A variable is listed under more than one dataset")
    return table.sort_values(["block", "variable"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dictionary", type=Path, help="dd_nako882.xlsx")
    args = parser.parse_args()

    table = build_table(args.dictionary.expanduser())
    table.to_csv(MRI_VARIABLE_TABLE, index=False, lineterminator="\n")
    used = table[table["excluded"] == ""]
    print(f"Wrote {MRI_VARIABLE_TABLE} ({len(table)} variables, {len(used)} used)")
    print(used.groupby("block").size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
