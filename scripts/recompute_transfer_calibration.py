"""Recompute the transfer's calibration intervals and equivalence verdict.

The calibration slope and intercept intervals of the transfer consume nothing
but the target cohort's `y_true` and `y_pred_proba`, both stored in the
transfer run's `predictions.csv`. A change to how that bootstrap resamples
(DECISIONS §2.30) therefore needs no new model application, only this script.

It refuses to overwrite what it cannot first reproduce. The stored intervals
are recomputed under the stored settings (stratified, the stored number of
resamples, the pipeline seed) and compared against `transfer_summary.json`;
only if both match does the script compute the intervals under the current
settings, rerun the equivalence check on them and, with `--write`, replace the
calibration entries of the summary. ROC-AUC and its interval are left as they
are. A summary that already records unstratified intervals is left alone.

Usage:
    uv run python scripts/recompute_transfer_calibration.py            # check
    uv run python scripts/recompute_transfer_calibration.py --write    # apply
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pcc_analysis.config import get_results_dir

TRANSFER_SCRIPT = Path(__file__).resolve().parent / "pipeline" / "03_apply_transfer.py"
SEED_OFFSET = 2
"""03_apply_transfer.py seeds the calibration bootstrap at random_state + 2."""

REPRODUCTION_TOLERANCE = 1e-9


def _load_transfer_module() -> Any:
    spec = importlib.util.spec_from_file_location("transfer_cli", TRANSFER_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transfer-run",
        type=Path,
        default=None,
        help="Transfer run (default: transfer_lean_mri_to_non_mri under the "
        "configured results directory)",
    )
    parser.add_argument(
        "--source-run",
        type=Path,
        default=None,
        help="Lean-MRI training run; its config.csv carries the random_state "
        "(default: lean_mri under the configured results directory)",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    # Resolved after parsing, so --help works without a configuration.
    if args.transfer_run is None:
        args.transfer_run = get_results_dir() / "runs" / "transfer_lean_mri_to_non_mri"
    if args.source_run is None:
        args.source_run = get_results_dir() / "runs" / "lean_mri"

    transfer = _load_transfer_module()
    summary_path = args.transfer_run / "transfer_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    equivalence = summary["performance_equivalence"]
    if summary.get("calibration_bootstrap") == "unstratified":
        print(f"{summary_path} already carries unstratified intervals; nothing to do.")
        return 0

    random_state = int(
        pd.read_csv(args.source_run / "config.csv").iloc[0]["random_state"]
    )
    seed = random_state + SEED_OFFSET
    predictions = pd.read_csv(args.transfer_run / "predictions.csv")
    y_true = predictions["y_true"].to_numpy().astype(np.int8)
    y_pred = predictions["y_pred_proba"].to_numpy()

    stored_n = int(summary["n_bootstrap_calibration"])
    reproduced = transfer._bootstrap_target_calibration(
        y_true, y_pred, n_bootstrap=stored_n, random_state=seed, stratify=True
    )
    for key, stored_key in (
        ("calibration_slope_ci", "calibration_slope"),
        ("calibration_intercept_ci", "calibration_intercept"),
    ):
        stored = equivalence[stored_key]["target_ci"]
        gap = max(abs(a - b) for a, b in zip(reproduced[key], stored, strict=True))
        if gap > REPRODUCTION_TOLERANCE:
            print(
                f"{key}: stored {stored} not reproduced ({list(reproduced[key])}); "
                "nothing written."
            )
            return 1
    print(
        f"Stored intervals reproduced ({stored_n} stratified resamples, seed {seed})."
    )

    n_new = transfer.CALIB_BOOTSTRAP_ITERATIONS
    print(f"Recomputing with {n_new} unstratified resamples ...")
    calib_ci = transfer._bootstrap_target_calibration(
        y_true, y_pred, n_bootstrap=n_new, random_state=seed, stratify=False
    )
    roc = equivalence["delta_roc_auc"]
    updated = transfer._performance_equivalence_check(
        source_roc_auc=float(roc["source"]),
        target_roc_auc=float(roc["target"]),
        target_roc_auc_ci=(float(roc["target_ci"][0]), float(roc["target_ci"][1])),
        target_calibration_slope=float(equivalence["calibration_slope"]["target"]),
        target_calibration_slope_ci=calib_ci["calibration_slope_ci"],
        target_calibration_intercept=float(
            equivalence["calibration_intercept"]["target"]
        ),
        target_calibration_intercept_ci=calib_ci["calibration_intercept_ci"],
    )
    for name in ("calibration_slope", "calibration_intercept"):
        old, new = equivalence[name], updated[name]
        print(
            f"{name}: [{old['target_ci'][0]:+.4f}, {old['target_ci'][1]:+.4f}] "
            f"pass={old['pass']}  ->  [{new['target_ci'][0]:+.4f}, "
            f"{new['target_ci'][1]:+.4f}] pass={new['pass']}"
        )
    print(f"all_pass: {equivalence['all_pass']} -> {updated['all_pass']}")

    if not args.write:
        print("Check only; pass --write to update the summary.")
        return 0
    summary["performance_equivalence"] = updated
    summary["n_bootstrap_calibration"] = n_new
    summary["calibration_bootstrap"] = "unstratified"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
