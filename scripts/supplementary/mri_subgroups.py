"""Does brain MRI predict PCC in any subgroup?

A model that performs at chance in the whole sample could still predict in
part of it: in one sex, after a severe acute course, or in participants
scanned shortly before their infection, when a structural predisposition
would be least diluted by time.

The stacked model is not the only way to combine the blocks, and a
meta-learner fitted to nine inputs near chance can do worse than its inputs.
The unweighted mean of the nine base-learner predictions is therefore
reported next to the stack: it has nothing to fit and so nothing to overfit.

This script reads the held-out predictions of the MRI-only stack, so no
model is fitted here. Every prediction comes from a model that never saw
the participant. The base learners are orthogonalised against age, sex and
centre, so discrimination within a subgroup is not carried by those
covariates.

Subgroups:
    sex
    acute hospitalisation (reported at follow-up)
    years from the baseline examination to the first infection, split at
        the median. The baseline examination is known to the calendar
        year, so the interval is accurate to about half a year.

Reads the raw NAKO export for the baseline year.

Outputs:
    results/paper/constants/mri_subgroups.json
    results/paper/constants/mri_subgroups_tex.tex

Usage:
    uv run python scripts/supplementary/mri_subgroups.py
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from severity_interaction import TIMING, load_severity
from sklearn.metrics import roc_auc_score

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import NAKOPaths, get_paper_constants_dir, get_results_dir
from pcc_analysis.data_manager import load_pipeline_data, prepare_index
from pcc_analysis.data_processing.followup1 import _load_visit_anchor

console = Console()

RUN_NAME = "mri_only"
STACK = "stack"
N_BOOTSTRAP = 2000
SEED = 20261119
MIN_PER_CLASS = 20
Z_ALPHA_TWO_SIDED = 1.959964
Z_POWER_80 = 0.841621
SHORT_INTERVAL_YEARS = 3.0
FEMALE = 2
CHANCE = 0.5

# First-infection months count from December 2019; a baseline known only to
# the calendar year is placed at mid-year.
INFECTION_EPOCH_YEAR = 2019 + 11 / 12
MID_YEAR = 0.5


def held_out_predictions(y: pd.Series) -> pd.DataFrame:
    """Held-out predictions, indexed like the analytic sample.

    Column ``stack`` is the stacked prediction; the others are the base
    learners, one per MRI block.
    """
    table = pd.read_csv(
        get_results_dir() / "runs" / RUN_NAME / "held_out_predictions.csv"
    )
    table = table.sort_values("row").reset_index(drop=True)
    if len(table) != len(y) or not np.array_equal(
        table["y_true"].to_numpy(), y.to_numpy().astype(int)
    ):
        msg = (
            f"held-out predictions of run {RUN_NAME!r} do not match the "
            "reloaded sample; the run was fitted on other data"
        )
        raise ValueError(msg)
    scores = table.drop(columns=["row", "fold", "y_true"]).rename(
        columns={"y_pred_proba": STACK}
    )
    return scores.set_axis(y.index)


def years_to_infection(index: pd.Index) -> pd.Series:
    anchor = _load_visit_anchor(NAKOPaths().supplementary_baseline_csv, "basis_year")
    if anchor is None:
        msg = "baseline year not available; this script needs the raw export"
        raise FileNotFoundError(msg)
    baseline_year = pd.to_numeric(
        prepare_index(anchor, "baseline year")["basis_year"], errors="coerce"
    ).reindex(index)
    months = load_severity(index)[TIMING]
    infection = INFECTION_EPOCH_YEAR + months / 12
    return (infection - (baseline_year.astype(float) + MID_YEAR)).rename("years")


def discrimination(
    y: pd.Series, score: pd.Series, mask: pd.Series, rng: np.random.Generator
) -> dict[str, Any]:
    # A participant without a block has no prediction from its base learner.
    keep = mask.fillna(False).to_numpy(dtype=bool) & score.notna().to_numpy()
    truth = y.to_numpy()[keep].astype(int)
    pred = score.to_numpy()[keep]
    result: dict[str, Any] = {
        "n": int(keep.sum()),
        "n_events": int(truth.sum()),
        "estimable": bool(
            truth.sum() >= MIN_PER_CLASS and (1 - truth).sum() >= MIN_PER_CLASS
        ),
    }
    if not result["estimable"]:
        return result
    draws = np.empty(N_BOOTSTRAP)
    cases, controls = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    for b in range(N_BOOTSTRAP):
        sample = np.concatenate(
            [
                rng.choice(cases, size=len(cases)),
                rng.choice(controls, size=len(controls)),
            ]
        )
        draws[b] = roc_auc_score(truth[sample], pred[sample])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return result | {
        "roc_auc": float(roc_auc_score(truth, pred)),
        "ci_95": [float(lo), float(hi)],
    }


def detectable_auc(n_cases: int, n_controls: int) -> float:
    """Smallest ROC-AUC detectable at two-sided 0.05 with 80 % power.

    Uses the standard error of the AUC under no discrimination (Hanley and
    McNeil 1982), which depends on the two group sizes only.
    """
    se_null = np.sqrt((n_cases + n_controls + 1) / (12 * n_cases * n_controls))
    return float(CHANCE + (Z_ALPHA_TWO_SIDED + Z_POWER_80) * se_null)


def interval_distribution(years: pd.Series) -> dict[str, float]:
    """Years from the baseline examination to the first infection.

    The extremes are kept in the JSON for inspection but are not reported:
    the baseline examination is known to the calendar year only, and the
    shortest intervals belong to first infections dated December 2019.
    """
    known = years.dropna()
    lo, hi = np.percentile(known, [2.5, 97.5])
    return {
        "n": len(known),
        "median": float(known.median()),
        "p2_5": float(lo),
        "p97_5": float(hi),
        "min": float(known.min()),
        "max": float(known.max()),
        "share_below_three_years": float((known < SHORT_INTERVAL_YEARS).mean()),
    }


def subgroup_masks(y: pd.Series, conf: pd.DataFrame) -> dict[str, pd.Series]:
    female = conf["basis_sex"].astype(float) == FEMALE
    hospitalised = load_severity(y.index)["acute_hospitalised"]
    years = years_to_infection(y.index)
    median = float(years.median())
    return {
        "All": pd.Series(data=True, index=y.index),
        "Women": female,
        "Men": ~female,
        "Hospitalised": hospitalised == 1,
        "NotHospitalised": hospitalised == 0,
        "ShortInterval": (years <= median).where(years.notna()),
        "LongInterval": (years > median).where(years.notna()),
    }


def _block_suffix(key: str) -> str:
    """Block key as a macro-safe suffix: ``mri_desikan_cat12`` -> ``DesikanCatTwelve``."""
    parts = key.removeprefix("mri_").replace("12", "Twelve").split("_")
    return "".join(part[:1].upper() + part[1:] for part in parts)


def _tex(panel: dict[str, Any]) -> str:
    lines = [
        "% Generated by scripts/supplementary/mri_subgroups.py — do not edit",
        "% by hand. Held-out ROC-AUC of the MRI-only stack within subgroups.",
        f"\\newcommand{{\\resMriSubIntervalMedian}}{{{panel['interval_median_years']:.1f}}}",
        f"\\newcommand{{\\resMriSubCells}}{{{panel['n_block_subgroup_cells']}}}",
        f"\\newcommand{{\\resMriSubCellsAboveChance}}{{{panel['n_cells_ci_above_chance']}}}",
    ]
    interval = panel["interval_years"]
    mean_fit = panel["block_mean"]["All"]
    lines += [
        f"\\newcommand{{\\resIntervalMedian}}{{{interval['median']:.1f}}}",
        f"\\newcommand{{\\resIntervalLo}}{{{interval['p2_5']:.1f}}}",
        f"\\newcommand{{\\resIntervalHi}}{{{interval['p97_5']:.1f}}}",
        f"\\newcommand{{\\resIntervalShareBelowThree}}{{{interval['share_below_three_years'] * 100:.1f}}}",
        f"\\newcommand{{\\resMriDetectableAuc}}{{{panel['detectable_roc_auc']:.2f}}}",
        f"\\newcommand{{\\resMriBlockMeanAuc}}{{{mean_fit['roc_auc']:.3f}}}",
        f"\\newcommand{{\\resMriBlockMeanAucLo}}{{{mean_fit['ci_95'][0]:.3f}}}",
        f"\\newcommand{{\\resMriBlockMeanAucHi}}{{{mean_fit['ci_95'][1]:.3f}}}",
        f"\\newcommand{{\\resMriBlockAucHiMax}}{{{panel['largest_block_upper_limit']:.3f}}}",
        f"\\newcommand{{\\resMriBlocksAboveChance}}{{{panel['n_blocks_ci_above_chance']}}}",
    ]
    lines.append(
        f"\\newcommand{{\\resMriOnlySlope}}{{{panel['stack_calibration_slope']:.2f}}}"
    )
    for block, fits in panel["blocks"].items():
        fit = fits["All"]
        stem = _block_suffix(block)
        lines += [
            f"\\newcommand{{\\resMriSubBlock{stem}Auc}}{{{fit['roc_auc']:.3f}}}",
            f"\\newcommand{{\\resMriSubBlock{stem}AucLo}}{{{fit['ci_95'][0]:.3f}}}",
            f"\\newcommand{{\\resMriSubBlock{stem}AucHi}}{{{fit['ci_95'][1]:.3f}}}",
        ]
    for name, fit in panel["block_mean"].items():
        if fit["estimable"]:
            lines += [
                f"\\newcommand{{\\resMriSubMean{name}Auc}}{{{fit['roc_auc']:.3f}}}",
                f"\\newcommand{{\\resMriSubMean{name}AucLo}}{{{fit['ci_95'][0]:.3f}}}",
                f"\\newcommand{{\\resMriSubMean{name}AucHi}}{{{fit['ci_95'][1]:.3f}}}",
            ]
    for name, fit in panel["subgroups"].items():
        lines += [
            f"\\newcommand{{\\resMriSub{name}N}}{{{fit['n']}}}",
            f"\\newcommand{{\\resMriSub{name}Events}}{{{fit['n_events']}}}",
        ]
        if fit["estimable"]:
            lines += [
                f"\\newcommand{{\\resMriSub{name}Auc}}{{{fit['roc_auc']:.3f}}}",
                f"\\newcommand{{\\resMriSub{name}AucLo}}{{{fit['ci_95'][0]:.3f}}}",
                f"\\newcommand{{\\resMriSub{name}AucHi}}{{{fit['ci_95'][1]:.3f}}}",
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]MRI-only stack: discrimination within subgroups")

    y, _, conf = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort="mri", stack_variant="mri"
    )
    scores = held_out_predictions(y)
    masks = subgroup_masks(y, conf)
    rng = np.random.default_rng(SEED)
    panel: dict[str, Any] = {
        "run": RUN_NAME,
        "n_bootstrap": N_BOOTSTRAP,
        "interval_median_years": float(years_to_infection(y.index).median()),
        "subgroups": {
            name: discrimination(y, scores[STACK], mask, rng)
            for name, mask in masks.items()
        },
        "blocks": {
            block: {
                name: discrimination(y, scores[block], mask, rng)
                for name, mask in masks.items()
            }
            for block in scores.columns.drop(STACK)
        },
    }
    # Appended after the existing draws, so the numbers above keep their
    # random stream.
    # A participant without one of the blocks gets the mean of those present.
    block_mean = scores.drop(columns=STACK).mean(axis=1)
    panel["block_mean"] = {
        name: discrimination(y, block_mean, mask, rng) for name, mask in masks.items()
    }
    whole_sample = [fits["All"] for fits in panel["blocks"].values()]
    panel["largest_block_upper_limit"] = max(fit["ci_95"][1] for fit in whole_sample)
    panel["n_blocks_ci_above_chance"] = sum(
        fit["ci_95"][0] > CHANCE for fit in whole_sample
    )
    metrics = pd.read_csv(get_results_dir() / "runs" / RUN_NAME / "metrics.csv")
    panel["stack_calibration_slope"] = float(metrics["calibration_slope"].iloc[0])
    panel["detectable_roc_auc"] = detectable_auc(int(y.sum()), int((1 - y).sum()))
    panel["interval_years"] = interval_distribution(years_to_infection(y.index))
    estimable = [
        (fit["ci_95"][0], block, name)
        for block, fits in panel["blocks"].items()
        for name, fit in fits.items()
        if fit["estimable"]
    ]
    panel["n_block_subgroup_cells"] = len(estimable)
    panel["n_cells_ci_above_chance"] = sum(lo > CHANCE for lo, _, _ in estimable)

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "mri_subgroups.json"
    json_path.write_text(json.dumps(panel, indent=2))
    write_output_provenance(json_path)
    tex_path = constants_dir / "mri_subgroups_tex.tex"
    tex_path.write_text(_tex(panel))

    table = Table(title="Held-out ROC-AUC of the MRI-only stack")
    for column in ("Subgroup", "N", "Cases", "ROC-AUC (95% CI)"):
        table.add_column(column)
    for name, fit in panel["subgroups"].items():
        estimate = (
            f"{fit['roc_auc']:.3f} ({fit['ci_95'][0]:.3f}-{fit['ci_95'][1]:.3f})"
            if fit["estimable"]
            else "not estimable"
        )
        table.add_row(name, str(fit["n"]), str(fit["n_events"]), estimate)
    console.print(table)
    for block, fits in panel["blocks"].items():
        cells = "  ".join(
            f"{name} {fit['roc_auc']:.3f}" + ("*" if fit["ci_95"][0] > CHANCE else "")
            for name, fit in fits.items()
            if fit["estimable"]
        )
        console.print(f"  {block}: {cells}")
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
