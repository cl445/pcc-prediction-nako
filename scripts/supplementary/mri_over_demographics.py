"""Does brain MRI add to age, sex and centre when nothing is removed from it?

The primary pipeline removes age, sex, centre and intracranial volume from
every imaging feature before it is modelled, and it combines the inputs with
a meta-learner that does poorly on inputs near chance. Both choices could
hide a contribution of brain structure: a vulnerability aligned with age or
head size is removed by design, and the block ablation shows what the
meta-learner uses, not what the images carry.

This script asks the question without either. It takes the held-out
predictions of the demographics base learner and of the nine MRI base
learners and compares two logistic combinations: demographics alone, and
demographics together with the unweighted mean of the nine MRI predictions.
The combination is fitted on nine outer folds and scored on the tenth, so no
participant is scored by a combination fitted on that participant. It is run
on the primary run, where the imaging features are orthogonalised, and on
the run without orthogonalisation, where they are not and intracranial
volume is not adjusted for either.

No base model is fitted here.

Outputs:
    results/paper/constants/mri_over_demographics.json
    results/paper/constants/mri_over_demographics_tex.tex

Usage:
    uv run python scripts/supplementary/mri_over_demographics.py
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import get_paper_constants_dir, get_results_dir
from pcc_analysis.mri_blocks import MRI_BLOCK_KEYS

console = Console()

RUNS: dict[str, str] = {"Primary": "primary", "NoDml": "no_dml"}
"""Macro infix to run directory."""

DEMOGRAPHICS = "demographics"
MRI_MEAN = "mri_mean"
N_BOOTSTRAP = 2000
RANDOM_STATE = 42
CLIP = 1e-6


def logit(probability: pd.Series) -> pd.Series:
    clipped = probability.clip(CLIP, 1 - CLIP)
    odds = clipped / (1 - clipped)
    return pd.Series(np.log(odds.to_numpy()), index=probability.index)


def inputs(run: str) -> pd.DataFrame:
    """Held-out base-learner predictions on the logit scale, one row per participant."""
    table = pd.read_csv(get_results_dir() / "runs" / run / "held_out_predictions.csv")
    blocks = [key for key in MRI_BLOCK_KEYS if key in table.columns]
    if len(blocks) != len(MRI_BLOCK_KEYS):
        missing = sorted(set(MRI_BLOCK_KEYS) - set(blocks))
        msg = f"run {run!r} has no held-out predictions for {missing}"
        raise ValueError(msg)
    # A participant without one of the blocks gets the mean of those present.
    return pd.DataFrame(
        {
            "fold": table["fold"],
            "y": table["y_true"].astype(int),
            DEMOGRAPHICS: logit(table[DEMOGRAPHICS]),
            MRI_MEAN: logit(table[blocks].mean(axis=1)),
        }
    )


def cross_fitted(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Predictions of a logistic combination that never saw the fold it scores."""
    scores = pd.Series(np.nan, index=frame.index)
    for fold in sorted(frame["fold"].unique()):
        test = frame["fold"] == fold
        model = LogisticRegression(C=np.inf, max_iter=1000)
        model.fit(frame.loc[~test, columns], frame.loc[~test, "y"])
        scores.loc[test] = model.decision_function(frame.loc[test, columns])
    return scores


def paired_bootstrap(
    y: np.ndarray, first: np.ndarray, second: np.ndarray
) -> tuple[float, float]:
    """Percentile interval of the ROC-AUC difference, second minus first."""
    rng = np.random.default_rng(RANDOM_STATE)
    cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        sample = np.concatenate(
            [
                rng.choice(cases, size=len(cases)),
                rng.choice(controls, size=len(controls)),
            ]
        )
        draws[b] = roc_auc_score(y[sample], second[sample]) - roc_auc_score(
            y[sample], first[sample]
        )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def compare(frame: pd.DataFrame) -> dict[str, Any]:
    complete = frame.dropna(subset=[DEMOGRAPHICS, MRI_MEAN])
    alone = cross_fitted(complete, [DEMOGRAPHICS])
    both = cross_fitted(complete, [DEMOGRAPHICS, MRI_MEAN])
    y = complete["y"].to_numpy()
    lo, hi = paired_bootstrap(y, alone.to_numpy(), both.to_numpy())
    within = [
        float(roc_auc_score(part["y"], both.loc[part.index]))
        - float(roc_auc_score(part["y"], alone.loc[part.index]))
        for _, part in complete.groupby("fold")
    ]
    return {
        "n": len(complete),
        "n_events": int(y.sum()),
        "roc_demographics": float(roc_auc_score(y, alone)),
        "roc_demographics_and_mri": float(roc_auc_score(y, both)),
        "delta_roc": float(roc_auc_score(y, both) - roc_auc_score(y, alone)),
        "delta_roc_ci": [lo, hi],
        "delta_roc_within_folds": float(np.mean(within)),
        "n_folds_higher_with_mri": int(sum(delta > 0 for delta in within)),
        "delta_pr": float(
            average_precision_score(y, both) - average_precision_score(y, alone)
        ),
        "roc_mri_mean_alone": float(roc_auc_score(y, complete[MRI_MEAN])),
    }


def _tex(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "% Generated by scripts/supplementary/mri_over_demographics.py -- do not",
        "% edit by hand. Demographics alone against demographics plus the mean",
        "% of the nine MRI base-learner predictions, cross-fitted over folds.",
    ]
    for infix, fit in results.items():

        def macro(name: str, value: str, infix: str = infix) -> str:
            return f"\\newcommand{{\\resMriOverDemo{infix}{name}}}{{{value}}}"

        lines += [
            macro("N", str(fit["n"])),
            macro("RocDemo", f"{fit['roc_demographics']:.3f}"),
            macro("RocBoth", f"{fit['roc_demographics_and_mri']:.3f}"),
            macro("Delta", f"{fit['delta_roc']:.3f}"),
            macro("DeltaLo", f"{fit['delta_roc_ci'][0]:.3f}"),
            macro("DeltaHi", f"{fit['delta_roc_ci'][1]:.3f}"),
            # Adding zero turns a rounded "-0.000" into "0.000".
            macro("FoldDelta", f"{round(fit['delta_roc_within_folds'], 3) + 0.0:.3f}"),
            macro("RocMriMean", f"{fit['roc_mri_mean_alone']:.3f}"),
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]Brain MRI over demographics")

    results = {infix: compare(inputs(run)) for infix, run in RUNS.items()}

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "mri_over_demographics.json"
    json_path.write_text(json.dumps(results, indent=2))
    write_output_provenance(json_path)
    tex_path = constants_dir / "mri_over_demographics_tex.tex"
    tex_path.write_text(_tex(results))

    table = Table(title="ROC-AUC, cross-fitted logistic combination")
    for column in (
        "Run",
        "N",
        "Demographics",
        "+ MRI mean",
        "Difference (95% CI)",
        "Within folds",
        "MRI mean alone",
    ):
        table.add_column(column)
    for infix, fit in results.items():
        lo, hi = fit["delta_roc_ci"]
        table.add_row(
            RUNS[infix],
            str(fit["n"]),
            f"{fit['roc_demographics']:.3f}",
            f"{fit['roc_demographics_and_mri']:.3f}",
            f"{fit['delta_roc']:+.3f} ({lo:+.3f} to {hi:+.3f})",
            f"{fit['delta_roc_within_folds']:+.3f}",
            f"{fit['roc_mri_mean_alone']:.3f}",
        )
    console.print(table)
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
