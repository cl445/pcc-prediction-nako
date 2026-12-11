"""Does a brain that looks older than its age predict PCC?

Reduced neural reserve is one reading of a structural first hit. Its usual
single summary is the brain-age gap: the age a model predicts from the
images minus the age of the participant. This script estimates the gap from
all brain-MRI features and relates it to PCC.

Brain age is predicted out of fold (ridge regression on the features of all
blocks), so no participant's gap comes from a model that saw the
participant. A predicted age is pulled towards the sample mean, which makes
the raw gap depend on age; the association is therefore estimated with age
in the model, as a cubic that may differ by sex, together with centre and
intracranial volume. The estimate is repeated with double machine learning
with baseline mental health, body mass index, education and smoking
added, and for the neurocognitive subtype, where a structural predisposition
would be most plausible.

Outputs:
    results/paper/constants/mri_brain_age.json
    results/paper/constants/mri_brain_age_tex.tex

Usage:
    uv run python scripts/supplementary/mri_brain_age.py
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from mri_univariate import (
    DML_REPETITIONS,
    ETIV,
    DoubleMl,
    feature_association,
    flexible_confounders,
    health_covariates,
    standardise,
)
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import get_paper_constants_dir
from pcc_analysis.data_manager import load_pipeline_data
from pcc_analysis.mri_blocks import MRI_BLOCK_KEYS

console = Console()

RANDOM_STATE = 42
N_FOLDS = 10
N_BOOTSTRAP = 2000
OUTCOMES: dict[str, str] = {"Pcc": "bahmer", "Neurocog": "neurocog"}
"""Macro suffix to outcome name of the pipeline."""


def brain_features(X: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """All regional measures of all blocks; intracranial volume left out."""
    frames = [
        X[key].loc[:, [c for c in X[key].columns if c != ETIV]]
        for key in MRI_BLOCK_KEYS
        if key in X
    ]
    return pd.concat(frames, axis=1).astype(float)


def predicted_age(features: pd.DataFrame, age: pd.Series) -> pd.Series:
    """Out-of-fold brain age."""
    model = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))),
        ]
    )
    folds = KFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    predicted = cross_val_predict(model, features, age.to_numpy(), cv=folds)
    return pd.Series(np.asarray(predicted, dtype=float), index=age.index)


def gap_discrimination(
    y: pd.Series, gap: pd.Series, covariates: pd.DataFrame
) -> dict[str, float]:
    """ROC-AUC of the gap once the covariates are removed from it linearly."""
    design = covariates.dropna()
    rows = design.index.intersection(gap.dropna().index)
    fitted = LinearRegression().fit(design.loc[rows], gap.loc[rows])
    residual = gap.loc[rows].to_numpy() - fitted.predict(design.loc[rows])
    truth = y.loc[rows].to_numpy().astype(int)
    rng = np.random.default_rng(RANDOM_STATE)
    cases, controls = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    draws = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        sample = np.concatenate(
            [
                rng.choice(cases, size=len(cases)),
                rng.choice(controls, size=len(controls)),
            ]
        )
        draws[b] = roc_auc_score(truth[sample], residual[sample])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "roc_auc": float(roc_auc_score(truth, residual)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def analyse(target: str) -> dict[str, Any]:
    y, X, conf = load_pipeline_data(
        target=target,  # type: ignore[arg-type]
        clean_controls=True,
        cohort="mri",
        stack_variant="full",
    )
    features = brain_features(X)
    age = pd.Series(conf["basis_age"].astype(float), index=y.index)
    brain_age = predicted_age(features, age)
    gap = brain_age - age

    etiv = (
        pd.concat([X[key][ETIV] for key in MRI_BLOCK_KEYS if key in X], axis=1)
        .bfill(axis=1)
        .iloc[:, 0]
    )
    covariates = flexible_confounders(conf).assign(etiv=standardise(etiv))
    gap_z = standardise(gap)
    double_ml = DoubleMl(y, conf.astype(float).assign(etiv=etiv), covariates)
    with_health = pd.concat(
        [covariates, *health_covariates(y.index, X).values()], axis=1
    )
    complete = with_health.dropna().index

    return {
        "target": target,
        "n": len(y),
        "n_events": int(y.sum()),
        "n_features": int(features.shape[1]),
        "age_r2": float(r2_score(age, brain_age)),
        "age_mae_years": float(mean_absolute_error(age, brain_age)),
        "gap_sd_years": float(gap.std(ddof=1)),
        "gap_age_correlation": float(np.corrcoef(gap, age)[0, 1]),
        "gap_mean_cases": float(gap[y == 1].mean()),
        "gap_mean_controls": float(gap[y == 0].mean()),
        "logistic": feature_association(y, gap_z, covariates),
        "logistic_health_adjusted": feature_association(y, gap_z, with_health),
        # The base model on the participants of the model above.
        "logistic_health_sample": feature_association(
            y.loc[complete], gap_z.loc[complete], covariates
        ),
        "double_ml": double_ml.association(gap_z, DML_REPETITIONS),
        "discrimination": gap_discrimination(y, gap, covariates),
    }


def _tex(results: dict[str, dict[str, Any]]) -> str:
    def macro(name: str, value: str) -> str:
        return f"\\newcommand{{\\resBrainAge{name}}}{{{value}}}"

    primary = results["Pcc"]
    lines = [
        "% Generated by scripts/supplementary/mri_brain_age.py — do not edit by",
        "% hand. Brain-age gap (out-of-fold ridge on all MRI features) and PCC.",
        macro("Rtwo", f"{primary['age_r2']:.2f}"),
        macro("Mae", f"{primary['age_mae_years']:.1f}"),
        macro("GapSd", f"{primary['gap_sd_years']:.1f}"),
    ]
    for suffix, fit in results.items():
        logistic, dml, auc = fit["logistic"], fit["double_ml"], fit["discrimination"]
        health = fit["logistic_health_adjusted"]
        reference = fit["logistic_health_sample"]
        lines += [
            macro(f"{suffix}HealthN", str(health["n"])),
            macro(f"{suffix}HealthRefOr", f"{reference['or']:.2f}"),
            macro(f"{suffix}HealthRefOrLo", f"{reference['ci_lo']:.2f}"),
            macro(f"{suffix}HealthRefOrHi", f"{reference['ci_hi']:.2f}"),
            macro(f"{suffix}HealthOr", f"{health['or']:.2f}"),
            macro(f"{suffix}HealthOrLo", f"{health['ci_lo']:.2f}"),
            macro(f"{suffix}HealthOrHi", f"{health['ci_hi']:.2f}"),
            macro(f"{suffix}HealthP", f"{health['p_value']:.3f}"),
            macro(f"{suffix}N", str(fit["n"])),
            macro(f"{suffix}Events", str(fit["n_events"])),
            macro(f"{suffix}Or", f"{logistic['or']:.2f}"),
            macro(f"{suffix}OrLo", f"{logistic['ci_lo']:.2f}"),
            macro(f"{suffix}OrHi", f"{logistic['ci_hi']:.2f}"),
            macro(f"{suffix}P", f"{logistic['p_value']:.3f}"),
            macro(f"{suffix}DmlOr", f"{dml['or']:.2f}"),
            macro(f"{suffix}DmlOrLo", f"{dml['ci_lo']:.2f}"),
            macro(f"{suffix}DmlOrHi", f"{dml['ci_hi']:.2f}"),
            macro(f"{suffix}DmlP", f"{dml['p_value']:.3f}"),
            macro(f"{suffix}Auc", f"{auc['roc_auc']:.3f}"),
            macro(f"{suffix}AucLo", f"{auc['ci_lo']:.3f}"),
            macro(f"{suffix}AucHi", f"{auc['ci_hi']:.3f}"),
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]Brain-age gap and PCC")

    results = {suffix: analyse(target) for suffix, target in OUTCOMES.items()}

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "mri_brain_age.json"
    json_path.write_text(json.dumps(results, indent=2))
    write_output_provenance(json_path)
    tex_path = constants_dir / "mri_brain_age_tex.tex"
    tex_path.write_text(_tex(results))

    table = Table(title="Brain-age gap, odds ratio of the outcome per SD")
    for column in (
        "Outcome",
        "N",
        "Cases",
        "OR (95% CI)",
        "p",
        "Double ML",
        "Health-adjusted",
        "AUC",
    ):
        table.add_column(column)
    for suffix, fit in results.items():
        logistic, dml, auc = fit["logistic"], fit["double_ml"], fit["discrimination"]
        table.add_row(
            suffix,
            str(fit["n"]),
            str(fit["n_events"]),
            f"{logistic['or']:.2f} ({logistic['ci_lo']:.2f}-{logistic['ci_hi']:.2f})",
            f"{logistic['p_value']:.3f}",
            f"{dml['or']:.2f} (p = {dml['p_value']:.3f})",
            f"{fit['logistic_health_adjusted']['or']:.2f} "
            f"(p = {fit['logistic_health_adjusted']['p_value']:.3f})",
            f"{auc['roc_auc']:.3f} ({auc['ci_lo']:.3f}-{auc['ci_hi']:.3f})",
        )
    console.print(table)
    primary = results["Pcc"]
    console.print(
        f"Brain age: R^2 {primary['age_r2']:.2f}, MAE {primary['age_mae_years']:.1f} "
        f"years; gap SD {primary['gap_sd_years']:.1f} years, correlation with age "
        f"{primary['gap_age_correlation']:.2f}"
    )
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
