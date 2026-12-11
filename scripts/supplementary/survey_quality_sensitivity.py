"""Main results without the Corona-2 questionnaires the cohort flags as doubtful.

The NAKO data handbook advises that two kinds of Corona-2 questionnaire may
have to be left out of analyses, because the answers may not belong to the
participant they are filed under: questionnaires filled in by a relative
(``d_co2_t1``) and questionnaires whose stated birth date or sex does not
match the cohort's record (``d_co2_val_agesex``). The analytic samples do not
apply either rule.

This script counts the flagged participants in both analytic samples and
re-evaluates the main results without them. Nothing is refitted except the
association model: the discrimination of the stacked model, of the
mental-health base learner and of the mean of the nine MRI base learners is
recomputed from the held-out predictions of the primary run, and the
discrimination of the transferred model from the predictions of the transfer
run. The odds ratio of baseline mental health is estimated again on the
participants who remain.

Reads the raw Corona-2 export, because the processed tables do not carry the
flags.

Outputs:
    results/paper/constants/survey_quality_sensitivity.json
    results/paper/constants/survey_quality_sensitivity_tex.tex

Usage:
    uv run python scripts/supplementary/survey_quality_sensitivity.py
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.logging import RichHandler
from sklearn.metrics import roc_auc_score

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import NAKOPaths, get_paper_constants_dir, get_results_dir
from pcc_analysis.data_manager import load_pipeline_data, prepare_index
from pcc_analysis.data_processing._common import _load_nako_csv
from pcc_analysis.mri_blocks import MRI_BLOCK_KEYS
from pcc_analysis.sensitivity import (
    baseline_mental_health,
    build_confounder_design,
    composite_mh_positive,
    logit_odds_ratio,
)

console = Console()

COMPLETED_BY = "d_co2_t1"
AGE_SEX_VALID = "d_co2_val_agesex"
RELATIVE = 2
IMPLAUSIBLE = 0

PRIMARY_RUN = "primary"
TRANSFER_RUN = "transfer_lean_mri_to_non_mri"
STACK = "stack"
MENTAL_HEALTH = "mental_health"
MRI_MEAN = "mri_mean"
EXPOSURE = "baseline_mh"
N_BOOTSTRAP = 2000
SEED = 20261212


def doubtful_records(survey: pd.DataFrame) -> pd.DataFrame:
    """Per participant: filled in by a relative, age or sex implausible, either."""
    relative = survey[COMPLETED_BY] == RELATIVE
    implausible = survey[AGE_SEX_VALID] == IMPLAUSIBLE
    return pd.DataFrame(
        {
            "relative": relative.fillna(False).astype(bool),
            "implausible": implausible.fillna(False).astype(bool),
            "either": (relative | implausible).fillna(False).astype(bool),
        },
        index=survey.index,
    )


def flag_counts(flags: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    own = flags.reindex(y.index).fillna(False).astype(bool)
    either = own["either"]
    return {
        "n": len(y),
        "n_relative": int(own["relative"].sum()),
        "n_implausible": int(own["implausible"].sum()),
        "n_either": int(either.sum()),
        "share_either": float(either.mean()),
        "prevalence_flagged": float(y[either].mean()) if either.any() else None,
        "prevalence_retained": float(y[~either].mean()),
    }


def discrimination(
    y: pd.Series, score: pd.Series, rng: np.random.Generator
) -> dict[str, Any]:
    """ROC-AUC with a percentile interval, resampled within cases and controls."""
    keep = score.notna().to_numpy()
    truth = y.to_numpy()[keep].astype(int)
    pred = score.to_numpy()[keep]
    cases, controls = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    draws = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        sample = np.concatenate(
            [
                rng.choice(cases, size=len(cases)),
                rng.choice(controls, size=len(controls)),
            ]
        )
        draws[b] = roc_auc_score(truth[sample], pred[sample])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "n": int(keep.sum()),
        "n_events": int(truth.sum()),
        "roc_auc": float(roc_auc_score(truth, pred)),
        "ci_95": [float(lo), float(hi)],
    }


def with_and_without(
    y: pd.Series, score: pd.Series, doubtful: pd.Series, rng: np.random.Generator
) -> dict[str, Any]:
    keep = ~doubtful.reindex(y.index).fillna(False).astype(bool)
    return {
        "all": discrimination(y, score, rng),
        "retained": discrimination(y[keep], score[keep], rng),
    }


def primary_scores(y: pd.Series) -> pd.DataFrame:
    """Held-out predictions of the primary run, indexed like the sample."""
    table = pd.read_csv(
        get_results_dir() / "runs" / PRIMARY_RUN / "held_out_predictions.csv"
    )
    table = table.sort_values("row").reset_index(drop=True)
    if len(table) != len(y) or not np.array_equal(
        table["y_true"].to_numpy(), y.to_numpy().astype(int)
    ):
        msg = (
            f"held-out predictions of run {PRIMARY_RUN!r} do not match the "
            "reloaded sample; the run was fitted on other data"
        )
        raise ValueError(msg)
    blocks = [key for key in MRI_BLOCK_KEYS if key in table.columns]
    scores = pd.DataFrame(
        {
            STACK: table["y_pred_proba"],
            MENTAL_HEALTH: table[MENTAL_HEALTH],
            MRI_MEAN: table[blocks].mean(axis=1),
        }
    )
    return scores.set_axis(y.index)


def transfer_predictions() -> tuple[pd.Series, pd.Series]:
    table = pd.read_csv(get_results_dir() / "runs" / TRANSFER_RUN / "predictions.csv")
    table = table.set_index("id")
    return table["y_true"].astype(int), table["y_pred_proba"]


def odds_ratio(y: pd.Series, conf: pd.DataFrame) -> dict[str, Any]:
    exposure = composite_mh_positive(baseline_mental_health(y.index))
    design = pd.concat(
        [exposure.rename(EXPOSURE).astype(float), build_confounder_design(conf)],
        axis=1,
    )
    fitted = logit_odds_ratio(y, design, EXPOSURE)
    result: dict[str, Any] = {
        "n": len(y),
        "n_events": int(y.sum()),
        "estimable": fitted is not None,
    }
    if fitted is not None:
        result |= {"odds_ratio": fitted.point, "ci_95": [fitted.ci_lo, fitted.ci_hi]}
    return result


def _tex(panel: dict[str, Any]) -> str:
    lines = [
        "% Generated by scripts/supplementary/survey_quality_sensitivity.py -- do",
        "% not edit by hand. Main results without the Corona-2 questionnaires",
        "% filled in by a relative or with implausible age or sex.",
    ]

    def macro(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\resSurveyQ{name}}}{{{value}}}")

    for cohort, suffix in (("mri", "Mri"), ("non_mri", "NonMri")):
        counts = panel["flags"][cohort]
        macro(f"Relative{suffix}", str(counts["n_relative"]))
        macro(f"Implausible{suffix}", str(counts["n_implausible"]))
        macro(f"Either{suffix}", str(counts["n_either"]))
        macro(f"EitherPct{suffix}", f"{100 * counts['share_either']:.1f}")
    for key, suffix in (
        (STACK, "Stack"),
        (MENTAL_HEALTH, "Mh"),
        (MRI_MEAN, "MriMean"),
        ("transfer", "Transfer"),
    ):
        fit = panel["discrimination"][key]["retained"]
        macro(f"{suffix}Roc", f"{fit['roc_auc']:.3f}")
        macro(f"{suffix}RocLo", f"{fit['ci_95'][0]:.3f}")
        macro(f"{suffix}RocHi", f"{fit['ci_95'][1]:.3f}")
    fit = panel["odds_ratio"]["retained"]
    if fit["estimable"]:
        macro("Or", f"{fit['odds_ratio']:.2f}")
        macro("OrLo", f"{fit['ci_95'][0]:.2f}")
        macro("OrHi", f"{fit['ci_95'][1]:.2f}")
        macro("OrN", str(fit["n"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]Results without doubtful Corona-2 questionnaires")

    survey = prepare_index(_load_nako_csv(NAKOPaths().corona2_csv), "Corona-2")
    flags = doubtful_records(survey)
    rng = np.random.default_rng(SEED)

    y, _, _ = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort="mri", stack_variant="full"
    )
    scores = primary_scores(y)
    y_target, score_target = transfer_predictions()
    y_lean, _, conf_lean = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort="mri", stack_variant="lean"
    )
    keep_lean = ~flags["either"].reindex(y_lean.index).fillna(False).astype(bool)

    panel: dict[str, Any] = {
        "n_bootstrap": N_BOOTSTRAP,
        "flags": {
            "mri": flag_counts(flags, y),
            "non_mri": flag_counts(flags, y_target),
        },
        "discrimination": {
            key: with_and_without(y, scores[key], flags["either"], rng)
            for key in (STACK, MENTAL_HEALTH, MRI_MEAN)
        }
        | {"transfer": with_and_without(y_target, score_target, flags["either"], rng)},
        "odds_ratio": {
            "all": odds_ratio(y_lean, conf_lean),
            "retained": odds_ratio(y_lean[keep_lean], conf_lean[keep_lean]),
        },
    }

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "survey_quality_sensitivity.json"
    json_path.write_text(json.dumps(panel, indent=2, default=float))
    write_output_provenance(json_path)
    tex_path = constants_dir / "survey_quality_sensitivity_tex.tex"
    tex_path.write_text(_tex(panel))

    for cohort, counts in panel["flags"].items():
        console.print(
            f"{cohort}: {counts['n_either']} of {counts['n']} flagged "
            f"({counts['n_relative']} relative, {counts['n_implausible']} age or sex)"
        )
    for key, fit in panel["discrimination"].items():
        full, kept = fit["all"], fit["retained"]
        console.print(
            f"{key}: ROC-AUC {full['roc_auc']:.3f} -> {kept['roc_auc']:.3f} "
            f"({kept['ci_95'][0]:.3f}-{kept['ci_95'][1]:.3f})"
        )
    full, kept = panel["odds_ratio"]["all"], panel["odds_ratio"]["retained"]
    console.print(
        f"odds ratio {full['odds_ratio']:.2f} -> {kept['odds_ratio']:.2f} "
        f"({kept['ci_95'][0]:.2f}-{kept['ci_95'][1]:.2f})"
    )
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
