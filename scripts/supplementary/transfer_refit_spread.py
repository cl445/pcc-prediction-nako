"""How much does the transfer's calibration move when the model is fitted again?

The within-study transfer applies one fitted Lean model to the cohort without
MRI and judges its calibration slope and intercept against fixed bands. The
model that is applied is the product of a hyperparameter search, and a rerun
on nearly the same data can settle on a different meta-learner. This script
applies every stored version of the Lean model to today's target cohort and
reports the spread of the three transfer quantities across them.

It also separates the two parts of the stack: the meta-learner of one run is
applied to the base-learner predictions of the other. If the calibration
follows the meta-learner and not the base learners, the difference between
two runs lies in the final stage alone.

The stored versions are the ``lean_mri`` and ``control_lean`` runs of the
current rerun and of the earlier reruns kept under ``results/runs_<date>/``.
Earlier reruns exist only where they were archived, so this script is not
part of ``run_analysis.sh``; it reports the runs it finds.

Outputs:
    results/paper/constants/transfer_refit_spread.json
    results/paper/constants/transfer_refit_spread_tex.tex

Usage:
    uv run python scripts/supplementary/transfer_refit_spread.py
"""

from __future__ import annotations

import importlib.util
import json
import logging
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import statsmodels.api as sm
from rich.console import Console
from rich.table import Table
from sklearn.metrics import roc_auc_score

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import get_paper_constants_dir, get_results_dir
from pcc_analysis.data_manager import load_pipeline_data

console = Console()

CURRENT = "runs"
REFERENCE_RUN = "lean_mri"
SOURCE_RUNS = (REFERENCE_RUN, "control_lean")
PROBABILITY_FLOOR = 1e-7
TRANSFER_SCRIPT = Path(__file__).parents[1] / "pipeline" / "03_apply_transfer.py"


def _transfer_module() -> Any:
    """The transfer script, whose file name is not importable as a module."""
    spec = importlib.util.spec_from_file_location("apply_transfer", TRANSFER_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(TRANSFER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibration(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of the logistic recalibration model."""
    clipped = np.clip(probability, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    logit = np.log(clipped / (1 - clipped))
    fit = sm.Logit(y, sm.add_constant(logit)).fit(disp=0)
    return float(fit.params[1]), float(fit.params[0])


def describe(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    slope, intercept = calibration(y, probability)
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }


def stored_models() -> dict[str, Path]:
    """Run label to pickle, earlier reruns first, the current one last."""
    results = get_results_dir()
    archived = sorted(p.name for p in results.glob("runs_*") if p.is_dir())
    found: dict[str, Path] = {}
    for rerun in [*archived, CURRENT]:
        for run in SOURCE_RUNS:
            pickle_path = results / rerun / run / "final_model.pkl"
            if pickle_path.exists():
                label = rerun.removeprefix("runs_") if rerun != CURRENT else "current"
                found[f"{label}/{run}"] = pickle_path
    return found


def main() -> None:
    parse_no_arguments(__doc__)
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning)
    console.rule("[bold]Transfer calibration across stored fits of the Lean model")

    transfer = _transfer_module()
    y, X, conf = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort="non_mri", stack_variant="lean"
    )
    truth = y.to_numpy(dtype=float)

    base: dict[str, np.ndarray] = {}
    modality_names: list[str] = []
    meta: dict[str, Any] = {}
    fits: dict[str, dict[str, float]] = {}
    for label, pickle_path in stored_models().items():
        with pickle_path.open("rb") as handle:
            model = pickle.load(handle)
        confounders = conf[list(model["confounders_train"].columns)]
        base[label] = np.asarray(transfer._score_modalities(model, X, confounders))
        modality_names = list(model["modality_names"])
        meta[label] = model["meta_learner"]
        probability = np.asarray(meta[label].predict_proba(base[label]))[:, 1]
        fits[label] = describe(truth, probability)

    # Two runs can store the same fitted model (a control run whose setting
    # equals the default); count a model once.
    distinct: dict[tuple[float, ...], str] = {}
    for label, fit in fits.items():
        distinct.setdefault(tuple(round(v, 6) for v in fit.values()), label)
    current = f"current/{REFERENCE_RUN}"
    earlier = [
        fits[label] for label in distinct.values() if not label.startswith("current")
    ]

    def span(key: str) -> list[float]:
        values = [fit[key] for fit in earlier]
        return [min(values), max(values)]

    def recency(label: str) -> tuple[str, bool]:
        return label.split("/", maxsplit=1)[0], label.endswith(REFERENCE_RUN)

    previous = max(
        (label for label in fits if not label.startswith("current")), key=recency
    )
    crossed = {
        f"meta_{m_name}_base_{b_name}": describe(
            truth, np.asarray(meta[m].predict_proba(base[b]))[:, 1]
        )
        for m_name, m in (("previous", previous), ("current", current))
        for b_name, b in (("previous", previous), ("current", current))
    }
    base_correlation = {
        name: float(np.corrcoef(base[previous][:, i], base[current][:, i])[0, 1])
        for i, name in enumerate(modality_names)
    }

    summary = {
        "n_target": len(y),
        "fits": fits,
        "n_distinct_fits": len(distinct),
        "n_earlier_fits": len(earlier),
        "earlier_range": {
            key: span(key)
            for key in ("roc_auc", "calibration_slope", "calibration_intercept")
        },
        "current": fits[current],
        "previous_run": previous,
        "crossed": crossed,
        "base_learner_correlation_previous_current": base_correlation,
    }
    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "transfer_refit_spread.json"
    json_path.write_text(json.dumps(summary, indent=2))
    write_output_provenance(json_path)

    def macro(name: str, value: str) -> str:
        return f"\\newcommand{{\\resRefit{name}}}{{{value}}}"

    ranges = summary["earlier_range"]
    swapped = crossed["meta_previous_base_current"]
    tex = [
        "% Generated by scripts/supplementary/transfer_refit_spread.py — do not",
        "% edit by hand. Stored fits of the Lean model applied to the target cohort.",
        macro("EarlierFits", str(len(earlier))),
        macro("SlopeMin", f"{ranges['calibration_slope'][0]:.2f}"),
        macro("SlopeMax", f"{ranges['calibration_slope'][1]:.2f}"),
        macro("InterceptMin", f"{ranges['calibration_intercept'][0]:.3f}"),
        macro("InterceptMax", f"{ranges['calibration_intercept'][1]:.3f}"),
        macro("RocMin", f"{ranges['roc_auc'][0]:.3f}"),
        macro("RocMax", f"{ranges['roc_auc'][1]:.3f}"),
        macro("SwappedSlope", f"{swapped['calibration_slope']:.2f}"),
        macro("SwappedIntercept", f"{swapped['calibration_intercept']:.3f}"),
        macro("BaseCorrelationMin", f"{min(base_correlation.values()):.3f}"),
    ]
    (constants_dir / "transfer_refit_spread_tex.tex").write_text("\n".join(tex) + "\n")

    table = Table(title=f"Target cohort, N = {len(y)}")
    for column in ("Fit", "ROC-AUC", "Slope", "Intercept"):
        table.add_column(column)
    for label, fit in {**fits, **crossed}.items():
        table.add_row(
            label,
            f"{fit['roc_auc']:.4f}",
            f"{fit['calibration_slope']:.3f}",
            f"{fit['calibration_intercept']:+.3f}",
        )
    console.print(table)
    console.print(f"[green]Wrote {json_path}")


if __name__ == "__main__":
    main()
