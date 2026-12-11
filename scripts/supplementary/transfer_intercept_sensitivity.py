"""How narrowly does the transfer's calibration intercept meet its band?

The within-study transfer is judged on three equivalence criteria fixed
before the runs reported here. The calibration-intercept criterion is the tight one. Its reported
95 % interval comes from an unstratified bootstrap with 100 000 resamples
(DECISIONS §2.30). Resampling stratified by outcome holds the prevalence
fixed in every draw and so narrows the interval of the one quantity most
sensitive to prevalence.

This script sets the reported interval next to the two others a reader might
expect, on the transfer's own target predictions:

    reported       read from transfer_summary.json (unstratified bootstrap;
                   scripts/recompute_transfer_calibration.py reproduces the
                   stored run before it writes this interval)
    stratified     the scheme the pipeline used before §2.30, at its seed and
                   with its 1000 resamples
    Wald           the model-based interval of the same recalibration fit

It also reports calibration-in-the-large in the strict sense. The criterion
above uses the intercept of a recalibration model whose slope is estimated
too; calibration-in-the-large is the intercept with the slope held at one
(the predicted logit as an offset), which asks only whether predictions are
too high or too low on average. The two differ whenever the slope is not
exactly one, and the second is the quantity the term names.

Pointed at an earlier transfer run, the same computation reproduces that
run's numbers, which is how the supplement shows that a change in the
verdict comes from the model and not from the method.

Outputs:
    results/paper/constants/transfer_intercept_sensitivity.json
    results/paper/constants/transfer_intercept_sensitivity_tex.tex

Usage:
    uv run python scripts/supplementary/transfer_intercept_sensitivity.py \\
        --source-run results/runs/lean_mri \\
        --transfer-run results/runs/transfer_lean_mri_to_non_mri
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from rich.console import Console
from rich.table import Table
from sklearn.linear_model import LogisticRegression

from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import get_paper_constants_dir

console = Console()

N_BOOTSTRAP_STRATIFIED = 1000
"""Resamples of the stratified scheme the pipeline used before §2.30."""

SEED_OFFSET = 2
"""03_apply_transfer.py seeds the calibration bootstrap at random_state + 2."""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source-run",
        type=Path,
        required=True,
        help="Lean-MRI training run (its config.csv carries the random_state).",
    )
    parser.add_argument(
        "--transfer-run",
        type=Path,
        required=True,
        help="Transfer run (predictions.csv and transfer_summary.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to the paper constants directory.",
    )
    return parser.parse_args()


def _logits(y_pred: np.ndarray) -> np.ndarray:
    proba = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return np.log(proba / (1 - proba))


def _intercept(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Recalibration intercept, fitted as in _bootstrap_target_calibration."""
    model = LogisticRegression(C=1e10, max_iter=1000)
    model.fit(logits.reshape(-1, 1), y_true)
    return float(model.intercept_[0])


def stratified_interval(
    logits: np.ndarray, y_true: np.ndarray, seed: int
) -> tuple[float, float]:
    """Percentile 95 % interval of the intercept, resampled within outcome.

    Positives are drawn before negatives on one generator, as the pipeline
    did before §2.30, so the same seed gives the same draws.
    """
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(y_true == 1)
    negatives = np.flatnonzero(y_true == 0)
    estimates = []
    for _ in range(N_BOOTSTRAP_STRATIFIED):
        index = np.concatenate(
            [
                rng.choice(positives, size=len(positives), replace=True),
                rng.choice(negatives, size=len(negatives), replace=True),
            ]
        )
        estimates.append(_intercept(logits[index], y_true[index]))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


N_BOOTSTRAP_OFFSET = 10_000
"""Unstratified resamples for calibration-in-the-large."""


def calibration_in_the_large(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Intercept of logit P(y) = a + logit(p), the slope held at one.

    The score equation sum(y - expit(a + logit)) = 0 has one root; Newton's
    method from zero reaches it in a few steps.
    """
    intercept = 0.0
    for _ in range(50):
        fitted = 1.0 / (1.0 + np.exp(-(intercept + logits)))
        step = float((y_true - fitted).sum() / (fitted * (1.0 - fitted)).sum())
        intercept += step
        if abs(step) < 1e-10:
            break
    return intercept


def offset_intervals(
    logits: np.ndarray, y_true: np.ndarray, seed: int
) -> dict[str, tuple[float, float]]:
    """Wald and unstratified-bootstrap 95 % intervals of calibration-in-the-large."""
    point = calibration_in_the_large(logits, y_true)
    fitted = 1.0 / (1.0 + np.exp(-(point + logits)))
    standard_error = float(1.0 / np.sqrt((fitted * (1.0 - fitted)).sum()))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws = np.empty(N_BOOTSTRAP_OFFSET)
    for i in range(N_BOOTSTRAP_OFFSET):
        index = rng.integers(0, n, size=n)
        draws[i] = calibration_in_the_large(logits[index], y_true[index])
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "wald": (point - 1.959964 * standard_error, point + 1.959964 * standard_error),
        "bootstrap": (float(low), float(high)),
    }


def wald_interval(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    fit = sm.Logit(y_true, sm.add_constant(logits)).fit(disp=0)
    low, high = np.asarray(fit.conf_int())[0]
    return float(low), float(high)


def main() -> None:
    args = _parse_args()
    summary_path = args.transfer_run / "transfer_summary.json"
    transfer: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    criterion = transfer["performance_equivalence"]["calibration_intercept"]
    band_low, band_high = (float(v) for v in criterion["equivalence_band"])
    reported = (float(criterion["target_ci"][0]), float(criterion["target_ci"][1]))

    source_config = pd.read_csv(args.source_run / "config.csv").iloc[0]
    seed = int(source_config["random_state"]) + SEED_OFFSET

    predictions = pd.read_csv(args.transfer_run / "predictions.csv")
    y_true = predictions["y_true"].to_numpy().astype(np.int8)
    logits = _logits(predictions["y_pred_proba"].to_numpy())

    point = _intercept(logits, y_true)
    console.log(f"Stratified bootstrap at seed {seed} ...")
    stratified = stratified_interval(logits, y_true, seed)
    wald = wald_interval(logits, y_true)

    citl = calibration_in_the_large(logits, y_true.astype(float))
    console.log("Calibration-in-the-large (slope fixed at one) ...")
    citl_ci = offset_intervals(logits, y_true.astype(float), seed)

    def inside(ci: tuple[float, float]) -> bool:
        return band_low <= ci[0] and ci[1] <= band_high

    result = {
        "transfer_run": str(args.transfer_run),
        "n_target": len(y_true),
        "band": [band_low, band_high],
        "pipeline_seed": seed,
        "point": point,
        "reported": {
            "ci": list(reported),
            "n_bootstrap": transfer.get("n_bootstrap_calibration"),
            "scheme": transfer.get("calibration_bootstrap", "stratified"),
            "pass": inside(reported),
        },
        "stratified": {
            "ci": list(stratified),
            "n_bootstrap": N_BOOTSTRAP_STRATIFIED,
            "pass": inside(stratified),
        },
        "wald": {"ci": list(wald), "pass": inside(wald)},
        "calibration_in_the_large": {
            "definition": "intercept with the slope fixed at one (logit offset)",
            "point": citl,
            "wald": {"ci": list(citl_ci["wald"]), "pass": inside(citl_ci["wald"])},
            "bootstrap": {
                "ci": list(citl_ci["bootstrap"]),
                "n_bootstrap": N_BOOTSTRAP_OFFSET,
                "scheme": "unstratified",
                "pass": inside(citl_ci["bootstrap"]),
            },
        },
    }

    output_dir = args.output_dir or get_paper_constants_dir()
    json_path = output_dir / "transfer_intercept_sensitivity.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_output_provenance(json_path)

    macros = {
        "resTransferInterceptStratHi": f"{stratified[1]:.3f}",
        "resTransferInterceptWaldHi": f"{wald[1]:.3f}",
        "resTransferCitl": f"{citl:+.3f}",
        "resTransferCitlLo": f"{citl_ci['bootstrap'][0]:+.3f}",
        "resTransferCitlHi": f"{citl_ci['bootstrap'][1]:+.3f}",
    }
    tex_lines = [
        "% Generated by scripts/supplementary/transfer_intercept_sensitivity.py; "
        "do not edit by hand.",
        "% Post hoc sensitivity of the transfer calibration-intercept interval.",
        *(f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()),
    ]
    tex_path = output_dir / "transfer_intercept_sensitivity_tex.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    table = Table(title=f"Transfer calibration intercept (point {point:+.4f})")
    table.add_column("Scheme", style="bold")
    table.add_column("95 % interval", justify="right")
    table.add_column(f"Inside [{band_low}, {band_high}]")
    for name, ci in (
        ("reported", reported),
        ("stratified (before §2.30)", stratified),
        ("Wald", wald),
        ("slope fixed at one, bootstrap", citl_ci["bootstrap"]),
        ("slope fixed at one, Wald", citl_ci["wald"]),
    ):
        table.add_row(
            name, f"[{ci[0]:+.4f}, {ci[1]:+.4f}]", "yes" if inside(ci) else "no"
        )
    console.print(table)
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
