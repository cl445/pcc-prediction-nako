"""MRI positive-control figure: the same atlases, three prediction targets.

Panel a shows what each brain-MRI parcellation contributes to PCC prediction
in the primary pipeline (orthogonalised against age, sex and centre; fold
values and their median), with the non-orthogonalised run as an open marker.
The combined row of panel a is the unweighted mean of the nine block
predictions with its 95 % interval.
Panels b and c show the same volumetric features predicting baseline sex
(ROC-AUC) and age (R^2) before orthogonalisation, from
``scripts/supplementary/mri_positive_control.py``. Together they show that
the PCC null is not a property of an uninformative imaging pipeline.

Inputs:
    results/runs/primary/modality_scores_cv.csv
    results/runs/no_dml/modality_scores_cv.csv
    results/paper/constants/mri_positive_control.json
    results/paper/constants/mri_subgroups.json

Output: mri_positive_control.pgf/.pdf in the paper figures directory.

Usage:
    uv run python scripts/figures/regenerate_mri_positive_control.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _style import RUNS, STEEL_BLUE, figure_output_dir, save_pgf_pdf
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis.mri_blocks import MRI_BLOCK_SHORT_LABELS

POSITIVE_CONTROL = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "paper"
    / "constants"
    / "mri_positive_control.json"
)

SUBGROUPS = POSITIVE_CONTROL.with_name("mri_subgroups.json")

# Top to bottom in the figure.
ATLASES = dict(MRI_BLOCK_SHORT_LABELS)
COMBINED_LABEL = "All blocks combined"


def main() -> None:
    parse_no_arguments(__doc__)
    primary = pd.read_csv(RUNS / "primary" / "modality_scores_cv.csv")
    no_dml = pd.read_csv(RUNS / "no_dml" / "modality_scores_cv.csv")
    control = json.loads(POSITIVE_CONTROL.read_text())["feature_level"]

    labels = [*ATLASES.values(), COMBINED_LABEL]
    y = np.arange(len(labels))[::-1]
    y_of = dict(zip(labels, y, strict=True))

    fig, axes = plt.subplots(
        1, 3, figsize=(6.0, 3.6), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    ax_pcc, ax_sex, ax_age = axes

    for key, label in ATLASES.items():
        folds = primary.loc[primary["modality"] == key, "roc_auc"].to_numpy()
        yi = y_of[label]
        ax_pcc.scatter(folds, np.full_like(folds, yi), color="black", s=9, zorder=3)
        ax_pcc.plot(
            [np.median(folds)],
            [yi],
            marker="|",
            color=STEEL_BLUE,
            markersize=12,
            markeredgewidth=1.8,
            zorder=4,
        )
        raw = no_dml.loc[no_dml["modality"] == key, "roc_auc"].median()
        ax_pcc.plot(
            [raw],
            [yi],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=STEEL_BLUE,
            markersize=5,
            linestyle="none",
            zorder=4,
        )

    def bars(ax: Axes, values: dict[str, float], fmt: str) -> None:
        for label, value in values.items():
            yi = y_of[label]
            ax.barh(yi, value, height=0.6, color=STEEL_BLUE, alpha=0.75)
            ax.text(value + 0.01, yi, fmt.format(value), va="center", fontsize=7.5)

    sex = {label: control[key]["sex"]["roc_auc"] for key, label in ATLASES.items()}
    sex[COMBINED_LABEL] = control["combined"]["sex"]["roc_auc"]
    age = {label: control[key]["age"]["r2"] for key, label in ATLASES.items()}
    age[COMBINED_LABEL] = control["combined"]["age"]["r2"]
    bars(ax_sex, sex, "{:.3f}")
    bars(ax_age, age, "{:.2f}")

    ax_pcc.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, zorder=0)
    ax_sex.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, zorder=0)
    ax_pcc.set_xlim(0.42, 0.62)
    ax_sex.set_xlim(0.5, 1.14)
    ax_age.set_xlim(0.0, 1.0)
    ax_pcc.set_xlabel("ROC-AUC")
    ax_sex.set_xlabel("ROC-AUC")
    ax_age.set_xlabel("$R^2$")
    for ax, letter, title in zip(axes, "abc", ("PCC", "Sex", "Age"), strict=True):
        ax.set_title(rf"\textbf{{{letter}}}\enspace {title}", loc="left")
        ax.grid(axis="x", alpha=0.2, linestyle="--")
    ax_pcc.set_yticks(y)
    ax_pcc.set_yticklabels(labels)
    ax_pcc.set_ylim(-0.6, len(labels) - 0.4)
    # The combined row for PCC is the unweighted mean of the nine block
    # predictions, pooled over folds, with its bootstrap interval. The stacked
    # model of the blocks is not drawn: it falls below its inputs.
    mean = json.loads(SUBGROUPS.read_text())["block_mean"]["All"]
    yi = y_of[COMBINED_LABEL]
    ax_pcc.errorbar(
        [mean["roc_auc"]],
        [yi],
        xerr=[
            [mean["roc_auc"] - mean["ci_95"][0]],
            [mean["ci_95"][1] - mean["roc_auc"]],
        ],
        fmt="D",
        color=STEEL_BLUE,
        markersize=4,
        capsize=2,
        linewidth=1.0,
        zorder=4,
    )

    handles = [
        Line2D([], [], marker="o", color="black", markersize=3, linestyle="none"),
        Line2D(
            [],
            [],
            marker="|",
            color=STEEL_BLUE,
            markersize=10,
            markeredgewidth=1.8,
            linestyle="none",
        ),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=STEEL_BLUE,
            markersize=5,
            linestyle="none",
        ),
        Line2D([], [], marker="D", color=STEEL_BLUE, markersize=4, linewidth=1.0),
    ]
    fig.legend(
        handles,
        ["Fold value", "Median", "Median, not orthogonalized", "Mean of the blocks"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.2,
    )

    output_dir = figure_output_dir()
    save_pgf_pdf(fig, output_dir / "mri_positive_control")
    plt.close(fig)
    print("Saved mri_positive_control.pgf/.pdf")


if __name__ == "__main__":
    main()
