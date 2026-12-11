"""Regenerate modality contributions figure with professional labels."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _style import (  # configures matplotlib for PGF
    CHOCOLATE,
    RUNS,
    STEEL_BLUE,
    figure_output_dir,
    save_pgf_pdf,
)
from matplotlib.figure import Figure

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis.mri_blocks import MRI_BLOCK_KEYS, MRI_BLOCK_SHORT_LABELS

# --- Config ---
DATA_PATH = RUNS / "primary" / "modality_scores_cv.csv"

DISPLAY_NAMES = {
    "demographics": "Demographics",
    "ses": "SES",
    "cognitive": "Cognitive",
    "physical_activity": "Physical Activity",
    "medical_history": "Medical History",
    "lab_values": "Laboratory",
    "cardiovascular": "Cardiovascular",
    "lung_function": "Lung Function",
    "mental_health": "Mental Health",
    **MRI_BLOCK_SHORT_LABELS,
}

MRI_MODALITIES = set(MRI_BLOCK_KEYS)

COLOR_MRI = STEEL_BLUE
COLOR_OTHER = CHOCOLATE
# The two hues are equally light, so the bars also differ in strength: in a
# greyscale print the imaging rows stay the darker ones.
ALPHA_MRI = 0.85
ALPHA_OTHER = 0.4


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["display_name"] = df["modality"].map(DISPLAY_NAMES)
    df["is_mri"] = df["modality"].isin(MRI_MODALITIES)
    return df


def plot_single_metric(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    chance_line: float | None = None,
) -> Figure:
    """Create a horizontal fold-level dot plot for one metric.

    With only k=5 cross-validation folds, quartile-based summaries
    (boxplots) are poorly defined. We therefore show the individual
    fold values, a min--max range bar, and the median explicitly.
    """
    # Sort by median (descending, so best at top)
    medians = df.groupby("display_name")[metric].median().sort_values()
    order = medians.index.tolist()

    fig, ax = plt.subplots(figsize=(6.30, 4.5))

    positions = list(range(len(order)))
    span_x = float(df[metric].max() - df[metric].min())
    label_gap = 0.015 * span_x
    right_edge = float(df[metric].min())
    for i, name in enumerate(order):
        subset = df[df["display_name"] == name][metric].to_numpy()
        is_mri = df[df["display_name"] == name]["is_mri"].iloc[0]
        color = COLOR_MRI if is_mri else COLOR_OTHER

        lo, hi = float(np.min(subset)), float(np.max(subset))
        med = float(np.median(subset))

        # Min--max range bar (thin, colored)
        ax.plot(
            [lo, hi],
            [i, i],
            color=color,
            alpha=ALPHA_MRI if is_mri else ALPHA_OTHER,
            linewidth=5.0,
            solid_capstyle="round",
            zorder=2,
        )

        # Individual fold points (no jitter: honest 1:1 mapping)
        ax.scatter(
            subset,
            np.full_like(subset, i, dtype=float),
            color="black",
            s=9,
            zorder=3,
        )

        # Median marker
        ax.plot(
            [med],
            [i],
            marker="|",
            color="black",
            markersize=14,
            markeredgewidth=1.6,
            zorder=4,
        )

        # Median annotation, to the right of the row so that no marker of
        # this or a neighbouring row runs through it.
        ax.text(
            hi + label_gap,
            i,
            f"{med:.3f}",
            ha="left",
            va="center",
            fontsize=7.5,
            color="black",
        )
        right_edge = max(right_edge, hi)

    # Chance-level line
    if chance_line is not None:
        ax.axvline(x=chance_line, color="gray", linestyle="--", linewidth=0.8, zorder=0)
        ax.text(
            chance_line,
            1.01,
            "chance",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color="dimgray",
        )

    ax.set_yticks(positions)
    ax.set_yticklabels(order)
    ax.set_ylim(-0.6, len(order) - 0.4)
    # Room for the median annotations right of the widest row.
    ax.set_xlim(right=right_edge + 0.12 * span_x)
    ax.tick_params(axis="y", pad=4)
    ax.set_xlabel(ylabel)
    ax.grid(axis="x", alpha=0.2, linestyle="--")

    # Legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor=COLOR_OTHER, alpha=ALPHA_OTHER, label="Non-imaging (min--max)"),
        Patch(facecolor=COLOR_MRI, alpha=ALPHA_MRI, label="Brain MRI (min--max)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="black",
            markeredgecolor="black",
            markersize=5,
            label="Fold value",
        ),
        Line2D(
            [0],
            [0],
            marker="|",
            color="black",
            markersize=10,
            markeredgewidth=1.6,
            linestyle="none",
            label="Median",
        ),
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=False)

    fig.tight_layout()
    return fig


def main() -> None:
    parse_no_arguments(__doc__)
    df = load_data()
    output_dir = figure_output_dir()

    # Main paper figure: ROC-AUC only
    fig_roc = plot_single_metric(df, "roc_auc", "ROC-AUC", chance_line=0.5)
    save_pgf_pdf(fig_roc, output_dir / "modality_contributions")
    print("Saved main figure: modality_contributions.pgf/.pdf")
    plt.close(fig_roc)

    # Supplementary figure: PR-AUC
    fig_pr = plot_single_metric(df, "pr_auc", "PR-AUC", chance_line=None)
    save_pgf_pdf(fig_pr, output_dir / "modality_contributions_prauc")
    print("Saved supplementary figure: modality_contributions_prauc.pgf/.pdf")
    plt.close(fig_pr)


if __name__ == "__main__":
    main()
