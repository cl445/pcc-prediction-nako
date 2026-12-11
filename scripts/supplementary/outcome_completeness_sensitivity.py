"""Participants excluded for too few answered symptom items who are certain cases.

A participant who affirmed persistent complaints but answered fewer than 80 %
of the symptom items is treated as having no observable outcome and leaves
the sample. The weighted score only ever rises with an affirmed item, so the
items such a participant did affirm give a lower bound of their score. Where
that bound already exceeds the PCC cut-off, the participant is a case
whatever the unanswered items would have said.

This script counts those participants and refits the association of baseline
mental health with PCC with them included as cases. Participants whose lower
bound stays at or below the cut-off remain excluded: their status is not
determined by what they answered.

Reads the raw Corona-2 export, because the processed table blanks the items
of these participants.

Outputs:
    results/paper/constants/outcome_completeness_sensitivity.json
    results/paper/constants/outcome_completeness_sensitivity_tex.tex

Usage:
    uv run python scripts/supplementary/outcome_completeness_sensitivity.py
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from rich.console import Console
from rich.logging import RichHandler

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import NAKOPaths, get_paper_constants_dir
from pcc_analysis.data_manager import (
    CONFOUNDER_COLUMNS,
    CohortName,
    NakoDataManager,
    load_pipeline_data,
    prepare_index,
)
from pcc_analysis.data_processing._common import _load_nako_csv
from pcc_analysis.data_processing.pcc_outcome import _determine_pcc_status
from pcc_analysis.sensitivity import (
    baseline_mental_health,
    build_confounder_design,
    composite_mh_positive,
    logit_odds_ratio,
)

console = Console()

EXPOSURE = "baseline_mh"
PCC_CUTOFF = 10.75
ASSESSED = 1
"""Routing code of participants who affirmed complaints and saw the items."""

COHORTS: dict[CohortName, str] = {"mri": "Mri", "non_mri": "NonMri"}


def certain_cases() -> pd.DataFrame:
    """Infected, assessed participants below the completeness rule.

    One row each, with the lower bound of the score and whether it exceeds
    the cut-off.
    """
    raw = _load_nako_csv(NAKOPaths().corona2_csv)
    status = prepare_index(
        _determine_pcc_status(raw, blank_incomplete=False), "Corona-2, items kept"
    )
    incomplete = (
        (status["had_covid"] == 1)
        & (status["valid_symptoms"] == 0)
        & (status["d_co2_k0"] == ASSESSED)
    )
    table = status.loc[incomplete, ["bahmer_pcs_score", "n_symptoms"]].rename(
        columns={"bahmer_pcs_score": "score_lower_bound", "n_symptoms": "n_affirmed"}
    )
    table["certain_case"] = table["score_lower_bound"] > PCC_CUTOFF
    return table


def _odds_ratio(
    y: pd.Series, exposure: pd.Series, confounders: pd.DataFrame
) -> dict[str, Any]:
    design = pd.concat([exposure.rename(EXPOSURE).astype(float), confounders], axis=1)
    fitted = logit_odds_ratio(y, design, EXPOSURE)
    result: dict[str, Any] = {
        "n": len(y),
        "n_events": int(y.sum()),
        "estimable": fitted is not None,
    }
    if fitted is not None:
        result |= {
            "odds_ratio": fitted.point,
            "ci_95": [fitted.ci_lo, fitted.ci_hi],
        }
    return result


def cohort_panel(cohort: CohortName, incomplete: pd.DataFrame) -> dict[str, Any]:
    y, _, conf = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort=cohort, stack_variant="lean"
    )
    # The excluded participants of this cohort: complete demographics, and on
    # the same side of the MRI split as the sample.
    demographics = prepare_index(NakoDataManager().load_demographics(), "demographics")
    confounders_all = demographics[CONFOUNDER_COLUMNS].dropna()
    mri_ids = _mri_ids()
    in_cohort = pd.Index(
        [
            i
            for i in incomplete.index.intersection(confounders_all.index)
            if (i in mri_ids) == (cohort == "mri")
        ]
    )
    excluded = incomplete.loc[in_cohort]
    added = excluded.index[excluded["certain_case"]]

    y_added = pd.Series(1, index=added, dtype=y.dtype)
    y_all = pd.concat([y, y_added])
    conf_all = pd.concat([conf, confounders_all.loc[added]])
    mental = baseline_mental_health(y_all.index)
    exposure = composite_mh_positive(mental)
    design_conf = build_confounder_design(conf_all)

    return {
        "cohort": cohort,
        "n_excluded_incomplete": len(excluded),
        "n_certain_cases": len(added),
        "mean_items_affirmed": float(excluded["n_affirmed"].mean()),
        "exposed_share_certain_cases": float(exposure.loc[added].mean()),
        "exposed_share_retained_cases": float(exposure.loc[y.index][y == 1].mean()),
        "primary": _odds_ratio(y, exposure.loc[y.index], design_conf.loc[y.index]),
        "with_certain_cases": _odds_ratio(y_all, exposure, design_conf),
    }


def _mri_ids() -> set[Any]:
    from pcc_analysis.data_manager import _mri_participant_ids

    return set(_mri_participant_ids(NakoDataManager()))


def _tex(panels: dict[CohortName, dict[str, Any]]) -> str:
    lines = [
        "% Generated by scripts/supplementary/outcome_completeness_sensitivity.py",
        "% — do not edit by hand. Participants below the 80 % item rule whose",
        "% affirmed items alone exceed the PCC cut-off, counted as cases.",
    ]
    for cohort, panel in panels.items():
        suffix = COHORTS[cohort]
        lines += [
            f"\\newcommand{{\\resIncompleteN{suffix}}}{{{panel['n_excluded_incomplete']}}}",
            f"\\newcommand{{\\resIncompleteCertain{suffix}}}{{{panel['n_certain_cases']}}}",
        ]
        fit = panel["with_certain_cases"]
        if fit["estimable"]:
            lines += [
                f"\\newcommand{{\\resIncompleteOr{suffix}}}{{{fit['odds_ratio']:.2f}}}",
                f"\\newcommand{{\\resIncompleteOrLo{suffix}}}{{{fit['ci_95'][0]:.2f}}}",
                f"\\newcommand{{\\resIncompleteOrHi{suffix}}}{{{fit['ci_95'][1]:.2f}}}",
                f"\\newcommand{{\\resIncompleteNmodel{suffix}}}{{{fit['n']}}}",
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]Certain cases below the item-completeness rule")

    incomplete = certain_cases()
    panels = {cohort: cohort_panel(cohort, incomplete) for cohort in COHORTS}

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "outcome_completeness_sensitivity.json"
    json_path.write_text(json.dumps(panels, indent=2, default=float))
    write_output_provenance(json_path)
    tex_path = constants_dir / "outcome_completeness_sensitivity_tex.tex"
    tex_path.write_text(_tex(panels))

    for cohort, panel in panels.items():
        primary, widened = panel["primary"], panel["with_certain_cases"]
        console.print(
            f"{cohort}: {panel['n_excluded_incomplete']} excluded, "
            f"{panel['n_certain_cases']} certain cases; OR "
            f"{primary['odds_ratio']:.2f} -> {widened['odds_ratio']:.2f} "
            f"({widened['ci_95'][0]:.2f}-{widened['ci_95'][1]:.2f})"
        )
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
