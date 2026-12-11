"""One model per brain-MRI feature: is any single measure related to PCC?

The prediction models ask whether brain structure, taken together, predicts
PCC. This script asks the conventional complementary question, one feature
at a time, and reports how large an association the data leave room for. A
null is only as informative as the effect sizes it excludes, and a small
association can be real without being predictive.

Three parts.

1. Per feature. A logistic regression of PCC on each delivered MRI variable
   (per standard deviation), adjusted for age, sex, study centre and
   intracranial volume, with Benjamini-Hochberg correction over all features.
   Age enters as a cubic with sex interactions: brain structure and PCC both
   depend on age non-linearly, and a linear term would leave part of that in
   the feature. The prediction pipeline removes the same dependence with a
   flexible learner.

2. All features at once. The features are strongly correlated, so the count
   of nominally significant ones has no simple null distribution. Score
   statistics of all features are recomputed on outcomes simulated from the
   covariate-only model, which gives the null distribution of that count, of
   the largest statistic and of the mean statistic (a shift of all features
   in one direction).

3. Global measures. A list of whole-brain summaries fixed here, before
   looking at them: cortical and total grey-matter volume, subcortical grey
   matter, cerebral white matter, mean cortical thickness, total surface
   area and lesion volume. Each is refitted with baseline mental health,
   body-mass index, education and smoking added, to see whether an
   association reflects general health rather than the brain.

4. The same associations by double machine learning. Parts 1 and 3 adjust
   with a parametric model, which could leave covariate signal in a feature.
   Here the feature and the outcome are each predicted from age, sex, centre
   and intracranial volume by gradient boosting, out of fold, as the
   prediction pipeline does, and the association is estimated between what
   is left. The share of a feature's variance that the covariates explain is
   reported with it, because an odds ratio per standard deviation of the
   whole feature overstates the effect per standard deviation of what the
   covariates leave.

Lesion measures enter on the log scale, as in the prediction pipeline. The
delivery carries surface area for one hemisphere only (DECISIONS §2.39).

Outputs:
    results/paper/constants/mri_univariate.json
    results/paper/constants/mri_univariate_tex.tex
    results/paper/constants/mri_univariate_features.csv   (one row per feature)

Usage:
    uv run python scripts/supplementary/mri_univariate.py
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from scipy import stats
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier, XGBRegressor

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import get_paper_constants_dir
from pcc_analysis.data_manager import (
    NakoDataManager,
    load_pipeline_data,
    prepare_index,
)
from pcc_analysis.mri_blocks import MRI_BLOCKS
from pcc_analysis.orthogonalization import _xgb_params
from pcc_analysis.sensitivity import build_confounder_design, fit_logit, is_estimable

console = Console()

FEATURE = "feature"
ETIV = "etiv"
FDR_LEVEL = 0.05
NOMINAL_LEVEL = 0.05
Z_95 = 1.959964
MIN_PER_INDICATOR = 10
N_SIMULATIONS = 5000
RANDOM_STATE = 42
DML_FOLDS = 5
DML_REPETITIONS = 5
"""Cross-fits per feature; estimates are the median over them. A single
cross-fit moves the count of nominally significant features by about 20."""

GLOBAL_MEASURES: dict[str, tuple[str, str, str]] = {
    "CortexVol": ("mri_segmentation", "ma_n_cortexvol", "Cortical grey-matter volume"),
    "TotalGrayVol": (
        "mri_segmentation",
        "ma_n_totalgrayvol",
        "Total grey-matter volume",
    ),
    "SubcortGray": (
        "mri_segmentation",
        "ma_n_subcortgray",
        "Subcortical grey-matter volume",
    ),
    "CerebralWm": (
        "mri_segmentation",
        "ma_n_cerebralwm",
        "Cerebral white-matter volume",
    ),
    "ThicknessLeft": (
        "mri_desikan_thickness",
        "ma_n_l_mean_ct",
        "Mean cortical thickness, left",
    ),
    "ThicknessRight": (
        "mri_desikan_thickness",
        "ma_n_r_mean_ct",
        "Mean cortical thickness, right",
    ),
    "Area": (
        "mri_desikan_area",
        "ma_n_l_whitesurf_sa",
        "Surface area, one hemisphere",
    ),
    "LesionVol": (
        "mri_wm_lesions",
        "ma_n_wmlesion_vol",
        "White-matter lesion volume",
    ),
}
"""Whole-brain summaries: macro suffix to (block, variable, label)."""


def standardise(values: pd.Series, log_transform: bool = False) -> pd.Series:
    numeric = values.astype(float)
    if log_transform:
        numeric = pd.Series(np.log1p(numeric.clip(lower=0)), index=values.index)
    spread = numeric.std(ddof=1)
    if not np.isfinite(spread) or spread == 0:
        return pd.Series(np.nan, index=values.index)
    return (numeric - numeric.mean()) / spread


def varying(frame: pd.DataFrame) -> pd.Series:
    """Columns that are not constant; a constant one makes the fit singular."""
    return frame.max() != frame.min()


def flexible_confounders(conf: pd.DataFrame) -> pd.DataFrame:
    """Centre, sex, and age as a cubic that may differ by sex."""
    design = build_confounder_design(conf)
    age = standardise(conf["basis_age"])
    female = (conf["basis_sex"].astype(float) == 2).astype(float)
    return design.assign(
        age_squared=age**2,
        age_cubed=age**3,
        age_x_female=age * female,
        age_squared_x_female=age**2 * female,
        age_cubed_x_female=age**3 * female,
    )


def feature_association(
    y: pd.Series, feature: pd.Series, covariates: pd.DataFrame
) -> dict[str, Any] | None:
    """Odds ratio of PCC per standard deviation of one feature."""
    design = pd.concat([feature.rename(FEATURE), covariates], axis=1).dropna()
    design = design.loc[:, varying(design)]
    # A centre with a handful of participants in this sample, none of them a
    # case, drives its coefficient to infinity and the whole fit is then
    # reported as not estimable. Its participants join the reference centre.
    indicator = design.isin([0, 1]).all()
    sparse = indicator & (design.sum() < MIN_PER_INDICATOR)
    design = design.loc[:, ~sparse]
    if FEATURE not in design.columns:
        return None
    fit = fit_logit(y.loc[design.index], design)
    if fit is None or not is_estimable(fit):
        return None
    beta = float(fit.params[FEATURE])
    se = float(fit.bse[FEATURE])
    return {
        "n": len(design),
        "log_or": beta,
        "se": se,
        "or": float(np.exp(beta)),
        "ci_lo": float(np.exp(beta - Z_95 * se)),
        "ci_hi": float(np.exp(beta + Z_95 * se)),
        "p_value": float(fit.pvalues[FEATURE]),
    }


def omnibus_test(
    y: pd.Series, features: pd.DataFrame, covariates: pd.DataFrame
) -> dict[str, Any]:
    """Score statistics of all features against outcomes simulated under the null.

    The covariate-only logistic model gives each participant a probability.
    A feature's score statistic is its covariance with the outcome residual,
    after the feature itself has been residualised on the covariates with the
    model's weights. Simulating outcomes from the fitted probabilities and
    recomputing every statistic keeps the correlation between features, which
    is what makes the count of significant features interpretable.
    """
    rows = covariates.dropna().index
    design = sm.add_constant(covariates.loc[rows].astype(float))
    design = design.loc[:, varying(design)].assign(const=1.0)
    outcome = y.loc[rows].astype(float).to_numpy()
    null_fit = sm.Logit(outcome, design).fit(disp=0, maxiter=300)
    probability = np.asarray(null_fit.predict(design))
    weight = probability * (1.0 - probability)

    matrix = features.loc[rows].astype(float)
    matrix = matrix.fillna(matrix.mean()).to_numpy()
    covariate_matrix = design.to_numpy()
    weighted = covariate_matrix * weight[:, None]
    projection = np.linalg.solve(covariate_matrix.T @ weighted, weighted.T @ matrix)
    residualised = matrix - covariate_matrix @ projection
    scale = np.sqrt((weight[:, None] * residualised**2).sum(axis=0))

    def statistics(residual: np.ndarray) -> np.ndarray:
        return (residualised.T @ residual) / scale

    threshold = Z_95
    observed = statistics(outcome - probability)
    rng = np.random.default_rng(RANDOM_STATE)
    null_count = np.empty(N_SIMULATIONS)
    null_max = np.empty(N_SIMULATIONS)
    null_mean = np.empty(N_SIMULATIONS)
    for i in range(N_SIMULATIONS):
        simulated = (rng.random(len(probability)) < probability).astype(float)
        z = statistics(simulated - probability)
        null_count[i] = (np.abs(z) > threshold).sum()
        null_max[i] = np.abs(z).max()
        null_mean[i] = z.mean()

    def upper_p(null: np.ndarray, value: float) -> float:
        return float((1 + (null >= value).sum()) / (1 + len(null)))

    count = int((np.abs(observed) > threshold).sum())
    return {
        "n": len(rows),
        "n_features": int(matrix.shape[1]),
        "n_simulations": N_SIMULATIONS,
        "count_nominal": {
            "observed": count,
            "null_mean": float(null_count.mean()),
            "null_95th_percentile": float(np.percentile(null_count, 95)),
            "p_value": upper_p(null_count, count),
        },
        "largest_statistic": {
            "observed": float(np.abs(observed).max()),
            "null_95th_percentile": float(np.percentile(null_max, 95)),
            "p_value": upper_p(null_max, float(np.abs(observed).max())),
        },
        "mean_statistic": {
            "observed": float(observed.mean()),
            "null_sd": float(null_mean.std(ddof=1)),
            "p_value_two_sided": upper_p(
                np.abs(null_mean), float(abs(observed.mean()))
            ),
        },
        "share_negative": float((observed < 0).mean()),
    }


def _se_across_cross_fits(estimates: pd.Series, standard_errors: pd.Series) -> float:
    """Standard error of a median over cross-fits.

    Each cross-fit splits the sample differently, so the estimates scatter
    around their median. That scatter is added to the sampling variance of
    each fit before the median is taken (Chernozhukov et al. 2018).
    """
    spread = (estimates - estimates.median()) ** 2
    return float(np.sqrt((standard_errors**2 + spread).median()))


class DoubleMl:
    """Associations after out-of-fold removal of the confounders.

    The feature and the outcome are each predicted from the raw confounders
    with the gradient-boosting settings of the pipeline's orthogonaliser.
    Two estimates follow from the residuals: the coefficient of the
    partially linear model (outcome residual on feature residual, with its
    influence-function standard error), and the odds ratio of a logistic
    model in which the residualised feature replaces the feature.
    """

    def __init__(
        self, y: pd.Series, confounders: pd.DataFrame, covariates: pd.DataFrame
    ) -> None:
        self.y = y.astype(float)
        self.confounders = confounders.astype(float)
        self.covariates = covariates
        self._outcome_residuals: dict[tuple[int, int], np.ndarray] = {}

    def _outcome_residual(self, rows: pd.Index, seed: int) -> np.ndarray:
        key = (hash(tuple(rows)), seed)
        if key not in self._outcome_residuals:
            outcome = self.y.loc[rows].to_numpy()
            model = XGBClassifier(**_xgb_params(random_state=seed))
            folds = StratifiedKFold(DML_FOLDS, shuffle=True, random_state=seed)
            probability = cross_val_predict(
                model,
                self.confounders.loc[rows].to_numpy(),
                outcome.astype(int),
                cv=folds,
                method="predict_proba",
            )[:, 1]
            self._outcome_residuals[key] = outcome - probability
        return self._outcome_residuals[key]

    def _one_cross_fit(self, feature: pd.Series, seed: int) -> dict[str, float] | None:
        rows = feature.dropna().index.intersection(self.confounders.dropna().index)
        values = feature.loc[rows].to_numpy()
        predicted = cross_val_predict(
            XGBRegressor(**_xgb_params(random_state=seed)),
            self.confounders.loc[rows].to_numpy(),
            values,
            cv=KFold(DML_FOLDS, shuffle=True, random_state=seed),
        )
        residual = values - predicted
        outcome_residual = self._outcome_residual(rows, seed)
        theta = float(residual @ outcome_residual / (residual @ residual))
        influence = residual * (outcome_residual - theta * residual)
        se = float(np.sqrt((influence**2).mean() / len(rows)) / (residual**2).mean())
        logistic = feature_association(
            self.y, pd.Series(residual, index=rows), self.covariates
        )
        if logistic is None:
            return None
        return {
            "n": len(rows),
            "theta": theta,
            "theta_se": se,
            "log_or": logistic["log_or"],
            "log_or_se": logistic["se"],
            "residual_sd": float(residual.std(ddof=1)),
            "share_explained": float(1 - residual.var() / values.var()),
        }

    def association(
        self, feature: pd.Series, repetitions: int = 1
    ) -> dict[str, Any] | None:
        """Median over cross-fits, as usual for cross-fitted estimates."""
        fits = [
            self._one_cross_fit(feature, RANDOM_STATE + i) for i in range(repetitions)
        ]
        if any(fit is None for fit in fits):
            return None
        frame = pd.DataFrame(fits)
        median = frame.median()
        theta_se = _se_across_cross_fits(frame["theta"], frame["theta_se"])
        z = median["theta"] / theta_se
        beta = median["log_or"]
        se = _se_across_cross_fits(frame["log_or"], frame["log_or_se"])
        per_residual_sd = median["residual_sd"]
        return {
            "n": int(median["n"]),
            "repetitions": repetitions,
            "risk_difference": float(median["theta"]),
            "risk_difference_se": theta_se,
            "z": float(z),
            "p_value": float(2 * stats.norm.sf(abs(z))),
            "or": float(np.exp(beta)),
            "ci_lo": float(np.exp(beta - Z_95 * se)),
            "ci_hi": float(np.exp(beta + Z_95 * se)),
            "share_explained_by_confounders": float(median["share_explained"]),
            "or_per_residual_sd": float(np.exp(beta * per_residual_sd)),
            "or_per_residual_sd_ci": [
                float(np.exp((beta - Z_95 * se) * per_residual_sd)),
                float(np.exp((beta + Z_95 * se) * per_residual_sd)),
            ],
        }


def health_covariates(
    index: pd.Index, X: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Baseline traits that could carry an association without being the brain."""
    mental = X["mental_health"]
    smoking = prepare_index(NakoDataManager().load_smoking(), "smoking").reindex(index)
    return {
        "mental_health": pd.concat(
            [
                standardise(mental["phq9_sum"]).rename("phq9"),
                standardise(mental["gad7_sum"]).rename("gad7"),
            ],
            axis=1,
        ),
        "bmi": standardise(X["medical_history"]["bmi_self_reported"])
        .rename("bmi")
        .to_frame(),
        "education": standardise(X["ses"]["education_isced_level"])
        .rename("education")
        .to_frame(),
        "smoking": smoking["current_smoker"].astype(float).rename("smoker").to_frame(),
    }


def _or_text(result: dict[str, Any] | None) -> str:
    if result is None:
        return "not estimable"
    return f"{result['or']:.2f} ({result['ci_lo']:.2f}-{result['ci_hi']:.2f})"


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]Brain MRI, one feature at a time")

    y, X, conf = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort="mri", stack_variant="full"
    )
    confounders = flexible_confounders(conf)
    blocks = [block for block in MRI_BLOCKS if block.key in X]
    # One intracranial volume per participant; every block carries a copy
    # wherever the block itself has data, so take the first value present.
    etiv = (
        pd.concat([X[block.key][ETIV] for block in blocks], axis=1)
        .bfill(axis=1)
        .iloc[:, 0]
    )
    covariates = confounders.assign(etiv=standardise(etiv))

    # --- 1. Per feature ------------------------------------------------------
    standardised: dict[str, pd.Series] = {}
    block_of: dict[str, str] = {}
    for block in blocks:
        for name in X[block.key].columns:
            if name == ETIV:
                continue
            standardised[name] = standardise(X[block.key][name], block.log_transform)
            block_of[name] = block.key

    rows: list[dict[str, Any]] = []
    not_estimable: list[str] = []
    for name, feature in standardised.items():
        result = feature_association(y, feature, covariates)
        if result is None:
            not_estimable.append(name)
            continue
        rows.append({"block": block_of[name], "feature": name, **result})
    table = pd.DataFrame(rows)
    rejected, p_fdr, _, _ = multipletests(
        table["p_value"], alpha=FDR_LEVEL, method="fdr_bh"
    )
    table["p_fdr"] = p_fdr
    table["significant_fdr"] = rejected

    double_ml = DoubleMl(y, conf.astype(float).assign(etiv=etiv), covariates)
    console.log(
        f"Double machine learning, {DML_REPETITIONS} cross-fits per feature ..."
    )
    dml_rows = [
        {"feature": name, **fit}
        for name in table["feature"]
        if (fit := double_ml.association(standardised[name], DML_REPETITIONS))
        is not None
    ]
    dml_table = pd.DataFrame(dml_rows).set_index("feature")
    dml_rejected = multipletests(
        dml_table["p_value"], alpha=FDR_LEVEL, method="fdr_bh"
    )[0]
    table = table.join(
        dml_table[["z", "p_value"]].rename(
            columns={"z": "dml_z", "p_value": "dml_p_value"}
        ),
        on="feature",
    )
    parametric_z = table["log_or"] / table["se"]
    dml_summary = {
        "n_features": len(dml_table),
        "n_nominal": int((dml_table["p_value"] < NOMINAL_LEVEL).sum()),
        "n_significant_fdr": int(dml_rejected.sum()),
        "significant_fdr": dml_table.index[dml_rejected].tolist(),
        "n_nominal_in_both": int(
            (
                (table["dml_p_value"] < NOMINAL_LEVEL)
                & (table["p_value"] < NOMINAL_LEVEL)
            ).sum()
        ),
        "correlation_with_parametric_statistic": float(
            parametric_z.corr(table["dml_z"])
        ),
    }

    # --- 2. All features at once --------------------------------------------
    console.log(f"Simulating the null {N_SIMULATIONS} times ...")
    estimable = pd.DataFrame({name: standardised[name] for name in table["feature"]})
    omnibus = omnibus_test(y, estimable, covariates)

    # --- 3. Global measures --------------------------------------------------
    health = health_covariates(y.index, X)
    # Within one sex the sex terms are constant or repeat the age terms.
    within_sex = covariates.drop(
        columns=[c for c in covariates.columns if c.endswith("_x_female")]
    )
    all_health = pd.concat(list(health.values()), axis=1)
    with_health = all_health.dropna().index
    global_results: dict[str, dict[str, Any]] = {}
    for suffix, (block_key, variable, label) in GLOBAL_MEASURES.items():
        if block_key not in X or variable not in X[block_key].columns:
            continue
        feature = standardised[variable]
        female = conf["basis_sex"].astype(float) == 2
        global_results[suffix] = {
            "label": label,
            "variable": variable,
            "base": feature_association(y, feature, covariates),
            "dml": double_ml.association(feature, DML_REPETITIONS),
            **{
                f"plus_{name}": feature_association(
                    y, feature, pd.concat([covariates, extra], axis=1)
                )
                for name, extra in health.items()
            },
            "plus_all": feature_association(
                y, feature, pd.concat([covariates, all_health], axis=1)
            ),
            # The base model on the participants of the model above, so that
            # the two differ by the adjustment and not by the sample.
            "base_health_sample": feature_association(
                y.loc[with_health], feature.loc[with_health], covariates
            ),
            "women": feature_association(
                y[female], feature[female], within_sex.loc[female]
            ),
            "men": feature_association(
                y[~female], feature[~female], within_sex.loc[~female]
            ),
        }

    smallest_p = table.loc[table["p_value"].idxmin()].to_dict()
    summary = {
        "sample": {"n": len(y), "n_events": int(y.sum())},
        "model": (
            "logit P(PCC) ~ feature (per SD) + cubic age x sex + centre + "
            "intracranial volume, one model per feature"
        ),
        "n_features": len(table),
        "not_estimable": not_estimable,
        "fdr_level": FDR_LEVEL,
        "n_significant_fdr": int(table["significant_fdr"].sum()),
        "significant_fdr": table.loc[
            table["significant_fdr"],
            ["block", "feature", "or", "ci_lo", "ci_hi", "p_fdr"],
        ].to_dict("records"),
        "n_nominal": int((table["p_value"] < NOMINAL_LEVEL).sum()),
        "expected_nominal_if_independent": NOMINAL_LEVEL * len(table),
        "smallest_p": {
            "feature": smallest_p["feature"],
            "block": smallest_p["block"],
            "p_value": float(smallest_p["p_value"]),
            "p_fdr": float(smallest_p["p_fdr"]),
            "or": float(smallest_p["or"]),
        },
        "or_range": [float(table["or"].min()), float(table["or"].max())],
        "or_median": float(table["or"].median()),
        "share_or_below_one": float((table["or"] < 1).mean()),
        "ci_envelope": [float(table["ci_lo"].min()), float(table["ci_hi"].max())],
        "omnibus": omnibus,
        "double_ml": dml_summary,
        "global_measures": global_results,
        "per_block": {
            key: {
                "n_features": len(group),
                "n_significant_fdr": int(group["significant_fdr"].sum()),
                "n_nominal": int((group["p_value"] < NOMINAL_LEVEL).sum()),
                "or_median": float(group["or"].median()),
                "or_min": float(group["or"].min()),
                "or_max": float(group["or"].max()),
            }
            for key, group in table.groupby("block", sort=False)
        },
    }

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "mri_univariate.json"
    json_path.write_text(json.dumps(summary, indent=2, default=float))
    write_output_provenance(json_path)
    table.to_csv(constants_dir / "mri_univariate_features.csv", index=False)

    def macro(name: str, value: str) -> str:
        return f"\\newcommand{{\\resMriUni{name}}}{{{value}}}"

    def p_text(p_value: float) -> str:
        return "<.001" if p_value < 0.001 else f"{p_value:.3f}".removeprefix("0")

    tex_lines = [
        "% Generated by scripts/supplementary/mri_univariate.py — do not edit by hand.",
        "% One logistic model per MRI feature (per SD), adjusted for a cubic of",
        "% age by sex, centre and intracranial volume.",
        macro("N", str(summary["n_features"])),
        macro("Fdr", str(summary["n_significant_fdr"])),
        macro("Nominal", str(summary["n_nominal"])),
        macro("NominalNull", f"{omnibus['count_nominal']['null_mean']:.0f}"),
        macro(
            "NominalNullHi", f"{omnibus['count_nominal']['null_95th_percentile']:.0f}"
        ),
        macro("NominalP", p_text(omnibus["count_nominal"]["p_value"])),
        macro("MaxP", p_text(omnibus["largest_statistic"]["p_value"])),
        macro("MeanP", p_text(omnibus["mean_statistic"]["p_value_two_sided"])),
        macro("ShareBelowOne", f"{summary['share_or_below_one'] * 100:.0f}"),
        macro("OrMedian", f"{summary['or_median']:.2f}"),
        macro("OrMin", f"{summary['or_range'][0]:.2f}"),
        macro("OrMax", f"{summary['or_range'][1]:.2f}"),
        macro("CiMin", f"{summary['ci_envelope'][0]:.2f}"),
        macro("CiMax", f"{summary['ci_envelope'][1]:.2f}"),
        macro("DmlNominal", str(dml_summary["n_nominal"])),
        macro("DmlFdr", str(dml_summary["n_significant_fdr"])),
        macro("DmlBoth", str(dml_summary["n_nominal_in_both"])),
        macro(
            "DmlCorrelation",
            f"{dml_summary['correlation_with_parametric_statistic']:.2f}",
        ),
    ]
    for suffix, entry in global_results.items():
        for model, tag in (
            ("base", ""),
            ("plus_mental_health", "Mh"),
            ("plus_all", "All"),
            ("base_health_sample", "AllRef"),
            ("women", "Women"),
            ("men", "Men"),
        ):
            result = entry[model]
            if result is None:
                continue
            if tag in {"All", "AllRef"}:
                tex_lines.append(macro(f"{suffix}{tag}N", str(result["n"])))
            tex_lines += [
                macro(f"{suffix}{tag}Or", f"{result['or']:.2f}"),
                macro(f"{suffix}{tag}OrLo", f"{result['ci_lo']:.2f}"),
                macro(f"{suffix}{tag}OrHi", f"{result['ci_hi']:.2f}"),
            ]
        if entry["base"] is not None:
            tex_lines.append(macro(f"{suffix}P", p_text(entry["base"]["p_value"])))
        dml = entry["dml"]
        if dml is not None:
            lo, hi = dml["or_per_residual_sd_ci"]
            tex_lines += [
                macro(f"{suffix}DmlOr", f"{dml['or']:.2f}"),
                macro(f"{suffix}DmlOrLo", f"{dml['ci_lo']:.2f}"),
                macro(f"{suffix}DmlOrHi", f"{dml['ci_hi']:.2f}"),
                macro(f"{suffix}DmlP", p_text(dml["p_value"])),
                macro(
                    f"{suffix}Explained",
                    f"{dml['share_explained_by_confounders'] * 100:.0f}",
                ),
                macro(f"{suffix}ResidualOr", f"{dml['or_per_residual_sd']:.2f}"),
                macro(f"{suffix}ResidualOrLo", f"{lo:.2f}"),
                macro(f"{suffix}ResidualOrHi", f"{hi:.2f}"),
            ]
    (constants_dir / "mri_univariate_tex.tex").write_text("\n".join(tex_lines) + "\n")

    out = Table(title=f"MRI features and PCC (N = {len(y)})")
    for column in ("Block", "Features", "FDR < 0.05", "p < 0.05", "Median OR per SD"):
        out.add_column(column)
    for key, block in summary["per_block"].items():
        out.add_row(
            str(key),
            str(block["n_features"]),
            str(block["n_significant_fdr"]),
            str(block["n_nominal"]),
            f"{block['or_median']:.3f}",
        )
    console.print(out)
    count = omnibus["count_nominal"]
    console.print(
        f"Nominally significant: {count['observed']} of {omnibus['n_features']}; "
        f"null mean {count['null_mean']:.0f}, 95th percentile "
        f"{count['null_95th_percentile']:.0f}, p = {count['p_value']:.4f}. "
        f"Largest statistic p = {omnibus['largest_statistic']['p_value']:.4f}; "
        f"mean statistic p = {omnibus['mean_statistic']['p_value_two_sided']:.4f}."
    )
    glob = Table(title="Global measures, OR per SD")
    for column in (
        "Measure",
        "Base",
        "+ mental health",
        "+ all four",
        "Women",
        "Men",
        "Double ML",
        "Explained by confounders",
        "Per residual SD",
    ):
        glob.add_column(column)
    for entry in global_results.values():
        glob.add_row(
            entry["label"],
            _or_text(entry["base"]),
            _or_text(entry["plus_mental_health"]),
            _or_text(entry["plus_all"]),
            _or_text(entry["women"]),
            _or_text(entry["men"]),
            _or_text(entry["dml"]),
            f"{entry['dml']['share_explained_by_confounders']:.0%}"
            if entry["dml"]
            else "",
            f"{entry['dml']['or_per_residual_sd']:.3f}" if entry["dml"] else "",
        )
    console.print(glob)
    console.print(f"[green]Wrote {json_path}")


if __name__ == "__main__":
    main()
