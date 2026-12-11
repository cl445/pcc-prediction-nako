"""Positive controls for the brain-MRI blocks.

The primary analysis reports that no brain-MRI block predicts PCC. A null of
that kind is informative only if the same features, through the same
processing, can find a signal that is known to exist. Two controls answer
two different questions.

1. Feature level. Each block's features, before any adjustment, predict
   baseline age and sex out of fold. High values show that the delivered
   features carry biological information at all.

2. Pipeline level. Each block goes through the *identical* base-learner
   pipeline used for PCC (intracranial-volume adjustment, orthogonalisation
   against age, sex and study centre, PCA, penalised logistic regression
   tuned on average precision), with only the label replaced by a trait
   that is known to relate to brain structure independently of age and sex:
   obesity (BMI >= 30) and current smoking. Discrimination above chance
   shows that the pipeline still detects signal after the adjustment that
   removes the age and sex axis.

Both run on the clean-controls MRI analytic sample of the main analysis.

Outputs:
    results/mri_positive_control.json
    results/mri_positive_control_tex.tex   (LaTeX constants)

Usage:
    uv run python scripts/supplementary/mri_positive_control.py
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
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pcc_analysis._cli import parse_no_arguments
from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import get_paper_constants_dir
from pcc_analysis.data_manager import (
    NakoDataManager,
    load_pipeline_data,
    prepare_index,
)
from pcc_analysis.modality_pipelines import ModalityPipelineFactory
from pcc_analysis.mri_blocks import MRI_BLOCK_KEYS, MRI_BLOCK_LABELS

console = Console()

RANDOM_STATE = 42
N_FOLDS = 10
INNER_FOLDS = 5
"""Cross-fitting folds of the orthogonaliser, as in the main pipeline."""

COMBINED = "combined"

OBESITY_BMI_CUTOFF = 30.0

PIPELINE_TARGETS: dict[str, str] = {
    "obesity": "Obesity (BMI >= 30)",
    "smoking": "Current smoking",
}


OOF = "oof"
N_BOOTSTRAP = 2000


def tex_suffix(key: str) -> str:
    """Block key as a TeX-macro-safe suffix: ``mri_desikan_cat12`` -> ``DesikanCatTwelve``."""
    digits = {"12": "Twelve"}
    parts = key.removeprefix("mri_").split("_")
    out = []
    for part in parts:
        for number, word in digits.items():
            part = part.replace(number, word)
        out.append(part[:1].upper() + part[1:])
    return "".join(out)


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The block's own features, without the intracranial-volume covariate.

    ``load_pipeline_data`` attaches ``etiv`` to each block for the adjustment.
    Leaving it out makes the feature-level control a test of the regional
    measures themselves, not of head size, which separates the sexes on its
    own.
    """
    cols = [c for c in df.columns if c.startswith("ma_")]
    return pd.DataFrame(df[cols]).astype(float)


def predict_age(features: pd.DataFrame, age: np.ndarray) -> dict[str, float]:
    """Out-of-fold age prediction (RidgeCV regression)."""
    model = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))),
        ]
    )
    oof = np.asarray(cross_val_predict(model, features, age, cv=N_FOLDS), dtype=float)
    return {
        "r2": float(r2_score(age, oof)),
        "mae_years": float(mean_absolute_error(age, oof)),
        "pearson_r": float(np.corrcoef(np.asarray(age, dtype=float), oof)[0, 1]),
    }


def predict_sex(features: pd.DataFrame, sex: np.ndarray) -> dict[str, float]:
    """Out-of-fold sex prediction (L2 logistic regression), ROC-AUC."""
    model = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "logit",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    proba_oof = np.asarray(
        cross_val_predict(model, features, sex, cv=cv, method="predict_proba"),
        dtype=float,
    )
    return {"roc_auc": float(roc_auc_score(sex, proba_oof[:, 1]))}


def load_pipeline_targets(index: pd.Index) -> pd.DataFrame:
    """Obesity and current smoking at baseline, aligned to the sample."""
    mgr = NakoDataManager()
    medical = prepare_index(mgr.load_medical_history(), "medical history")
    smoking = prepare_index(mgr.load_smoking(), "smoking")
    bmi = medical["bmi_self_reported"].astype(float).reindex(index)
    smoker = smoking["current_smoker"].astype(float).reindex(index)
    return pd.DataFrame(
        {
            "obesity": (bmi >= OBESITY_BMI_CUTOFF).astype(float).where(bmi.notna()),
            "smoking": smoker,
        },
        index=index,
    )


def pipeline_control(
    block_frame: pd.DataFrame,
    target: pd.Series,
    confounders: pd.DataFrame,
    factory: ModalityPipelineFactory,
    block_key: str,
) -> dict[str, Any]:
    """Out-of-fold discrimination of one block for a control trait.

    The pipeline is the one the main analysis builds for this block; only the
    label differs. Participants without the block or without the trait are
    left out, as the stacking leaves out participants without a block.
    """
    has_block = ~block_frame.isna().all(axis=1)
    usable = (has_block & target.notna()).to_numpy()
    X = block_frame.loc[usable]
    y = target.loc[usable].astype(int).to_numpy()
    conf = confounders.loc[usable]

    oof = np.full(len(y), np.nan)
    fold_scores: list[float] = []
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for train_idx, test_idx in cv.split(X, y):
        pipe = clone(factory.create_mri_pipeline(block_key))
        pipe.fit(X.iloc[train_idx], y[train_idx], confounders=conf.iloc[train_idx])
        proba = pipe.predict_proba(X.iloc[test_idx], confounders=conf.iloc[test_idx])
        oof[test_idx] = proba[:, 1]
        fold_scores.append(float(roc_auc_score(y[test_idx], oof[test_idx])))
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "roc_auc": float(np.mean(fold_scores)),
        "roc_auc_sd": float(np.std(fold_scores, ddof=1)),
        "roc_auc_pooled": float(roc_auc_score(y, oof)),
        "roc_auc_folds": fold_scores,
        OOF: pd.Series(oof, index=X.index),
    }


def block_mean_control(
    predictions: dict[str, pd.Series], target: pd.Series
) -> dict[str, Any]:
    """Discrimination of the unweighted mean of the blocks' predictions.

    The same combination is reported for PCC, so the control covers the step
    from single blocks to their combination as well. Every prediction is out
    of fold; the mean has no parameters.
    """
    mean = pd.DataFrame(predictions).mean(axis=1)
    y = target.loc[mean.index].astype(int).to_numpy()
    score = mean.to_numpy()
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
        draws[b] = roc_auc_score(y[sample], score[sample])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "n": len(y),
        "roc_auc": float(roc_auc_score(y, score)),
        "ci_95": [float(lo), float(hi)],
    }


def _range_macros(name: str, values: dict[str, float], fmt: str) -> list[str]:
    """Minimum and maximum over the blocks, with the block that attains each."""
    low = min(values, key=values.__getitem__)
    high = max(values, key=values.__getitem__)
    return [
        f"\\newcommand{{\\res{name}Min}}{{{values[low]:{fmt}}}}  % {low}",
        f"\\newcommand{{\\res{name}Max}}{{{values[high]:{fmt}}}}  % {high}",
    ]


def main() -> None:
    parse_no_arguments(__doc__)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    console.rule("[bold]MRI positive controls")

    y, X, conf = load_pipeline_data(
        target="bahmer", clean_controls=True, cohort="mri", stack_variant="full"
    )
    n = len(y)
    blocks = [key for key in MRI_BLOCK_KEYS if key in X]

    age = conf["basis_age"].astype(float).to_numpy()
    # basis_sex: 1 = male, 2 = female -> female indicator (positive class).
    sex = (conf["basis_sex"].astype(float).to_numpy() == 2).astype(int)
    console.log(f"Analytic sample N = {n}, female share = {sex.mean():.3f}")

    # --- 1. Feature level: age and sex from the unadjusted features --------
    feature_frames = {key: _feature_frame(X[key]) for key in blocks}
    feature_frames[COMBINED] = pd.concat([feature_frames[k] for k in blocks], axis=1)

    feature_level: dict[str, dict[str, Any]] = {}
    for key, feats in feature_frames.items():
        console.log(f"[features] {key}: {feats.shape[1]} features ...")
        feature_level[key] = {
            "n_features": int(feats.shape[1]),
            "age": predict_age(feats, age),
            "sex": predict_sex(feats, sex),
        }

    # --- 2. Pipeline level: control traits through the PCC pipeline --------
    targets = load_pipeline_targets(y.index)
    factory = ModalityPipelineFactory(
        random_state=RANDOM_STATE, orthogonalize=True, cv=INNER_FOLDS
    )
    pipeline_level: dict[str, dict[str, Any]] = {}
    block_mean: dict[str, dict[str, Any]] = {}
    for trait in PIPELINE_TARGETS:
        pipeline_level[trait] = {}
        predictions: dict[str, pd.Series] = {}
        for key in blocks:
            console.log(f"[pipeline] {trait} from {key} ...")
            result = pipeline_control(X[key], targets[trait], conf, factory, key)
            predictions[key] = result.pop(OOF)
            pipeline_level[trait][key] = result
        block_mean[trait] = block_mean_control(predictions, targets[trait])

    summary = {
        "sample": {
            "cohort": "mri",
            "clean_controls": True,
            "n": int(n),
            "female_share": float(sex.mean()),
            "age_mean": float(age.mean()),
            "age_sd": float(age.std(ddof=1)),
        },
        "method": {
            "feature_level": (
                f"{N_FOLDS}-fold out-of-fold prediction of baseline age "
                "(RidgeCV regression; R^2, MAE) and sex (L2 logistic "
                "regression, balanced; ROC-AUC) from each block's features "
                "before any adjustment."
            ),
            "pipeline_level": (
                f"{N_FOLDS}-fold out-of-fold ROC-AUC of each block for "
                "obesity (BMI >= 30) and current smoking, through the "
                "base-learner pipeline of the main analysis (intracranial-"
                "volume adjustment, orthogonalisation against age, sex and "
                "centre, PCA, penalised logistic regression)."
            ),
        },
        "feature_level": feature_level,
        "pipeline_level": pipeline_level,
        "pipeline_block_mean": block_mean,
    }

    constants_dir = get_paper_constants_dir()
    json_path = constants_dir / "mri_positive_control.json"
    json_path.write_text(json.dumps(summary, indent=2))
    write_output_provenance(json_path)

    # --- LaTeX constants -------------------------------------------------
    tex_lines = [
        "% Generated by scripts/supplementary/mri_positive_control.py — do not edit by hand.",
        "% Positive controls for the brain-MRI blocks, on the clean-controls",
        f"% MRI analytic sample (N = {n}).",
        f"\\newcommand{{\\resMriPosN}}{{{n}}}",
        f"\\newcommand{{\\resMriPosNfeatures}}{{{feature_level[COMBINED]['n_features']}}}",
        "% Feature level: age R^2 / MAE and sex ROC-AUC, unadjusted features.",
    ]
    for key, res in feature_level.items():
        suf = "Combined" if key == COMBINED else tex_suffix(key)
        tex_lines += [
            f"\\newcommand{{\\resMriPosAgeRtwo{suf}}}{{{res['age']['r2']:.2f}}}",
            f"\\newcommand{{\\resMriPosAgeMae{suf}}}{{{res['age']['mae_years']:.1f}}}",
            f"\\newcommand{{\\resMriPosSexRoc{suf}}}{{{res['sex']['roc_auc']:.3f}}}",
        ]
    per_block = {k: v for k, v in feature_level.items() if k != COMBINED}
    tex_lines += _range_macros(
        "MriPosSexRoc", {k: v["sex"]["roc_auc"] for k, v in per_block.items()}, ".3f"
    )
    tex_lines += _range_macros(
        "MriPosAgeRtwo", {k: v["age"]["r2"] for k, v in per_block.items()}, ".2f"
    )
    tex_lines.append(
        "% Pipeline level: ROC-AUC for control traits through the PCC pipeline."
    )
    for trait, by_block in pipeline_level.items():
        trait_suf = trait[:1].upper() + trait[1:]
        for key, res in by_block.items():
            tex_lines.append(
                f"\\newcommand{{\\resMriPipe{trait_suf}Roc{tex_suffix(key)}}}"
                f"{{{res['roc_auc']:.3f}}}"
            )
        tex_lines += _range_macros(
            f"MriPipe{trait_suf}Roc",
            {k: v["roc_auc"] for k, v in by_block.items()},
            ".3f",
        )
        combined = block_mean[trait]
        tex_lines += [
            f"\\newcommand{{\\resMriPipe{trait_suf}RocBlockMean}}"
            f"{{{combined['roc_auc']:.3f}}}",
            f"\\newcommand{{\\resMriPipe{trait_suf}RocBlockMeanLo}}"
            f"{{{combined['ci_95'][0]:.3f}}}",
            f"\\newcommand{{\\resMriPipe{trait_suf}RocBlockMeanHi}}"
            f"{{{combined['ci_95'][1]:.3f}}}",
        ]
        first = next(iter(by_block.values()))
        tex_lines.append(
            f"\\newcommand{{\\resMriPipe{trait_suf}Prev}}"
            f"{{{first['prevalence'] * 100:.1f}}}"
        )
    tex_path = constants_dir / "mri_positive_control_tex.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")

    # --- Pretty-print ----------------------------------------------------
    tbl = Table(title=f"MRI positive controls (N = {n})", show_header=True)
    tbl.add_column("Block", style="bold")
    tbl.add_column("p", justify="right")
    tbl.add_column("Age R²", justify="right")
    tbl.add_column("Sex ROC", justify="right")
    for trait_label in PIPELINE_TARGETS.values():
        tbl.add_column(f"{trait_label} ROC", justify="right")
    for key, res in feature_level.items():
        row = [
            MRI_BLOCK_LABELS.get(key, "All blocks combined"),
            f"{res['n_features']}",
            f"{res['age']['r2']:.2f}",
            f"{res['sex']['roc_auc']:.3f}",
        ]
        for trait in PIPELINE_TARGETS:
            cell = pipeline_level[trait].get(key)
            row.append(f"{cell['roc_auc']:.3f}" if cell else "")
        tbl.add_row(*row)
    console.print(tbl)
    console.print(f"[green]Wrote {json_path}")
    console.print(f"[green]Wrote {tex_path}")


if __name__ == "__main__":
    main()
