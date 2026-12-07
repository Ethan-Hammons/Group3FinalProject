"""
Gradient Boosted Decision Tree (GBDT) classification pipeline for ICU
in-hospital mortality prediction (`In-hospital_death`), excluding composite
severity scores (SOFA, SAPS-I) and sharing the exact same preprocessing
pipeline (`build_preprocessor()`) and stratified CV splits as
`svm_classification.py`.

Uses scikit-learn's histogram-based gradient boosting (`HistGradientBoostingClassifier`)
with balanced class weights, L2 leaf regularization, and leaf-wise complexity control.

Strictly obeys the Golden Rule: all smoke tests, nested CV, probability
calibration, threshold tuning, hyperparameter landscapes, and permutation
importance run exclusively on the 80% development set (`n = 2,880`). The 20%
holdout test set (`n = 720`) remains completely sealed.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from preprocess import (
    build_preprocessor,
    get_preprocessed_feature_names,
    load_classification_splits,
)
from svm_classification import (
    compute_classification_metrics,
    select_optimal_threshold_mcc,
)


RANDOM_STATE = 42
RESULTS_DIR = Path("results")


def build_gbdt_model() -> tuple[HistGradientBoostingClassifier, dict]:
    """Define HistGradientBoostingClassifier and its nested-CV tuning grid."""
    clf = HistGradientBoostingClassifier(
        class_weight="balanced",
        min_samples_leaf=30,
        max_features=0.8,
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    param_grid = {
        "clf__learning_rate": [0.03, 0.05, 0.1],
        "clf__max_iter": [100, 200],
        "clf__max_leaf_nodes": [7, 15, 31],
        "clf__l2_regularization": [0.1, 5.0],
    }
    return clf, param_grid


def _eval_gbdt_combo(
    params: dict,
    inner_cached: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[float, dict]:
    """Evaluate one GBDT hyperparameter combination across pre-fitted inner folds."""
    with threadpool_limits(limits=1):
        aucs = []
        for Xt_tr, y_tr, Xt_val, y_val in inner_cached:
            clf = HistGradientBoostingClassifier(
                class_weight="balanced",
                min_samples_leaf=30,
                max_features=0.8,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **params,
            )
            clf.fit(Xt_tr, y_tr)
            probs = clf.predict_proba(Xt_val)[:, 1]
            aucs.append(roc_auc_score(y_val, probs))
        return float(np.mean(aucs)), params


def run_smoke_test(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """Quick 1-fold check verifying the GBDT pipeline fits and scores cleanly."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, val_idx = next(cv.split(X_dev, y_dev))
    X_tr, y_tr = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
    X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

    clf, grid = build_gbdt_model()
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    raw_probs = pipe.predict_proba(X_val)[:, 1]
    preds = pipe.predict(X_val)
    m = compute_classification_metrics(y_val.values, preds, raw_probs, probs=raw_probs)

    out = {
        "GBDT (HistGB)": {
            "status": "verified",
            "n_iter_": int(pipe.named_steps["clf"].n_iter_),
            "param_grid": grid,
            "smoke_roc_auc": m["roc_auc"],
            "smoke_pr_auc": m["pr_auc"],
            "smoke_mcc": m["mcc"],
            "smoke_kappa": m["kappa"],
            "smoke_bal_acc": m["balanced_acc"],
            "smoke_f1": m["f1"],
            "smoke_raw_brier": m["brier"],
        }
    }
    print(
        f"  GBDT (HistGB) : verified ({out['GBDT (HistGB)']['n_iter_']} trees) | "
        f"1-fold smoke ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, MCC={m['mcc']:.4f}",
        flush=True,
    )
    return out


def run_nested_cv(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """
    Run 10-fold outer / 5-fold inner Stratified Nested CV for GBDT on the exact
    same outer/inner CV splits as `svm_classification.py`.
    Inside each outer training fold:
      1. Fits `build_preprocessor()` strictly inside each of the 5 inner folds
         and evaluates all 36 grid combinations optimizing inner-CV ROC-AUC.
      2. Refits the winning Pipeline on the outer training fold for raw predictions.
      3. Applies Platt (sigmoid) probability calibration strictly inside the outer
         training fold (`CalibratedClassifierCV`, cv=5) to recalibrate class-weighted
         probabilities back to the true ~14% clinical prior without leakage.
      4. Selects an MCC-optimal threshold strictly from inner OOF calibrated
         probabilities (zero outer validation leakage).
    """
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X_dev, y_dev))

    _, param_grid = build_gbdt_model()
    grid_keys = [k.replace("clf__", "") for k in param_grid]
    grid_combos = [
        dict(zip(grid_keys, vals))
        for vals in itertools.product(*param_grid.values())
    ]

    name = "GBDT (HistGB)"
    print(f"Running 10-fold outer / 5-fold inner nested CV for {name} ({len(grid_combos)} grid configs)...", flush=True)

    fold_metrics_default: list[dict[str, float]] = []
    fold_metrics_tuned: list[dict[str, float]] = []
    raw_briers: list[float] = []
    best_params_per_fold: list[dict] = []
    tuned_thresholds: list[float] = []

    oof_raw_probs = np.zeros(len(y_dev), dtype=float)
    oof_probs = np.zeros(len(y_dev), dtype=float)
    oof_preds_default = np.zeros(len(y_dev), dtype=int)
    oof_preds_tuned = np.zeros(len(y_dev), dtype=int)

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_splits):
        X_tr, y_tr = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
        X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

        # Precompute strictly leakage-free inner folds ONCE per outer fold
        inner_splits = list(inner_cv.split(X_tr, y_tr))
        inner_cached = []
        for itr, iva in inner_splits:
            p_in = build_preprocessor()
            Xt_itr = p_in.fit_transform(X_tr.iloc[itr])
            Xt_iva = p_in.transform(X_tr.iloc[iva])
            inner_cached.append((Xt_itr, y_tr.iloc[itr].values, Xt_iva, y_tr.iloc[iva].values))

        scores_and_params = Parallel(n_jobs=-1)(
            delayed(_eval_gbdt_combo)(cfg, inner_cached) for cfg in grid_combos
        )
        best_inner_auc, best_cfg = max(scores_and_params, key=lambda pair: pair[0])
        best_params_per_fold.append(
            {
                f"clf__{k}": (float(v) if isinstance(v, (float, np.floating)) else int(v))
                for k, v in best_cfg.items()
            }
        )

        # Fit winning pipeline on outer training fold
        best_pipe = Pipeline([
            ("prep", build_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    min_samples_leaf=30,
                    max_features=0.8,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                    **best_cfg,
                ),
            ),
        ])
        best_pipe.fit(X_tr, y_tr)
        val_raw_probs = best_pipe.predict_proba(X_val)[:, 1]
        val_preds_default = best_pipe.predict(X_val)
        raw_briers.append(float(brier_score_loss(y_val.values, val_raw_probs)))

        # Platt calibration strictly inside outer training fold
        cal_base = Pipeline([
            ("prep", build_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    min_samples_leaf=30,
                    max_features=0.8,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                    **best_cfg,
                ),
            ),
        ])
        cal_clf = CalibratedClassifierCV(cal_base, method="sigmoid", cv=inner_cv)
        cal_clf.fit(X_tr, y_tr)
        val_cal_probs = cal_clf.predict_proba(X_val)[:, 1]

        # Zero-leakage inner-OOF calibrated probabilities for MCC threshold selection
        inner_oof_raw = np.zeros(len(y_tr), dtype=float)
        for (_, iva), (Xt_itr, y_itr, Xt_iva, _) in zip(inner_splits, inner_cached):
            clf_in = HistGradientBoostingClassifier(
                class_weight="balanced",
                min_samples_leaf=30,
                max_features=0.8,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **best_cfg,
            )
            clf_in.fit(Xt_itr, y_itr)
            inner_oof_raw[iva] = clf_in.predict_proba(Xt_iva)[:, 1]

        # Fit 1D Platt sigmoid on inner OOF logits (strictly inside X_tr) via inner CV
        inner_logits = logit(np.clip(inner_oof_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
        inner_oof_cal = np.zeros(len(y_tr), dtype=float)
        for itr, iva in inner_splits:
            lr_cal = LogisticRegression(C=1e6, solver="lbfgs")
            lr_cal.fit(inner_logits[itr], y_tr.iloc[itr].values)
            inner_oof_cal[iva] = lr_cal.predict_proba(inner_logits[iva])[:, 1]

        opt_thr = select_optimal_threshold_mcc(y_tr.values, inner_oof_cal)
        tuned_thresholds.append(opt_thr)
        val_preds_tuned = (val_cal_probs >= opt_thr).astype(int)

        oof_raw_probs[val_idx] = val_raw_probs
        oof_probs[val_idx] = val_cal_probs
        oof_preds_default[val_idx] = val_preds_default
        oof_preds_tuned[val_idx] = val_preds_tuned

        m_def = compute_classification_metrics(
            y_val.values, val_preds_default, val_raw_probs, probs=val_cal_probs
        )
        m_tun = compute_classification_metrics(
            y_val.values, val_preds_tuned, val_cal_probs, probs=val_cal_probs
        )
        fold_metrics_default.append(m_def)
        fold_metrics_tuned.append(m_tun)
        print(
            f"  Fold {fold_idx+1:2d}/10 | best={best_cfg} | "
            f"ROC-AUC={m_def['roc_auc']:.4f} PR-AUC={m_def['pr_auc']:.4f} "
            f"MCC(def/tun)={m_def['mcc']:.3f}/{m_tun['mcc']:.3f} Brier={m_def['brier']:.4f}",
            flush=True,
        )

    def summarize(metric_rows: list[dict[str, float]]) -> dict:
        keys = list(metric_rows[0].keys())
        return {
            k: {
                "mean": float(np.mean([r[k] for r in metric_rows])),
                "std": float(np.std([r[k] for r in metric_rows], ddof=1)),
                "folds": [float(r[k]) for r in metric_rows],
            }
            for k in keys
        }

    summary_default = summarize(fold_metrics_default)
    summary_tuned = summarize(fold_metrics_tuned)
    summary_default["raw_brier"] = {
        "mean": float(np.mean(raw_briers)),
        "std": float(np.std(raw_briers, ddof=1)),
        "folds": raw_briers,
    }

    print(
        f"\n  [Default] ROC-AUC: {summary_default['roc_auc']['mean']:.4f} +/- {summary_default['roc_auc']['std']:.4f} | "
        f"PR-AUC: {summary_default['pr_auc']['mean']:.4f} +/- {summary_default['pr_auc']['std']:.4f} | "
        f"MCC: {summary_default['mcc']['mean']:.4f} | BalAcc: {summary_default['balanced_acc']['mean']:.4f} | "
        f"Raw Brier: {summary_default['raw_brier']['mean']:.4f} -> Cal Brier: {summary_default['brier']['mean']:.4f}"
    )
    print(
        f"  [Tuned  ] MCC: {summary_tuned['mcc']['mean']:.4f} | "
        f"F1: {summary_tuned['f1']['mean']:.4f} | "
        f"Sens: {summary_tuned['sensitivity']['mean']:.4f} | "
        f"Spec: {summary_tuned['specificity']['mean']:.4f} | "
        f"Mean thr: {np.mean(tuned_thresholds):.3f}",
        flush=True,
    )

    return {
        name: {
            "summary": summary_default,
            "summary_threshold_tuned": summary_tuned,
            "best_params_per_fold": best_params_per_fold,
            "tuned_threshold_mean": float(np.mean(tuned_thresholds)),
            "tuned_threshold_std": float(np.std(tuned_thresholds, ddof=1)),
            "oof_raw_probs": [float(x) for x in oof_raw_probs],
            "oof_probs": [float(x) for x in oof_probs],
            "oof_preds_default": [int(x) for x in oof_preds_default],
            "oof_preds_tuned": [int(x) for x in oof_preds_tuned],
        }
    }


def compute_gbdt_tuning_landscape(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """
    Compute 5-fold stratified CV optimization curves for GBDT:
      1. Staged boosting trajectory (ROC-AUC & PR-AUC vs. n_trees 20..300)
         across learning rates (0.03, 0.05, 0.10) showing train vs. val curves.
      2. Tree complexity / regularization heatmap (`max_leaf_nodes` x `l2_regularization`).
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_dev, y_dev))

    cached_folds = []
    for tr_idx, val_idx in splits:
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_dev.iloc[tr_idx])
        Xt_val = prep.transform(X_dev.iloc[val_idx])
        cached_folds.append((Xt_tr, y_dev.iloc[tr_idx].values, Xt_val, y_dev.iloc[val_idx].values))

    iter_steps = [20, 40, 60, 80, 100, 125, 150, 200, 250, 300]
    lr_curves = {}
    for lr in [0.03, 0.05, 0.10]:
        val_aucs_by_step = {s: [] for s in iter_steps}
        tr_aucs_by_step = {s: [] for s in iter_steps}
        val_prs_by_step = {s: [] for s in iter_steps}
        for Xt_tr, y_tr, Xt_val, y_val in cached_folds:
            clf = HistGradientBoostingClassifier(
                learning_rate=lr,
                max_iter=max(iter_steps),
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=5.0,
                max_features=0.8,
                class_weight="balanced",
                early_stopping=False,
                random_state=RANDOM_STATE,
            )
            clf.fit(Xt_tr, y_tr)
            for idx, (p_tr, p_val) in enumerate(
                zip(clf.staged_predict_proba(Xt_tr), clf.staged_predict_proba(Xt_val)),
                start=1,
            ):
                if idx in val_aucs_by_step:
                    tr_aucs_by_step[idx].append(roc_auc_score(y_tr, p_tr[:, 1]))
                    val_aucs_by_step[idx].append(roc_auc_score(y_val, p_val[:, 1]))
                    val_prs_by_step[idx].append(average_precision_score(y_val, p_val[:, 1]))
        lr_curves[str(lr)] = [
            {
                "n_trees": int(s),
                "train_roc_auc_mean": float(np.mean(tr_aucs_by_step[s])),
                "val_roc_auc_mean": float(np.mean(val_aucs_by_step[s])),
                "val_roc_auc_std": float(np.std(val_aucs_by_step[s], ddof=1)),
                "val_pr_auc_mean": float(np.mean(val_prs_by_step[s])),
                "val_pr_auc_std": float(np.std(val_prs_by_step[s], ddof=1)),
            }
            for s in iter_steps
        ]

    leaves_list = [5, 7, 15, 31, 63]
    l2_list = [0.0, 0.1, 1.0, 5.0, 20.0]

    def _eval_cell(ml: int, l2: float) -> dict:
        with threadpool_limits(limits=1):
            aucs, prs = [], []
            for Xt_tr, y_tr, Xt_val, y_val in cached_folds:
                clf = HistGradientBoostingClassifier(
                    learning_rate=0.03,
                    max_iter=200,
                    max_leaf_nodes=ml,
                    min_samples_leaf=30,
                    l2_regularization=l2,
                    max_features=0.8,
                    class_weight="balanced",
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                )
                clf.fit(Xt_tr, y_tr)
                pr = clf.predict_proba(Xt_val)[:, 1]
                aucs.append(roc_auc_score(y_val, pr))
                prs.append(average_precision_score(y_val, pr))
            return {
                "max_leaf_nodes": int(ml),
                "l2_regularization": float(l2),
                "roc_auc_mean": float(np.mean(aucs)),
                "roc_auc_std": float(np.std(aucs, ddof=1)),
                "pr_auc_mean": float(np.mean(prs)),
                "pr_auc_std": float(np.std(prs, ddof=1)),
            }

    complexity_grid = Parallel(n_jobs=-1)(
        delayed(_eval_cell)(ml, l2) for ml in leaves_list for l2 in l2_list
    )

    return {
        "iter_steps": iter_steps,
        "lr_curves": lr_curves,
        "leaves_list": leaves_list,
        "l2_list": l2_list,
        "complexity_grid": complexity_grid,
    }


def inspect_gbdt_model(
    X_dev: pd.DataFrame, y_dev: pd.Series, nested_results: dict
) -> dict:
    """Compute 5-fold CV held-out permutation feature importance for GBDT."""
    fold_params = nested_results["GBDT (HistGB)"]["best_params_per_fold"]
    chosen = {
        k.replace("clf__", ""): pd.Series([p[k] for p in fold_params]).mode().iloc[0]
        for k in fold_params[0]
    }
    chosen["max_iter"] = int(chosen["max_iter"])
    chosen["max_leaf_nodes"] = int(chosen["max_leaf_nodes"])
    chosen["learning_rate"] = float(chosen["learning_rate"])
    chosen["l2_regularization"] = float(chosen["l2_regularization"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    imp_accum: dict[str, list[float]] = {}
    for tr_idx, val_idx in cv.split(X_dev, y_dev):
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_dev.iloc[tr_idx])
        Xt_val = prep.transform(X_dev.iloc[val_idx])
        fnames_fold = get_preprocessed_feature_names(prep)
        clf = HistGradientBoostingClassifier(
            class_weight="balanced",
            min_samples_leaf=30,
            max_features=0.8,
            early_stopping=False,
            random_state=RANDOM_STATE,
            **chosen,
        )
        clf.fit(Xt_tr, y_dev.iloc[tr_idx])
        with threadpool_limits(limits=1):
            perm = permutation_importance(
                clf,
                Xt_val,
                y_dev.iloc[val_idx],
                scoring="roc_auc",
                n_repeats=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        for fn, val in zip(fnames_fold, perm.importances_mean):
            imp_accum.setdefault(fn, []).append(float(val))

    gbdt_imp = sorted(
        [
            {
                "feature": fn,
                "importance_mean": float(np.mean(vals)),
                "importance_std": float(np.std(vals, ddof=1)),
            }
            for fn, vals in imp_accum.items()
            if len(vals) == 5
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    return {
        "chosen_params": chosen,
        "top_permutation_importance": gbdt_imp[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GBDT classifier nested CV and diagnostics.")
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run only the fast 1-fold smoke test (skip full nested CV).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    X_dev, X_test, y_dev, _ = load_classification_splits(drop_severity_scores=True)
    print(
        f"GBDT Classification (In-hospital_death, SOFA & SAPS-I excluded) | "
        f"Dev n={len(X_dev):,} ({X_dev.shape[1]} raw feats) | Test n={len(X_test):,} [SEALED]\n",
        flush=True,
    )

    print("--- 1-Fold Pipeline Smoke Test ---", flush=True)
    smoke = run_smoke_test(X_dev, y_dev)

    nested = None
    landscape = None
    inspection = None
    if not args.smoke_only:
        print("\n--- 10-Fold Outer / 5-Fold Inner Stratified Nested CV ---", flush=True)
        nested = run_nested_cv(X_dev, y_dev)
        print("\n--- Computing 5-Fold Hyperparameter Tuning Landscape ---", flush=True)
        landscape = compute_gbdt_tuning_landscape(X_dev, y_dev)
        print("\n--- Inspecting GBDT Permutation Importance (Dev Set) ---", flush=True)
        inspection = inspect_gbdt_model(X_dev, y_dev, nested)
        print(
            "  GBDT top perm:",
            [(x["feature"], round(x["importance_mean"], 4)) for x in inspection["top_permutation_importance"][:6]],
        )

    out_path = RESULTS_DIR / "gbdt_results.json"
    out_path.write_text(
        json.dumps(
            {
                "target": "In-hospital_death",
                "n_dev": int(len(X_dev)),
                "n_test_sealed": int(len(X_test)),
                "excluded_severity_scores": ["SOFA", "SAPS-I"],
                "smoke_test": smoke,
                "nested_cv": nested,
                "tuning_landscape": landscape,
                "model_inspection": inspection,
            },
            indent=2,
        )
    )
    print(f"\nSaved GBDT results to {out_path}")


if __name__ == "__main__":
    main()
