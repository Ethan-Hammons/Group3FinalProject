"""
Support Vector Machine (SVM) classification pipeline for ICU in-hospital
mortality prediction (`In-hospital_death`), excluding composite severity scores
(SOFA, SAPS-I) so classifiers learn directly from raw vitals, labs, and
demographics using the exact same preprocessing pipeline as `regression.py`.

Strictly obeys the Golden Rule: all smoke tests, nested CV, probability
calibration, threshold tuning, hyperparameter landscapes, and model inspections
run exclusively on the 80% development set (`n = 2,880`). The 20% holdout test
set (`n = 720`) remains completely sealed.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocess import (
    build_preprocessor,
    get_preprocessed_feature_names,
    load_classification_splits,
)


RANDOM_STATE = 42
RESULTS_DIR = Path("results")


def build_svm_models() -> dict[str, tuple[SVC, dict]]:
    """Define Linear and RBF SVM classifiers and hyperparameter tuning grids."""
    return {
        "SVM (Linear)": (
            SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
            {
                "clf__C": [0.1, 1.0, 10.0, 100.0],
                "clf__gamma": [1e-4, 1e-3, 3e-3, 1e-2, 1e-1],
            },
        ),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    probs: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive imbalance-aware binary classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    out = {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
    }
    if probs is not None:
        out["brier"] = float(brier_score_loss(y_true, probs))
    return out


def select_optimal_threshold_mcc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select probability threshold maximizing MCC on inner-fold OOF probabilities."""
    thresholds = np.linspace(0.05, 0.85, 81)
    best_t, best_mcc = 0.50, -1.0
    for t in thresholds:
        mcc = matthews_corrcoef(y_true, (probs >= t).astype(int))
        if mcc > best_mcc:
            best_mcc = mcc
            best_t = float(t)
    return best_t


def run_smoke_test(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """Quick 1-fold check verifying both SVM pipelines fit and score cleanly."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, val_idx = next(cv.split(X_dev, y_dev))
    X_tr, y_tr = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
    X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

    out = {}
    for name, (clf, grid) in build_svm_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        scores = pipe.decision_function(X_val)
        preds = pipe.predict(X_val)
        m = compute_classification_metrics(y_val.values, preds, scores)
        out[name] = {
            "status": "verified",
            "n_support_vectors": int(len(pipe.named_steps["clf"].support_)),
            "param_grid": grid,
            "smoke_roc_auc": m["roc_auc"],
            "smoke_pr_auc": m["pr_auc"],
            "smoke_mcc": m["mcc"],
            "smoke_kappa": m["kappa"],
            "smoke_bal_acc": m["balanced_acc"],
            "smoke_f1": m["f1"],
        }
        print(
            f"  {name:<14}: verified ({out[name]['n_support_vectors']} SVs) | "
            f"1-fold smoke ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, MCC={m['mcc']:.4f}"
        )
    return out


def run_nested_cv(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """
    Run 10-fold outer / 5-fold inner Stratified Nested CV for Linear and RBF SVMs.
    Inside each outer training fold:
      1. GridSearchCV selects (C[, gamma]) optimizing ROC-AUC on 5 inner folds.
      2. Best pipeline is evaluated on the outer validation fold (raw decision
         scores and default balanced-weight decision boundary).
      3. Platt scaling (CalibratedClassifierCV, method='sigmoid', cv=5) is fitted
         strictly on the outer training fold to produce calibrated probabilities
         and an inner-OOF MCC-optimal threshold (zero leakage to outer val fold).
    """
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X_dev, y_dev))

    results = {}
    for name, (clf, param_grid) in build_svm_models().items():
        print(f"Running 10-fold outer / 5-fold inner nested CV for {name}...")
        fold_metrics_default: list[dict[str, float]] = []
        fold_metrics_tuned: list[dict[str, float]] = []
        best_params_per_fold: list[dict] = []
        sv_counts: list[int] = []
        tuned_thresholds: list[float] = []

        oof_scores = np.zeros(len(y_dev), dtype=float)
        oof_probs = np.zeros(len(y_dev), dtype=float)
        oof_preds_default = np.zeros(len(y_dev), dtype=int)
        oof_preds_tuned = np.zeros(len(y_dev), dtype=int)

        with tempfile.TemporaryDirectory() as cache_dir:
            for fold_idx, (tr_idx, val_idx) in enumerate(outer_splits):
                X_tr, y_tr = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
                X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

                pipe = Pipeline(
                    [("prep", build_preprocessor()), ("clf", clf)],
                    memory=cache_dir,
                )
                search = GridSearchCV(
                    pipe,
                    param_grid,
                    scoring="roc_auc",
                    cv=inner_cv,
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_tr, y_tr)
                best_pipe = search.best_estimator_
                best_params = {
                    k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                    for k, v in search.best_params_.items()
                }
                best_params_per_fold.append(best_params)
                sv_counts.append(int(len(best_pipe.named_steps["clf"].support_)))

                val_scores = best_pipe.decision_function(X_val)
                val_preds_default = best_pipe.predict(X_val)

                # Platt scaling strictly inside outer training fold
                cal_base = Pipeline(
                    [
                        ("prep", build_preprocessor()),
                        (
                            "clf",
                            SVC(
                                kernel=clf.kernel,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                                **{
                                    k.replace("clf__", ""): v
                                    for k, v in search.best_params_.items()
                                },
                            ),
                        ),
                    ]
                )
                # Get inner-fold calibrated OOF probabilities to choose MCC threshold without leakage
                cal_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                cal_clf = CalibratedClassifierCV(cal_base, method="sigmoid", cv=cal_cv)
                cal_clf.fit(X_tr, y_tr)
                val_probs = cal_clf.predict_proba(X_val)[:, 1]

                # Compute inner OOF probabilities strictly on X_tr for threshold selection
                inner_oof_probs = cross_val_predict(
                    CalibratedClassifierCV(cal_base, method="sigmoid", cv=3),
                    X_tr,
                    y_tr,
                    cv=cal_cv,
                    method="predict_proba",
                    n_jobs=-1,
                )[:, 1]
                opt_thr = select_optimal_threshold_mcc(y_tr.values, inner_oof_probs)
                tuned_thresholds.append(opt_thr)
                val_preds_tuned = (val_probs >= opt_thr).astype(int)

                oof_scores[val_idx] = val_scores
                oof_probs[val_idx] = val_probs
                oof_preds_default[val_idx] = val_preds_default
                oof_preds_tuned[val_idx] = val_preds_tuned

                fold_metrics_default.append(
                    compute_classification_metrics(
                        y_val.values, val_preds_default, val_scores, probs=val_probs
                    )
                )
                fold_metrics_tuned.append(
                    compute_classification_metrics(
                        y_val.values, val_preds_tuned, val_probs, probs=val_probs
                    )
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
        results[name] = {
            "summary": summary_default,
            "summary_threshold_tuned": summary_tuned,
            "best_params_per_fold": best_params_per_fold,
            "support_vectors_mean": float(np.mean(sv_counts)),
            "support_vectors_std": float(np.std(sv_counts, ddof=1)),
            "tuned_threshold_mean": float(np.mean(tuned_thresholds)),
            "tuned_threshold_std": float(np.std(tuned_thresholds, ddof=1)),
            "oof_scores": [float(x) for x in oof_scores],
            "oof_probs": [float(x) for x in oof_probs],
            "oof_preds_default": [int(x) for x in oof_preds_default],
            "oof_preds_tuned": [int(x) for x in oof_preds_tuned],
        }
        print(
            f"  [Default] ROC-AUC: {summary_default['roc_auc']['mean']:.4f} +/- {summary_default['roc_auc']['std']:.4f} | "
            f"PR-AUC: {summary_default['pr_auc']['mean']:.4f} +/- {summary_default['pr_auc']['std']:.4f} | "
            f"MCC: {summary_default['mcc']['mean']:.4f} | BalAcc: {summary_default['balanced_acc']['mean']:.4f} | "
            f"Brier: {summary_default['brier']['mean']:.4f}"
        )
        print(
            f"  [Tuned  ] MCC: {summary_tuned['mcc']['mean']:.4f} | "
            f"F1: {summary_tuned['f1']['mean']:.4f} | "
            f"Sens: {summary_tuned['sensitivity']['mean']:.4f} | "
            f"Spec: {summary_tuned['specificity']['mean']:.4f} | "
            f"Mean thr: {np.mean(tuned_thresholds):.3f}"
        )

    return results


def compute_svm_tuning_landscape(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """Compute 5-fold stratified CV tuning curves/surface for Linear and RBF SVMs."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(X_dev, y_dev))

    # Pre-compute preprocessed folds once (strictly leakage-free: fit on train fold only)
    cached_folds = []
    for tr_idx, val_idx in splits:
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_dev.iloc[tr_idx])
        Xt_val = prep.transform(X_dev.iloc[val_idx])
        cached_folds.append((Xt_tr, y_dev.iloc[tr_idx].values, Xt_val, y_dev.iloc[val_idx].values))

    linear_Cs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]
    linear_curve = []
    for C in linear_Cs:
        aucs, prs, svs = [], [], []
        for Xt_tr, y_tr, Xt_val, y_val in cached_folds:
            clf = SVC(kernel="linear", C=C, class_weight="balanced", random_state=RANDOM_STATE)
            clf.fit(Xt_tr, y_tr)
            sc = clf.decision_function(Xt_val)
            aucs.append(roc_auc_score(y_val, sc))
            prs.append(average_precision_score(y_val, sc))
            svs.append(len(clf.support_))
        linear_curve.append({
            "C": float(C),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs, ddof=1)),
            "pr_auc_mean": float(np.mean(prs)),
            "pr_auc_std": float(np.std(prs, ddof=1)),
            "sv_mean": float(np.mean(svs)),
        })

    rbf_Cs = [0.1, 1.0, 10.0, 100.0]
    rbf_gammas = [1e-4, 1e-3, 3e-3, 1e-2, 1e-1]
    rbf_grid = []
    for C in rbf_Cs:
        for g in rbf_gammas:
            aucs, prs, svs = [], [], []
            for Xt_tr, y_tr, Xt_val, y_val in cached_folds:
                clf = SVC(kernel="rbf", C=C, gamma=g, class_weight="balanced", random_state=RANDOM_STATE)
                clf.fit(Xt_tr, y_tr)
                sc = clf.decision_function(Xt_val)
                aucs.append(roc_auc_score(y_val, sc))
                prs.append(average_precision_score(y_val, sc))
                svs.append(len(clf.support_))
            rbf_grid.append({
                "C": float(C),
                "gamma": float(g),
                "roc_auc_mean": float(np.mean(aucs)),
                "roc_auc_std": float(np.std(aucs, ddof=1)),
                "pr_auc_mean": float(np.mean(prs)),
                "pr_auc_std": float(np.std(prs, ddof=1)),
                "sv_mean": float(np.mean(svs)),
            })

    return {
        "linear_curve": linear_curve,
        "rbf_Cs": rbf_Cs,
        "rbf_gammas": rbf_gammas,
        "rbf_grid": rbf_grid,
    }


def inspect_svm_models(
    X_dev: pd.DataFrame, y_dev: pd.Series, nested_results: dict
) -> dict:
    """
    Look inside learned SVM models strictly on X_dev:
      - Linear SVM: extract learned hyperplane weights (highest mortality risk +/-).
      - RBF SVM: compute held-out permutation feature importance (ROC-AUC drop)
        averaged across 5 stratified dev folds.
    """
    # 1. Linear SVM weights using modal/median C from nested CV
    lin_Cs = [p["clf__C"] for p in nested_results["SVM (Linear)"]["best_params_per_fold"]]
    chosen_lin_C = float(pd.Series(lin_Cs).mode().iloc[0])
    lin_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", SVC(kernel="linear", C=chosen_lin_C, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    lin_pipe.fit(X_dev, y_dev)
    feat_names = get_preprocessed_feature_names(lin_pipe.named_steps["prep"])
    coefs = pd.Series(np.ravel(lin_pipe.named_steps["clf"].coef_), index=feat_names)

    # 2. RBF SVM permutation importance (5-fold CV on preprocessed features)
    rbf_params = nested_results["SVM (RBF)"]["best_params_per_fold"]
    chosen_rbf_C = float(pd.Series([p["clf__C"] for p in rbf_params]).mode().iloc[0])
    chosen_rbf_g = float(pd.Series([p["clf__gamma"] for p in rbf_params]).mode().iloc[0])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    imp_accum: dict[str, list[float]] = {}
    for tr_idx, val_idx in cv.split(X_dev, y_dev):
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_dev.iloc[tr_idx])
        Xt_val = prep.transform(X_dev.iloc[val_idx])
        fnames_fold = get_preprocessed_feature_names(prep)
        clf = SVC(
            kernel="rbf",
            C=chosen_rbf_C,
            gamma=chosen_rbf_g,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        clf.fit(Xt_tr, y_dev.iloc[tr_idx])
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

    rbf_imp = sorted(
        [
            {"feature": fn, "importance_mean": float(np.mean(vals)), "importance_std": float(np.std(vals, ddof=1))}
            for fn, vals in imp_accum.items()
            if len(vals) == 5
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    return {
        "linear_chosen_C": chosen_lin_C,
        "linear_top_positive": [
            {"feature": k, "coef": float(v)}
            for k, v in coefs.sort_values(ascending=False).head(8).items()
        ],
        "linear_top_negative": [
            {"feature": k, "coef": float(v)}
            for k, v in coefs.sort_values(ascending=True).head(8).items()
        ],
        "rbf_chosen_C": chosen_rbf_C,
        "rbf_chosen_gamma": chosen_rbf_g,
        "rbf_top_permutation_importance": rbf_imp[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SVM classifier nested CV and diagnostics.")
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run only the fast 1-fold smoke test (skip full nested CV).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    X_dev, X_test, y_dev, _ = load_classification_splits(drop_severity_scores=True)
    print(
        f"SVM Classification (In-hospital_death, SOFA & SAPS-I excluded) | "
        f"Dev n={len(X_dev):,} ({X_dev.shape[1]} raw feats) | Test n={len(X_test):,} [SEALED]\n"
    )

    print("--- 1-Fold Pipeline Smoke Test ---")
    smoke = run_smoke_test(X_dev, y_dev)

    nested = None
    landscape = None
    inspection = None
    if not args.smoke_only:
        print("\n--- 10-Fold Outer / 5-Fold Inner Stratified Nested CV ---")
        nested = run_nested_cv(X_dev, y_dev)
        print("\n--- Computing 5-Fold Hyperparameter Tuning Landscape ---")
        landscape = compute_svm_tuning_landscape(X_dev, y_dev)
        print("\n--- Inspecting Learned SVM Predictors (Dev Set) ---")
        inspection = inspect_svm_models(X_dev, y_dev, nested)
        print(
            "  Linear SVM top +:",
            [(x["feature"], round(x["coef"], 3)) for x in inspection["linear_top_positive"][:5]],
        )
        print(
            "  Linear SVM top -:",
            [(x["feature"], round(x["coef"], 3)) for x in inspection["linear_top_negative"][:5]],
        )
        print(
            "  RBF SVM top perm:",
            [(x["feature"], round(x["importance_mean"], 4)) for x in inspection["rbf_top_permutation_importance"][:6]],
        )

    out_path = RESULTS_DIR / "svm_results.json"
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
    print(f"\nSaved SVM results to {out_path}")


if __name__ == "__main__":
    main()
