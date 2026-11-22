"""
Baseline modeling, regularization comparison, and SVM classifier groundwork
for ICU in-hospital mortality prediction (PhysioNet Challenge 2012).

Methodological safeguards following Michael A. Lones (2021),
"How to avoid machine learning pitfalls" (arXiv:2108.02497v1):
  - Sec 3.1 & 4.4: The 20% stratified holdout test set (n=720) remains strictly
    sealed during model comparison and hyperparameter tuning.
  - Sec 3.4 & 3.5: Preprocessing and hyperparameter tuning are nested INSIDE
    each outer cross-validation fold (10-fold outer, 5-fold inner Stratified CV)
    to prevent leakage and selection bias.
  - Sec 4.5 & 6.2: Reports multiple imbalance-aware metrics (ROC-AUC, PR-AUC,
    MCC, Cohen's kappa, Balanced Accuracy, F1, Sensitivity, Specificity) alongside
    Accuracy to show why Accuracy alone is misleading under 86%/14% imbalance.
  - Sec 5.1-5.3 & 6.4: Compares models on identical CV partitions using paired
    non-parametric Wilcoxon signed-rank tests with Bonferroni correction and
    effect sizes (Cohen's d).
  - Sec 6.5: Inspects learned model coefficients and L1 sparsity to verify
    clinical plausibility.

Usage:
  .venv/bin/python classify.py            # Run Logistic Regression comparison + SVM groundwork verification
  .venv/bin/python classify.py --run-svm  # Also run full nested CV for Linear & RBF SVM
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocess import (
    build_preprocessor,
    filter_sparse_training_samples,
    load_and_split_data,
)


RANDOM_STATE = 42
OUTER_FOLDS = 10
INNER_FOLDS = 5
RESULTS_DIR = Path("results")


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, float]:
    """Compute imbalance-aware classification metrics (Lones 2021, Sec 4.5 & 6.2)."""
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def get_model_score(estimator, X) -> np.ndarray:
    """Return continuous decision score (probability or margin) for AUC metrics."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


def build_logistic_regression_specs() -> dict[str, dict]:
    """
    Define baseline Logistic Regression models comparing regularization methods
    (scikit-learn 1.9 API using `l1_ratio` and `C`).
    """
    c_grid = np.logspace(-4, 2, 13)
    return {
        "Unregularized": {
            "estimator": LogisticRegression(
                C=np.inf,
                l1_ratio=0.0,
                solver="lbfgs",
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": None,
        },
        "L2 (Ridge)": {
            "estimator": LogisticRegression(
                l1_ratio=0.0,
                solver="lbfgs",
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {"clf__C": c_grid},
        },
        "L1 (Lasso)": {
            "estimator": LogisticRegression(
                l1_ratio=1.0,
                solver="saga",
                class_weight="balanced",
                max_iter=4000,
                tol=1e-3,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {"clf__C": c_grid},
        },
        "ElasticNet": {
            "estimator": LogisticRegression(
                solver="saga",
                class_weight="balanced",
                max_iter=4000,
                tol=1e-3,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__C": np.logspace(-3, 1, 9),
                "clf__l1_ratio": [0.2, 0.5, 0.8],
            },
        },
    }


def build_svm_groundwork_specs() -> dict[str, dict]:
    """
    Groundwork specifications for Linear and RBF-kernel SVM classifiers.

    Compatible with the exact same leakage-free `ClinicalFeaturePreprocessor`
    (zero-mean, unit-variance, Winsorized, skew-corrected features are critical
    for SVM margin scaling and RBF Euclidean kernel distances). Uses
    `decision_function` for ROC-AUC/PR-AUC (avoiding deprecated probability=True
    in scikit-learn 1.9).
    """
    return {
        "SVM (Linear)": {
            "estimator": SVC(
                kernel="linear",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "param_grid": {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        },
        "SVM (RBF)": {
            "estimator": SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0, 100.0],
                "clf__gamma": ["scale", 1e-3, 1e-2, 1e-1],
            },
        },
    }


def run_nested_cv(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    model_specs: dict[str, dict],
    filter_sparse_train_rows: bool = True,
    max_col_missing: float = 0.50,
    max_row_missing: float = 0.50,
    scoring: str = "roc_auc",
) -> dict[str, dict]:
    """
    Execute 10-fold outer / 5-fold inner Stratified Nested Cross-Validation
    strictly on the development set (Lones 2021, Sec 3.5 & 4.3).

    If `filter_sparse_train_rows` is True, ultra-sparse rows (>max_row_missing)
    are removed ONLY from each outer training split; every validation fold is
    evaluated on 100% of its samples to prevent selection bias (Lones Sec 4.1).
    """
    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    results: dict[str, dict] = {}
    y_dev_arr = y_dev.to_numpy()

    for name, spec in model_specs.items():
        print(f"\nRunning {OUTER_FOLDS}-fold nested CV for: {name} ...")
        fold_metrics: list[dict[str, float]] = []
        best_params_per_fold: list[dict] = []
        nonzero_counts: list[int] = []
        total_feat_counts: list[int] = []
        oof_scores = np.zeros(len(X_dev), dtype=float)
        oof_preds = np.zeros(len(X_dev), dtype=int)

        for fold_idx, (tr_idx, val_idx) in enumerate(
            outer_cv.split(X_dev, y_dev_arr), start=1
        ):
            X_tr_raw = X_dev.iloc[tr_idx].reset_index(drop=True)
            y_tr_raw = y_dev.iloc[tr_idx].reset_index(drop=True)
            X_val = X_dev.iloc[val_idx].reset_index(drop=True)
            y_val = y_dev_arr[val_idx]

            if filter_sparse_train_rows:
                X_tr, y_tr, _ = filter_sparse_training_samples(
                    X_tr_raw,
                    y_tr_raw,
                    max_col_missing=max_col_missing,
                    max_row_missing=max_row_missing,
                )
            else:
                X_tr, y_tr = X_tr_raw, y_tr_raw

            pipe = Pipeline(
                steps=[
                    (
                        "prep",
                        build_preprocessor(max_col_missing=max_col_missing),
                    ),
                    ("clf", spec["estimator"]),
                ]
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                if spec["param_grid"] is not None:
                    search = GridSearchCV(
                        estimator=pipe,
                        param_grid=spec["param_grid"],
                        scoring=scoring,
                        cv=inner_cv,
                        n_jobs=-1,
                        refit=True,
                    )
                    search.fit(X_tr, y_tr)
                    best_model = search.best_estimator_
                    best_params_per_fold.append(
                        {
                            k: (float(v) if isinstance(v, (np.floating, float)) else v)
                            for k, v in search.best_params_.items()
                        }
                    )
                else:
                    best_model = pipe.fit(X_tr, y_tr)
                    best_params_per_fold.append({})

            y_score = get_model_score(best_model, X_val)
            y_pred = best_model.predict(X_val)
            oof_scores[val_idx] = y_score
            oof_preds[val_idx] = y_pred

            metrics = compute_classification_metrics(y_val, y_pred, y_score)
            fold_metrics.append(metrics)

            clf = best_model.named_steps["clf"]
            if hasattr(clf, "coef_"):
                coefs = np.ravel(clf.coef_)
                nonzero_counts.append(int(np.sum(np.abs(coefs) > 1e-6)))
                total_feat_counts.append(int(len(coefs)))

        summary = {}
        for metric_name in fold_metrics[0]:
            vals = np.array([m[metric_name] for m in fold_metrics], dtype=float)
            summary[metric_name] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)),
                "folds": [float(v) for v in vals],
            }

        results[name] = {
            "summary": summary,
            "best_params_per_fold": best_params_per_fold,
            "nonzero_features_mean": (
                float(np.mean(nonzero_counts)) if nonzero_counts else None
            ),
            "total_features_mean": (
                float(np.mean(total_feat_counts)) if total_feat_counts else None
            ),
            "oof_metrics": compute_classification_metrics(
                y_dev_arr, oof_preds, oof_scores
            ),
            "oof_preds": oof_preds.tolist(),
        }
        print(
            f"  -> ROC-AUC: {summary['roc_auc']['mean']:.4f} +/- {summary['roc_auc']['std']:.4f} | "
            f"PR-AUC: {summary['pr_auc']['mean']:.4f} +/- {summary['pr_auc']['std']:.4f} | "
            f"MCC: {summary['mcc']['mean']:.4f} +/- {summary['mcc']['std']:.4f} | "
            f"BalAcc: {summary['balanced_acc']['mean']:.4f}"
        )

    return results


def compute_regularization_path(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    filter_sparse_train_rows: bool = True,
) -> dict:
    """
    Compute 5-fold Stratified CV ROC-AUC & sparsity curves across C for L2 and L1
    Logistic Regression (for hyperparameter tuning visualization).
    """
    c_values = np.logspace(-4, 2, 13)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y_arr = y_dev.to_numpy()

    path_data = {"c_values": [float(c) for c in c_values], "L2": [], "L1": [], "L1_nonzero": []}

    # Pre-fit fold splits once so L1 and L2 see identical folds
    folds = list(cv.split(X_dev, y_arr))

    for c in c_values:
        l2_scores, l1_scores, l1_nz = [], [], []
        for tr_idx, val_idx in folds:
            X_tr_raw = X_dev.iloc[tr_idx].reset_index(drop=True)
            y_tr_raw = y_dev.iloc[tr_idx].reset_index(drop=True)
            if filter_sparse_train_rows:
                X_tr, y_tr, _ = filter_sparse_training_samples(X_tr_raw, y_tr_raw)
            else:
                X_tr, y_tr = X_tr_raw, y_tr_raw

            prep = build_preprocessor()
            X_tr_t = prep.fit_transform(X_tr)
            X_val_t = prep.transform(X_dev.iloc[val_idx].reset_index(drop=True))
            y_val = y_arr[val_idx]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m_l2 = LogisticRegression(
                    C=float(c),
                    l1_ratio=0.0,
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ).fit(X_tr_t, y_tr)
                l2_scores.append(roc_auc_score(y_val, m_l2.predict_proba(X_val_t)[:, 1]))

                m_l1 = LogisticRegression(
                    C=float(c),
                    l1_ratio=1.0,
                    solver="saga",
                    class_weight="balanced",
                    max_iter=4000,
                    tol=1e-3,
                    random_state=RANDOM_STATE,
                ).fit(X_tr_t, y_tr)
                l1_scores.append(roc_auc_score(y_val, m_l1.predict_proba(X_val_t)[:, 1]))
                l1_nz.append(int(np.sum(np.abs(m_l1.coef_[0]) > 1e-6)))

        path_data["L2"].append(
            {"mean": float(np.mean(l2_scores)), "std": float(np.std(l2_scores, ddof=1))}
        )
        path_data["L1"].append(
            {"mean": float(np.mean(l1_scores)), "std": float(np.std(l1_scores, ddof=1))}
        )
        path_data["L1_nonzero"].append(float(np.mean(l1_nz)))

    return path_data


def run_pairwise_statistical_tests(
    results: dict[str, dict], metric: str = "roc_auc"
) -> list[dict]:
    """
    Pairwise Wilcoxon signed-rank tests across outer CV folds with Bonferroni
    correction and paired Cohen's d effect size (Lones 2021, Sec 5.2, 5.3, 6.4).
    """
    model_names = list(results.keys())
    n_pairs = len(model_names) * (len(model_names) - 1) // 2
    comparisons = []

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            s1 = np.array(results[m1]["summary"][metric]["folds"])
            s2 = np.array(results[m2]["summary"][metric]["folds"])
            diff = s1 - s2
            mean_diff = float(diff.mean())
            sd_diff = float(diff.std(ddof=1))
            cohen_d = float(mean_diff / sd_diff) if sd_diff > 0 else 0.0

            if np.allclose(diff, 0.0):
                p_val = 1.0
                stat = 0.0
            else:
                res = stats.wilcoxon(s1, s2, alternative="two-sided")
                stat = float(res.statistic)
                p_val = float(res.pvalue)

            p_bonf = min(1.0, p_val * n_pairs)
            comparisons.append(
                {
                    "model_a": m1,
                    "model_b": m2,
                    "metric": metric,
                    "mean_diff_a_minus_b": mean_diff,
                    "cohen_d": cohen_d,
                    "wilcoxon_stat": stat,
                    "p_value": p_val,
                    "p_bonferroni": p_bonf,
                }
            )
    return comparisons


def inspect_best_linear_model(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    best_model_name: str,
    best_params_per_fold: list[dict],
    filter_sparse_train_rows: bool = True,
) -> dict:
    """
    Fit the winning regularized Logistic Regression on X_dev to inspect learned
    standardized coefficients (Lones 2021, Sec 6.5: 'Do look at your models').
    """
    if filter_sparse_train_rows:
        X_tr, y_tr, _ = filter_sparse_training_samples(X_dev, y_dev)
    else:
        X_tr, y_tr = X_dev, y_dev

    # Pick median optimal C (and modal l1_ratio if ElasticNet) from nested CV folds
    c_vals = [p["clf__C"] for p in best_params_per_fold if "clf__C" in p]
    chosen_c = float(np.median(c_vals)) if c_vals else 0.05

    if "L1" in best_model_name:
        l1_ratio = 1.0
        solver = "saga"
    elif "ElasticNet" in best_model_name:
        ratios = [p["clf__l1_ratio"] for p in best_params_per_fold if "clf__l1_ratio" in p]
        l1_ratio = float(pd.Series(ratios).mode().iloc[0]) if ratios else 0.5
        solver = "saga"
    elif "L2" in best_model_name:
        l1_ratio = 0.0
        solver = "lbfgs"
    else:
        chosen_c = np.inf
        l1_ratio = 0.0
        solver = "lbfgs"

    prep = build_preprocessor()
    X_t = prep.fit_transform(X_tr)
    feat_names = list(prep.get_feature_names_out())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(
            C=chosen_c,
            l1_ratio=l1_ratio,
            solver=solver,
            class_weight="balanced",
            max_iter=4000,
            random_state=RANDOM_STATE,
        ).fit(X_t, y_tr)

    coefs = pd.Series(clf.coef_[0], index=feat_names)
    top_pos = coefs.sort_values(ascending=False).head(8)
    top_neg = coefs.sort_values(ascending=True).head(8)

    return {
        "model_name": best_model_name,
        "chosen_C": None if np.isinf(chosen_c) else chosen_c,
        "chosen_l1_ratio": l1_ratio,
        "n_total_features": len(coefs),
        "n_nonzero_features": int((coefs.abs() > 1e-6).sum()),
        "top_risk_factors": [
            {"feature": k, "coef": float(v), "odds_ratio": float(np.exp(v))}
            for k, v in top_pos.items()
        ],
        "top_protective_factors": [
            {"feature": k, "coef": float(v), "odds_ratio": float(np.exp(v))}
            for k, v in top_neg.items()
        ],
    }


def verify_svm_groundwork(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """
    Smoke-test both Linear and RBF SVM pipelines on a single stratified split
    of X_dev (never touching X_test) to confirm end-to-end compatibility with
    the preprocessing pipeline before full Final Report tuning.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, val_idx = next(cv.split(X_dev, y_dev))
    X_tr, y_tr, _ = filter_sparse_training_samples(
        X_dev.iloc[tr_idx].reset_index(drop=True),
        y_dev.iloc[tr_idx].reset_index(drop=True),
    )
    X_val = X_dev.iloc[val_idx].reset_index(drop=True)
    y_val = y_dev.iloc[val_idx].to_numpy()

    smoke_results = {}
    for name, spec in build_svm_groundwork_specs().items():
        pipe = Pipeline(
            steps=[("prep", build_preprocessor()), ("clf", spec["estimator"])]
        )
        pipe.fit(X_tr, y_tr)
        scores = pipe.decision_function(X_val)
        preds = pipe.predict(X_val)
        metrics = compute_classification_metrics(y_val, preds, scores)
        smoke_results[name] = {
            "status": "verified",
            "n_support_vectors": int(pipe.named_steps["clf"].support_.shape[0]),
            "param_grid": {
                k: [float(x) if isinstance(x, (int, float)) else x for x in v]
                for k, v in spec["param_grid"].items()
            },
            "single_fold_smoke_metrics": metrics,
        }
    return smoke_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run leakage-free ICU mortality classification experiments."
    )
    parser.add_argument(
        "--run-svm",
        action="store_true",
        help="Run full 10-fold nested CV for SVM groundwork models as well.",
    )
    parser.add_argument(
        "--no-row-filter",
        action="store_true",
        help="Disable sparse training-row filtering (>50%% missing).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    split = load_and_split_data()
    X_dev, y_dev = split.X_dev, split.y_dev

    filter_rows = not args.no_row_filter
    print("=" * 72)
    print("NESTED STRATIFIED CV: LOGISTIC REGRESSION REGULARIZATION COMPARISON")
    print(f"Development set: n={len(X_dev):,} (80%) | Holdout test: n={len(split.X_test):,} [SEALED]")
    print(f"Sparse training-row filter (>50% NA): {filter_rows}")
    print("=" * 72)

    lr_specs = build_logistic_regression_specs()
    lr_results = run_nested_cv(
        X_dev, y_dev, lr_specs, filter_sparse_train_rows=filter_rows
    )

    # Also run quick ablation comparing with vs without sparse-row filtering on L2
    print("\n--- Ablation: L2 (Ridge) WITHOUT sparse training-row filtering ---")
    l2_no_filter = run_nested_cv(
        X_dev,
        y_dev,
        {"L2 (Ridge) [No Row Filter]": lr_specs["L2 (Ridge)"]},
        filter_sparse_train_rows=False,
    )

    # Statistical tests across the 4 regularization methods
    stat_tests_roc = run_pairwise_statistical_tests(lr_results, metric="roc_auc")
    stat_tests_pr = run_pairwise_statistical_tests(lr_results, metric="pr_auc")
    stat_tests_mcc = run_pairwise_statistical_tests(lr_results, metric="mcc")

    print("\n" + "=" * 72)
    print("SUMMARY TABLE (10-FOLD NESTED STRATIFIED CV, MEAN +/- SD)")
    print("=" * 72)
    header = (
        f"{'Model':<16} {'ROC-AUC':>15} {'PR-AUC':>15} {'MCC':>15} "
        f"{'BalAcc':>15} {'F1':>15} {'Acc*':>13} {'NZ Feats':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, res in lr_results.items():
        s = res["summary"]
        nz = (
            f"{res['nonzero_features_mean']:.1f}/{res['total_features_mean']:.0f}"
            if res["nonzero_features_mean"] is not None
            else "-"
        )
        print(
            f"{name:<16} "
            f"{s['roc_auc']['mean']:.4f}+/-{s['roc_auc']['std']:.4f} "
            f"{s['pr_auc']['mean']:.4f}+/-{s['pr_auc']['std']:.4f} "
            f"{s['mcc']['mean']:.4f}+/-{s['mcc']['std']:.4f} "
            f"{s['balanced_acc']['mean']:.4f}+/-{s['balanced_acc']['std']:.4f} "
            f"{s['f1']['mean']:.4f}+/-{s['f1']['std']:.4f} "
            f"{s['accuracy']['mean']:.4f}+/-{s['accuracy']['std']:.3f} "
            f"{nz:>9}"
        )
    print("*Accuracy shown only to contrast with imbalance-aware metrics (86% majority class).")

    print("\n" + "=" * 72)
    print("PAIRWISE WILCOXON SIGNED-RANK TESTS (ROC-AUC, BONFERRONI ADJUSTED)")
    print("=" * 72)
    for row in stat_tests_roc:
        print(
            f"  {row['model_a']:<14} vs {row['model_b']:<14}: "
            f"diff={row['mean_diff_a_minus_b']:+.4f}, d={row['cohen_d']:+.2f}, "
            f"p={row['p_value']:.4f}, p_bonf={row['p_bonferroni']:.4f}"
        )

    # Pick winning regularized model by outer CV mean ROC-AUC
    best_name = max(
        lr_results.keys(),
        key=lambda k: lr_results[k]["summary"]["roc_auc"]["mean"],
    )
    model_inspection = inspect_best_linear_model(
        X_dev,
        y_dev,
        best_name,
        lr_results[best_name]["best_params_per_fold"],
        filter_sparse_train_rows=filter_rows,
    )
    l1_inspection = inspect_best_linear_model(
        X_dev,
        y_dev,
        "L1 (Lasso)",
        lr_results["L1 (Lasso)"]["best_params_per_fold"],
        filter_sparse_train_rows=filter_rows,
    )

    print("\n" + "=" * 72)
    print(f"MODEL INSPECTION ({best_name}, C={model_inspection['chosen_C']:.4g})")
    print("=" * 72)
    print("Top Mortality Risk Factors (+1 SD standardized log-odds / OR):")
    for item in model_inspection["top_risk_factors"][:6]:
        print(f"  {item['feature']:<28s} coef={item['coef']:+.3f} (OR={item['odds_ratio']:.2f})")
    print("Top Protective Factors (+1 SD standardized log-odds / OR):")
    for item in model_inspection["top_protective_factors"][:6]:
        print(f"  {item['feature']:<28s} coef={item['coef']:+.3f} (OR={item['odds_ratio']:.2f})")

    print("\nComputing regularization path for visualization...")
    reg_path = compute_regularization_path(
        X_dev, y_dev, filter_sparse_train_rows=filter_rows
    )

    print("\n" + "=" * 72)
    print("SVM CLASSIFIER GROUNDWORK VERIFICATION (1-FOLD DEV SMOKE TEST)")
    print("=" * 72)
    svm_smoke = verify_svm_groundwork(X_dev, y_dev)
    for name, info in svm_smoke.items():
        m = info["single_fold_smoke_metrics"]
        print(
            f"  {name:<14}: status={info['status']}, support_vectors={info['n_support_vectors']}, "
            f"smoke ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, MCC={m['mcc']:.4f}"
        )

    svm_nested = None
    if args.run_svm:
        print("\nRunning full 10-fold nested CV for SVM models...")
        svm_nested = run_nested_cv(
            X_dev,
            y_dev,
            build_svm_groundwork_specs(),
            filter_sparse_train_rows=filter_rows,
        )

    payload = {
        "config": {
            "random_state": RANDOM_STATE,
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "n_dev": int(len(X_dev)),
            "n_test_sealed": int(len(split.X_test)),
            "filter_sparse_train_rows": filter_rows,
        },
        "logistic_regression_nested_cv": lr_results,
        "row_filter_ablation": l2_no_filter,
        "statistical_tests": {
            "roc_auc": stat_tests_roc,
            "pr_auc": stat_tests_pr,
            "mcc": stat_tests_mcc,
        },
        "best_model_inspection": model_inspection,
        "l1_model_inspection": l1_inspection,
        "regularization_path": reg_path,
        "svm_groundwork_smoke": svm_smoke,
        "svm_nested_cv": svm_nested,
    }
    out_path = RESULTS_DIR / "progress_report_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete experiment results to {out_path}")


if __name__ == "__main__":
    main()
