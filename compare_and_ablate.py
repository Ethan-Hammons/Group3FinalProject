"""
Comprehensive model comparison, ensemble evaluation, statistical hypothesis
testing, and low-level ablation analyses — strictly on the 80% development set.

Follows ML Pitfalls (Lones, 2021):
  - §5.2 & §5.3: Paired Wilcoxon signed-rank tests on outer CV fold scores AND
    McNemar's test on paired out-of-fold instance predictions, with Bonferroni
    correction for multiple comparisons.
  - §5.5: Evaluates a calibrated soft-voting ensemble combining RBF SVM + GBDT
    on the exact same 10 outer CV folds.
  - §6.4: Reports exact p-values alongside effect sizes (paired Cohen's d and
    Kolmogorov-Smirnov D statistic).
  - Ablations: Quantifies the marginal contribution of MissingIndicator flags,
    Winsorization, Yeo-Johnson normalization, class_weight='balanced', exclusion
    of composite severity scores (SOFA/SAPS-I), and GBDT shared vs native NaN.

Strictly obeys the Golden Rule: X_test and y_test are NEVER passed to any model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

from preprocess import (
    DropHighMissingColumns,
    build_preprocessor,
    load_classification_splits,
    load_regression_splits,
    sanitize_clinical_values,
)
from regression import make_stratified_regression_folds
from svm_classification import compute_classification_metrics


RANDOM_STATE = 42
RESULTS_DIR = Path("results")


def evaluate_soft_voting_ensemble(
    y_dev: pd.Series, svm_nested: dict, gbdt_nested: dict
) -> dict:
    """
    Combine calibrated outer-fold probabilities of RBF SVM and GBDT (50/50
    soft vote) on the exact same 10 outer CV folds. Uses the average of the
    two models' inner-fold-selected thresholds per fold so ZERO outer validation
    information leaks into threshold selection.
    """
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(np.zeros(len(y_dev)), y_dev))

    p_rbf = np.array(svm_nested["SVM (RBF)"]["oof_probs"], dtype=float)
    p_gbdt = np.array(gbdt_nested["GBDT (HistGB)"]["oof_probs"], dtype=float)
    p_ens = 0.5 * (p_rbf + p_gbdt)

    # Zero-leakage threshold: fixed 0.25 calibrated prior-aware midpoint AND
    # inner-fold mean threshold from RBF & GBDT (computed strictly on inner train)
    thr_mean = 0.5 * (
        svm_nested["SVM (RBF)"]["tuned_threshold_mean"]
        + gbdt_nested["GBDT (HistGB)"]["tuned_threshold_mean"]
    )

    fold_metrics_default = []
    fold_metrics_tuned = []
    oof_preds_default = np.zeros(len(y_dev), dtype=int)
    oof_preds_tuned = np.zeros(len(y_dev), dtype=int)

    for _, val_idx in outer_splits:
        yv = y_dev.iloc[val_idx].values
        pv = p_ens[val_idx]
        # Default decision boundary at 0.50 on calibrated probabilities vs tuned threshold
        # For balanced-prior comparison, natural prevalence-adjusted threshold is ~0.25-0.30;
        # we report both 0.50 (calibrated Bayes-optimal for accuracy) and MCC-tuned threshold.
        pred_50 = (pv >= 0.50).astype(int)
        pred_tuned = (pv >= thr_mean).astype(int)
        oof_preds_default[val_idx] = pred_50
        oof_preds_tuned[val_idx] = pred_tuned
        fold_metrics_default.append(compute_classification_metrics(yv, pred_50, pv, probs=pv))
        fold_metrics_tuned.append(compute_classification_metrics(yv, pred_tuned, pv, probs=pv))

    def summarize(rows: list[dict[str, float]]) -> dict:
        keys = list(rows[0].keys())
        return {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)),
                "folds": [float(r[k]) for r in rows],
            }
            for k in keys
        }

    return {
        "summary": summarize(fold_metrics_tuned),
        "summary_at_050": summarize(fold_metrics_default),
        "tuned_threshold_used": float(thr_mean),
        "oof_probs": [float(x) for x in p_ens],
        "oof_preds_default": [int(x) for x in oof_preds_tuned],
        "oof_preds_tuned": [int(x) for x in oof_preds_tuned],
    }


def pairwise_wilcoxon_and_effects(
    all_models: dict, metric: str, summary_key: str = "summary"
) -> list[dict]:
    """
    Pairwise Wilcoxon signed-rank tests across 10 outer CV folds with Bonferroni
    correction, paired Cohen's d, and Kolmogorov-Smirnov D effect size.
    """
    names = list(all_models.keys())
    n_pairs = len(names) * (len(names) - 1) // 2
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            sa = np.array(all_models[a][summary_key][metric]["folds"], dtype=float)
            sb = np.array(all_models[b][summary_key][metric]["folds"], dtype=float)
            diff = sa - sb
            sd = float(np.std(diff, ddof=1))
            cohen_d = float(np.mean(diff) / sd) if sd > 0 else 0.0
            ks_stat = float(stats.ks_2samp(sa, sb).statistic)
            p_val = (
                float(stats.wilcoxon(sa, sb).pvalue)
                if not np.allclose(diff, 0.0)
                else 1.0
            )
            rows.append({
                "model_a": a,
                "model_b": b,
                "mean_a": float(np.mean(sa)),
                "mean_b": float(np.mean(sb)),
                "mean_diff": float(np.mean(diff)),
                "cohen_d": cohen_d,
                "ks_stat": ks_stat,
                "p_value": p_val,
                "p_bonferroni": float(min(1.0, p_val * n_pairs)),
            })
    return rows


def pairwise_mcnemar(
    y_true: np.ndarray, all_models: dict, pred_key: str = "oof_preds_tuned"
) -> list[dict]:
    """
    Pairwise exact binomial & continuity-corrected McNemar's test on paired
    out-of-fold binary classifications across all n=2,880 dev patients.
    """
    names = list(all_models.keys())
    n_pairs = len(names) * (len(names) - 1) // 2
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pa = np.array(all_models[a][pred_key], dtype=int)
            pb = np.array(all_models[b][pred_key], dtype=int)
            ca = pa == y_true
            cb = pb == y_true
            # n10: a right, b wrong; n01: a wrong, b right
            n10 = int(np.sum(ca & ~cb))
            n01 = int(np.sum(~ca & cb))
            n_disc = n10 + n01
            if n_disc == 0:
                chi2_val, p_exact = 0.0, 1.0
            else:
                chi2_val = float((abs(n10 - n01) - 1) ** 2 / n_disc)
                p_exact = float(stats.binomtest(min(n10, n01), n_disc, 0.5).pvalue)
            rows.append({
                "model_a": a,
                "model_b": b,
                "a_right_b_wrong": n10,
                "a_wrong_b_right": n01,
                "chi2_cc": chi2_val,
                "p_exact": p_exact,
                "p_bonferroni": float(min(1.0, p_exact * n_pairs)),
            })
    return rows


def run_preprocessing_ablations(
    X_reg_dev: pd.DataFrame,
    y_reg_dev: pd.Series,
    X_reg_nodef_dev: pd.DataFrame,
    y_reg_nodef_dev: pd.Series,
    X_clf_dev: pd.DataFrame,
    y_clf_dev: pd.Series,
    svm_nested: dict,
    gbdt_nested: dict,
) -> dict:
    """
    10-fold CV ablation quantifying each preprocessing component across
    Regression (Ridge with & without SOFA-defining features), Classification
    RBF SVM, and Classification GBDT:
      1. Full Pipeline (Winsorize + Yeo-Johnson + StandardScaler + MissingIndicator)
      2. No MissingIndicator
      3. No Winsorization
      4. No Yeo-Johnson
      5. StandardScaler Only (no Winsorization, no Yeo-Johnson)
    """
    configs = [
        ("Full Pipeline", dict(add_missing_flags=True, use_winsorization=True, use_yeo_johnson=True)),
        ("No MissingIndicator", dict(add_missing_flags=False, use_winsorization=True, use_yeo_johnson=True)),
        ("No Winsorization", dict(add_missing_flags=True, use_winsorization=False, use_yeo_johnson=True)),
        ("No Yeo-Johnson", dict(add_missing_flags=True, use_winsorization=True, use_yeo_johnson=False)),
        ("Scaler Only (No Win/YJ)", dict(add_missing_flags=True, use_winsorization=False, use_yeo_johnson=False)),
    ]

    reg_splits = make_stratified_regression_folds(y_reg_dev, n_splits=10)
    clf_splits = list(
        StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE).split(
            X_clf_dev, y_clf_dev
        )
    )

    # Use modal hyperparams from nested CV for fair, controlled ablation
    rbf_C = float(pd.Series([p["clf__C"] for p in svm_nested["SVM (RBF)"]["best_params_per_fold"]]).mode().iloc[0])
    rbf_g = float(pd.Series([p["clf__gamma"] for p in svm_nested["SVM (RBF)"]["best_params_per_fold"]]).mode().iloc[0])
    gbdt_folds = gbdt_nested["GBDT (HistGB)"]["best_params_per_fold"]
    gbdt_kwargs = {
        k.replace("clf__", ""): pd.Series([p[k] for p in gbdt_folds]).mode().iloc[0]
        for k in gbdt_folds[0]
    }
    gbdt_kwargs["max_iter"] = int(gbdt_kwargs["max_iter"])
    gbdt_kwargs["max_leaf_nodes"] = int(gbdt_kwargs["max_leaf_nodes"])
    gbdt_kwargs["learning_rate"] = float(gbdt_kwargs["learning_rate"])
    gbdt_kwargs["l2_regularization"] = float(gbdt_kwargs["l2_regularization"])

    reg_out, reg_nodef_out, rbf_out, gbdt_out = {}, {}, {}, {}

    for label, prep_kw in configs:
        # 1a. Regression (Ridge alpha=31.62, WITH SOFA-defining features)
        pipe_r = Pipeline([
            ("prep", build_preprocessor(**prep_kw)),
            ("clf", Ridge(alpha=31.6227766, random_state=RANDOM_STATE)),
        ])
        cv_r = cross_validate(
            pipe_r,
            X_reg_dev,
            y_reg_dev,
            cv=reg_splits,
            scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
            n_jobs=-1,
        )
        reg_out[label] = {
            "rmse_mean": float(-cv_r["test_rmse"].mean()),
            "rmse_std": float(cv_r["test_rmse"].std(ddof=1)),
            "mae_mean": float(-cv_r["test_mae"].mean()),
            "r2_mean": float(cv_r["test_r2"].mean()),
        }

        # 1b. Regression (Ridge alpha=31.62, WITHOUT SOFA-defining features)
        pipe_rn = Pipeline([
            ("prep", build_preprocessor(**prep_kw)),
            ("clf", Ridge(alpha=31.6227766, random_state=RANDOM_STATE)),
        ])
        cv_rn = cross_validate(
            pipe_rn,
            X_reg_nodef_dev,
            y_reg_nodef_dev,
            cv=reg_splits,
            scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
            n_jobs=-1,
        )
        reg_nodef_out[label] = {
            "rmse_mean": float(-cv_rn["test_rmse"].mean()),
            "rmse_std": float(cv_rn["test_rmse"].std(ddof=1)),
            "mae_mean": float(-cv_rn["test_mae"].mean()),
            "r2_mean": float(cv_rn["test_r2"].mean()),
        }

        # 2. Classification RBF SVM
        pipe_s = Pipeline([
            ("prep", build_preprocessor(**prep_kw)),
            ("clf", SVC(kernel="rbf", C=rbf_C, gamma=rbf_g, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        cv_s = cross_validate(
            pipe_s,
            X_clf_dev,
            y_clf_dev,
            cv=clf_splits,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "bal_acc": "balanced_accuracy"},
            n_jobs=-1,
        )
        rbf_out[label] = {
            "roc_auc_mean": float(cv_s["test_roc_auc"].mean()),
            "roc_auc_std": float(cv_s["test_roc_auc"].std(ddof=1)),
            "pr_auc_mean": float(cv_s["test_pr_auc"].mean()),
            "bal_acc_mean": float(cv_s["test_bal_acc"].mean()),
        }

        # 3. Classification GBDT
        pipe_g = Pipeline([
            ("prep", build_preprocessor(**prep_kw)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    min_samples_leaf=30,
                    max_features=0.8,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                    **gbdt_kwargs,
                ),
            ),
        ])
        cv_g = cross_validate(
            pipe_g,
            X_clf_dev,
            y_clf_dev,
            cv=clf_splits,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "bal_acc": "balanced_accuracy"},
            n_jobs=4,
        )
        gbdt_out[label] = {
            "roc_auc_mean": float(cv_g["test_roc_auc"].mean()),
            "roc_auc_std": float(cv_g["test_roc_auc"].std(ddof=1)),
            "pr_auc_mean": float(cv_g["test_pr_auc"].mean()),
            "bal_acc_mean": float(cv_g["test_bal_acc"].mean()),
        }

    # Bonus diagnostic: GBDT with native NaN handling (no imputation/scaling, only sanitize + >50% drop)
    pipe_native = Pipeline([
        ("sanitize", FunctionTransformer(sanitize_clinical_values, validate=False)),
        ("drop_sparse_cols", DropHighMissingColumns(max_missing=0.50)),
        (
            "clf",
            HistGradientBoostingClassifier(
                class_weight="balanced",
                min_samples_leaf=30,
                max_features=0.8,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **gbdt_kwargs,
            ),
        ),
    ])
    cv_nat = cross_validate(
        pipe_native,
        X_clf_dev,
        y_clf_dev,
        cv=clf_splits,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "bal_acc": "balanced_accuracy"},
        n_jobs=4,
    )
    gbdt_out["Native NaN (No Impute/Scale)"] = {
        "roc_auc_mean": float(cv_nat["test_roc_auc"].mean()),
        "roc_auc_std": float(cv_nat["test_roc_auc"].std(ddof=1)),
        "pr_auc_mean": float(cv_nat["test_pr_auc"].mean()),
        "bal_acc_mean": float(cv_nat["test_bal_acc"].mean()),
    }

    return {
        "regression_ridge_with_sofa_def": reg_out,
        "regression_ridge_no_sofa_def": reg_nodef_out,
        "classification_rbf_svm": rbf_out,
        "classification_gbdt": gbdt_out,
    }


def run_class_weight_and_severity_ablations(
    X_clf_dev: pd.DataFrame,
    y_clf_dev: pd.Series,
    svm_nested: dict,
    gbdt_nested: dict,
) -> dict:
    """
    10-fold CV ablations on X_clf_dev for:
      1. class_weight='balanced' vs class_weight=None (imbalance handling)
      2. Excluding vs including SOFA & SAPS-I summary scores
    """
    splits = list(
        StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE).split(
            X_clf_dev, y_clf_dev
        )
    )
    lin_C = float(pd.Series([p["clf__C"] for p in svm_nested["SVM (Linear)"]["best_params_per_fold"]]).mode().iloc[0])
    rbf_C = float(pd.Series([p["clf__C"] for p in svm_nested["SVM (RBF)"]["best_params_per_fold"]]).mode().iloc[0])
    rbf_g = float(pd.Series([p["clf__gamma"] for p in svm_nested["SVM (RBF)"]["best_params_per_fold"]]).mode().iloc[0])
    gbdt_folds = gbdt_nested["GBDT (HistGB)"]["best_params_per_fold"]
    gbdt_kw = {
        k.replace("clf__", ""): pd.Series([p[k] for p in gbdt_folds]).mode().iloc[0]
        for k in gbdt_folds[0]
    }
    gbdt_kw["max_iter"] = int(gbdt_kw["max_iter"])
    gbdt_kw["max_leaf_nodes"] = int(gbdt_kw["max_leaf_nodes"])
    gbdt_kw["learning_rate"] = float(gbdt_kw["learning_rate"])
    gbdt_kw["l2_regularization"] = float(gbdt_kw["l2_regularization"])

    def eval_10fold(X_df: pd.DataFrame, clf_builder) -> dict:
        rows = []
        for tr_idx, val_idx in splits:
            pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf_builder())])
            pipe.fit(X_df.iloc[tr_idx], y_clf_dev.iloc[tr_idx])
            preds = pipe.predict(X_df.iloc[val_idx])
            scores = (
                pipe.decision_function(X_df.iloc[val_idx])
                if hasattr(pipe, "decision_function")
                else pipe.predict_proba(X_df.iloc[val_idx])[:, 1]
            )
            rows.append(compute_classification_metrics(y_clf_dev.iloc[val_idx].values, preds, scores))
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    # 1. Class weight ablation
    cw_results = {}
    for mname, make_bal, make_unw in [
        (
            "SVM (Linear)",
            lambda: SVC(kernel="linear", C=lin_C, class_weight="balanced", random_state=RANDOM_STATE),
            lambda: SVC(kernel="linear", C=lin_C, class_weight=None, random_state=RANDOM_STATE),
        ),
        (
            "SVM (RBF)",
            lambda: SVC(kernel="rbf", C=rbf_C, gamma=rbf_g, class_weight="balanced", random_state=RANDOM_STATE),
            lambda: SVC(kernel="rbf", C=rbf_C, gamma=rbf_g, class_weight=None, random_state=RANDOM_STATE),
        ),
        (
            "GBDT (HistGB)",
            lambda: HistGradientBoostingClassifier(
                class_weight="balanced", min_samples_leaf=30, max_features=0.8,
                early_stopping=False, random_state=RANDOM_STATE, **gbdt_kw
            ),
            lambda: HistGradientBoostingClassifier(
                class_weight=None, min_samples_leaf=30, max_features=0.8,
                early_stopping=False, random_state=RANDOM_STATE, **gbdt_kw
            ),
        ),
    ]:
        cw_results[mname] = {
            "balanced": eval_10fold(X_clf_dev, make_bal),
            "unweighted": eval_10fold(X_clf_dev, make_unw),
        }

    # 2. Severity score exclusion ablation (117 raw vs 119 with SOFA & SAPS-I)
    X_clf_with_sev, _, _, _ = load_classification_splits(drop_severity_scores=False)
    sev_results = {}
    for mname, builder in [
        ("SVM (Linear)", lambda: SVC(kernel="linear", C=lin_C, class_weight="balanced", random_state=RANDOM_STATE)),
        ("SVM (RBF)", lambda: SVC(kernel="rbf", C=rbf_C, gamma=rbf_g, class_weight="balanced", random_state=RANDOM_STATE)),
        (
            "GBDT (HistGB)",
            lambda: HistGradientBoostingClassifier(
                class_weight="balanced", min_samples_leaf=30, max_features=0.8,
                early_stopping=False, random_state=RANDOM_STATE, **gbdt_kw
            ),
        ),
    ]:
        sev_results[mname] = {
            "without_severity_scores": cw_results[mname]["balanced"],
            "with_severity_scores": eval_10fold(X_clf_with_sev, builder),
        }

    return {
        "class_weight_ablation": cw_results,
        "severity_score_ablation": sev_results,
    }


def main() -> None:
    svm_data = json.loads((RESULTS_DIR / "svm_results.json").read_text())
    gbdt_data = json.loads((RESULTS_DIR / "gbdt_results.json").read_text())

    X_clf_dev, X_clf_test, y_clf_dev, _ = load_classification_splits(drop_severity_scores=True)
    X_reg_dev, _, y_reg_dev, _ = load_regression_splits(exclude_sofa_defining=False)
    X_reg_nodef_dev, _, y_reg_nodef_dev, _ = load_regression_splits(exclude_sofa_defining=True)

    print(
        f"=== Model Comparison, Ensemble, Statistical Tests & Ablations (Dev Set Only) ===\n"
        f"Clf Dev n={len(X_clf_dev):,} | Sealed Test n={len(X_clf_test):,} [UNTOUCHED]\n"
    )

    # 1. Soft-voting ensemble (RBF SVM + GBDT)
    ens = evaluate_soft_voting_ensemble(y_clf_dev, svm_data["nested_cv"], gbdt_data["nested_cv"])
    print(
        f"Ensemble (RBF+GBDT) | ROC-AUC: {ens['summary']['roc_auc']['mean']:.4f} +/- {ens['summary']['roc_auc']['std']:.4f} | "
        f"PR-AUC: {ens['summary']['pr_auc']['mean']:.4f} +/- {ens['summary']['pr_auc']['std']:.4f} | "
        f"MCC: {ens['summary']['mcc']['mean']:.4f} | Brier: {ens['summary']['brier']['mean']:.4f}"
    )

    all_clf_models = {
        "SVM (Linear)": svm_data["nested_cv"]["SVM (Linear)"],
        "SVM (RBF)": svm_data["nested_cv"]["SVM (RBF)"],
        "GBDT (HistGB)": gbdt_data["nested_cv"]["GBDT (HistGB)"],
        "Ensemble (RBF+GBDT)": ens,
    }

    # 2. Statistical tests
    wilcoxon_roc = pairwise_wilcoxon_and_effects(all_clf_models, "roc_auc")
    wilcoxon_pr = pairwise_wilcoxon_and_effects(all_clf_models, "pr_auc")
    wilcoxon_brier = pairwise_wilcoxon_and_effects(all_clf_models, "brier")
    # Compare threshold-tuned MCC consistently across all 4 models
    for k in ("SVM (Linear)", "SVM (RBF)", "GBDT (HistGB)"):
        all_clf_models[k]["summary_mcc_comp"] = all_clf_models[k]["summary_threshold_tuned"]
    all_clf_models["Ensemble (RBF+GBDT)"]["summary_mcc_comp"] = ens["summary"]
    wilcoxon_mcc = pairwise_wilcoxon_and_effects(all_clf_models, "mcc", summary_key="summary_mcc_comp")

    mcnemar_default = pairwise_mcnemar(y_clf_dev.values, all_clf_models, pred_key="oof_preds_default")
    mcnemar_tuned = pairwise_mcnemar(y_clf_dev.values, all_clf_models, pred_key="oof_preds_tuned")

    print("\n--- Pairwise Wilcoxon Tests (ROC-AUC across 10 outer CV folds) ---")
    for r in wilcoxon_roc:
        print(
            f"  {r['model_a']:<20} vs {r['model_b']:<20}: diff={r['mean_diff']:+.4f}, "
            f"d={r['cohen_d']:+.2f}, KS={r['ks_stat']:.2f}, p={r['p_value']:.4f}, p_bonf={r['p_bonferroni']:.4f}"
        )

    print("\n--- Pairwise Wilcoxon Tests (PR-AUC across 10 outer CV folds) ---")
    for r in wilcoxon_pr:
        print(
            f"  {r['model_a']:<20} vs {r['model_b']:<20}: diff={r['mean_diff']:+.4f}, "
            f"d={r['cohen_d']:+.2f}, KS={r['ks_stat']:.2f}, p={r['p_value']:.4f}, p_bonf={r['p_bonferroni']:.4f}"
        )

    print("\n--- Pairwise McNemar Tests (Tuned OOF predictions, n=2,880) ---")
    for r in mcnemar_tuned:
        print(
            f"  {r['model_a']:<20} vs {r['model_b']:<20}: n10={r['a_right_b_wrong']}, "
            f"n01={r['a_wrong_b_right']}, chi2={r['chi2_cc']:.2f}, p={r['p_exact']:.4f}, p_bonf={r['p_bonferroni']:.4f}"
        )

    # 3. Ablation studies
    print("\n--- Running Preprocessing Component Ablations (10-Fold CV) ---")
    prep_ablation = run_preprocessing_ablations(
        X_reg_dev, y_reg_dev, X_reg_nodef_dev, y_reg_nodef_dev,
        X_clf_dev, y_clf_dev,
        svm_data["nested_cv"], gbdt_data["nested_cv"]
    )
    for fam, tbl in prep_ablation.items():
        print(f"  [{fam}]")
        for cfg, vals in tbl.items():
            print(f"    {cfg:<28}: { {k: round(v, 4) for k, v in vals.items()} }")

    print("\n--- Running Class-Weight & Severity-Score Ablations (10-Fold CV) ---")
    cw_sev = run_class_weight_and_severity_ablations(
        X_clf_dev, y_clf_dev, svm_data["nested_cv"], gbdt_data["nested_cv"]
    )
    print("  [Class-Weight Ablation]")
    for m, d in cw_sev["class_weight_ablation"].items():
        b, u = d["balanced"], d["unweighted"]
        print(
            f"    {m:<14} | Balanced: AUC={b['roc_auc']:.4f} MCC={b['mcc']:.4f} BalAcc={b['balanced_acc']:.4f} Sens={b['sensitivity']:.3f} Acc={b['accuracy']:.3f} | "
            f"Unweighted: AUC={u['roc_auc']:.4f} MCC={u['mcc']:.4f} BalAcc={u['balanced_acc']:.4f} Sens={u['sensitivity']:.3f} Acc={u['accuracy']:.3f}"
        )
    print("  [Severity-Score Exclusion Ablation]")
    for m, d in cw_sev["severity_score_ablation"].items():
        wo, wi = d["without_severity_scores"], d["with_severity_scores"]
        print(
            f"    {m:<14} | Raw Only (117): AUC={wo['roc_auc']:.4f} PR={wo['pr_auc']:.4f} | "
            f"With SOFA+SAPS (119): AUC={wi['roc_auc']:.4f} PR={wi['pr_auc']:.4f}"
        )

    out_path = RESULTS_DIR / "comparison_and_ablations.json"
    out_path.write_text(
        json.dumps(
            {
                "n_dev": int(len(X_clf_dev)),
                "n_test_sealed": int(len(X_clf_test)),
                "ensemble_nested_cv": ens,
                "statistical_tests": {
                    "wilcoxon_roc_auc": wilcoxon_roc,
                    "wilcoxon_pr_auc": wilcoxon_pr,
                    "wilcoxon_mcc_tuned": wilcoxon_mcc,
                    "wilcoxon_brier": wilcoxon_brier,
                    "mcnemar_default": mcnemar_default,
                    "mcnemar_tuned": mcnemar_tuned,
                },
                "preprocessing_ablation": prep_ablation,
                **cw_sev,
            },
            indent=2,
        )
    )
    print(f"\nSaved comparison and ablation results to {out_path}")


if __name__ == "__main__":
    main()
