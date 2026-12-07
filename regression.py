"""
Regularized linear regression predicting continuous ICU SOFA score
(excluding SAPS-I and SOFA from predictors and dropping missing SOFA == -1 rows).

Compares four regularization methods using scikit-learn's built-in Pipeline,
GridSearchCV, and cross_validate (10-fold outer / 5-fold inner nested CV,
stratified on SOFA quintiles so every fold has balanced severity):
  - OLS (Unregularized LinearRegression)
  - L2 (Ridge)
  - L1 (Lasso)
  - ElasticNet
"""

from __future__ import annotations

import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from preprocess import (
    build_preprocessor,
    get_preprocessed_feature_names,
    load_regression_splits,
)


RANDOM_STATE = 42
RESULTS_DIR = Path("results")

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def make_stratified_regression_folds(y: pd.Series, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified CV folds on SOFA quintiles so every fold has balanced severity."""
    bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return list(skf.split(np.zeros(len(y)), bins))


def build_models() -> dict[str, tuple[object, dict | None]]:
    """Define OLS, Ridge, Lasso, and ElasticNet models and alpha tuning grids."""
    return {
        "OLS (Unreg.)": (LinearRegression(), None),
        "L2 (Ridge)": (
            Ridge(random_state=RANDOM_STATE),
            {"clf__alpha": np.logspace(-1, 4, 15)},
        ),
        "L1 (Lasso)": (
            Lasso(max_iter=10000, random_state=RANDOM_STATE),
            {"clf__alpha": np.logspace(-4, 1, 15)},
        ),
        "ElasticNet": (
            ElasticNet(max_iter=10000, random_state=RANDOM_STATE),
            {
                "clf__alpha": np.logspace(-3, 1, 11),
                "clf__l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
    }


def evaluate_models_nested_cv(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """Run 10-fold outer / 5-fold inner nested CV stratified on SOFA quintiles."""
    outer_splits = make_stratified_regression_folds(y_dev, n_splits=10)

    results = {}
    with tempfile.TemporaryDirectory() as cache_dir:
        for name, (reg, param_grid) in build_models().items():
            print(f"Running 10-fold nested CV for {name}...", flush=True)
            pipe = Pipeline(
                [("prep", build_preprocessor()), ("clf", reg)],
                memory=cache_dir if param_grid is not None else None,
            )

            estimator = (
                GridSearchCV(
                    pipe,
                    param_grid,
                    scoring="neg_root_mean_squared_error",
                    cv=5,
                    n_jobs=-1,
                )
                if param_grid is not None
                else pipe
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                cv_out = cross_validate(
                    estimator,
                    X_dev,
                    y_dev,
                    cv=outer_splits,
                    scoring=SCORING,
                    return_estimator=True,
                    n_jobs=1 if param_grid is not None else -1,
                )

            # Flip sign on negative RMSE/MAE back to positive error values
            summary = {}
            for metric in SCORING:
                raw = cv_out[f"test_{metric}"]
                vals = -raw if metric in ("rmse", "mae") else raw
                summary[metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                    "folds": [float(v) for v in vals],
                }

            nz_counts, total_counts, best_params = [], [], []
            for est in cv_out["estimator"]:
                fitted_pipe = est.best_estimator_ if isinstance(est, GridSearchCV) else est
                coefs = np.ravel(fitted_pipe.named_steps["clf"].coef_)
                nz_counts.append(int(np.sum(np.abs(coefs) > 1e-6)))
                total_counts.append(int(len(coefs)))
                if isinstance(est, GridSearchCV):
                    best_params.append({k: float(v) for k, v in est.best_params_.items()})

            results[name] = {
                "summary": summary,
                "nonzero_features_mean": float(np.mean(nz_counts)),
                "total_features_mean": float(np.mean(total_counts)),
                "best_params_per_fold": best_params,
            }
            print(
                f"  RMSE: {summary['rmse']['mean']:.4f} +/- {summary['rmse']['std']:.4f} | "
                f"MAE: {summary['mae']['mean']:.4f} +/- {summary['mae']['std']:.4f} | "
                f"R2: {summary['r2']['mean']:.4f} +/- {summary['r2']['std']:.4f} | "
                f"Active feats: {np.mean(nz_counts):.1f}/{np.mean(total_counts):.0f}",
                flush=True,
            )

    return results


def run_ablation_missing_flags(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """Compare Ridge regression with vs. without built-in MissingIndicator flags."""
    splits = make_stratified_regression_folds(y_dev, n_splits=10)
    out = {}
    for label, use_flags in [("with_missing_flags", True), ("no_missing_flags", False)]:
        pipe = Pipeline([
            ("prep", build_preprocessor(add_missing_flags=use_flags)),
            ("clf", Ridge(alpha=100.0, random_state=RANDOM_STATE)),
        ])
        cv_out = cross_validate(pipe, X_dev, y_dev, cv=splits, scoring=SCORING, n_jobs=-1)
        out[label] = {
            "rmse": float(-cv_out["test_rmse"].mean()),
            "mae": float(-cv_out["test_mae"].mean()),
            "r2": float(cv_out["test_r2"].mean()),
        }
    return out


def compute_regularization_path(X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    """Compute 5-fold CV RMSE & active feature counts across alpha for Ridge & Lasso."""
    splits = make_stratified_regression_folds(y_dev, n_splits=5)
    ridge_alphas = np.logspace(-1, 4, 15)
    lasso_alphas = np.logspace(-4, 1, 15)

    # Fit preprocessor strictly inside each of the 5 training folds once
    cached_folds = []
    for tr_idx, val_idx in splits:
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_dev.iloc[tr_idx])
        Xt_val = prep.transform(X_dev.iloc[val_idx])
        cached_folds.append((Xt_tr, y_dev.iloc[tr_idx].values, Xt_val, y_dev.iloc[val_idx].values))

    ridge_curve, lasso_curve, lasso_nz = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for a in ridge_alphas:
            rmses = []
            for Xt_tr, y_tr, Xt_val, y_val in cached_folds:
                clf = Ridge(alpha=float(a), random_state=RANDOM_STATE).fit(Xt_tr, y_tr)
                preds = clf.predict(Xt_val)
                rmses.append(float(np.sqrt(np.mean((y_val - preds) ** 2))))
            ridge_curve.append({"mean": float(np.mean(rmses)), "std": float(np.std(rmses, ddof=1))})

        for a in lasso_alphas:
            rmses, nzs = [], []
            for Xt_tr, y_tr, Xt_val, y_val in cached_folds:
                clf = Lasso(alpha=float(a), max_iter=10000, random_state=RANDOM_STATE).fit(Xt_tr, y_tr)
                preds = clf.predict(Xt_val)
                rmses.append(float(np.sqrt(np.mean((y_val - preds) ** 2))))
                nzs.append(int(np.sum(np.abs(clf.coef_) > 1e-6)))
            lasso_curve.append({"mean": float(np.mean(rmses)), "std": float(np.std(rmses, ddof=1))})
            lasso_nz.append(float(np.mean(nzs)))

    return {
        "ridge_alphas": [float(a) for a in ridge_alphas],
        "ridge_rmse": ridge_curve,
        "lasso_alphas": [float(a) for a in lasso_alphas],
        "lasso_rmse": lasso_curve,
        "lasso_nonzero": lasso_nz,
    }


def compare_models_wilcoxon(results: dict, metric: str = "rmse") -> list[dict]:
    """Pairwise Wilcoxon signed-rank tests across outer CV folds with Bonferroni correction & KS D."""
    names = list(results.keys())
    n_pairs = len(names) * (len(names) - 1) // 2
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            sa = np.array(results[a]["summary"][metric]["folds"])
            sb = np.array(results[b]["summary"][metric]["folds"])
            diff = sa - sb
            d = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
            ks_d = float(stats.ks_2samp(sa, sb).statistic)
            p = float(stats.wilcoxon(sa, sb).pvalue) if not np.allclose(diff, 0.0) else 1.0
            rows.append({
                "model_a": a,
                "model_b": b,
                "mean_diff": float(diff.mean()),
                "cohen_d": d,
                "ks_stat": ks_d,
                "p_value": p,
                "p_bonferroni": min(1.0, p * n_pairs),
            })
    return rows


def inspect_top_predictors(
    X_dev: pd.DataFrame, y_dev: pd.Series, model_name: str, best_params: list[dict]
) -> dict:
    """Fit the winning regularized regression model on X_dev to inspect learned weights."""
    alphas = [p["clf__alpha"] for p in best_params if "clf__alpha" in p]
    chosen_alpha = float(np.median(alphas)) if alphas else 0.05

    if "Lasso" in model_name:
        clf = Lasso(alpha=chosen_alpha, max_iter=10000, random_state=RANDOM_STATE)
        chosen_l1_ratio = 1.0
    elif "ElasticNet" in model_name:
        ratios = [p["clf__l1_ratio"] for p in best_params if "clf__l1_ratio" in p]
        chosen_l1_ratio = float(pd.Series(ratios).mode().iloc[0]) if ratios else 0.5
        clf = ElasticNet(
            alpha=chosen_alpha, l1_ratio=chosen_l1_ratio, max_iter=10000, random_state=RANDOM_STATE
        )
    elif "Ridge" in model_name:
        clf = Ridge(alpha=chosen_alpha, random_state=RANDOM_STATE)
        chosen_l1_ratio = 0.0
    else:
        clf = LinearRegression()
        chosen_l1_ratio = 0.0

    pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(X_dev, y_dev)

    feat_names = get_preprocessed_feature_names(pipe.named_steps["prep"])
    coefs = pd.Series(pipe.named_steps["clf"].coef_, index=feat_names)

    return {
        "model_name": model_name,
        "chosen_alpha": chosen_alpha,
        "chosen_l1_ratio": chosen_l1_ratio,
        "n_total_features": len(coefs),
        "n_nonzero_features": int((coefs.abs() > 1e-6).sum()),
        "top_positive": [
            {"feature": k, "coef": float(v)}
            for k, v in coefs.sort_values(ascending=False).head(6).items()
        ],
        "top_negative": [
            {"feature": k, "coef": float(v)}
            for k, v in coefs.sort_values(ascending=True).head(6).items()
        ],
    }


def run_experiment_suite(
    X_dev: pd.DataFrame, y_dev: pd.Series, label: str
) -> dict:
    """Run full 10-fold nested CV, ablation, Wilcoxon, path, and inspection on X_dev."""
    print(f"\n=== SOFA Regression Suite: {label} ({X_dev.shape[1]} raw features) ===")
    results = evaluate_models_nested_cv(X_dev, y_dev)
    ablation = run_ablation_missing_flags(X_dev, y_dev)
    wilcoxon_rmse = compare_models_wilcoxon(results, metric="rmse")

    best_name = min(results, key=lambda k: results[k]["summary"]["rmse"]["mean"])
    inspection = inspect_top_predictors(
        X_dev, y_dev, best_name, results[best_name]["best_params_per_fold"]
    )
    reg_path = compute_regularization_path(X_dev, y_dev)

    print(f"\n--- Missing-Flag Ablation [{label}] (Ridge alpha=100, 10-fold CV) ---")
    for abl_label, vals in ablation.items():
        print(f"  {abl_label:<22s}: RMSE={vals['rmse']:.4f}, MAE={vals['mae']:.4f}, R2={vals['r2']:.4f}")

    print(f"\n--- Pairwise Wilcoxon Tests [{label}] (RMSE; negative diff = model_a lower error) ---")
    for row in wilcoxon_rmse:
        print(
            f"  {row['model_a']:<14} vs {row['model_b']:<14}: "
            f"diff={row['mean_diff']:+.4f}, d={row['cohen_d']:+.2f}, KS={row['ks_stat']:.2f}, "
            f"p={row['p_value']:.4f}, p_bonf={row['p_bonferroni']:.4f}"
        )

    print(
        f"\n--- Top Predictors of SOFA [{label}] ({inspection['model_name']}, "
        f"alpha={inspection['chosen_alpha']:.4g}, "
        f"{inspection['n_nonzero_features']}/{inspection['n_total_features']} active) ---"
    )
    print("  Higher SOFA (+):", [(x["feature"], round(x["coef"], 3)) for x in inspection["top_positive"]])
    print("  Lower  SOFA (-):", [(x["feature"], round(x["coef"], 3)) for x in inspection["top_negative"]])

    return {
        "n_raw_features": int(X_dev.shape[1]),
        "models": results,
        "ablation": ablation,
        "wilcoxon_rmse": wilcoxon_rmse,
        "best_model_inspection": inspection,
        "regularization_path": reg_path,
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    X_dev_full, X_test, y_dev, _ = load_regression_splits(
        exclude_sofa_defining=False, exclude_sofa_proxies=False
    )
    X_dev_nodef, _, y_dev_nodef, _ = load_regression_splits(
        exclude_sofa_defining=True, exclude_sofa_proxies=False
    )
    X_dev_strict, _, y_dev_strict, _ = load_regression_splits(
        exclude_sofa_defining=True, exclude_sofa_proxies=True
    )

    print(
        f"SOFA Linear Regression Nested CV (SAPS-I excluded) | "
        f"Dev n={len(X_dev_full):,} | Test n={len(X_test):,} [SEALED]"
    )

    suite_full = run_experiment_suite(X_dev_full, y_dev, "With SOFA-Defining Features (117 raw)")
    suite_nodef = run_experiment_suite(X_dev_nodef, y_dev_nodef, "Without SOFA-Defining Features (91 raw)")
    suite_strict = run_experiment_suite(X_dev_strict, y_dev_strict, "Strict No-SOFA-Defining & No-Proxy (68 raw)")

    # Cross-regime paired Wilcoxon comparing Best Lasso WITH vs WITHOUT SOFA-defining features
    f_with = np.array(suite_full["models"]["L1 (Lasso)"]["summary"]["rmse"]["folds"])
    f_nodef = np.array(suite_nodef["models"]["L1 (Lasso)"]["summary"]["rmse"]["folds"])
    f_strict = np.array(suite_strict["models"]["L1 (Lasso)"]["summary"]["rmse"]["folds"])
    cross_regime = {
        "with_vs_without_defining_lasso_rmse": {
            "mean_diff": float(np.mean(f_nodef - f_with)),
            "cohen_d": float(np.mean(f_nodef - f_with) / np.std(f_nodef - f_with, ddof=1)),
            "ks_stat": float(stats.ks_2samp(f_nodef, f_with).statistic),
            "p_value": float(stats.wilcoxon(f_nodef, f_with).pvalue),
        },
        "without_defining_vs_strict_lasso_rmse": {
            "mean_diff": float(np.mean(f_strict - f_nodef)),
            "cohen_d": float(np.mean(f_strict - f_nodef) / np.std(f_strict - f_nodef, ddof=1)),
            "ks_stat": float(stats.ks_2samp(f_strict, f_nodef).statistic),
            "p_value": float(stats.wilcoxon(f_strict, f_nodef).pvalue),
        },
    }

    out_path = RESULTS_DIR / "regression_results.json"
    out_path.write_text(
        json.dumps(
            {
                "target": "SOFA",
                "n_dev": int(len(X_dev_full)),
                "n_test_sealed": int(len(X_test)),
                "models": suite_full["models"],
                "ablation": suite_full["ablation"],
                "wilcoxon_rmse": suite_full["wilcoxon_rmse"],
                "best_model_inspection": suite_full["best_model_inspection"],
                "regularization_path": suite_full["regularization_path"],
                "sofa_leakage_comparison": {
                    "with_sofa_defining": suite_full,
                    "without_sofa_defining": suite_nodef,
                    "strict_no_proxies": suite_strict,
                    "cross_regime_wilcoxon": cross_regime,
                },
            },
            indent=2,
        )
    )
    print(f"\nSaved SOFA regression results (all 3 leakage regimes) to {out_path}")


if __name__ == "__main__":
    main()
