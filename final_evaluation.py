"""
Once-Only Final Holdout Test Evaluation for Group 3 ICU Clinical Modeling.

Strictly obeys the Golden Rule:
  - Model families and primary selections were frozen beforehand strictly from
    10-fold outer / 5-fold inner nested CV on the 80% development set.
  - All preprocessing, inner 5-fold CV hyperparameter selection, Platt sigmoid
    calibration, and MCC-optimal threshold selection are fitted EXCLUSIVELY on
    the 80% development set (X_dev, y_dev).
  - The unified 20% holdout test set (n=689 regression; n=720 classification)
    is unsealed and evaluated ONCE here, with 1,000-resample bootstrap 95% CIs.

Outputs:
  - results/final_test_results.json
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from preprocess import (
    build_preprocessor,
    get_preprocessed_feature_names,
    load_classification_splits,
    load_regression_splits,
)
from regression import make_stratified_regression_folds
from svm_classification import (
    compute_classification_metrics,
    select_optimal_threshold_mcc,
)


RANDOM_STATE = 42
N_BOOTSTRAP = 1000
RESULTS_DIR = Path("results")
RANK_CSV = Path("data/feature_cost_invasiveness.csv")


def bootstrap_regression_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 1,000-resample 95% percentile bootstrap CIs."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = {"rmse": [], "mae": [], "r2": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        boots["rmse"].append(float(root_mean_squared_error(yt, yp)))
        boots["mae"].append(float(mean_absolute_error(yt, yp)))
        boots["r2"].append(float(r2_score(yt, yp)))

    point = {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
    out = {}
    for k, val in point.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        out[k] = {"point": val, "ci_low": float(lo), "ci_high": float(hi)}
    return out


def bootstrap_classification_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 1,000-resample 95% percentile bootstrap CIs."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = compute_classification_metrics(y_true, y_pred, probs, probs=probs)
    boots: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_classification_metrics(yt, y_pred[idx], probs[idx], probs=probs[idx])
        for k, v in m.items():
            boots[k].append(float(v))

    out = {}
    for k, val in point.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        out[k] = {"point": float(val), "ci_low": float(lo), "ci_high": float(hi)}
    return out


def evaluate_lasso_regime(
    label: str,
    exclude_sofa_defining: bool,
    exclude_sofa_proxies: bool,
    save_predictions: bool = False,
) -> dict:
    """Tune L1 (Lasso) via 5-fold stratified CV strictly on X_dev; test once on X_test."""
    X_dev, X_test, y_dev, y_test = load_regression_splits(
        exclude_sofa_defining=exclude_sofa_defining,
        exclude_sofa_proxies=exclude_sofa_proxies,
    )
    inner_splits = make_stratified_regression_folds(y_dev, n_splits=5)

    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", Lasso(max_iter=10000, random_state=RANDOM_STATE)),
        ]
    )
    search = GridSearchCV(
        pipe,
        param_grid={"clf__alpha": np.logspace(-4, 1, 15)},
        scoring="neg_root_mean_squared_error",
        cv=inner_splits,
        n_jobs=-1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X_dev, y_dev)

    best_pipe = search.best_estimator_
    feat_names = get_preprocessed_feature_names(best_pipe.named_steps["prep"])
    coefs = np.ravel(best_pipe.named_steps["clf"].coef_)
    n_active = int(np.sum(np.abs(coefs) > 1e-6))

    # Once-only holdout evaluation
    y_pred_test = best_pipe.predict(X_test)
    metrics_ci = bootstrap_regression_ci(y_test.values, y_pred_test)

    print(
        f"  [{label}] alpha={search.best_params_['clf__alpha']:.5g} | "
        f"Active={n_active}/{len(feat_names)} | "
        f"RMSE={metrics_ci['rmse']['point']:.4f} ({metrics_ci['rmse']['ci_low']:.4f}-{metrics_ci['rmse']['ci_high']:.4f}) | "
        f"MAE={metrics_ci['mae']['point']:.4f} | "
        f"R2={metrics_ci['r2']['point']:.4f} ({metrics_ci['r2']['ci_low']:.4f}-{metrics_ci['r2']['ci_high']:.4f})",
        flush=True,
    )

    out = {
        "regime": label,
        "n_dev": int(len(X_dev)),
        "n_test": int(len(X_test)),
        "n_raw_features": int(X_dev.shape[1]),
        "n_preprocessed_features": int(len(feat_names)),
        "n_active_features": n_active,
        "chosen_alpha": float(search.best_params_["clf__alpha"]),
        "dev_inner_cv_rmse": float(-search.best_score_),
        "metrics": metrics_ci,
    }
    if save_predictions:
        out["y_test"] = [float(v) for v in y_test.values]
        out["y_pred"] = [float(v) for v in y_pred_test]
    return out


def _eval_rbf_cfg(cfg: dict, inner_cached: list) -> tuple[float, dict]:
    with threadpool_limits(limits=1):
        aucs = []
        for Xt_tr, y_tr, Xt_va, y_va in inner_cached:
            clf = SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                **cfg,
            )
            clf.fit(Xt_tr, y_tr)
            aucs.append(roc_auc_score(y_va, clf.decision_function(Xt_va)))
        return float(np.mean(aucs)), cfg


def _eval_gbdt_cfg(cfg: dict, inner_cached: list) -> tuple[float, dict]:
    with threadpool_limits(limits=1):
        aucs = []
        for Xt_tr, y_tr, Xt_va, y_va in inner_cached:
            clf = HistGradientBoostingClassifier(
                class_weight="balanced",
                min_samples_leaf=30,
                max_features=0.8,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **cfg,
            )
            clf.fit(Xt_tr, y_tr)
            aucs.append(roc_auc_score(y_va, clf.predict_proba(Xt_va)[:, 1]))
        return float(np.mean(aucs)), cfg


def fit_and_evaluate_classification_suite(
    X_dev: pd.DataFrame,
    X_test: pd.DataFrame,
    y_dev: pd.Series,
    y_test: pd.Series,
    suite_label: str,
    save_test_arrays: bool = False,
) -> dict:
    """
    Fit RBF SVM, GBDT (HistGB), and Soft-Voting Ensemble (RBF+GBDT) strictly on
    (X_dev, y_dev):
      1. 5-fold stratified inner CV (with preprocessor fitted inside each inner
         fold) selects optimal hyperparameters maximizing ROC-AUC.
      2. 5-fold Platt sigmoid calibration (`CalibratedClassifierCV`) is fitted
         strictly on X_dev.
      3. Zero-leakage OOF calibrated probabilities on X_dev select the
         MCC-optimal probability threshold for each model and the ensemble.
      4. Final calibrated models are evaluated ONCE on (X_test, y_test) with
         1,000-resample bootstrap 95% CIs.
    """
    print(f"\n--- Fitting Classification Suite [{suite_label}] ({X_dev.shape[1]} raw features) ---", flush=True)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_splits = list(inner_cv.split(X_dev, y_dev))

    # Precompute strictly leakage-free inner folds ONCE
    inner_cached = []
    for itr, iva in inner_splits:
        p_in = build_preprocessor()
        Xt_itr = p_in.fit_transform(X_dev.iloc[itr])
        Xt_iva = p_in.transform(X_dev.iloc[iva])
        inner_cached.append((Xt_itr, y_dev.iloc[itr].values, Xt_iva, y_dev.iloc[iva].values))

    # 1. Hyperparameter grids (exact match to svm_classification.py & gbdt_classification.py)
    rbf_grid = [
        {"C": c, "gamma": g}
        for c, g in itertools.product([0.1, 1.0, 10.0, 100.0], [1e-4, 1e-3, 3e-3, 1e-2, 1e-1])
    ]
    gbdt_grid = [
        {
            "learning_rate": lr,
            "max_iter": mi,
            "max_leaf_nodes": ml,
            "l2_regularization": l2,
        }
        for lr, mi, ml, l2 in itertools.product(
            [0.03, 0.05, 0.1], [100, 200], [7, 15, 31], [0.1, 5.0]
        )
    ]

    best_rbf_auc, best_rbf_cfg = max(
        Parallel(n_jobs=-1)(delayed(_eval_rbf_cfg)(c, inner_cached) for c in rbf_grid),
        key=lambda x: x[0],
    )
    best_gbdt_auc, best_gbdt_cfg = max(
        Parallel(n_jobs=-1)(delayed(_eval_gbdt_cfg)(c, inner_cached) for c in gbdt_grid),
        key=lambda x: x[0],
    )
    print(f"  Inner 5-fold CV best RBF SVM : {best_rbf_cfg} (dev inner AUC={best_rbf_auc:.4f})", flush=True)
    print(f"  Inner 5-fold CV best GBDT    : {best_gbdt_cfg} (dev inner AUC={best_gbdt_auc:.4f})", flush=True)

    # Check preprocessed feature count on full X_dev
    prep_check = build_preprocessor()
    n_preproc = int(prep_check.fit_transform(X_dev).shape[1])

    # 2. Compute zero-leakage dev OOF calibrated probabilities strictly inside X_dev
    #    for MCC-optimal threshold selection
    dev_oof_rbf_raw = np.zeros(len(y_dev), dtype=float)
    dev_oof_gbdt_raw = np.zeros(len(y_dev), dtype=float)
    for (_, iva), (Xt_itr, y_itr, Xt_iva, _) in zip(inner_splits, inner_cached):
        rbf_in = SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            **best_rbf_cfg,
        ).fit(Xt_itr, y_itr)
        dev_oof_rbf_raw[iva] = rbf_in.decision_function(Xt_iva)

        gbdt_in = HistGradientBoostingClassifier(
            class_weight="balanced",
            min_samples_leaf=30,
            max_features=0.8,
            early_stopping=False,
            random_state=RANDOM_STATE,
            **best_gbdt_cfg,
        ).fit(Xt_itr, y_itr)
        dev_oof_gbdt_raw[iva] = gbdt_in.predict_proba(Xt_iva)[:, 1]

    # Out-of-fold 1D Platt sigmoid calibration strictly inside X_dev
    rbf_oof_cal = np.zeros(len(y_dev), dtype=float)
    gbdt_oof_cal = np.zeros(len(y_dev), dtype=float)
    gbdt_logits = logit(np.clip(dev_oof_gbdt_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    rbf_scores_2d = dev_oof_rbf_raw.reshape(-1, 1)
    for itr, iva in inner_splits:
        lr_r = LogisticRegression(C=1e6, solver="lbfgs").fit(rbf_scores_2d[itr], y_dev.iloc[itr].values)
        rbf_oof_cal[iva] = lr_r.predict_proba(rbf_scores_2d[iva])[:, 1]

        lr_g = LogisticRegression(C=1e6, solver="lbfgs").fit(gbdt_logits[itr], y_dev.iloc[itr].values)
        gbdt_oof_cal[iva] = lr_g.predict_proba(gbdt_logits[iva])[:, 1]

    ens_oof_cal = 0.5 * (rbf_oof_cal + gbdt_oof_cal)

    thr_rbf = select_optimal_threshold_mcc(y_dev.values, rbf_oof_cal)
    thr_gbdt = select_optimal_threshold_mcc(y_dev.values, gbdt_oof_cal)
    thr_ens = select_optimal_threshold_mcc(y_dev.values, ens_oof_cal)
    print(
        f"  Dev-OOF MCC thresholds       : RBF={thr_rbf:.2f}, GBDT={thr_gbdt:.2f}, Ensemble={thr_ens:.2f}",
        flush=True,
    )

    # 3. Fit final calibrated pipelines on full (X_dev, y_dev)
    rbf_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    **best_rbf_cfg,
                ),
            ),
        ]
    )
    gbdt_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    min_samples_leaf=30,
                    max_features=0.8,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                    **best_gbdt_cfg,
                ),
            ),
        ]
    )

    cal_rbf = CalibratedClassifierCV(rbf_pipe, method="sigmoid", cv=inner_cv).fit(X_dev, y_dev)
    cal_gbdt = CalibratedClassifierCV(gbdt_pipe, method="sigmoid", cv=inner_cv).fit(X_dev, y_dev)

    # Also fit one uncalibrated GBDT strictly on X_dev to log raw vs. calibrated Brier on test
    raw_gbdt_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    min_samples_leaf=30,
                    max_features=0.8,
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                    **best_gbdt_cfg,
                ),
            ),
        ]
    ).fit(X_dev, y_dev)

    # 4. ONCE-ONLY evaluation on sealed holdout X_test
    p_rbf_test = cal_rbf.predict_proba(X_test)[:, 1]
    p_gbdt_test = cal_gbdt.predict_proba(X_test)[:, 1]
    p_gbdt_raw_test = raw_gbdt_pipe.predict_proba(X_test)[:, 1]
    p_ens_test = 0.5 * (p_rbf_test + p_gbdt_test)

    pred_rbf_test = (p_rbf_test >= thr_rbf).astype(int)
    pred_gbdt_test = (p_gbdt_test >= thr_gbdt).astype(int)
    pred_ens_test = (p_ens_test >= thr_ens).astype(int)

    def pack_model(name: str, probs: np.ndarray, preds: np.ndarray, thr: float, extra: dict) -> dict:
        tn, fp, fn, tp = confusion_matrix(y_test.values, preds, labels=[0, 1]).ravel()
        m_ci = bootstrap_classification_ci(y_test.values, preds, probs)
        print(
            f"  [TEST {name:<22}] "
            f"ROC-AUC={m_ci['roc_auc']['point']:.4f} ({m_ci['roc_auc']['ci_low']:.4f}-{m_ci['roc_auc']['ci_high']:.4f}) | "
            f"PR-AUC={m_ci['pr_auc']['point']:.4f} ({m_ci['pr_auc']['ci_low']:.4f}-{m_ci['pr_auc']['ci_high']:.4f}) | "
            f"MCC={m_ci['mcc']['point']:.4f} | F1={m_ci['f1']['point']:.4f} | "
            f"Sens={m_ci['sensitivity']['point']:.3f} Spec={m_ci['specificity']['point']:.3f} | "
            f"Brier={m_ci['brier']['point']:.4f} | CM=[TN={tn}, FP={fp}, FN={fn}, TP={tp}]",
            flush=True,
        )
        res = {
            "threshold_from_dev_oof": float(thr),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "metrics": m_ci,
            **extra,
        }
        if save_test_arrays:
            res["test_probs"] = [float(x) for x in probs]
            res["test_preds"] = [int(x) for x in preds]
        return res

    models_out = {
        "SVM (RBF)": pack_model(
            "SVM (RBF)",
            p_rbf_test,
            pred_rbf_test,
            thr_rbf,
            {"best_params": best_rbf_cfg, "dev_inner_cv_auc": float(best_rbf_auc)},
        ),
        "GBDT (HistGB)": pack_model(
            "GBDT (HistGB)",
            p_gbdt_test,
            pred_gbdt_test,
            thr_gbdt,
            {
                "best_params": best_gbdt_cfg,
                "dev_inner_cv_auc": float(best_gbdt_auc),
                "raw_uncalibrated_brier": float(brier_score_loss(y_test.values, p_gbdt_raw_test)),
            },
        ),
        "Ensemble (RBF+GBDT)": pack_model(
            "Ensemble (RBF+GBDT)",
            p_ens_test,
            pred_ens_test,
            thr_ens,
            {"components": ["SVM (RBF)", "GBDT (HistGB)"], "weights": [0.5, 0.5]},
        ),
    }

    suite_out = {
        "suite": suite_label,
        "n_dev": int(len(X_dev)),
        "n_test": int(len(X_test)),
        "test_positive_count": int(y_test.sum()),
        "test_positive_rate": float(y_test.mean()),
        "n_raw_features": int(X_dev.shape[1]),
        "n_preprocessed_features": n_preproc,
        "models": models_out,
    }
    if save_test_arrays:
        suite_out["y_test"] = [int(v) for v in y_test.values]
    return suite_out


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    print("=== ONCE-ONLY FINAL HOLDOUT TEST EVALUATION ===", flush=True)
    print("All model selections frozen beforehand from 10-fold nested CV on 80% dev set.\n", flush=True)

    # ---------------- TASK 1: SOFA REGRESSION ----------------
    print("=== Task 1: SOFA Regression (L1 Lasso, n_dev=2,775, n_test=689) ===", flush=True)
    reg_primary = evaluate_lasso_regime(
        "Without SOFA-Defining (Primary, 91 raw)",
        exclude_sofa_defining=True,
        exclude_sofa_proxies=False,
        save_predictions=True,
    )
    reg_strict = evaluate_lasso_regime(
        "Strict Indirect (Reference, 68 raw)",
        exclude_sofa_defining=True,
        exclude_sofa_proxies=True,
        save_predictions=False,
    )
    reg_with_def = evaluate_lasso_regime(
        "With SOFA-Defining (Reference, 117 raw)",
        exclude_sofa_defining=False,
        exclude_sofa_proxies=False,
        save_predictions=False,
    )

    # ---------------- TASK 2: MORTALITY CLASSIFICATION ----------------
    print("\n=== Task 2: In-Hospital Mortality Classification (n_dev=2,880, n_test=720) ===", flush=True)
    X_clf_dev, X_clf_test, y_clf_dev, y_clf_test = load_classification_splits(drop_severity_scores=True)

    clf_all117 = fit_and_evaluate_classification_suite(
        X_clf_dev,
        X_clf_test,
        y_clf_dev,
        y_clf_test,
        suite_label="All 117 Raw Features (Primary)",
        save_test_arrays=True,
    )

    # Deployment comparison: Rank <= 3 (Non-Invasive + Routine/Specialized Venous, 0 arterial/ABG/vent)
    rank_df = pd.read_csv(RANK_CSV)
    rank3_set = set(rank_df.loc[rank_df["rank"] <= 3, "feature"].tolist())
    rank3_cols = [c for c in X_clf_dev.columns if c in rank3_set]

    clf_rank3 = fit_and_evaluate_classification_suite(
        X_clf_dev[rank3_cols],
        X_clf_test[rank3_cols],
        y_clf_dev,
        y_clf_test,
        suite_label="Rank <= 3 Non-Invasive + Venous (Deployment Comparison)",
        save_test_arrays=True,
    )

    out = {
        "protocol": {
            "golden_rule_enforced": True,
            "once_only_holdout_evaluation": True,
            "n_bootstrap_resamples": N_BOOTSTRAP,
            "random_state": RANDOM_STATE,
            "primary_regression_selection": "L1 (Lasso) Without SOFA-Defining Features (91 raw)",
            "primary_classification_selection": "Calibrated Soft-Voting Ensemble (RBF SVM + GBDT), All 117 Raw Features",
        },
        "task1_sofa_regression": {
            "primary_without_sofa_defining": reg_primary,
            "reference_strict_indirect": reg_strict,
            "reference_with_sofa_defining": reg_with_def,
        },
        "task2_mortality_classification": {
            "primary_all_117_features": clf_all117,
            "deployment_comparison_rank_le_3": clf_rank3,
        },
    }

    out_path = RESULTS_DIR / "final_test_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved once-only holdout test results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
