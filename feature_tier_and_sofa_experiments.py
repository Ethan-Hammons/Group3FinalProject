"""
Development-set feature-subset experiments for ICU in-hospital mortality
classification (`In-hospital_death`), strictly obeying the Golden Rule
(20% holdout test set n=720 remains completely sealed):

Experiment A — Classification With vs. Without the 6 SOFA-Defining Domains:
  Compares Linear SVM, RBF SVM, GBDT (HistGB), and Soft-Voting Ensemble across:
    1. All 117 Raw Features (baseline, excluding SOFA & SAPS-I)
    2. Without 26 Direct SOFA-Defining Features (91 raw: drops PaO2, FiO2,
       Platelets, Bilirubin, MAP/NIMAP, GCS, Creatinine, UrineOutputSum)
    3. Strict Indirect (68 raw: also drops 23 MechVent* & Sys/DiasABP* proxies)
    4. SOFA-Surrogate Lasso-Selected Markers (strictly inside each outer
       training fold, fits L1 Lasso predicting SOFA on non-definitional markers
       and classifies mortality using only the Lasso-selected SOFA correlates)

Experiment B — Cost & Invasiveness Tiered Classification:
  Reads feature ranks dynamically from `data/feature_cost_invasiveness.csv` and
  evaluates all 4 classifiers across cumulative tiers:
    - Rank <= 1: Non-Invasive Bedside Only (45 raw; zero blood draws / lines)
    - Rank <= 2: + Routine Venous Labs (BMP/CBC) (68 raw)
    - Rank <= 3: + Specialized Venous Assays (Lactate, etc.) (86 raw)
    - Rank <= 4: + Invasive Arterial Line, ABG & Mechanical Vent (117 raw)

Every subset uses the exact same `build_preprocessor()` pipeline and exact same
10-fold outer / 5-fold inner stratified CV splits (`random_state=42`).
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from preprocess import (
    SOFA_COL,
    SOFA_DEFINING_COLS,
    SOFA_PROXY_COLS,
    _load_base_splits,
    build_preprocessor,
    load_classification_splits,
)
from svm_classification import compute_classification_metrics


RANDOM_STATE = 42
RESULTS_DIR = Path("results")
RANK_CSV = Path("data/feature_cost_invasiveness.csv")


def _eval_svc_cfg(kernel: str, cfg: dict, inner_cached: list) -> tuple[float, dict]:
    with threadpool_limits(limits=1):
        aucs = []
        for Xt_tr, y_tr, Xt_va, y_va in inner_cached:
            clf = SVC(kernel=kernel, class_weight="balanced", random_state=RANDOM_STATE, **cfg)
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
                l2_regularization=5.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **cfg,
            )
            clf.fit(Xt_tr, y_tr)
            aucs.append(roc_auc_score(y_va, clf.predict_proba(Xt_va)[:, 1]))
        return float(np.mean(aucs)), cfg


def evaluate_subset_nested_cv(
    X_sub: pd.DataFrame,
    y_dev: pd.Series,
    label: str,
    y_sofa_for_selection: pd.Series | None = None,
) -> dict:
    """
    Run 10-fold outer / 5-fold inner stratified nested CV for Linear SVM,
    RBF SVM, GBDT (HistGB), and Soft-Voting Ensemble (RBF+GBDT) on a given
    feature subset `X_sub` using the shared `build_preprocessor()` pipeline.

    If `y_sofa_for_selection` is provided, fits an L1 Lasso (alpha=0.0061) on
    valid-SOFA patients strictly inside each outer training fold (never touching
    outer validation) to select only non-zero SOFA-correlated features before
    inner-CV tuning and fitting classifiers.
    """
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X_sub, y_dev))

    lin_grid = [{"C": c} for c in [1e-3, 1e-2, 1e-1, 1.0]]
    rbf_grid = [
        {"C": c, "gamma": g}
        for c, g in itertools.product([0.1, 1.0, 10.0], [1e-3, 3e-3, 1e-2])
    ]
    gbdt_grid = [
        {"learning_rate": lr, "max_iter": mi, "max_leaf_nodes": ml}
        for lr, mi, ml in itertools.product([0.03, 0.05], [100, 200], [7, 15])
    ]

    model_names = ["SVM (Linear)", "SVM (RBF)", "GBDT (HistGB)", "Ensemble (RBF+GBDT)"]
    fold_metrics = {m: [] for m in model_names}
    selected_dim_counts: list[int] = []
    total_dim_counts: list[int] = []

    print(f"  Evaluating [{label}] ({X_sub.shape[1]} raw cols)...", flush=True)

    for tr_idx, val_idx in outer_splits:
        X_tr, y_tr = X_sub.iloc[tr_idx], y_dev.iloc[tr_idx]
        X_val, y_val = X_sub.iloc[val_idx], y_dev.iloc[val_idx]

        # Fit outer preprocessor strictly on X_tr
        prep_out = build_preprocessor()
        Xt_tr_full = prep_out.fit_transform(X_tr)
        Xt_val_full = prep_out.transform(X_val)
        total_dim_counts.append(int(Xt_tr_full.shape[1]))

        # Optional strictly in-fold SOFA Lasso feature selection
        if y_sofa_for_selection is not None:
            sofa_tr = y_sofa_for_selection.iloc[tr_idx].values
            valid = sofa_tr >= 0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                lasso_sel = Lasso(alpha=0.0061054, max_iter=10000, random_state=RANDOM_STATE)
                lasso_sel.fit(Xt_tr_full[valid], sofa_tr[valid])
            keep_mask = np.abs(lasso_sel.coef_) > 1e-6
            if keep_mask.sum() < 5:
                keep_mask = np.ones(Xt_tr_full.shape[1], dtype=bool)
            selected_dim_counts.append(int(keep_mask.sum()))
        else:
            keep_mask = np.ones(Xt_tr_full.shape[1], dtype=bool)
            selected_dim_counts.append(int(Xt_tr_full.shape[1]))

        # Prepare strictly leakage-free inner CV folds
        inner_cached = []
        for itr, iva in inner_cv.split(X_tr, y_tr):
            p_in = build_preprocessor()
            Xt_itr = p_in.fit_transform(X_tr.iloc[itr])
            Xt_iva = p_in.transform(X_tr.iloc[iva])
            if y_sofa_for_selection is not None:
                s_in = y_sofa_for_selection.iloc[tr_idx].iloc[itr].values
                v_in = s_in >= 0
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    ls = Lasso(alpha=0.0061054, max_iter=10000, random_state=RANDOM_STATE)
                    ls.fit(Xt_itr[v_in], s_in[v_in])
                km_in = np.abs(ls.coef_) > 1e-6
                if km_in.sum() < 5:
                    km_in = np.ones(Xt_itr.shape[1], dtype=bool)
                Xt_itr = Xt_itr[:, km_in]
                Xt_iva = Xt_iva[:, km_in]
            inner_cached.append((Xt_itr, y_tr.iloc[itr].values, Xt_iva, y_tr.iloc[iva].values))

        Xt_tr = Xt_tr_full[:, keep_mask]
        Xt_val = Xt_val_full[:, keep_mask]

        # Inner CV tuning for Linear SVM, RBF SVM, and GBDT
        _, best_lin = max(
            Parallel(n_jobs=-1)(delayed(_eval_svc_cfg)("linear", c, inner_cached) for c in lin_grid),
            key=lambda x: x[0],
        )
        _, best_rbf = max(
            Parallel(n_jobs=-1)(delayed(_eval_svc_cfg)("rbf", c, inner_cached) for c in rbf_grid),
            key=lambda x: x[0],
        )
        _, best_gbdt = max(
            Parallel(n_jobs=-1)(delayed(_eval_gbdt_cfg)(c, inner_cached) for c in gbdt_grid),
            key=lambda x: x[0],
        )

        # Fit best outer models + Platt calibration strictly inside X_tr
        cal_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        lin_clf = SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE, **best_lin)
        lin_clf.fit(Xt_tr, y_tr)
        lin_cal = CalibratedClassifierCV(
            SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE, **best_lin),
            method="sigmoid",
            cv=cal_cv,
        ).fit(Xt_tr, y_tr)
        lin_probs = lin_cal.predict_proba(Xt_val)[:, 1]
        fold_metrics["SVM (Linear)"].append(
            compute_classification_metrics(
                y_val.values, lin_clf.predict(Xt_val), lin_clf.decision_function(Xt_val), probs=lin_probs
            )
        )

        rbf_clf = SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE, **best_rbf)
        rbf_clf.fit(Xt_tr, y_tr)
        rbf_cal = CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE, **best_rbf),
            method="sigmoid",
            cv=cal_cv,
        ).fit(Xt_tr, y_tr)
        rbf_probs = rbf_cal.predict_proba(Xt_val)[:, 1]
        fold_metrics["SVM (RBF)"].append(
            compute_classification_metrics(
                y_val.values, rbf_clf.predict(Xt_val), rbf_clf.decision_function(Xt_val), probs=rbf_probs
            )
        )

        gbdt_clf = HistGradientBoostingClassifier(
            class_weight="balanced",
            min_samples_leaf=30,
            max_features=0.8,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=RANDOM_STATE,
            **best_gbdt,
        )
        gbdt_clf.fit(Xt_tr, y_tr)
        gbdt_cal = CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                class_weight="balanced",
                min_samples_leaf=30,
                max_features=0.8,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
                **best_gbdt,
            ),
            method="sigmoid",
            cv=cal_cv,
        ).fit(Xt_tr, y_tr)
        gbdt_probs = gbdt_cal.predict_proba(Xt_val)[:, 1]
        fold_metrics["GBDT (HistGB)"].append(
            compute_classification_metrics(
                y_val.values, gbdt_clf.predict(Xt_val), gbdt_clf.predict_proba(Xt_val)[:, 1], probs=gbdt_probs
            )
        )

        # Soft-Voting Ensemble (RBF SVM + GBDT calibrated probabilities)
        ens_probs = 0.5 * (rbf_probs + gbdt_probs)
        # Use prior-informed balanced midpoint 0.25 (fixed, zero outer-fold tuning)
        ens_preds = (ens_probs >= 0.25).astype(int)
        fold_metrics["Ensemble (RBF+GBDT)"].append(
            compute_classification_metrics(y_val.values, ens_preds, ens_probs, probs=ens_probs)
        )

    summary = {}
    for m in model_names:
        keys = list(fold_metrics[m][0].keys())
        summary[m] = {
            k: {
                "mean": float(np.mean([r[k] for r in fold_metrics[m]])),
                "std": float(np.std([r[k] for r in fold_metrics[m]], ddof=1)),
                "folds": [float(r[k]) for r in fold_metrics[m]],
            }
            for k in keys
        }

    print(
        f"    -> Preproc dims: {np.mean(selected_dim_counts):.1f}/{np.mean(total_dim_counts):.0f} | "
        f"Linear AUC={summary['SVM (Linear)']['roc_auc']['mean']:.4f} | "
        f"RBF AUC={summary['SVM (RBF)']['roc_auc']['mean']:.4f} | "
        f"GBDT AUC={summary['GBDT (HistGB)']['roc_auc']['mean']:.4f} (PR={summary['GBDT (HistGB)']['pr_auc']['mean']:.4f}) | "
        f"Ens AUC={summary['Ensemble (RBF+GBDT)']['roc_auc']['mean']:.4f} (PR={summary['Ensemble (RBF+GBDT)']['pr_auc']['mean']:.4f})",
        flush=True,
    )

    return {
        "n_raw_features": int(X_sub.shape[1]),
        "preprocessed_features_mean": float(np.mean(selected_dim_counts)),
        "models": summary,
    }


def paired_wilcoxon(folds_a: list[float], folds_b: list[float]) -> dict:
    a, b = np.asarray(folds_a, dtype=float), np.asarray(folds_b, dtype=float)
    diff = a - b
    sd = float(np.std(diff, ddof=1))
    return {
        "mean_diff": float(np.mean(diff)),
        "cohen_d": float(np.mean(diff) / sd) if sd > 0 else 0.0,
        "ks_stat": float(stats.ks_2samp(a, b).statistic),
        "p_value": float(stats.wilcoxon(a, b).pvalue) if not np.allclose(diff, 0.0) else 1.0,
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rank_df = pd.read_csv(RANK_CSV)

    X_base_dev, _, _, _ = _load_base_splits()
    y_sofa_dev = X_base_dev[SOFA_COL].astype(float)
    X_dev, X_test, y_dev, _ = load_classification_splits(drop_severity_scores=True)

    print(
        f"=== Feature-Subset Classification Experiments (Dev Set Only) ===\n"
        f"Dev n={len(X_dev):,} ({X_dev.shape[1]} raw feats) | Test n={len(X_test):,} [SEALED]\n",
        flush=True,
    )

    # ---------------- EXPERIMENT A: With vs. Without SOFA-Defining Features ----------------
    print("--- Experiment A: Classification With vs. Without SOFA-Defining Features ---", flush=True)
    cols_all = list(X_dev.columns)
    cols_nodef = [c for c in cols_all if c not in SOFA_DEFINING_COLS]
    cols_strict = [c for c in cols_nodef if c not in SOFA_PROXY_COLS]

    exp_a = {
        "All 117 Raw Features": evaluate_subset_nested_cv(X_dev[cols_all], y_dev, "All 117 Raw Features"),
        "No SOFA-Defining (91 raw)": evaluate_subset_nested_cv(X_dev[cols_nodef], y_dev, "No SOFA-Defining (91 raw)"),
        "Strict Indirect (68 raw)": evaluate_subset_nested_cv(X_dev[cols_strict], y_dev, "Strict Indirect (68 raw)"),
        "SOFA-Lasso Selected Non-Def.": evaluate_subset_nested_cv(
            X_dev[cols_nodef],
            y_dev,
            "SOFA-Lasso Selected Non-Def.",
            y_sofa_for_selection=y_sofa_dev,
        ),
    }

    exp_a_tests = {}
    for m in ["SVM (Linear)", "SVM (RBF)", "GBDT (HistGB)", "Ensemble (RBF+GBDT)"]:
        exp_a_tests[m] = {
            "all_vs_no_sofa_def_roc_auc": paired_wilcoxon(
                exp_a["No SOFA-Defining (91 raw)"]["models"][m]["roc_auc"]["folds"],
                exp_a["All 117 Raw Features"]["models"][m]["roc_auc"]["folds"],
            ),
            "all_vs_no_sofa_def_pr_auc": paired_wilcoxon(
                exp_a["No SOFA-Defining (91 raw)"]["models"][m]["pr_auc"]["folds"],
                exp_a["All 117 Raw Features"]["models"][m]["pr_auc"]["folds"],
            ),
            "no_sofa_def_vs_lasso_selected_roc_auc": paired_wilcoxon(
                exp_a["SOFA-Lasso Selected Non-Def."]["models"][m]["roc_auc"]["folds"],
                exp_a["No SOFA-Defining (91 raw)"]["models"][m]["roc_auc"]["folds"],
            ),
        }

    # ---------------- EXPERIMENT B: Cost & Invasiveness Cumulative Tiers ----------------
    print("\n--- Experiment B: Cost & Invasiveness Tiered Classification ---", flush=True)
    exp_b = {}
    tier_specs = [
        (1, "Rank <= 1: Bedside Non-Invasive"),
        (2, "Rank <= 2: + Routine Venous Labs"),
        (3, "Rank <= 3: + Specialized Labs (Lactate)"),
        (4, "Rank <= 4: All 117 (+ Arterial/ABG/Vent)"),
    ]
    for max_r, tlabel in tier_specs:
        tier_cols = rank_df.loc[rank_df["rank"] <= max_r, "feature"].tolist()
        tier_cols = [c for c in cols_all if c in tier_cols]
        if max_r == 4:
            # Reuse identical All 117 Raw Features result (exact same columns & splits)
            exp_b[tlabel] = exp_a["All 117 Raw Features"]
            print(f"  Reusing [{tlabel}] ({len(tier_cols)} raw cols) from baseline.", flush=True)
        else:
            exp_b[tlabel] = evaluate_subset_nested_cv(X_dev[tier_cols], y_dev, tlabel)

    # Incremental Wilcoxon tests across tiers for GBDT and Ensemble
    tier_keys = [lbl for _, lbl in tier_specs]
    exp_b_tests = {}
    for m in ["SVM (RBF)", "GBDT (HistGB)", "Ensemble (RBF+GBDT)"]:
        exp_b_tests[m] = {
            "rank1_vs_rank2_roc_auc": paired_wilcoxon(
                exp_b[tier_keys[1]]["models"][m]["roc_auc"]["folds"],
                exp_b[tier_keys[0]]["models"][m]["roc_auc"]["folds"],
            ),
            "rank2_vs_rank3_roc_auc": paired_wilcoxon(
                exp_b[tier_keys[2]]["models"][m]["roc_auc"]["folds"],
                exp_b[tier_keys[1]]["models"][m]["roc_auc"]["folds"],
            ),
            "rank3_vs_rank4_roc_auc": paired_wilcoxon(
                exp_b[tier_keys[3]]["models"][m]["roc_auc"]["folds"],
                exp_b[tier_keys[2]]["models"][m]["roc_auc"]["folds"],
            ),
            "rank1_vs_rank4_roc_auc": paired_wilcoxon(
                exp_b[tier_keys[3]]["models"][m]["roc_auc"]["folds"],
                exp_b[tier_keys[0]]["models"][m]["roc_auc"]["folds"],
            ),
            "rank1_vs_rank4_pr_auc": paired_wilcoxon(
                exp_b[tier_keys[3]]["models"][m]["pr_auc"]["folds"],
                exp_b[tier_keys[0]]["models"][m]["pr_auc"]["folds"],
            ),
        }

    out_path = RESULTS_DIR / "feature_tier_and_sofa_results.json"
    out_path.write_text(
        json.dumps(
            {
                "n_dev": int(len(X_dev)),
                "n_test_sealed": int(len(X_test)),
                "rank_csv": str(RANK_CSV),
                "experiment_a_sofa_exclusion": exp_a,
                "experiment_a_wilcoxon": exp_a_tests,
                "experiment_b_cost_tiers": exp_b,
                "experiment_b_wilcoxon": exp_b_tests,
            },
            indent=2,
        )
    )
    print(f"\nSaved feature-subset & cost-tier results to {out_path}")


if __name__ == "__main__":
    main()
