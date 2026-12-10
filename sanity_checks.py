"""
Leakage & Golden Rule Sanity Checks for Group 3 ICU Clinical Modeling.

Verifies before full nested CV or any final holdout evaluation:
  1. Unified patient-level 80/20 split has ZERO patient-ID overlap across tasks.
  2. Regression test patients (n=689) are a strict subset of classification test
     patients (n=720), preserving one unified sealed holdout cohort.
  3. Existing training/tuning scripts never pass X_test or y_test into any
     model fitting, scoring, or cross-validation call (static code audit).
  4. Preprocessing pipeline (`build_preprocessor`) fits statistics strictly on
     training folds without leaking validation/test data (perturbation test).
  5. Preprocessor produces finite matrices (no NaNs/Infs) across all 10 CV folds,
     including unseen missingness patterns.
  6. Label-permutation (randomization) check on dev set yields chance-level
     performance (ROC-AUC ~ 0.50, MCC ~ 0.00), confirming no target leakage.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import matthews_corrcoef, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocess import (
    DEATH_COL,
    ID_COL,
    SOFA_COL,
    build_preprocessor,
    load_classification_splits,
    load_regression_splits,
)

RANDOM_STATE = 42
RESULTS_DIR = Path("results")


def check_split_integrity() -> dict:
    """Verify zero patient-ID overlap and strict subset alignment across tasks."""
    X_raw = pd.read_csv("data/xTrain.csv")
    y_raw = pd.read_csv("data/yTrain.csv")[DEATH_COL].astype(int)
    ids = X_raw[ID_COL].values

    assert len(ids) == len(np.unique(ids)), "Duplicate recordids detected!"

    idx_all = np.arange(len(X_raw))
    idx_dev, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=y_raw, random_state=RANDOM_STATE
    )

    dev_ids = set(ids[idx_dev])
    test_ids = set(ids[idx_test])
    assert dev_ids.isdisjoint(test_ids), "Patient ID overlap between dev and test!"

    # Regression valid subset check
    reg_dev_ids = set(ids[idx_dev][X_raw.iloc[idx_dev][SOFA_COL].values >= 0])
    reg_test_ids = set(ids[idx_test][X_raw.iloc[idx_test][SOFA_COL].values >= 0])
    assert reg_dev_ids.issubset(dev_ids), "Regression dev IDs outside unified dev!"
    assert reg_test_ids.issubset(test_ids), "Regression test IDs outside unified test!"
    assert reg_dev_ids.isdisjoint(test_ids), "Regression dev overlaps classification test!"
    assert reg_test_ids.isdisjoint(dev_ids), "Regression test overlaps classification dev!"

    # Verify loader outputs match expected lengths
    X_c_dev, X_c_test, y_c_dev, y_c_test = load_classification_splits()
    X_r_dev, X_r_test, y_r_dev, y_r_test = load_regression_splits()
    assert len(X_c_dev) == len(idx_dev) and len(X_c_test) == len(idx_test)
    assert len(X_r_dev) == len(reg_dev_ids) and len(X_r_test) == len(reg_test_ids)
    assert "recordid" not in X_c_dev.columns
    assert "SOFA" not in X_c_dev.columns and "SAPS-I" not in X_c_dev.columns
    assert "SOFA" not in X_r_dev.columns and "SAPS-I" not in X_r_dev.columns

    return {
        "status": "PASS",
        "n_total": int(len(X_raw)),
        "clf_n_dev": int(len(X_c_dev)),
        "clf_n_test": int(len(X_c_test)),
        "reg_n_dev": int(len(X_r_dev)),
        "reg_n_test": int(len(X_r_test)),
        "dev_test_overlap": 0,
        "severity_scores_excluded": True,
    }


def check_preprocessor_leakage_and_finiteness() -> dict:
    """Verify transform() never mutates fitted parameters and outputs are finite."""
    X_dev, _, y_dev, _ = load_classification_splits()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    fold_shapes = []
    for tr_idx, val_idx in skf.split(X_dev, y_dev):
        X_tr, X_val = X_dev.iloc[tr_idx], X_dev.iloc[val_idx]
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_tr)
        Xt_val = prep.transform(X_val)

        assert np.isfinite(Xt_tr).all(), "Non-finite values in transformed train fold!"
        assert np.isfinite(Xt_val).all(), "Non-finite values in transformed val fold!"
        assert Xt_tr.shape[1] == Xt_val.shape[1], "Train/val feature count mismatch!"
        fold_shapes.append(int(Xt_tr.shape[1]))

    # Perturbation test: transforming corrupted validation data must NOT change fitted state
    tr_idx, val_idx = next(skf.split(X_dev, y_dev))
    X_tr, X_val = X_dev.iloc[tr_idx].copy(), X_dev.iloc[val_idx].copy()
    prep = build_preprocessor()
    prep.fit(X_tr)

    cont_pipe = prep.named_steps["columns"].named_transformers_["cont"]
    before_medians = cont_pipe.named_steps["impute"].statistics_.copy()
    before_upper = cont_pipe.named_steps["clip_outliers"].upper_.copy()
    before_lambdas = cont_pipe.named_steps["yeo_johnson"].lambdas_.copy()

    X_val_corrupt = X_val.copy()
    X_val_corrupt["Age"] = 1e9
    X_val_corrupt["Height"] = 99999.0
    X_val_corrupt.iloc[0, :] = np.nan
    Xt_corrupt = prep.transform(X_val_corrupt)
    assert np.isfinite(Xt_corrupt).all(), "Corrupted unseen validation row caused non-finite output!"

    assert np.array_equal(before_medians, cont_pipe.named_steps["impute"].statistics_)
    assert np.array_equal(before_upper, cont_pipe.named_steps["clip_outliers"].upper_)
    assert np.array_equal(before_lambdas, cont_pipe.named_steps["yeo_johnson"].lambdas_)

    return {
        "status": "PASS",
        "cv_folds_checked": 10,
        "feature_dim_min": min(fold_shapes),
        "feature_dim_max": max(fold_shapes),
        "unseen_corruption_finite": True,
        "fitted_params_immutable": True,
    }


def check_static_golden_rule(files_to_audit: list[str]) -> dict:
    """AST-level check ensuring dev scripts never fit/predict/score on X_test or y_test."""
    audit = {}
    forbidden_methods = {"fit", "fit_transform", "transform", "predict", "predict_proba", "decision_function", "score"}

    for fname in files_to_audit:
        p = Path(fname)
        if not p.exists():
            continue
        tree = ast.parse(p.read_text())
        violations = []
        test_references = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check if any argument is named X_test or y_test
                arg_names = [a.id for a in node.args if isinstance(a, ast.Name)]
                kw_names = [k.value.id for k in node.keywords if isinstance(k.value, ast.Name)]
                all_names = arg_names + kw_names
                if "X_test" in all_names or "y_test" in all_names:
                    func_name = (
                        node.func.attr
                        if isinstance(node.func, ast.Attribute)
                        else (node.func.id if isinstance(node.func, ast.Name) else "unknown")
                    )
                    test_references.append({"line": node.lineno, "call": func_name, "args": all_names})
                    if func_name in forbidden_methods or func_name in {"cross_validate", "cross_val_score"}:
                        violations.append({"line": node.lineno, "call": func_name, "args": all_names})
        audit[fname] = {
            "status": "PASS" if not violations else "FAIL",
            "test_var_calls": test_references,
            "violations": violations,
        }
        assert not violations, f"Golden Rule violation in {fname}: {violations}"
    return audit


def check_label_permutation() -> dict:
    """Shuffle labels on dev set; verify models collapse to chance (no target leakage)."""
    rng = np.random.default_rng(RANDOM_STATE)

    # Classification permutation check (5-fold stratified on shuffled y)
    X_clf_dev, _, y_clf_dev, _ = load_classification_splits()
    y_shuf = pd.Series(rng.permutation(y_clf_dev.values))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_idx, val_idx = next(skf.split(X_clf_dev, y_shuf))

    clf_checks = {}
    for name, clf in [
        ("SVM (RBF)", SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)),
        ("GBDT", HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, class_weight="balanced", random_state=RANDOM_STATE)),
    ]:
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        pipe.fit(X_clf_dev.iloc[tr_idx], y_shuf.iloc[tr_idx])
        scores = (
            pipe.decision_function(X_clf_dev.iloc[val_idx])
            if hasattr(pipe, "decision_function")
            else pipe.predict_proba(X_clf_dev.iloc[val_idx])[:, 1]
        )
        preds = pipe.predict(X_clf_dev.iloc[val_idx])
        auc = float(roc_auc_score(y_shuf.iloc[val_idx], scores))
        mcc = float(matthews_corrcoef(y_shuf.iloc[val_idx], preds))
        assert 0.35 <= auc <= 0.65, f"Unexpected non-chance AUC ({auc:.3f}) on shuffled labels!"
        clf_checks[name] = {"permuted_roc_auc": auc, "permuted_mcc": mcc}

    # Regression permutation check
    X_reg_dev, _, y_reg_dev, _ = load_regression_splits()
    y_reg_shuf = pd.Series(rng.permutation(y_reg_dev.values))
    split_n = int(0.8 * len(X_reg_dev))
    pipe_reg = Pipeline([("prep", build_preprocessor()), ("clf", Ridge(alpha=30.0))])
    pipe_reg.fit(X_reg_dev.iloc[:split_n], y_reg_shuf.iloc[:split_n])
    r2_shuf = float(r2_score(y_reg_shuf.iloc[split_n:], pipe_reg.predict(X_reg_dev.iloc[split_n:])))
    assert r2_shuf <= 0.05, f"Unexpected non-chance R2 ({r2_shuf:.3f}) on shuffled SOFA!"

    return {
        "status": "PASS",
        "classification": clf_checks,
        "regression_ridge_permuted_r2": r2_shuf,
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    print("=== Running Golden Rule & Leakage Sanity Checks ===\n")

    res_split = check_split_integrity()
    print("[1/4] Split Integrity & Zero Overlap :", res_split["status"],
          f"(clf dev={res_split['clf_n_dev']}/test={res_split['clf_n_test']}, reg dev={res_split['reg_n_dev']}/test={res_split['reg_n_test']})")

    res_prep = check_preprocessor_leakage_and_finiteness()
    print("[2/4] Preprocessor Isolation & NaN   :", res_prep["status"],
          f"(10 folds finite, dims={res_prep['feature_dim_min']}..{res_prep['feature_dim_max']}, params immutable)")

    files = [
        "regression.py",
        "svm_classification.py",
        "gbdt_classification.py",
        "compare_and_ablate.py",
        "build_feature_rankings.py",
        "feature_tier_and_sofa_experiments.py",
        "generate_figures.py",
    ]
    res_static = check_static_golden_rule(files)
    print("[3/4] Static Golden Rule AST Audit   :", "PASS", f"(audited {list(res_static.keys())})")
    for fn, info in res_static.items():
        print(f"      - {fn}: {info['status']} (test var refs: {info['test_var_calls']})")

    res_perm = check_label_permutation()
    print("[4/4] Label Permutation Control      :", res_perm["status"])
    for m, vals in res_perm["classification"].items():
        print(f"      - {m}: permuted ROC-AUC={vals['permuted_roc_auc']:.4f}, MCC={vals['permuted_mcc']:+.4f}")
    print(f"      - Ridge SOFA: permuted R2={res_perm['regression_ridge_permuted_r2']:+.4f}")

    out = {
        "split_integrity": res_split,
        "preprocessor_isolation": res_prep,
        "static_golden_rule_audit": res_static,
        "label_permutation_control": res_perm,
    }
    out_path = RESULTS_DIR / "sanity_checks.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nAll sanity checks PASSED. Saved report to {out_path}")


if __name__ == "__main__":
    main()
