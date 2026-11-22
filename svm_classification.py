"""
Support Vector Machine (SVM) classifier groundwork for ICU in-hospital
mortality prediction (`In-hospital_death`), excluding composite severity
scores (SOFA, SAPS-I) so the classifier learns directly from raw vitals,
labs, and demographics using the same preprocessing pipeline as `regression.py`.

Default mode runs a fast single-fold pipeline verification smoke test on the
development set (leaving the 20% test set sealed). Pass `--run-cv` to run
full 10-fold outer / 5-fold inner nested stratified CV for the Final Report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocess import build_preprocessor, load_classification_splits


RANDOM_STATE = 42
RESULTS_DIR = Path("results")

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "mcc": make_scorer(matthews_corrcoef),
    "balanced_acc": "balanced_accuracy",
    "f1": "f1",
    "accuracy": "accuracy",
}


def build_svm_models() -> dict[str, tuple[SVC, dict]]:
    """Define Linear and RBF SVM classifiers and tuning grids."""
    return {
        "SVM (Linear)": (
            SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
            {
                "clf__C": [0.1, 1.0, 10.0, 100.0],
                "clf__gamma": ["scale", 1e-3, 1e-2, 1e-1],
            },
        ),
    }


def run_smoke_test(X_dev, y_dev) -> dict:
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
        out[name] = {
            "status": "verified",
            "n_support_vectors": int(len(pipe.named_steps["clf"].support_)),
            "param_grid": grid,
            "smoke_roc_auc": float(roc_auc_score(y_val, scores)),
            "smoke_pr_auc": float(average_precision_score(y_val, scores)),
            "smoke_mcc": float(matthews_corrcoef(y_val, preds)),
            "smoke_bal_acc": float(balanced_accuracy_score(y_val, preds)),
            "smoke_f1": float(f1_score(y_val, preds)),
        }
        print(
            f"  {name:<14}: verified ({out[name]['n_support_vectors']} support vectors) | "
            f"1-fold smoke ROC-AUC={out[name]['smoke_roc_auc']:.4f}, "
            f"PR-AUC={out[name]['smoke_pr_auc']:.4f}, MCC={out[name]['smoke_mcc']:.4f}"
        )
    return out


def run_nested_cv(X_dev, y_dev) -> dict:
    """Run full 10-fold outer / 5-fold inner Stratified Nested CV for SVMs."""
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, (clf, param_grid) in build_svm_models().items():
        print(f"Running 10-fold nested CV for {name}...")
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        search = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=inner_cv, n_jobs=-1)
        cv_out = cross_validate(
            search, X_dev, y_dev, cv=outer_cv, scoring=SCORING, n_jobs=1
        )
        results[name] = {
            metric: {
                "mean": float(np.mean(cv_out[f"test_{metric}"])),
                "std": float(np.std(cv_out[f"test_{metric}"], ddof=1)),
                "folds": [float(s) for s in cv_out[f"test_{metric}"]],
            }
            for metric in SCORING
        }
        print(
            f"  ROC-AUC: {results[name]['roc_auc']['mean']:.4f} +/- {results[name]['roc_auc']['std']:.4f} | "
            f"PR-AUC: {results[name]['pr_auc']['mean']:.4f} | "
            f"MCC: {results[name]['mcc']['mean']:.4f}"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="SVM classifier groundwork and nested CV.")
    parser.add_argument(
        "--run-cv",
        action="store_true",
        help="Run full 10-fold nested CV (otherwise runs fast pipeline smoke test).",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    X_dev, X_test, y_dev, _ = load_classification_splits(drop_severity_scores=True)
    print(
        f"SVM Groundwork (In-hospital_death, SOFA & SAPS-I excluded) | "
        f"Dev n={len(X_dev):,} ({X_dev.shape[1]} raw feats) | Test n={len(X_test):,} [SEALED]\n"
    )

    smoke = run_smoke_test(X_dev, y_dev)
    nested = run_nested_cv(X_dev, y_dev) if args.run_cv else None

    out_path = RESULTS_DIR / "svm_results.json"
    out_path.write_text(
        json.dumps(
            {
                "target": "In-hospital_death",
                "excluded_severity_scores": ["SOFA", "SAPS-I"],
                "smoke_test": smoke,
                "nested_cv": nested,
            },
            indent=2,
        )
    )
    print(f"\nSaved SVM results to {out_path}")


if __name__ == "__main__":
    main()
