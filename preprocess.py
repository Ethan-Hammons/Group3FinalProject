"""
Simple, leakage-free data partitioning and preprocessing pipeline for
ICU clinical modeling (PhysioNet Challenge 2012).

Supports two tasks sharing one unified patient-level 80/20 split and core
feature preprocessor (excluding composite severity scores SOFA and SAPS-I
from predictors so models learn directly from raw vitals, labs, and demographics):
  1. Regression (`load_regression_splits`): predict continuous SOFA score
     (drops patients with missing SOFA == -1 rather than imputing the target).
  2. Classification (`load_classification_splits`): predict In-hospital_death.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    PowerTransformer,
    StandardScaler,
)


ID_COL = "recordid"
DEATH_COL = "In-hospital_death"
SOFA_COL = "SOFA"
SEVERITY_SCORE_COLS = ("SOFA", "SAPS-I")
BINARY_COLS = ("Gender", "CCU", "CSRU", "SICU", "MechVentLast8Hour")

# Features directly entering the six mathematical SOFA organ-system subscores
# (Vincent et al., 1996): Respiration (PaO2, FiO2), Coagulation (Platelets),
# Liver (Bilirubin), Cardiovascular (MAP / NIMAP), CNS (GCS), Renal (Creatinine, UrineOutputSum).
SOFA_DEFINING_COLS = (
    "PaO2_first", "PaO2_last",
    "FiO2_first", "FiO2_last",
    "Platelets_first", "Platelets_last",
    "Bilirubin_first", "Bilirubin_last",
    "MAP_first", "MAP_highest", "MAP_last", "MAP_lowest", "MAP_median",
    "NIMAP_first", "NIMAP_highest", "NIMAP_last", "NIMAP_lowest", "NIMAP_median",
    "GCS_first", "GCS_highest", "GCS_last", "GCS_lowest", "GCS_median",
    "Creatinine_first", "Creatinine_last",
    "UrineOutputSum",
)

# Secondary algebraic/protocol proxies for SOFA subscores:
# Mechanical ventilation (respiratory support condition for SOFA Resp >= 3)
# and Systolic/Diastolic BP (MAP ~ 1/3 SysABP + 2/3 DiasABP).
SOFA_PROXY_COLS = (
    "MechVentDuration", "MechVentLast8Hour", "MechVentStartTime",
    "SysABP_first", "SysABP_highest", "SysABP_last", "SysABP_lowest", "SysABP_median",
    "DiasABP_first", "DiasABP_highest", "DiasABP_last", "DiasABP_lowest", "DiasABP_median",
    "NISysABP_first", "NISysABP_highest", "NISysABP_last", "NISysABP_lowest", "NISysABP_median",
    "NIDiasABP_first", "NIDiasABP_highest", "NIDiasABP_last", "NIDiasABP_lowest", "NIDiasABP_median",
)


def _load_base_splits(
    x_path: str = "data/xTrain.csv",
    y_path: str = "data/yTrain.csv",
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Create one unified stratified 80/20 patient split FIRST so the exact same
    20% holdout patients remain sealed across both regression and classification.
    """
    X = pd.read_csv(x_path)
    y_death = pd.read_csv(y_path)[DEATH_COL].astype(int)

    if ID_COL in X.columns:
        assert X[ID_COL].nunique() == len(X), "Duplicate patient IDs found!"
        X = X.drop(columns=[ID_COL])

    X_dev, X_test, y_dev_death, y_test_death = train_test_split(
        X, y_death, test_size=test_size, stratify=y_death, random_state=random_state
    )
    return (
        X_dev.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_dev_death.reset_index(drop=True),
        y_test_death.reset_index(drop=True),
    )


def load_classification_splits(
    x_path: str = "data/xTrain.csv",
    y_path: str = "data/yTrain.csv",
    drop_severity_scores: bool = True,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Load 80/20 stratified splits for binary In-hospital_death classification.
    Drops composite severity scores (SOFA, SAPS-I) by default so models learn
    directly from raw vitals, labs, and demographics.
    """
    X_dev, X_test, y_dev, y_test = _load_base_splits(
        x_path, y_path, test_size=test_size, random_state=random_state
    )
    if drop_severity_scores:
        drop = [c for c in SEVERITY_SCORE_COLS if c in X_dev.columns]
        X_dev = X_dev.drop(columns=drop)
        X_test = X_test.drop(columns=drop)
    return X_dev, X_test, y_dev, y_test


def load_regression_splits(
    x_path: str = "data/xTrain.csv",
    y_path: str = "data/yTrain.csv",
    exclude_sofa_defining: bool = False,
    exclude_sofa_proxies: bool = False,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Load 80/20 splits for continuous SOFA score regression.
    Excludes patients missing SOFA (SOFA == -1) rather than imputing the target,
    and drops both SOFA (target) and SAPS-I (overlapping severity score) from X.
    Optionally drops the 26 direct SOFA-defining organ-system features (and 23
    algebraic/protocol proxies) to prevent mathematical target leakage.
    """
    X_dev, X_test, _, _ = _load_base_splits(
        x_path, y_path, test_size=test_size, random_state=random_state
    )

    dev_valid = X_dev[SOFA_COL] >= 0
    test_valid = X_test[SOFA_COL] >= 0

    y_dev = X_dev.loc[dev_valid, SOFA_COL].astype(float).reset_index(drop=True)
    y_test = X_test.loc[test_valid, SOFA_COL].astype(float).reset_index(drop=True)

    drop = [c for c in SEVERITY_SCORE_COLS if c in X_dev.columns]
    if exclude_sofa_defining:
        drop.extend([c for c in SOFA_DEFINING_COLS if c in X_dev.columns])
    if exclude_sofa_proxies:
        drop.extend([c for c in SOFA_PROXY_COLS if c in X_dev.columns])
    drop = list(dict.fromkeys(drop))
    X_dev = X_dev.loc[dev_valid].drop(columns=drop).reset_index(drop=True)
    X_test = X_test.loc[test_valid].drop(columns=drop).reset_index(drop=True)
    return X_dev, X_test, y_dev, y_test


def sanitize_clinical_values(X: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible Height recording errors (<100 or >250 cm) with NaN."""
    X = X.copy()
    for col in SEVERITY_SCORE_COLS:
        if col in X.columns:
            X[col] = X[col].astype(float).replace(-1.0, np.nan)
    if "Height" in X.columns:
        X.loc[(X["Height"] < 100.0) | (X["Height"] > 250.0), "Height"] = np.nan
    return X


class DropHighMissingColumns(BaseEstimator, TransformerMixin):
    """Drop columns exceeding `max_missing` fraction on the training fold only."""

    def __init__(self, max_missing: float = 0.50):
        self.max_missing = max_missing

    def fit(self, X: pd.DataFrame, y=None):
        rates = X.isna().mean()
        self.kept_columns_ = rates[rates <= self.max_missing].index.tolist()
        self.dropped_columns_ = rates[rates > self.max_missing].index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_columns_].copy()


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip continuous outliers to training-fold [lower_q, upper_q] quantiles."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _select_binary_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c in BINARY_COLS]


def _select_continuous_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in BINARY_COLS]


def _select_all_cols(X: pd.DataFrame) -> list[str]:
    return X.columns.tolist()


def build_preprocessor(
    max_col_missing: float = 0.50,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    add_missing_flags: bool = True,
    use_winsorization: bool = True,
    use_yeo_johnson: bool = True,
) -> Pipeline:
    """
    Build the shared leakage-free preprocessing Pipeline fitted strictly inside
    training folds:
      1. Sanitize impossible Height errors (and any -1 severity codes if present).
      2. Drop columns with > `max_col_missing` missing values.
      3. Transform features via ColumnTransformer:
           - Continuous: median impute -> [1%, 99%] Winsorize -> StandardScaler
             -> Yeo-Johnson PowerTransformer (skew correction + unit scaling).
           - Binary (0/1): mode impute only (kept UNSCALED for interpretability).
           - Missingness flags (optional): built-in MissingIndicator (0/1, unscaled).
    """
    cont_steps = [("impute", SimpleImputer(strategy="median"))]
    if use_winsorization:
        cont_steps.append(("clip_outliers", QuantileClipper(lower_q=lower_q, upper_q=upper_q)))
    cont_steps.append(("pre_scale", StandardScaler()))
    if use_yeo_johnson:
        cont_steps.append(("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=True)))
    continuous_pipe = Pipeline(cont_steps)

    binary_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
        ]
    )

    transformers = [
        ("cont", continuous_pipe, _select_continuous_cols),
        ("bin", binary_pipe, _select_binary_cols),
    ]
    if add_missing_flags:
        transformers.append(
            (
                "missing",
                MissingIndicator(features="missing-only", error_on_new=False),
                _select_all_cols,
            )
        )

    return Pipeline(
        [
            ("sanitize", FunctionTransformer(sanitize_clinical_values, validate=False)),
            ("drop_sparse_cols", DropHighMissingColumns(max_missing=max_col_missing)),
            (
                "columns",
                ColumnTransformer(
                    transformers=transformers, verbose_feature_names_out=False
                ),
            ),
        ]
    )


def get_preprocessed_feature_names(prep_pipeline: Pipeline) -> list[str]:
    """Extract output feature names from a fitted `build_preprocessor()` pipeline."""
    col_step = prep_pipeline.named_steps["columns"]
    names: list[str] = []
    for name, transformer, cols in col_step.transformers_:
        if name == "missing":
            src_cols = np.asarray(cols)[transformer.features_]
            names.extend([f"missing_{c}" for c in src_cols])
        else:
            names.extend(list(cols))
    return names


if __name__ == "__main__":
    X_reg_dev, X_reg_test, y_sofa_dev, y_sofa_test = load_regression_splits()
    X_clf_dev, X_clf_test, y_death_dev, y_death_test = load_classification_splits()

    print("=== Unified Patient-Level 80/20 Split (SOFA & SAPS-I excluded from X) ===")
    print(
        f"Regression (SOFA)          : dev={len(X_reg_dev):,} (mean={y_sofa_dev.mean():.2f}, "
        f"range={y_sofa_dev.min():.0f}-{y_sofa_dev.max():.0f}) | "
        f"test={len(X_reg_test):,} [SEALED] (dropped {len(X_clf_dev)-len(X_reg_dev)} missing-SOFA dev rows)"
    )
    print(
        f"Classification (Mortality) : dev={len(X_clf_dev):,} ({y_death_dev.mean()*100:.2f}% death) | "
        f"test={len(X_clf_test):,} ({y_death_test.mean()*100:.2f}% death) [SEALED]"
    )

    prep = build_preprocessor()
    X_t = prep.fit_transform(X_reg_dev)
    feat_names = get_preprocessed_feature_names(prep)
    dropped = prep.named_steps["drop_sparse_cols"].dropped_columns_
    kept = prep.named_steps["drop_sparse_cols"].kept_columns_
    cont_cols = [c for c in kept if c not in BINARY_COLS]
    bin_cols = [c for c in kept if c in BINARY_COLS]

    raw_skew = X_reg_dev[cont_cols].skew().abs()
    post_skew = pd.DataFrame(X_t[:, : len(cont_cols)], columns=cont_cols).skew().abs()

    print(f"\nRaw clinical features (excl. recordid, SOFA, SAPS-I): {X_reg_dev.shape[1]}")
    print(f"Dropped >50% missing columns : {len(dropped)} / {X_reg_dev.shape[1]}")
    print(f"Retained clinical features   : {len(kept)} ({len(cont_cols)} continuous, {len(bin_cols)} binary)")
    print(f"Built-in MissingIndicator    : {len(feat_names) - len(kept)} unscaled binary flags")
    print(f"Total preprocessed features  : {X_t.shape[1]}")
    print(f"Continuous |skew| > 1.0      : {(raw_skew > 1.0).sum()} raw -> {(post_skew > 1.0).sum()} transformed")
    print(f"Continuous max |skew|        : {raw_skew.max():.2f} ({raw_skew.idxmax()}) -> {post_skew.max():.2f} ({post_skew.idxmax()})")
    print(f"Continuous std range         : [{X_t[:, :len(cont_cols)].std(axis=0).min():.3f}, {X_t[:, :len(cont_cols)].std(axis=0).max():.3f}]")
    print(f"Binary unique values         : {np.unique(X_t[:, len(cont_cols):len(cont_cols)+len(bin_cols)])}")
