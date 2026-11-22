"""
Leakage-free data partitioning and preprocessing pipeline for ICU in-hospital
mortality classification (PhysioNet Challenge 2012 tabular dataset).

Design follows Michael A. Lones (2021), "How to avoid machine learning pitfalls:
a guide for academic researchers" (arXiv:2108.02497v1):
  - Sec 2.1: Domain sanitization of sentinel values (-1 in SAPS-I/SOFA) and
    physically impossible recording artifacts (e.g., Height = 11,220 cm).
  - Sec 2.2 & 3.1: Stratified train/test partitioning is performed FIRST, before
    computing any summary statistics, missingness thresholds, outlier bounds,
    power transforms, or scaling parameters.
  - Sec 3.5 & 4.1: All stateful preprocessing steps are wrapped in scikit-learn
    transformers so they can be fitted strictly inside each cross-validation
    training fold with zero leakage into validation or held-out test sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler


ID_COLUMN = "recordid"
TARGET_COLUMN = "In-hospital_death"
SENTINEL_NEG_ONE_COLS = ("SAPS-I", "SOFA")
KNOWN_BINARY_COLS = ("Gender", "CCU", "CSRU", "SICU", "MechVentLast8Hour")


@dataclass
class SplitData:
    """Container for stratified development (train/CV) and locked test splits."""

    X_dev: pd.DataFrame
    X_test: pd.DataFrame
    y_dev: pd.Series
    y_test: pd.Series
    dev_record_ids: pd.Series
    test_record_ids: pd.Series


def load_and_split_data(
    x_path: str | Path = "data/xTrain.csv",
    y_path: str | Path = "data/yTrain.csv",
    test_size: float = 0.20,
    random_state: int = 42,
) -> SplitData:
    """
    Load raw dataset, verify ID uniqueness, drop non-predictive recordid, and
    perform an immediate stratified train/test split (Lones 2021, Sec 2.2 & 3.1).

    The returned (X_test, y_test) holdout split should remain sealed until final
    model evaluation (Lones 2021, Sec 4.4).
    """
    X_raw = pd.read_csv(x_path)
    y_raw = pd.read_csv(y_path)

    if len(X_raw) != len(y_raw):
        raise ValueError(
            f"Row mismatch between X ({len(X_raw)}) and y ({len(y_raw)})."
        )
    if TARGET_COLUMN not in y_raw.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in {y_path}.")

    y = y_raw[TARGET_COLUMN].astype(int)
    if y.isna().any():
        raise ValueError("Target variable contains missing values.")

    if ID_COLUMN in X_raw.columns:
        record_ids = X_raw[ID_COLUMN].copy()
        if record_ids.nunique() != len(record_ids):
            raise ValueError(
                "Duplicate recordid values detected; group-aware splitting required."
            )
        X = X_raw.drop(columns=[ID_COLUMN])
    else:
        record_ids = pd.Series(np.arange(len(X_raw)), name=ID_COLUMN)
        X = X_raw.copy()

    X_dev, X_test, y_dev, y_test, id_dev, id_test = train_test_split(
        X,
        y,
        record_ids,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    return SplitData(
        X_dev=X_dev.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_dev=y_dev.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        dev_record_ids=id_dev.reset_index(drop=True),
        test_record_ids=id_test.reset_index(drop=True),
    )


class PhysioNetSanitizer(BaseEstimator, TransformerMixin):
    """
    Stateless clinical sanity cleaning (Lones 2021, Sec 2.1):
      - Converts PhysioNet '-1' missing-value sentinels in SAPS-I and SOFA to NaN.
      - Converts physically impossible Height recording errors (<100 cm or >250 cm)
        to NaN so downstream imputation and scaling are not distorted.
    """

    def __init__(
        self,
        sentinel_cols: Iterable[str] = SENTINEL_NEG_ONE_COLS,
        min_height_cm: float = 100.0,
        max_height_cm: float = 250.0,
    ) -> None:
        self.sentinel_cols = tuple(sentinel_cols)
        self.min_height_cm = min_height_cm
        self.max_height_cm = max_height_cm

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_clean = X.copy()
        for col in self.sentinel_cols:
            if col in X_clean.columns:
                X_clean[col] = X_clean[col].astype(float)
                X_clean.loc[X_clean[col] == -1.0, col] = np.nan

        if "Height" in X_clean.columns:
            invalid_h = (X_clean["Height"] < self.min_height_cm) | (
                X_clean["Height"] > self.max_height_cm
            )
            X_clean.loc[invalid_h, "Height"] = np.nan

        return X_clean


class MissingColumnFilter(BaseEstimator, TransformerMixin):
    """
    Drops features whose missingness fraction exceeds `max_missing` on the
    training fold ONLY (preventing feature-selection leakage; Lones 2021, Sec 3.5).
    """

    def __init__(self, max_missing: float = 0.50) -> None:
        self.max_missing = max_missing

    def fit(self, X: pd.DataFrame, y=None):
        miss_rates = X.isna().mean()
        self.missing_rates_ = miss_rates
        self.kept_columns_ = list(miss_rates[miss_rates <= self.max_missing].index)
        self.dropped_columns_ = list(miss_rates[miss_rates > self.max_missing].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_columns_].copy()


class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """
    Clips each continuous feature to [lower_q, upper_q] quantiles fitted strictly
    on the training fold. Preserves critically ill ICU patient records while
    limiting extreme outlier leverage on linear and kernel models.
    """

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


class SelectiveSkewTransformer(BaseEstimator, TransformerMixin):
    """
    Numerically stable skewness correction + standardization fitted strictly on
    the training fold:
      1. Pre-standardizes all continuous features so variables far from zero
         with narrow spread (e.g., Temp ~37.8 C, pH ~7.4) do not cause extreme
         Yeo-Johnson exponents or floating-point variance collapse.
      2. Applies Yeo-Johnson PowerTransformer ONLY to features whose training
         |skewness| exceeds `skew_threshold` (default 0.75).
      3. Guarantees zero mean and unit variance for all transformed features.
    """

    def __init__(self, skew_threshold: float = 0.75) -> None:
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.pre_scaler_ = StandardScaler()
        arr_scaled = self.pre_scaler_.fit_transform(arr)

        skew_vals = pd.DataFrame(arr_scaled).skew().abs().to_numpy()
        self.skewed_mask_ = skew_vals > self.skew_threshold
        self.skewed_indices_ = np.flatnonzero(self.skewed_mask_)

        if len(self.skewed_indices_) > 0:
            self.power_transformer_ = PowerTransformer(
                method="yeo-johnson", standardize=True
            )
            self.power_transformer_.fit(arr_scaled[:, self.skewed_indices_])
        else:
            self.power_transformer_ = None
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        arr_scaled = self.pre_scaler_.transform(arr)
        if self.power_transformer_ is not None:
            arr_out = arr_scaled.copy()
            arr_out[:, self.skewed_indices_] = self.power_transformer_.transform(
                arr_scaled[:, self.skewed_indices_]
            )
            return arr_out
        return arr_scaled


class ClinicalFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-free end-to-end preprocessing transformer suitable for both
    regularized linear models (Logistic Regression) and margin-based models (SVM).

    Fitted strictly on training data, it executes:
      1. Domain sanitization (PhysioNet -1 sentinels & impossible Height entries).
      2. High-missingness feature removal (columns with > `max_col_missing`).
      3. Optional informative missingness features:
           - overall fraction of missing features per patient (`missing_frac`),
           - deduplicated binary missingness flags for features with missingness
             between `min_indicator_missing` and `max_col_missing`.
      4. Separation of binary vs. continuous clinical features:
           - Continuous: Median imputation -> Quantile Winsorization ->
             Yeo-Johnson PowerTransformer (skew correction + standardization).
           - Binary (+ missingness indicators): Mode imputation -> StandardScaler.
    """

    def __init__(
        self,
        max_col_missing: float = 0.50,
        lower_q: float = 0.01,
        upper_q: float = 0.99,
        skew_threshold: float = 0.75,
        add_missing_indicators: bool = True,
        min_indicator_missing: float = 0.03,
        scale_binary: bool = True,
    ) -> None:
        self.max_col_missing = max_col_missing
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.skew_threshold = skew_threshold
        self.add_missing_indicators = add_missing_indicators
        self.min_indicator_missing = min_indicator_missing
        self.scale_binary = scale_binary

    def _compute_missing_indicators(
        self, X_kept: pd.DataFrame, fit: bool = False
    ) -> tuple[np.ndarray, list[str]]:
        if not self.add_missing_indicators:
            return np.empty((len(X_kept), 0), dtype=float), []

        miss_frac = X_kept.isna().mean(axis=1).to_numpy(dtype=float).reshape(-1, 1)

        if fit:
            miss_rates = X_kept.isna().mean()
            cand_cols = [
                c
                for c in X_kept.columns
                if miss_rates[c] >= self.min_indicator_missing
            ]
            # Deduplicate columns that share an identical missingness mask on train
            # (e.g., MechVentStartTime/Duration/Last8Hour/UrineOutputSum or ABP groups)
            seen_masks: dict[bytes, str] = {}
            self.indicator_source_cols_: list[str] = []
            self.indicator_groups_: dict[str, list[str]] = {}
            for col in cand_cols:
                mask_bytes = X_kept[col].isna().to_numpy(dtype=np.uint8).tobytes()
                if mask_bytes not in seen_masks:
                    seen_masks[mask_bytes] = col
                    self.indicator_source_cols_.append(col)
                    self.indicator_groups_[col] = [col]
                else:
                    self.indicator_groups_[seen_masks[mask_bytes]].append(col)

        ind_arrays = [miss_frac]
        ind_names = ["missing_frac"]
        for col in self.indicator_source_cols_:
            ind_arrays.append(
                X_kept[col].isna().to_numpy(dtype=float).reshape(-1, 1)
            )
            ind_names.append(f"is_missing_{col}")

        return np.hstack(ind_arrays), ind_names

    def fit(self, X: pd.DataFrame, y=None):
        self.sanitizer_ = PhysioNetSanitizer()
        X_san = self.sanitizer_.fit_transform(X)

        self.col_filter_ = MissingColumnFilter(max_missing=self.max_col_missing)
        X_kept = self.col_filter_.fit_transform(X_san)

        self.binary_cols_ = [
            c
            for c in X_kept.columns
            if c in KNOWN_BINARY_COLS or X_kept[c].dropna().nunique() <= 2
        ]
        self.continuous_cols_ = [
            c for c in X_kept.columns if c not in self.binary_cols_
        ]

        # Continuous pipeline: Impute -> Winsorize -> Selective Yeo-Johnson + Standardize
        self.cont_pipeline_ = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "winsorizer",
                    QuantileWinsorizer(lower_q=self.lower_q, upper_q=self.upper_q),
                ),
                (
                    "skew_scaler",
                    SelectiveSkewTransformer(skew_threshold=self.skew_threshold),
                ),
            ]
        )
        self.cont_pipeline_.fit(X_kept[self.continuous_cols_].to_numpy(dtype=float))

        # Binary + missingness indicator pipeline
        bin_steps = [("imputer", SimpleImputer(strategy="most_frequent"))]
        if self.scale_binary:
            bin_steps.append(("scaler", StandardScaler()))
        self.bin_pipeline_ = Pipeline(steps=bin_steps)

        if self.binary_cols_:
            self.bin_pipeline_.fit(X_kept[self.binary_cols_].to_numpy(dtype=float))

        ind_mat, self.indicator_names_ = self._compute_missing_indicators(
            X_kept, fit=True
        )
        if ind_mat.shape[1] > 0:
            self.ind_scaler_ = StandardScaler() if self.scale_binary else None
            if self.ind_scaler_ is not None:
                self.ind_scaler_.fit(ind_mat)
        else:
            self.ind_scaler_ = None

        self.output_feature_names_ = (
            list(self.continuous_cols_)
            + list(self.binary_cols_)
            + list(self.indicator_names_)
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_san = self.sanitizer_.transform(X)
        X_kept = self.col_filter_.transform(X_san)

        blocks = [
            self.cont_pipeline_.transform(
                X_kept[self.continuous_cols_].to_numpy(dtype=float)
            )
        ]

        if self.binary_cols_:
            blocks.append(
                self.bin_pipeline_.transform(
                    X_kept[self.binary_cols_].to_numpy(dtype=float)
                )
            )

        ind_mat, _ = self._compute_missing_indicators(X_kept, fit=False)
        if ind_mat.shape[1] > 0:
            if self.ind_scaler_ is not None:
                ind_mat = self.ind_scaler_.transform(ind_mat)
            blocks.append(ind_mat)

        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.output_feature_names_, dtype=object)


def filter_sparse_training_samples(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_col_missing: float = 0.50,
    max_row_missing: float = 0.50,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Filter ultra-sparse rows from a TRAINING split only.

    IMPORTANT (Lones 2021, Sec 2.6 & 4.1):
    Never apply row-level missingness deletion to validation or held-out test sets.
    In ICU records, missingness correlates with lower illness severity (MNAR/MAR),
    so dropping sparse rows during evaluation creates selection bias and prevents
    the model from being evaluated on the full real-world patient population.
    """
    X_san = PhysioNetSanitizer().fit_transform(X_train)
    col_filter = MissingColumnFilter(max_missing=max_col_missing).fit(X_san)
    X_kept = col_filter.transform(X_san)

    row_missing = X_kept.isna().mean(axis=1)
    keep_mask = row_missing <= max_row_missing

    return (
        X_train.loc[keep_mask].reset_index(drop=True),
        y_train.loc[keep_mask].reset_index(drop=True),
        keep_mask,
    )


def build_preprocessor(
    max_col_missing: float = 0.50,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    skew_threshold: float = 0.75,
    add_missing_indicators: bool = True,
    min_indicator_missing: float = 0.03,
    scale_binary: bool = True,
) -> ClinicalFeaturePreprocessor:
    """Factory function for the leakage-free preprocessing transformer."""
    return ClinicalFeaturePreprocessor(
        max_col_missing=max_col_missing,
        lower_q=lower_q,
        upper_q=upper_q,
        skew_threshold=skew_threshold,
        add_missing_indicators=add_missing_indicators,
        min_indicator_missing=min_indicator_missing,
        scale_binary=scale_binary,
    )


def summarize_training_preprocessing(
    max_col_missing: float = 0.50,
    max_row_missing: float = 0.50,
) -> dict:
    """
    Run and print a training-set-only diagnostic summary of the preprocessing
    pipeline (strictly without inspecting the 20% held-out test set).
    """
    split = load_and_split_data()
    X_dev, y_dev = split.X_dev, split.y_dev
    X_test, y_test = split.X_test, split.y_test

    print("=" * 72)
    print("STRATIFIED DATA PARTITIONING (Lones 2021, Sec 2.2, 3.1, 4.4)")
    print("=" * 72)
    print(
        f"Total samples : {len(X_dev) + len(X_test):,} | "
        f"Raw clinical features (excl. recordid): {X_dev.shape[1]}"
    )
    print(
        f"Development   : {len(X_dev):,} (80.0%) | "
        f"Deaths: {y_dev.sum():,} ({y_dev.mean()*100:.2f}%)"
    )
    print(
        f"Held-out Test : {len(X_test):,} (20.0%) | "
        f"Deaths: {y_test.sum():,} ({y_test.mean()*100:.2f}%) [SEALED]"
    )

    # All diagnostics below run strictly on X_dev
    X_dev_filt, y_dev_filt, keep_mask = filter_sparse_training_samples(
        X_dev,
        y_dev,
        max_col_missing=max_col_missing,
        max_row_missing=max_row_missing,
    )
    n_dropped_rows = int((~keep_mask).sum())
    dropped_mort = float(y_dev.loc[~keep_mask].mean()) if n_dropped_rows else 0.0

    prep = build_preprocessor(max_col_missing=max_col_missing)
    X_dev_transformed = prep.fit_transform(X_dev_filt)

    # Compute skewness before vs after on continuous features
    X_san = prep.sanitizer_.transform(X_dev_filt)
    cont_cols = prep.continuous_cols_
    raw_skew = X_dev_filt[cont_cols].skew().abs()
    san_skew = X_san[cont_cols].skew().abs()
    post_df = pd.DataFrame(
        X_dev_transformed[:, : len(cont_cols)], columns=cont_cols
    )
    post_skew = post_df.skew().abs()

    print("\n" + "=" * 72)
    print("TRAINING-ONLY PREPROCESSING DIAGNOSTICS")
    print("=" * 72)
    print(
        f"Sentinel '-1' values replaced -> NaN : "
        f"SAPS-I={(X_dev['SAPS-I'] == -1).sum()}, SOFA={(X_dev['SOFA'] == -1).sum()}"
    )
    bad_h = ((X_dev["Height"] < 100.0) | (X_dev["Height"] > 250.0)).sum()
    print(f"Impossible Height (<100 or >250 cm)  : {bad_h} replaced -> NaN")
    print(
        f"Columns dropped (>{int(max_col_missing*100)}% missing)       : "
        f"{len(prep.col_filter_.dropped_columns_)} / {X_dev.shape[1]}"
    )
    print(
        f"Retained clinical features           : "
        f"{len(prep.col_filter_.kept_columns_)} "
        f"({len(prep.continuous_cols_)} continuous, {len(prep.binary_cols_)} binary)"
    )
    print(
        f"Deduplicated missingness indicators  : {len(prep.indicator_names_)} "
        f"(1 missing_frac + {len(prep.indicator_source_cols_)} group flags)"
    )
    print(f"Final transformed feature dimension  : {X_dev_transformed.shape[1]}")
    print(
        f"Optional sparse-row filter (>{int(max_row_missing*100)}% NA): "
        f"{n_dropped_rows} / {len(X_dev)} train rows dropped "
        f"({n_dropped_rows/len(X_dev)*100:.2f}%, mortality={dropped_mort*100:.2f}% "
        f"vs kept={y_dev_filt.mean()*100:.2f}%)"
    )
    print("\nSkewness reduction across retained continuous features (|skew|):")
    print(
        f"  Before preprocessing (raw)      : median={raw_skew.median():.3f}, "
        f"mean={raw_skew.mean():.3f}, max={raw_skew.max():.3f} ({raw_skew.idxmax()})"
    )
    print(
        f"  After clinical sanitization     : median={san_skew.median():.3f}, "
        f"mean={san_skew.mean():.3f}, max={san_skew.max():.3f} ({san_skew.idxmax()})"
    )
    print(
        f"  After Winsorization + Yeo-John. : median={post_skew.median():.3f}, "
        f"mean={post_skew.mean():.3f}, max={post_skew.max():.3f} ({post_skew.idxmax()})"
    )
    print(
        f"  Features with |skew| > 1.0      : "
        f"{int((raw_skew > 1.0).sum())} raw -> {int((post_skew > 1.0).sum())} transformed"
    )
    print(
        f"  Post-transform check            : "
        f"any NaN={np.isnan(X_dev_transformed).any()}, "
        f"mean range=[{X_dev_transformed.mean(axis=0).min():.2e}, {X_dev_transformed.mean(axis=0).max():.2e}], "
        f"std range=[{X_dev_transformed.std(axis=0).min():.3f}, {X_dev_transformed.std(axis=0).max():.3f}]"
    )

    return {
        "n_total": len(X_dev) + len(X_test),
        "n_dev": len(X_dev),
        "n_test": len(X_test),
        "n_dropped_cols": len(prep.col_filter_.dropped_columns_),
        "n_kept_cols": len(prep.col_filter_.kept_columns_),
        "n_continuous": len(prep.continuous_cols_),
        "n_binary": len(prep.binary_cols_),
        "n_indicators": len(prep.indicator_names_),
        "n_final_features": X_dev_transformed.shape[1],
        "n_dropped_rows": n_dropped_rows,
        "raw_skew": raw_skew,
        "post_skew": post_skew,
    }


if __name__ == "__main__":
    summarize_training_preprocessing()
