# STAT/DSAI 5655 Progress Report — Group 3
**Project:** Predicting ICU In-Hospital Mortality with Leakage-Free Regularized Linear and Kernel Models

## 1. Objective

This project aims to predict in-hospital mortality (`In-hospital_death`) for intensive care unit (ICU) patients from the first 48 hours of clinical records ($N = 3,600$ patients; 119 demographic, vital-sign, laboratory, and severity-score features after dropping `recordid`). Accurate early mortality stratification helps clinicians allocate ICU resources and prioritize high-risk patients. Because only 503 of 3,600 admissions (13.97%) end in death, our goal is to compare regularized Logistic Regression, Support Vector Machines (SVMs), and nonlinear tree ensembles while strictly following Lones (2021) to prevent data leakage, selection bias, and misleading evaluation metrics.

## 2. Progress

### Data Partitioning and Preprocessing (`preprocess.py`)
After confirming unique `recordid` values across all 3,600 patients and removing `recordid`, we immediately performed an **80/20 stratified split** (`random_state=42`) into a development set ($n = 2,880$; 402 deaths, 13.96%) and an independent holdout test set ($n = 720$; 101 deaths, 14.03%). Following Lones (2021, §2.2, §3.1, §4.4), the 20% test set remains strictly sealed until final model evaluation.

All preprocessing runs inside a scikit-learn `Pipeline` (`ClinicalFeaturePreprocessor`) fitted strictly on training folds:
1. **Sanitization (§2.1):** Replaces PhysioNet `-1` missing-score sentinels in `SAPS-I` (144 train rows) and `SOFA` (105 rows) and impossible `Height` errors (`<100` or `>250` cm, including `11,220` cm; 3 rows) with `NaN`.
2. **Feature missingness filtering:** Drops 26 sparse features exceeding 50% missingness (e.g., `TroponinI` 95%, `Cholesterol` 92%, `TroponinT` 78%, `RespRate` 72%), keeping 93 clinical predictors (88 continuous, 5 binary) plus 16 deduplicated missingness indicators (`missing_frac` + 15 group flags; 109 total features).
3. **Outlier, skew, and scale handling:** Continuous predictors receive median imputation, `[1%, 99%]` quantile Winsorization (limiting leverage without deleting critically ill patients), pre-standardization, and selective Yeo-Johnson transformation (`|skew| > 0.75`); binary/indicator columns receive mode imputation and standardization. Features with `|skew| > 1.0` drop from **35 to 0** (max `|skew|` falls from `38.31` to `0.96`; **Figure 2A**), with every output centered at $\mu = 0, \sigma = 1$.

### Baseline Model: Regularized Logistic Regression (`classify.py`)
We compared four class-balanced (`class_weight="balanced"`) Logistic Regression variants—**Unregularized**, **L2 (Ridge)**, **L1 (Lasso)**, and **ElasticNet**—via **10-fold outer / 5-fold inner Stratified Nested Cross-Validation** on the development set (Lones §3.4–3.5, §4.3). Because raw accuracy misleads under 86%/14% imbalance (a majority-class baseline scores 86.0% accuracy with 0.00 MCC; §4.5), we report imbalance-aware metrics (**Table 1**, **Figure 1**):

| Model | ROC-AUC | PR-AUC | MCC | Bal. Acc | F1 | Acc\* | Active Feats |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unregularized | 0.833±0.033 | 0.478±0.061 | 0.386±0.050 | 0.752±0.035 | 0.470±0.036 | 0.773 | 108.7/109 |
| L2 (Ridge) | 0.842±0.036 | 0.497±0.064 | 0.394±0.048 | 0.762±0.033 | 0.474±0.035 | 0.767 | 108.7/109 |
| **L1 (Lasso)** | **0.845±0.029** | **0.505±0.058** | 0.403±0.034 | 0.767±0.023 | 0.481±0.025 | 0.770 | **48.2/109** |
| **ElasticNet** | 0.844±0.031 | 0.501±0.062 | **0.406±0.031** | **0.769±0.021** | **0.483±0.023** | 0.771 | 55.7/109 |

*\*Included only to contrast with imbalance-aware metrics (86.0% majority baseline).*

All regularized variants beat Unregularized across every imbalance-aware metric, showing large paired effect sizes on ROC-AUC (L1 vs. Unregularized: $+0.0115$, Cohen's $d = +1.03$, Wilcoxon $p = 0.014$; ElasticNet: $+0.0101$, $d = +0.98$, $p = 0.020$). After Bonferroni correction across 6 pairwise tests ($p_{\text{bonf}} = 0.082, 0.117$) and between L1, L2, and ElasticNet ($|d| \le 0.27, p \ge 0.275$), differences are not statistically significant at $\alpha = 0.05$ (§5.2–5.3, §6.4). However, **L1 (Lasso)** matches L2 while removing >55% of features (`48.2/109`), improving interpretability. Inspecting L1 standardized coefficients (**Figure 2B**, §6.5) confirms clinical plausibility: higher `BUN_last` (OR 1.43), `Lactate_last` (OR 1.26), `Age` (OR 1.19), and `SAPS-I` (OR 1.18) raise risk, whereas higher `GCS_last` (OR 0.44), `CSRU` admission (OR 0.64), and `Weight` (OR 0.80) are protective.

### SVM Classifier Groundwork
Linear and RBF-kernel SVM pipelines (`SVC`, `class_weight="balanced"`, log-spaced `C`/`gamma` grids, `decision_function` scoring) are implemented atop `ClinicalFeaturePreprocessor`, whose scaled, Winsorized outputs satisfy SVM geometry requirements. Single-fold development smoke tests verified execution cleanly (Linear: 1,072 support vectors; RBF: 1,335), while formal evaluation awaits full nested CV (§4.3).

![Figure 1: Logistic Regression Regularization Comparison and Regularization Path](figures/fig1_regularization_comparison.png)

![Figure 2: Preprocessing Skewness Diagnostics and Learned Clinical Predictors](figures/fig2_preprocessing_and_coefficients.png)

## 3. Challenges and Next Steps

### Unexpected Challenges and Pivots
1. **Hidden sentinels and artifacts:** Uncovering `-1` codes in `SAPS-I`/`SOFA` and `Height = 11,220` cm avoided severe scaling distortion.
2. **Yeo-Johnson numerical collapse:** Raw Yeo-Johnson on narrowly distributed non-zero features (`Temp_highest`) yielded extreme $\lambda$ values and zero variance; pre-standardizing before selectively transforming skewed features (`|skew| > 0.75`) resolved this.
3. **Informative missingness (pivot from row deletion):** We initially planned to drop sparse patients. Training-set analysis revealed missingness reflects *lower* clinical acuity (MNAR): patients missing ventilation/urine fields (37.0%) had 10.0% mortality vs. 16.3% when recorded, and rows >50% missing (2.2%) had 6.35% mortality. Nested-CV ablation showed L2 *without* sparse training-row deletion slightly outperformed row-filtered L2 (`0.8441` vs. `0.8422` ROC-AUC; `0.5017` vs. `0.4965` PR-AUC). We therefore pivoted away from aggressive row filtering—preserving all evaluation samples to prevent selection bias (§4.1) and encoding missingness via indicator flags.

### Next Steps for the Final Report
1. **SVM Nested CV & Calibration:** Run `classify.py --run-svm` for 10-fold nested CV tuning of Linear and RBF SVMs, add probability calibration (`CalibratedClassifierCV`), and optimize classification thresholds inside inner CV for MCC/F1.
2. **Additional Models & Ensembles:** Evaluate Random Forest and Gradient Boosted Trees ($\ge 3$ model families) and test voting/stacking ensembles (§3.2, §5.5).
3. **Final Test Evaluation:** Compare all families via Bonferroni-corrected Wilcoxon tests, then evaluate the single final selected model **once** on the sealed 20% holdout set ($n = 720$; §4.4).

**Reference:** Lones, M. A. (2021). *How to avoid machine learning pitfalls: A guide for academic researchers*. arXiv:2108.02497v1.
