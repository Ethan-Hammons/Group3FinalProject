# STAT/DSAI 5655 Progress Report — Group 3
**Project:** Predicting ICU Organ Failure (`SOFA`) and In-Hospital Mortality

## 1. Objective

This project predicts ICU organ-failure severity and patient survival from the first 48 hours of raw clinical vitals, laboratory results, and demographics ($N = 3,600$ patients). Using 117 raw predictors (excluding `recordid` and pre-computed summary scores `SOFA` and `SAPS-I`), we pursue two goals: (1) predicting continuous **`SOFA`** score (0–22) with regularized linear regression, and (2) classifying **`In-hospital_death`** (503 deaths, 13.97%) using Support Vector Machines (SVMs) and a third nonlinear model family. Throughout, we follow best practices from the ML pitfalls guide to prevent data leakage, target bias, and misleading metrics.

## 2. Progress

### Data Partitioning and Preprocessing (`preprocess.py`)
After confirming unique `recordid` values and dropping the ID column, we created one **unified stratified 80/20 patient split** (`random_state=42`) so the same 20% holdout patients stay sealed across both tasks. Because `SOFA` and `SAPS-I` are summary scores computed from the underlying vitals and labs, we exclude both from all input predictors.

For **`SOFA` regression**, we exclude the 105 development patients (`3.65%`) with missing `SOFA` (`-1`) rather than imputing the target (`n = 2,775` dev, `n = 689` sealed test). For **`In-hospital_death` classification**, all `n = 2,880` dev (`n = 720` sealed test) patients are kept.

Both tasks share one scikit-learn `Pipeline` and `ColumnTransformer`, fitted strictly inside training folds:
- **Cleaning & filtering:** Replaces impossible `Height` entries (`<100` or `>250` cm, including `11,220` cm) with `NaN` and drops 26 sparse features missing in >50% of training rows (leaving 86 continuous and 5 binary features).
- **Imputation & missingness flags:** Continuous features are median-imputed and binary features mode-imputed. Because missing ICU labs often reflect lower acuity, we add scikit-learn's built-in `MissingIndicator` (`0/1`) flags so models account for missingness explicitly (178 total features).
- **Outliers, skew, and scaling:** Continuous features are Winsorized at `[1%, 99%]` training quantiles, standardized, and Yeo-Johnson transformed (`PowerTransformer`), reducing features with `|skew| > 1.0` from **35 to 0** (**Figure 2A**). Binary and missingness flags stay **unscaled (`0/1`)**.

### Baseline Model: Regularized Linear Regression for `SOFA` (`regression.py`)
We compared **OLS**, **L2 (Ridge)**, **L1 (Lasso)**, and **ElasticNet** using 10-fold outer / 5-fold inner nested CV (stratified on `SOFA` quintiles; **Table 1**, **Figure 1**):

| Model | RMSE (SOFA pts) | MAE (SOFA pts) | $R^2$ | Active Feats |
| :--- | :---: | :---: | :---: | :---: |
| OLS (Unreg.) | 2.004±0.047 | 1.563±0.053 | 0.754±0.018 | 178.0/178 |
| L2 (Ridge) | 1.999±0.043 | 1.555±0.050 | 0.756±0.018 | 178.0/178 |
| **L1 (Lasso)** | **1.992±0.043** | **1.553±0.050** | **0.757±0.017** | **94.7/178** |
| ElasticNet | 1.995±0.044 | 1.554±0.050 | 0.757±0.018 | 114.5/178 |

**L1 (Lasso)** achieved the lowest RMSE (`1.992` SOFA points, $R^2 = 0.757$) while dropping nearly half the predictors (`94.7/178`). Although the RMSE gain over OLS is modest after Bonferroni correction (Wilcoxon raw $p = 0.049$, adjusted $p = 0.293$), Lasso yields a much cleaner sparse model. An ablation showed that `MissingIndicator` flags markedly boosted performance (Ridge $R^2$: `0.755` with flags vs. `0.713` without; RMSE `2.003` vs. `2.168`). Lasso's top weights (**Figure 2B**) are clinically sensible: longer `MechVentDuration`, higher `Creatinine`, `Glucose_highest`, and `FiO2_last` raise predicted `SOFA`, while higher `GCS_lowest` and missing monitoring flags (`missing_GCS_first`, `missing_FiO2_first`, `missing_MAP_first`) lower it.

### SVM Classification Groundwork (`svm_classification.py`)
Linear and RBF SVM pipelines (`SVC` with balanced class weights and `C`/`gamma` grids) are implemented on the same 117 raw clinical features. A 5-fold CV check confirmed removing `SOFA` and `SAPS-I` preserves classification performance (RBF ROC-AUC `0.835` with vs. `0.835` without) while preventing summary scores from dominating. Single-fold development smoke tests verified both pipelines run cleanly (Linear: 1,110 support vectors; RBF: 1,359).

![Figure 1: SOFA Linear Regression Regularization Comparison and Lasso Path](figures/fig1_regularization_comparison.png)

![Figure 2: Preprocessing Skewness Diagnostics and Top Clinical Predictors of SOFA](figures/fig2_preprocessing_and_coefficients.png)

## 3. Challenges and Next Steps

### Challenges and Pivots
- **Missing `SOFA` targets:** Patients missing `SOFA` (`-1`, 3.65%) had lower mortality (`5.7%` vs. `14.3%`). Imputing the mean would bias the regression upward, so we excluded missing-target rows and note this scope boundary.
- **Composite scores & artifacts:** Excluding `SOFA` and `SAPS-I` avoided multicollinearity with raw labs. Catching the `11,220` cm height outlier and pre-standardizing before Yeo-Johnson also prevented scaling distortion and variance collapse.
- **Informative missingness:** Keeping all labeled patients and adding `MissingIndicator` flags avoided selection bias while improving `SOFA` $R^2$ by over 4 percentage points.

### Next Steps for the Final Report
1. **Full SVM Nested CV:** Run 10-fold nested stratified CV (`svm_classification.py --run-cv`) using imbalance-aware metrics (ROC-AUC, PR-AUC, MCC, Balanced Accuracy, F1), plus probability calibration and threshold tuning inside CV.
2. **Third Model Family (Tree Ensemble vs. Deep Learning):** We are deciding between a **tree ensemble** (Random Forest or Gradient Boosted Trees) and a **deep learning** model (a compact, regularized MLP). Tree ensembles typically excel on moderate-sized tabular clinical data (`n = 2,880`), while a regularized neural network with early stopping offers a useful nonlinear contrast; we will compare both on CV splits before finalizing.
3. **Final Evaluation:** Compare tuned models fairly with statistical tests across CV folds, then evaluate each task's single final selected model once on the sealed 20% holdout test set.
