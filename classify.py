"""
Top-level development pipeline runner for Group 3 ICU clinical modeling.

Runs all leakage-free development-set stages in order while keeping the
unified 20% holdout test set completely sealed:
  1. Golden Rule & leakage sanity checks (`sanity_checks.py`)
  2. Regularized linear regression for SOFA score (`regression.py`)
  3. Support Vector Machine classification for mortality (`svm_classification.py`)
  4. Gradient Boosted Decision Tree classification (`gbdt_classification.py`)
  5. Model comparison, soft-voting ensemble, statistical tests, and ablations
     (`compare_and_ablate.py`)

Note: Once-only holdout test evaluation lives strictly in `final_evaluation.py`
and should be executed ONLY after all model selection decisions are frozen.
"""

import compare_and_ablate
import gbdt_classification
import regression
import sanity_checks
import svm_classification


if __name__ == "__main__":
    sanity_checks.main()
    print("\n" + "=" * 72 + "\n")
    regression.main()
    print("\n" + "=" * 72 + "\n")
    svm_classification.main()
    print("\n" + "=" * 72 + "\n")
    gbdt_classification.main()
    print("\n" + "=" * 72 + "\n")
    compare_and_ablate.main()
