"""
Top-level runner for Group 3 ICU in-hospital mortality classification experiments.
Runs baseline regularized Logistic Regression (`regression.py`) and verifies the
SVM classifier groundwork (`svm_classification.py`).
"""

import regression
import svm_classification


if __name__ == "__main__":
    regression.main()
    print("\n" + "=" * 72 + "\n")
    svm_classification.main()
