# Credit Card Default Risk Prediction

## Overview
This project builds and evaluates machine-learning models in Python to predict whether a credit card customer will default on next month's payment (`0` = No Default, `1` = Default). Using the **UCI Default of Credit Card Clients** dataset (30,000 records, 23 predictive features), it investigates:

- Class imbalance handling (`class_weight="balanced"`, random oversampling, random undersampling)
- Model comparison (Logistic Regression, Decision Tree, Random Forest)
- Overfitting vs. generalization (Decision Tree depth tuning & 5-fold Stratified Cross-Validation)
- Feature-group ablation and financial-feature experiments
- Credit-limit (`LIMIT_BAL`) quantile segmentation
- Demographic fairness audit by `SEX`

> **Note:** Predictions are intended strictly as explainable, human-reviewed decision support — not automated rejection.

## Key Results (Test Set, n = 6,000)

| Model / Strategy | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Baseline) | 0.8077 | 0.6868 | 0.2396 | 0.3553 | 0.7076 |
| Decision Tree, depth=5 (Baseline) | 0.8172 | 0.6611 | 0.3557 | 0.4625 | 0.7423 |
| Random Forest (Baseline) | 0.8123 | 0.6310 | 0.3647 | 0.4623 | 0.7545 |
| Balanced Logistic Regression | 0.6797 | 0.3672 | 0.6202 | 0.4613 | 0.7081 |
| Balanced Decision Tree, depth=5 | 0.7708 | 0.4841 | 0.5516 | 0.5157 | 0.7571 |
| **Balanced Random Forest** | **0.8005** | **0.5562** | **0.4846** | **0.5179** | **0.7606** |
| Random Forest (Oversampling) | 0.8082 | 0.5932 | 0.4220 | 0.4932 | 0.7560 |
| Random Forest (Undersampling) | 0.7430 | 0.4425 | 0.6232 | 0.5175 | 0.7612 |

- **5-Fold Stratified CV (Balanced Random Forest):** Mean F1 = `0.5288` (SD = `0.0088`)
- **Top Predictive Feature:** `PAY_0` (most recent repayment status, importance = `0.0995`)
- **Overfitting Check (Decision Tree):** Best test F1 at `max_depth=3` (`0.4734`), whereas `max_depth=None` scored `0.9988` train vs. `0.3893` test.

## Project Structure
```text
├── main.py                                          # Complete training, experiments & plotting script
├── default of credit card clients.xls               # Original UCI dataset
├── results/                                         # Generated CSV metrics and PNG charts
│   ├── default_distribution.png
│   ├── default_by_payment.png
│   ├── default_by_age.png
│   ├── feature_importance.png
│   ├── default_by_credit_limit.png
│   └── *.csv
└── final_report/                                    # Final report & presentation deliverables
    ├── Credit_Card_Default_Prediction_Report_Final.docx
    ├── Credit_Card_Default_Prediction_Report_Final.pdf
    └── Credit_Card_Default_Prediction_Presentation.pptx
```

## How to Run
```bash
pip install pandas matplotlib seaborn scikit-learn python-calamine
python main.py
```

## Dataset Citation
Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

## Limitations & Ethics
The dataset comes from a single Taiwanese bank in 2005 and lacks verified income, employment, and external debt records. While recall across `SEX` groups is similar (`0.4866` vs. `0.4830`), this limited audit does not guarantee overall fairness due to potential proxy bias.
