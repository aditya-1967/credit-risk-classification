# Credit Risk Classification — End-to-End ML Pipeline

Binary classification on the German Credit dataset (UCI, 1000 applicants).
Full pipeline: EDA → feature engineering → imbalance handling → 
three models → SHAP explainability.

## Results

| Model               | CV ROC-AUC    | Test ROC-AUC | Default Recall |
|---------------------|---------------|--------------|----------------|
| Logistic Regression | 0.756 ±0.051  | 0.792        | 80%            |
| XGBoost             | 0.765 ±0.047  | 0.791        | 52%            |
| LightGBM            | 0.772 ±0.047  | 0.786        | 57%            |

All models trained on stratified 80/20 split.
CV run on real training data (not SMOTE) to avoid synthetic data leakage.

## Key EDA Findings

**1. Duration is the strongest continuous predictor of default.**
Applicants in the longest loan quartile (≥30 months) defaulted at 44.3% —
more than double the shortest quartile (21.2%). Nearly monotonic increase
across all quartiles.

**2. Credit amount shows a U-shaped relationship with default risk.**
Both the smallest loans (30.8%) and largest loans (42.0%) default more than
mid-range loans (22–25%). Small loans likely reflect financial stress; large
loans carry repayment risk from sheer size.

**3. Monthly burden is a weaker signal than duration alone.**
We engineer it anyway — it captures repayment pressure per month as a 
distinct dimension — and it finishes 5th in SHAP importance, validating 
the engineering decision.

## SHAP Top Features (Global)

| Rank | Feature | Direction | Interpretation |
|------|---------|-----------|----------------|
| 1 | Checking_status (no account) | ↑ risk | No banking relationship = highest risk signal |
| 2 | Duration | ↑ risk | Longer loans → more defaults, confirms EDA |
| 3 | Credit_history (all paid duly) | ↓ risk | Good history strongly protective |
| 4 | Credit_amount | ↑ risk | Larger loans → higher risk |
| 5 | monthly_burden (engineered) | ↑ risk | Top 5 finish validates feature engineering |

## Technical Decisions

**Why ROC-AUC not accuracy?**
70/30 class imbalance means predicting "no default" always gives 70% 
accuracy but zero recall on defaults. ROC-AUC measures ranking quality 
regardless of threshold.

**Why Logistic Regression has the best default recall (80%)?**
`class_weight="balanced"` aggressively shifts the decision boundary toward
catching defaults at the cost of more false alarms. In credit risk, missing
a defaulter costs more than rejecting a good applicant — a bank might 
operationally prefer this despite similar ROC-AUC.

**SMOTE leakage note:**
Initial CV on SMOTE data showed inflated scores (LightGBM 0.910 CV vs 0.786
test). CV was corrected to run on real training data only. SMOTE applied 
only for final model training.

## Stack
`scikit-learn` · `XGBoost` · `LightGBM` · `SHAP` · `imbalanced-learn`

## Limitations
- Dataset from 1994 Germany — may not generalise to modern lending
- No temporal validation (train on early loans, test on recent)
- SMOTE synthetic samples introduce distributional assumptions
- LightGBM probability estimates uncalibrated due to class weighting
- UCI category codes (A14, A34 etc.) not mapped to readable labels in features

## Project Structure
```
credit-risk/
├── data/
│   ├── X_eng.csv          # engineered features
│   └── y.csv              # binary target
├── notebooks/
│   ├── 01_eda.ipynb        # EDA + feature engineering
│   ├── 02_modelling.ipynb  # training + evaluation
│   └── 03_explainability.ipynb  # SHAP analysis
├── src/
│   ├── features.py
│   ├── train.py
│   └── explain.py
└── README.md