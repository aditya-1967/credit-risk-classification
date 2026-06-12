import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")


def get_models(scale_pos_weight: float) -> dict:
    """
    Return the three model definitions.

    Each model handles class imbalance differently:
        Logistic Regression — class_weight='balanced' upweights minority during training
        XGBoost             — scale_pos_weight = ratio of negatives to positives
        LightGBM            — class_weight='balanced' same as LR

    Args:
        scale_pos_weight: ratio of negative to positive samples in training set.
                          Computed as: n_negative / n_positive.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            # StandardScaler required for LR — features on different scales
            # (Age vs Credit_amount) would dominate unfairly without it
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000
            ))
        ]),
        "XGBoost": xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            verbosity=0
        ),
        "LightGBM": lgb.LGBMClassifier(
            class_weight="balanced",
            random_state=42,
            verbose=-1
        )
    }


def run_cross_validation(models: dict, X_train: np.ndarray,
                          y_train: np.ndarray, n_splits: int = 5) -> dict:
    """
    Run stratified k-fold cross-validation on real training data.

    NOTE: CV is intentionally run on raw (non-SMOTE) data to avoid leakage.
    Applying SMOTE before CV inflates scores because synthetic samples from
    the full training set leak into validation folds.

    Args:
        models:   dict of {name: model} from get_models()
        X_train:  raw training features (no SMOTE)
        y_train:  raw training labels (no SMOTE)
        n_splits: number of folds (default 5)

    Returns:
        dict of {name: {"mean": float, "std": float}}
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    # Stratified = each fold preserves the class ratio
    # Essential for imbalanced data — without it some folds could have very few defaults

    results = {}
    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train,
            cv=skf,
            scoring="roc_auc"
            # ROC-AUC not accuracy — with 70/30 imbalance, predicting 'no default'
            # always gives 70% accuracy but zero recall on defaults
        )
        results[name] = {"mean": scores.mean(), "std": scores.std()}
        print(f"{name:25s}: ROC-AUC = {scores.mean():.4f} ± {scores.std():.4f}")

    return results


def apply_smote(X_train: np.ndarray,
                y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to training data only.

    SMOTE creates synthetic minority samples by interpolating between
    real minority samples in feature space. Each synthetic point lies on
    the line between a real default sample and one of its k nearest neighbours.

    CRITICAL: Never apply SMOTE to test data. Test data must reflect
    real-world distribution — synthetic samples would make metrics meaningless.

    Returns:
        X_smote, y_smote: balanced training arrays
    """
    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train, y_train)

    print(f"Before SMOTE: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"After SMOTE:  {pd.Series(y_smote).value_counts().to_dict()}")

    return X_smote, y_smote


def evaluate_models(models: dict, X_smote: np.ndarray, y_smote: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Train each model on SMOTE data, evaluate on real test set.

    Args:
        models:  dict of {name: model} from get_models()
        X_smote: SMOTE-balanced training features
        y_smote: SMOTE-balanced training labels
        X_test:  held-out test features (never SMOTEd)
        y_test:  held-out test labels

    Returns:
        dict of trained models {name: fitted_model}
    """
    trained_models = {}

    for name, model in models.items():
        model.fit(X_smote, y_smote)

        y_proba = model.predict_proba(X_test)[:, 1]
        # [:, 1] = probability of class 1 (default)
        # We use probabilities not hard predictions for ROC-AUC

        y_pred  = (y_proba > 0.5).astype(int)
        test_auc = roc_auc_score(y_test, y_proba)

        print(f"\n{'='*45}")
        print(f"{name}")
        print(f"Test ROC-AUC: {test_auc:.4f}")
        print(classification_report(
            y_test, y_pred,
            target_names=["no default", "default"]
        ))

        trained_models[name] = model

    return trained_models