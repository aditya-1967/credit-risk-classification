import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import lightgbm as lgb


def get_shap_values(model: lgb.LGBMClassifier,
                    X_test: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Compute SHAP values for LightGBM model using TreeExplainer.

    TreeExplainer uses the tree structure directly — much faster than
    model-agnostic methods like KernelExplainer.

    Handles SHAP version differences:
        Old SHAP: shap_values is list of 2 arrays [class_0, class_1]
        New SHAP: shap_values is list of 1 array (positive class only)

    Args:
        model:  fitted LGBMClassifier
        X_test: test features as numpy array

    Returns:
        shap_for_default: array of shape (n_samples, n_features)
        base_value:       model's baseline prediction in log-odds space
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        if len(shap_values) == 1:
            # New SHAP behaviour
            shap_for_default = shap_values[0]
            base_value = explainer.expected_value
            if isinstance(base_value, np.ndarray):
                base_value = base_value[0]
        else:
            # Old SHAP behaviour
            shap_for_default = shap_values[1]
            base_value = explainer.expected_value[1]
    else:
        shap_for_default = shap_values
        base_value = explainer.expected_value

    # base_value is in log-odds space — convert to probability for interpretability
    base_prob = 1 / (1 + np.exp(-base_value))
    print(f"Base value (log-odds):   {base_value:.4f}")
    print(f"Base value (probability): {base_prob:.4f}")

    return shap_for_default, base_value


def plot_beeswarm(shap_for_default: np.ndarray, X_test: np.ndarray,
                  feature_names: list, save_path: str = "../data/shap_summary.png"):
    """
    Beeswarm summary plot — global feature importance.

    Each dot = one test sample.
    X axis  = SHAP value (right = pushes toward default, left = away).
    Colour  = feature value (red = high, blue = low).
    Features ranked by mean absolute SHAP value.

    Args:
        shap_for_default: SHAP values array (n_samples, n_features)
        X_test:           test features as numpy array
        feature_names:    list of feature name strings
        save_path:        output path for saved figure
    """
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_for_default,
        X_test,
        feature_names=feature_names,
        show=False
    )
    plt.title("Global Feature Importance (SHAP Beeswarm)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")


def plot_waterfall(shap_for_default: np.ndarray, base_value: float,
                   X_test: np.ndarray, feature_names: list,
                   sample_idx: int = 0,
                   save_path: str = "../data/shap_waterfall.png"):
    """
    Waterfall plot — explains a single prediction.

    Starts from base_value (average model output).
    Each bar shows how much one feature pushed the prediction up or down.
    Final value = model's actual prediction for this specific applicant.

    Args:
        shap_for_default: SHAP values array (n_samples, n_features)
        base_value:       model baseline in log-odds
        X_test:           test features as numpy array
        feature_names:    list of feature name strings
        sample_idx:       which test sample to explain (default 0)
        save_path:        output path for saved figure
    """
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_for_default[sample_idx],
            base_values=base_value,
            data=X_test[sample_idx],
            feature_names=feature_names
        ),
        show=False
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")


def get_feature_importance_table(shap_for_default: np.ndarray,
                                  feature_names: list) -> pd.DataFrame:
    """
    Return a DataFrame of features ranked by mean absolute SHAP value,
    with direction (increases or decreases default risk).

    Args:
        shap_for_default: SHAP values array (n_samples, n_features)
        feature_names:    list of feature name strings

    Returns:
        DataFrame sorted by mean_abs_shap descending
    """
    mean_abs = np.abs(shap_for_default).mean(axis=0)
    mean_dir = shap_for_default.mean(axis=0)

    df = pd.DataFrame({
        "feature":       feature_names,
        "mean_abs_shap": mean_abs,
        "direction":     ["↑ increases risk" if v > 0
                          else "↓ decreases risk" for v in mean_dir]
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return df