import pandas as pd


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw UCI attribute names to readable column names."""
    column_names = {
        "Attribute1":  "Checking_status",
        "Attribute2":  "Duration",
        "Attribute3":  "Credit_history",
        "Attribute4":  "Purpose",
        "Attribute5":  "Credit_amount",
        "Attribute6":  "Savings_status",
        "Attribute7":  "Employment",
        "Attribute8":  "Installment_rate",
        "Attribute9":  "Personal_status",
        "Attribute10": "Other_parties",
        "Attribute11": "Residence_since",
        "Attribute12": "Property_magnitude",
        "Attribute13": "Age",
        "Attribute14": "Other_payment_plans",
        "Attribute15": "Housing",
        "Attribute16": "Existing_credits",
        "Attribute17": "Job",
        "Attribute18": "Num_dependents",
        "Attribute19": "Telephone",
        "Attribute20": "Foreign_worker"
    }
    return df.rename(columns=column_names)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build domain-driven features on top of raw columns.

    Features added:
        monthly_burden  — credit amount per month of loan duration.
                          Captures repayment pressure; +1 avoids division by zero.
        loan_intensity  — binary flag: large loan AND short duration.
                          Represents maximum repayment pressure combination.
                          Counterintuitively predicts LOWER default (bank screening).
        age_group       — ordinal age bins replacing raw continuous age.
                          Age is not linear in risk across its full range.

    Encoding:
        All categorical columns one-hot encoded via pd.get_dummies.
        drop_first=True removes one column per feature to avoid multicollinearity
        (e.g. age_group_young is the reference category, implied when all others = 0).
    """
    df = df.copy()  # never mutate the original DataFrame

    # Feature 1: monthly repayment burden
    df["monthly_burden"] = df["Credit_amount"] / (df["Duration"] + 1)

    # Feature 2: high amount + short duration combination
    high_amount    = df["Credit_amount"] > df["Credit_amount"].median()
    short_duration = df["Duration"] < df["Duration"].median()
    df["loan_intensity"] = (high_amount & short_duration).astype(int)

    # Feature 3: age risk segment
    df["age_group"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 50, 100],
        labels=["young", "mid", "senior", "elder"]
    )

    # Encode all categoricals to numeric
    df = pd.get_dummies(df, drop_first=True)

    return df


def prepare_target(y: pd.Series) -> pd.Series:
    """
    Recode target from UCI convention (1=good, 2=bad)
    to standard binary (0=no default, 1=default).

    This ensures 'positive class = 1 = the thing we predict'
    which is assumed by all sklearn metrics (recall, ROC-AUC etc).
    """
    return (y == 2).astype(int)