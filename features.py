import numpy as np
import pandas as pd

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific engineered features for Telco Customer Churn."""
    data = df.copy()

    # 1. Required: count of subscribed services (based on original strings)
    data["num_services"] = (data[SERVICE_COLS] == "Yes").sum(axis=1)

    # 2. Required: average monthly spend (safe when tenure == 0)
    data["avg_monthly_spend"] = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / data["tenure"],
        0.0,
    )

    # 3. Required: automatic payment indicator
    data["is_autopay"] = (
        data["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
    )

    # 4. Required: tenure group buckets
    data["tenure_group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12", "13-24", "25-48", "49-60", "61+"],
    ).astype(str)

   # 5. Extra (safe for single-row inference & unit tests)
    if "Partner" in data.columns and "Dependents" in data.columns:
        data["has_family"] = (
            (data["Partner"] == "Yes") | (data["Dependents"] == "Yes")
        ).astype(int)
    # 6. Extra (fixed threshold instead of quantile to avoid leakage)
    data["is_vip"] = (
        (data["tenure"] > 45) | (data["TotalCharges"] >= 3800)
    ).astype(int)

    return data