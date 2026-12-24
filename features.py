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

    # 1. Count of subscribed services (safe for tests and original string values)
    available_services = [col for col in SERVICE_COLS if col in data.columns]
    if available_services:
        data["num_services"] = (data[available_services] == "Yes").sum(axis=1)

    # 2. Average monthly spend (safe when tenure == 0)
    if "tenure" in data.columns and "TotalCharges" in data.columns:
        total_charges = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0.0)
        data["avg_monthly_spend"] = np.where(
            data["tenure"] > 0, total_charges / data["tenure"], 0.0
        )

    # 3. Automatic payment indicator
    if "PaymentMethod" in data.columns:
        data["is_autopay"] = (
            data["PaymentMethod"]
            .astype(str)
            .str.contains("automatic", case=False, na=False)
            .astype(int)
        )

    # 4. Tenure group buckets
    if "tenure" in data.columns:
        bins = [-1, 12, 24, 48, 60, np.inf]
        labels = ["0-12", "13-24", "25-48", "49-60", "61+"]
        data["tenure_group"] = pd.cut(
            data["tenure"], bins=bins, labels=labels
        ).astype(str)

    # 5. Extra: has partner or dependents (safe for unit tests)
    if "Partner" in data.columns and "Dependents" in data.columns:
        data["has_family"] = (
            (data["Partner"] == "Yes") | (data["Dependents"] == "Yes")
        ).astype(int)

    # 6. Extra: VIP customer (fixed threshold to avoid data leakage)
    if "tenure" in data.columns and "TotalCharges" in data.columns:
        total_charges = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0.0)
        data["is_vip"] = ((data["tenure"] > 45) | (total_charges >= 3800)).astype(int)

    return data