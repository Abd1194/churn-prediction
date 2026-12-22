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

    # calculate how many services each customer has subscribed
    additional_internet_services = ["MultipleLines", "OnlineSecurity", "OnlineBackup",
             "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    data["service_count"] = (
        (data["PhoneService"] == 1).astype(int)
        + (data["InternetService"] >= 1).astype(int)
        + (data[additional_internet_services] == 2).sum(axis=1)
        )

    #add autopay feature, know who user is pay automatically and who not
    data["AutoPay"] = data["PaymentMethod"].isin([2, 3]).astype("Int64")

    #set vip customer when tenure >45 or TotalCharges >=Q3
    q3 = data["TotalCharges"].quantile(0.75)
    data["is_vip"] = ((data["tenure"] > 45) | (data["TotalCharges"] >= q3)).astype("Int64")

    #know user who have partner or dependent
    data["has_family"] = ((data["Partner"] == 1) | (data["Dependents"] == 1)).astype("Int64")

    return data