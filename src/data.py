import pandas as pd
from src.config import DATA_PATH, TARGET


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load Telco Customer Churn CSV and apply baseline cleaning."""
    df = pd.read_csv(path)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df