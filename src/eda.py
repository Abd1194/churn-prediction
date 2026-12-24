import os
import pandas as pd
from src.config import OUTPUT_DIR, TARGET


def run_eda(df: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> dict:
    """Generate baseline dataset summary statistics for EDA."""
    os.makedirs(output_dir, exist_ok=True)
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "churn_rate": round(float(df[TARGET].mean()), 4) if TARGET in df.columns else None,
    }
    return summary