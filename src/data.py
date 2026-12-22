import pandas as pd
from src.config import DATA_PATH, TARGET


def manipulate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Check for duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"There are {dup_count} duplicated rows")
    else:
        print("There are no duplicated rows")

    # Strip whitespace only (do NOT lowercase or encode feature columns)
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    # Check for inconsistent values (null or empty strings)
    for col in df.columns:
        na_count = df[col].isna().sum()
        space_count = (df[col] == "").sum()
        if na_count > 0 or space_count > 0:
            print(f"Column {col} has {na_count} null values and {space_count} empty cells")

    # Convert TotalCharges to numeric; empty cells correspond to tenure == 0 -> fill with 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Drop unusable ID column
    df = df.drop(columns="customerID", errors="ignore")

    # Encode only the target column (Churn: Yes -> 1, No -> 0)
    if TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    print("Data cleaned successfully")
    return df


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(df.head())
    rows, cols = df.shape
    print(f"DataFrame has {cols} columns and {rows} records")
    print(df.dtypes)
    print(df.sample(10, random_state=42))
    df = manipulate(df)
    return df


if __name__ == "__main__":
    load_data()