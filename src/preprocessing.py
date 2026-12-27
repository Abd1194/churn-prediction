import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import NUMERIC_COLS, SEED, TARGET
from src.data import load_data
from features import add_features


def split_data(df: pd.DataFrame):
    """Split data into stratified 70/15/15 sets."""

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=SEED,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=SEED,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing transformer for numeric and categorical features."""

    numeric_cols = NUMERIC_COLS.copy()

    missing_cols = [
        col for col in numeric_cols
        if col not in X.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing numerical columns: {missing_cols}"
        )

    # All remaining columns are treated as categorical,
    # including binary indicators such as SeniorCitizen and is_vip.
    categorical_cols = [
        col for col in X.columns
        if col not in numeric_cols
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def prepare_data():
    """Load data, create features, split and build preprocessor."""

    # Load cleaned data and generate engineered features
    df = add_features(load_data())

    # Split data before fitting any preprocessing transformer
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Return an unfitted preprocessor for use inside ML pipelines
    preprocessor = build_preprocessor(X_train)

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor,
    )
