import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import add_features

SEED = 42
TARGET = "Churn"
DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = "outputs"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def get_models():
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "DecisionTree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"model__max_depth": [3, 5, 7], "model__min_samples_split": [2, 10]},
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED),
            {"model__n_estimators": [100, 200], "model__max_depth": [5, 10]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"model__n_estimators": [100], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 11], "model__weights": ["uniform", "distance"]},
        ),
        "NaiveBayes": (
            GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-7]},
        ),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_data(DATA_PATH)
    df = add_features(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = []
    best_model = None
    best_f1 = -1.0

    for name, (clf, param_grid) in get_models().items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        y_pred = grid.predict(X_test)
        y_prob = grid.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
            "Best_Params": str(grid.best_params_),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1": round(f1_score(y_test, y_pred), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        }
        results.append(metrics)

        if metrics["F1"] > best_f1:
            best_f1 = metrics["F1"]
            best_model = grid.best_estimator_

    results_df = pd.DataFrame(results).sort_values(by="F1", ascending=False)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "results_test.csv"), index=False)
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_model.joblib"))
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()