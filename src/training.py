import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from src.config import SEED


def get_models():
    """Return dictionary of classical ML models and hyperparameter grids."""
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
            {"model__n_estimators": [100, 300], "model__max_depth": [5, 10, 15, 20], "model__min_samples_split": [2, 10, 20, 50]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.01, 0.05, 0.1, 0.2], "model__max_depth": [1, 2, 3, 5]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 11, 21, 31, 51, 71, 101], "model__weights": ["uniform", "distance"], "model__metric": ["euclidean", "manhattan"]},
        ),
        "NaiveBayes": (
            GaussianNB(),
                {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
        ),
    }


def train_and_tune(preprocessor, X_train, y_train):
    """Run 5-fold stratified GridSearchCV across all configured models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fitted_grids = {}

    for name, (clf, param_grid) in get_models().items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)
        fitted_grids[name] = grid

    return fitted_grids


def train_lr_dt_on_validation(
    preprocessor,
    X_train,
    y_train,
    X_val,
    y_val,
    output_dir="models",
):
    """
    Train and tune Logistic Regression and Decision Tree.
    Evaluate both models on validation data and save fitted pipelines.
    """

    os.makedirs(output_dir, exist_ok=True)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    models = get_models()

    selected_models = [
        "LogisticRegression",
        "DecisionTree",
    ]

    fitted_models = {}
    results = []

    for name in selected_models:

        clf, param_grid = models[name]

        # Combine preprocessing and classifier
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", clf),
            ]
        )

        # Tune hyperparameters using training data only
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )

        grid.fit(X_train, y_train)

        # Evaluate on validation data
        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_val)
        y_prob = best_model.predict_proba(X_val)[:, 1]

        metrics = {
            "Model": name,
            "Best_Params": str(grid.best_params_),
            "Accuracy": round(
                accuracy_score(y_val, y_pred), 4
            ),
            "Precision": round(
                precision_score(y_val, y_pred, zero_division=0), 4
            ),
            "Recall": round(
                recall_score(y_val, y_pred, zero_division=0), 4
            ),
            "F1": round(
                f1_score(y_val, y_pred, zero_division=0), 4
            ),
            "ROC_AUC": round(
                roc_auc_score(y_val, y_prob), 4
            ),
        }

        results.append(metrics)

        # Save complete fitted pipeline
        filename = {
            "LogisticRegression": "logistic_regression.joblib",
            "DecisionTree": "decision_tree.joblib",
        }[name]

        joblib.dump(
            best_model,
            os.path.join(output_dir, filename),
        )

        fitted_models[name] = best_model

        print(f"\n{name} completed.")
        print("Best parameters:", grid.best_params_)

    # Save validation metrics
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="F1",
        ascending=False,
    )

    results_df.to_csv(
        os.path.join(output_dir, "lr_dt_validation_metrics.csv"),
        index=False,
    )

    return fitted_models, results_df



def train_and_validate(files, metrics_file, preprocessor, X_train, y_train, X_val, y_val, output_dir="models"):
    """Tune each model with 5-fold CV, score it on validation data and save it."""
    os.makedirs(output_dir, exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = get_models()
    results = []

    for name, filename in files.items():
        clf, param_grid = models[name]
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)

        y_pred = grid.predict(X_val)
        y_prob = grid.predict_proba(X_val)[:, 1]
        results.append({
            "Model": name,
            "Best_Params": str(grid.best_params_),
            "Accuracy": round(accuracy_score(y_val, y_pred), 4),
            "Precision": round(precision_score(y_val, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_val, y_pred, zero_division=0), 4),
            "F1": round(f1_score(y_val, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_val, y_prob), 4),
        })
        joblib.dump(grid.best_estimator_, os.path.join(output_dir, filename))

    results_df = pd.DataFrame(results).sort_values(by="F1", ascending=False)
    results_df.to_csv(os.path.join(output_dir, metrics_file), index=False)
    return results_df

if __name__ == "__main__":
    from src.preprocessing import prepare_data

    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = prepare_data()
    fitted_models, results_df = train_lr_dt_on_validation(
        preprocessor, X_train, y_train, X_val, y_val
    )
    print("\nValidation Metrics:")
    print(results_df.to_string(index=False))
