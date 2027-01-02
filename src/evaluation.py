import os
import joblib
import matplotlib

matplotlib.use("Agg")  # save figures to files without opening windows

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from src.config import OUTPUT_DIR


def evaluate(fitted_grids: dict, X_test, y_test, output_dir: str = OUTPUT_DIR) -> pd.DataFrame:
    """Evaluate tuned models on test set, save metrics table and best model."""
    os.makedirs(output_dir, exist_ok=True)
    results = []
    best_model = None
    best_f1 = -1.0

    for name, grid in fitted_grids.items():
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
    results_df.to_csv(os.path.join(output_dir, "results_test.csv"), index=False)
    joblib.dump(best_model, os.path.join(output_dir, "best_model.joblib"))
    return results_df


# Final evaluation of the six saved models (no retraining)
MODELS_DIR = "models"
REPORTS_DIR = "reports"

MODEL_FILES = {
    "LogisticRegression": "logistic_regression.joblib",
    "DecisionTree": "decision_tree.joblib",
    "KNN": "knn.joblib",
    "NaiveBayes": "naive_bayes.joblib",
    "RandomForest": "random_forest.joblib",
    "GradientBoosting": "gradient_boosting.joblib",
}


def load_models(models_dir: str = MODELS_DIR) -> dict:
    """Load the fitted pipelines (preprocessor + model)."""
    return {
        name: joblib.load(os.path.join(models_dir, filename))
        for name, filename in MODEL_FILES.items()
    }


def score_models(models: dict, X, y) -> pd.DataFrame:
    """Compute the metrics of every model on the given data."""
    results = []
    for name, model in models.items():
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)[:, 1]
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y, y_pred),
            "Precision": precision_score(y, y_pred, zero_division=0),
            "Recall": recall_score(y, y_pred, zero_division=0),
            "F1": f1_score(y, y_pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, y_prob),
        })
    return pd.DataFrame(results).round(4)


def save_plots(models: dict, table: pd.DataFrame, best_name: str, X_test, y_test, output_dir: str):
    """Save the confusion matrix, ROC curves and F1/ROC_AUC bar chart."""
    ConfusionMatrixDisplay.from_estimator(
        models[best_name], X_test, y_test,
        display_labels=["No Churn", "Churn"], cmap="Blues",
    )
    plt.title(f"Confusion Matrix (Test) - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC Curves (Test)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "roc_curves.png"), dpi=150)
    plt.close(fig)

    ax = table.set_index("Model")[["F1", "ROC_AUC"]].plot.bar(figsize=(10, 6), ylim=(0, 1))
    ax.set_title("F1 and ROC_AUC by Model (Test)")
    ax.set_xlabel("")
    ax.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "f1_roc_auc_comparison.png"), dpi=150)
    plt.close()


def main():
    # Imported here so that run_pipeline.py can keep using evaluate() on its own
    from src.preprocessing import prepare_data

    _, X_val, X_test, _, y_val, y_test, _ = prepare_data()
    os.makedirs(REPORTS_DIR, exist_ok=True)

    models = load_models()
    test = score_models(models, X_test, y_test).sort_values("F1", ascending=False)
    val = score_models(models, X_val, y_val)

    # The best model is chosen on Validation, so that Test stays an unbiased estimate
    best_name = val.sort_values(["F1", "ROC_AUC"], ascending=False).iloc[0]["Model"]

    comparison = val[["Model", "F1", "ROC_AUC"]].merge(
        test[["Model", "F1", "ROC_AUC"]], on="Model", suffixes=("_val", "_test")
    )
    comparison["F1_gap"] = (comparison["F1_val"] - comparison["F1_test"]).round(4)
    comparison["ROC_AUC_gap"] = (comparison["ROC_AUC_val"] - comparison["ROC_AUC_test"]).round(4)
    comparison = comparison.sort_values("F1_test", ascending=False)

    test.to_csv(os.path.join(REPORTS_DIR, "test_metrics.csv"), index=False)
    comparison.to_csv(os.path.join(REPORTS_DIR, "val_vs_test.csv"), index=False)
    save_plots(models, test, best_name, X_test, y_test, REPORTS_DIR)

    print("\nTest metrics (sorted by F1):")
    print(test.to_string(index=False))
    print("\nValidation vs Test (gap = validation - test):")
    print(comparison.to_string(index=False))
    print(f"\nBest model (selected on Validation F1): {best_name}")


if __name__ == "__main__":
    main()
