import os
import joblib
import pandas as pd
from sklearn.metrics import (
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