import argparse
from features import add_features
from src.config import DATA_PATH, OUTPUT_DIR
from src.data import load_data
from src.eda import run_eda
from src.evaluation import evaluate
from src.preprocessing import build_preprocessor, split_data
from src.training import train_and_tune


def main():
    parser = argparse.ArgumentParser(description="Run Telco Customer Churn ML Pipeline")
    parser.add_argument("--data", type=str, default=DATA_PATH, help="Path to dataset CSV")
    args = parser.parse_args()

    df = load_data(args.data)
    run_eda(df, OUTPUT_DIR)
    df = add_features(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    preprocessor = build_preprocessor(X_train)
    fitted_grids = train_and_tune(preprocessor, X_train, y_train)
    results_df = evaluate(fitted_grids, X_test, y_test, OUTPUT_DIR)

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()