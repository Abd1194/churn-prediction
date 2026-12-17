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