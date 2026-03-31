from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
import pandas as pd
import mlflow
import mlflow.sklearn

# =========================
# Load Dataset
# =========================
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Model
# =========================
rf = RandomForestClassifier(random_state=42)

# =========================
# Parameter Grid
# =========================
param_grid = {
    'n_estimators': [10, 50, 100],
    'max_depth': [None, 10, 20, 30]
}

# =========================
# Randomized Search (FASTER)
# =========================
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=5,          # try only 5 combinations
    cv=3,              # reduce folds
    n_jobs=2,          # limit CPU usage
    verbose=2,
    random_state=42
)

# =========================
# MLflow Setup
# =========================
mlflow.set_experiment("breast-cancer-rf-hp")

with mlflow.start_run():

    # Train model
    random_search.fit(X_train, y_train)

    # Best results
    best_params = random_search.best_params_
    best_score = random_search.best_score_

    # =========================
    # Log Params & Metrics
    # =========================
    mlflow.log_params(best_params)
    mlflow.log_metric("accuracy", best_score)

    # =========================
    # Log Training Data
    # =========================
    train_df = X_train.copy()
    train_df['target'] = y_train
    mlflow.log_input(mlflow.data.from_pandas(train_df), context="training")

    # =========================
    # Log Testing Data
    # =========================
    test_df = X_test.copy()
    test_df['target'] = y_test
    mlflow.log_input(mlflow.data.from_pandas(test_df), context="testing")

    # =========================
    # Log Model
    # =========================
    mlflow.sklearn.log_model(
        random_search.best_estimator_,
        "random_forest_model"
    )

    # =========================
    # Tags
    # =========================
    mlflow.set_tag("author", "Pragyan")

# =========================
# Output
# =========================
print("Best Parameters:", best_params)
print("Best Score:", best_score)