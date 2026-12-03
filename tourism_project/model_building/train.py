
import json
import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)

ARTIFACT_DIR = Path("model_building/artifacts")
MODEL_PATH = Path("deployment/best_tourism_model.joblib")
METRICS_PATH = Path("deployment/model_metrics.json")
TARGET = "ProdTaken"

def train_model():
    # Load the train/test splits created by the preceding workflow job.
    X_train = pd.read_csv(ARTIFACT_DIR / "Xtrain.csv")
    X_test = pd.read_csv(ARTIFACT_DIR / "Xtest.csv")
    y_train = pd.read_csv(ARTIFACT_DIR / "ytrain.csv")[TARGET]
    y_test = pd.read_csv(ARTIFACT_DIR / "ytest.csv")[TARGET]

    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=42, class_weight="balanced", n_jobs=-1
        ))
    ])

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 12],
        "classifier__min_samples_split": [2, 5]
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    # Use the ngrok-exposed MLflow UI in the Colab development environment.
    # In GitHub Actions, MLFLOW_TRACKING_URI is not set, so use a local file store.
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Tourism_Package_Purchase_Prediction")

    with mlflow.start_run(run_name="RandomForest_GridSearch") as run:
        search.fit(X_train, y_train)

        # Log each hyperparameter combination as a nested MLflow run,
        # following the Week 3 experimentation-tracking example.
        cv_results = search.cv_results_
        for trial_index, parameter_set in enumerate(cv_results["params"]):
            with mlflow.start_run(nested=True):
                mlflow.log_params({key: str(value) for key, value in parameter_set.items()})
                mlflow.log_metric("mean_test_score", float(cv_results["mean_test_score"][trial_index]))
                mlflow.log_metric("std_test_score", float(cv_results["std_test_score"][trial_index]))

        best_model = search.best_estimator_

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "best_cv_f1": float(search.best_score_)
        }

        mlflow.log_params(search.best_params_)
        mlflow.log_param("model_family", "RandomForestClassifier")
        mlflow.log_param("cv_strategy", "StratifiedKFold(n_splits=3)")
        mlflow.log_param("scoring_metric", "f1")
        mlflow.log_param("parameter_grid", json.dumps(param_grid, sort_keys=True))
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("testing_rows", len(X_test))
        mlflow.log_metrics(metrics)

        # Preserve every hyperparameter combination and its cross-validation
        # results as an MLflow artifact, not only the selected best parameters.
        cv_results_path = ARTIFACT_DIR / "grid_search_cv_results.csv"
        pd.DataFrame(search.cv_results_).to_csv(cv_results_path, index=False)
        mlflow.log_artifact(str(cv_results_path), artifact_path="hyperparameter_search")
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)
        with open(METRICS_PATH, "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=4)

        print("MODEL TRAINING: COMPLETED")
        print("Best parameters:", search.best_params_)
        print("Best cross-validation F1:", round(search.best_score_, 4))
        print("Test metrics:", json.dumps(metrics, indent=4))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("Classification report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        print("MLflow run ID:", run.info.run_id)
        print("Saved model:", MODEL_PATH)
        print("Saved metrics:", METRICS_PATH)

    return best_model, metrics, y_test, y_pred

if __name__ == "__main__":
    train_model()
