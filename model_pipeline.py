import os
import subprocess  # nosec B404
import tempfile
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# MLflow : adresse du serveur et experiment du projet
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "atelier-mlops"
MODEL_NAME = "RandomForestClassifier"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 1
MODEL_RANDOM_STATE = 42


def get_git_commit():
    """Hash court du commit Git courant (relie le run au code)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )  # nosec B603 B607
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# 1. Prepare data
def prepare_data(data_path="Churn_Modelling.csv"):

    csv_path = Path(data_path)

    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parent / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    # Load dataset
    df = pd.read_csv(csv_path)

    # Check required columns
    required_columns = [
        "RowNumber",
        "CustomerId",
        "Surname",
        "Geography",
        "Gender",
        "Exited",
    ]

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Encode Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Remove unnecessary columns
    df = df.drop(["Surname", "Geography"], axis=1)

    # Separate features and target
    X = df.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = df["Exited"]

    # Split dataset: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test


# 2. Train model
def train_model(X_train, y_train, n_estimators=100, max_depth=None, run_name=None):
    """Entraîne le modèle dans un run MLflow et renvoie (model, run_id)."""

    mlflow.set_experiment(EXPERIMENT_NAME)

    if run_name is None:
        run_name = f"rf-{n_estimators}-arbres-depth-{max_depth or 'none'}"

    with mlflow.start_run(run_name=run_name) as run:

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "random_state": MODEL_RANDOM_STATE,
                "test_size": TEST_SIZE,
                "split_random_state": SPLIT_RANDOM_STATE,
                "train_rows": X_train.shape[0],
                "n_features": X_train.shape[1],
            }
        )

        mlflow.set_tags(
            {
                "author": "IbrahimBenSghaier",
                "model_name": MODEL_NAME,
                "git_commit": get_git_commit(),
            }
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=MODEL_RANDOM_STATE,
        )

        model.fit(X_train, y_train)

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        run_id = run.info.run_id

    print(f"MLflow run: {run_id}")

    return model, run_id


# 3. Evaluate model
def evaluate_model(model, X_test, y_test, run_id=None):
    """Évalue le modèle ; si run_id est fourni, logue dans ce run MLflow."""

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    report = classification_report(y_test, y_pred)

    print(f"Accuracy score: {metrics['accuracy'] * 100:.2f}%")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    if run_id is not None:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)

            with tempfile.TemporaryDirectory() as tmp_dir:
                cm_path = Path(tmp_dir) / "confusion_matrix.png"
                ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
                plt.title("Matrice de confusion")
                plt.savefig(cm_path)
                plt.close()
                mlflow.log_artifact(str(cm_path))

                report_path = Path(tmp_dir) / "classification_report.txt"
                report_path.write_text(report, encoding="utf-8")
                mlflow.log_artifact(str(report_path))

    return metrics["accuracy"]


# 4. Save model
def save_model(model, model_path="model.joblib"):

    path = Path(model_path)

    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    joblib.dump(model, path)

    print(f"Model saved to {path}")


# 5. Load model
def load_model(model_path="model.joblib"):

    path = Path(model_path)

    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    model = joblib.load(path)

    print(f"Model loaded from {path}")

    return model


# 6. Predict
FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def predict(model, features):
    """Predict churn for one customer."""

    # Vérifier les caractéristiques manquantes
    missing = [column for column in FEATURE_COLUMNS if column not in features]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    # Construire le DataFrame dans l'ordre exact de l'entraînement
    input_data = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    # Effectuer la prédiction
    prediction = model.predict(input_data)

    return int(prediction[0])
