import pandas as pd
import joblib
from pathlib import Path

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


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
        X, y, test_size=0.2, random_state=1
    )

    return X_train, X_test, y_train, y_test


# 2. Train model
def train_model(X_train, y_train):

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    return model


# 3. Evaluate model
def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy score: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return accuracy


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
