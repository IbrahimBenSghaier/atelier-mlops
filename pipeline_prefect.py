"""Atelier 3 : pipeline Prefect pour le projet atelier-mlops."""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"

# 0.0.0.0 : acceptable en développement local (accès depuis Windows vers WSL)
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"
UI_PORT = "8501"
MLFLOW_PORT = "5000"

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]

TEST_EXAMPLE = '''"""Exemple de test unitaire."""


def test_addition():
    assert 1 + 1 == 2
'''


# ------------------------------------------------------------------
# FONCTIONS UTILITAIRES
# ------------------------------------------------------------------


def run_cmd(cmd: list) -> None:
    """Exécute une commande dans le dossier du projet."""

    print(f"$ {' '.join(cmd)}")

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=PROJECT_DIR,
    )  # nosec B603

    print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(f"Échec de la commande : {' '.join(cmd)}")


def py(*args: str) -> list:
    """Utilise le Python de l'environnement virtuel actif."""
    return [sys.executable, *args]


# ------------------------------------------------------------------
# TASKS
# ------------------------------------------------------------------


@task(name="Synchroniser le dépôt Git")
def git_pull_task():
    run_cmd(["git", "pull"])


@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd(
        py(
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        )
    )


@task(name="Formatage du code")
def format_code():
    run_cmd(py("-m", "black", *FILES))


@task(name="Qualité du code")
def code_quality():
    run_cmd(
        py(
            "-m",
            "flake8",
            "--max-line-length=100",
            *FILES,
        )
    )


@task(name="Sécurité du code")
def code_security():
    run_cmd(py("-m", "bandit", "-q", *FILES))


@task(name="Tests unitaires")
def unit_tests():
    tests_dir = PROJECT_DIR / "tests"
    tests_dir.mkdir(exist_ok=True)

    example = tests_dir / "test_example.py"

    if not example.exists():
        example.write_text(
            TEST_EXAMPLE,
            encoding="utf-8",
        )

    run_cmd(py("-m", "pytest", "tests", "-v"))


@task(name="Préparation des données")
def prepare_data_task():
    run_cmd(py("main.py", "--prepare"))


@task(name="Entraînement du modèle")
def train_model_task(n_estimators: int = 100, max_depth: int | None = None) -> str:
    X_train, X_test, y_train, y_test = prepare_data()
    model, run_id = train_model(
        X_train, y_train, n_estimators=n_estimators, max_depth=max_depth
    )
    save_model(model)
    return run_id


@task(name="Sauvegarder le modèle")
def save_model_task():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle non sauvegardé : {MODEL_PATH}")

    print(f"Modèle sauvegardé : {MODEL_PATH}")


@task(name="Charger le modèle")
def load_model_task():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    print(f"Modèle prêt à être chargé : {MODEL_PATH}")


@task(name="Evaluer le modèle")
def evaluate_model_task(run_id: str | None = None):
    X_train, X_test, y_train, y_test = prepare_data()
    model = load_model()
    evaluate_model(model, X_test, y_test, run_id=run_id)


@task(name="Lancer le serveur MLflow")
def run_mlflow_task():
    cmd = py(
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        API_HOST,
        "--port",
        MLFLOW_PORT,
    )
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)  # nosec B603


@task(name="Lancer l'API FastAPI")
def run_api_task():
    cmd = py(
        "-m", "uvicorn", "app:app", "--reload", "--host", API_HOST, "--port", API_PORT
    )
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)  # nosec B603


@task(name="Lancer l'interface Streamlit")
def run_ui_task():
    cmd = py(
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        UI_PORT,
        "--server.headless",
        "true",
    )
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)  # nosec B603


# ------------------------------------------------------------------
# FLOWS
# ------------------------------------------------------------------


@flow(name="code")
def code_flow():
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train")
def train_flow(n_estimators: int = 100, max_depth: int | None = None):
    prepare_data_task()
    run_id = train_model_task(n_estimators, max_depth)
    save_model_task()
    evaluate_model_task(run_id)


@flow(name="evaluate")
def evaluate_flow():
    load_model_task()
    evaluate_model_task()


@flow(name="api")
def api_flow():
    run_api_task()


@flow(name="ui")
def ui_flow():
    run_ui_task()


@flow(name="mlflow")
def mlflow_flow():
    run_mlflow_task()


@flow(name="all")
def all_flow(n_estimators: int = 100, max_depth: int | None = None):
    git_pull_task()
    install_dependencies()

    format_code()
    code_quality()
    code_security()
    unit_tests()

    prepare_data_task()
    run_id = train_model_task(n_estimators, max_depth)
    save_model_task()
    evaluate_model_task(run_id)


# ------------------------------------------------------------------
# EXECUTION
# ------------------------------------------------------------------

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "api": api_flow,
    "ui": ui_flow,
    "mlflow": mlflow_flow,
}

TRAINING_FLOWS = {"all", "train", "entrainement"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")

    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
    )

    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)

    args = parser.parse_args()

    if args.flow in TRAINING_FLOWS:
        FLOWS[args.flow](n_estimators=args.n_estimators, max_depth=args.max_depth)
    else:
        FLOWS[args.flow]()
