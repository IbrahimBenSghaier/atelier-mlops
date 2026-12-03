
"""Atelier 3 : pipeline Prefect pour le projet atelier-mlops."""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task


# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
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
        raise RuntimeError(
            f"Échec de la commande : {' '.join(cmd)}"
        )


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
def train_model_task():
    run_cmd(py("main.py", "--train"))


@task(name="Sauvegarder le modèle")
def save_model_task():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle non sauvegardé : {MODEL_PATH}"
        )

    print(f"Modèle sauvegardé : {MODEL_PATH}")


@task(name="Charger le modèle")
def load_model_task():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    print(f"Modèle prêt à être chargé : {MODEL_PATH}")


@task(name="Evaluer le modèle")
def evaluate_model_task():
    run_cmd(py("main.py", "--evaluate"))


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
def train_flow():
    prepare_data_task()
    train_model_task()
    save_model_task()


@flow(name="evaluate")
def evaluate_flow():
    load_model_task()
    evaluate_model_task()


@flow(name="all")
def all_flow():
    git_pull_task()
    install_dependencies()

    format_code()
    code_quality()
    code_security()
    unit_tests()

    prepare_data_task()
    train_model_task()
    save_model_task()
    evaluate_model_task()


# ------------------------------------------------------------------
# EXECUTION
# ------------------------------------------------------------------

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline Prefect"
    )

    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
    )

    args = parser.parse_args()

    FLOWS[args.flow]()
