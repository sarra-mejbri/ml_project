import argparse
import os
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger


from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    log_to_mlflow,
)

PROJECT_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable  # python du venv actif
MODEL_PATH = PROJECT_DIR / "model.joblib"
DATA_PATH = str(PROJECT_DIR / "adult.csv")
REQUIREMENTS = PROJECT_DIR / "requirements.txt"


# Docker (atelier 6) : à adapter ou à passer en variables d'environnement
DOCKER_USER = os.getenv("DOCKER_USER", "ton_user_dockerhub")
IMAGE_NAME = os.getenv("IMAGE_NAME", "sarra_mejbri_classe_mlops")
IMAGE_TAG = os.getenv("IMAGE_TAG", "latest")
CONTAINER_NAME = "fastapi-mlflow-app"
LOCAL_IMAGE = f"{IMAGE_NAME}:{IMAGE_TAG}"
HUB_IMAGE = f"{DOCKER_USER}/{IMAGE_NAME}:{IMAGE_TAG}"

# Image du serveur MLflow (excellence)
MLFLOW_IMAGE = os.getenv("MLFLOW_IMAGE", "sarra_mejbri_4dasi9_mlflow")
MLFLOW_CONTAINER = "mlflow-server"
HUB_MLFLOW_IMAGE = f"{DOCKER_USER}/{MLFLOW_IMAGE}:latest"

CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def _run(cmd, allow_fail=False):
    """Lance une commande shell et logge sa sortie."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd, cwd=PROJECT_DIR, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0 and not allow_fail:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


REPO_URL = "https://github.com/sarra-mejbri/ml_project.git"


@task(name="fetch-repo")
def fetch_repo():
    logger = get_run_logger()
    if (PROJECT_DIR / ".git").exists():
        logger.info("Dépôt présent : récupération des dernières modifications")
        _run(["git", "pull", "origin", "main"], allow_fail=True)
    else:
        logger.info("Dépôt absent : clonage depuis %s", REPO_URL)
        _run(["git", "clone", REPO_URL, "."], allow_fail=True)


# ---------------------------------------------------------------------------
# Tasks - dépendances
# ---------------------------------------------------------------------------
@task(name="install-dependencies")
def install_dependencies():
    _run([PYTHON, "-m", "pip", "install", "-q", "-r", str(REQUIREMENTS)])


# ---------------------------------------------------------------------------
# Tasks - suivi du code (étape 4)
# ---------------------------------------------------------------------------
@task(name="format-code")
def format_code():
    _run([PYTHON, "-m", "black", *CODE_FILES])


@task(name="code-quality")
def code_quality():
    # allow_fail=True : on signale les problèmes sans bloquer tout le pipeline
    _run(
        [PYTHON, "-m", "flake8", "--max-line-length=100", *CODE_FILES],
        allow_fail=True,
    )


@task(name="code-security")
def code_security():
    _run([PYTHON, "-m", "bandit", "-q", *CODE_FILES], allow_fail=True)


@task(name="unit-tests")
def unit_tests():
    _run([PYTHON, "-m", "pytest", "tests/", "-v"])


@task(name="prepare-data")
def task_prepare_data():
    logger = get_run_logger()
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
    logger.info("Données prêtes : train=%s, test=%s", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


@task(name="train-model")
def task_train_model(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="save-model")
def task_save_model(model):
    save_model(model, MODEL_PATH)
    get_run_logger().info("Modèle sauvegardé : %s", MODEL_PATH)


@task(name="load-model")
def task_load_model():
    return load_model(MODEL_PATH)


@task(name="evaluate-model")
def task_evaluate_model(model, X_test, y_test):
    metrics = evaluate_model(model, X_test, y_test)
    get_run_logger().info("Métriques : %s", metrics)
    return metrics


# ---------------------------------------------------------------------------
# Tasks - MLflow (atelier 5)
# ---------------------------------------------------------------------------
@task(name="log-mlflow")
def task_log_mlflow(model, metrics, run_name):
    run_id = log_to_mlflow(model, metrics, run_name=run_name, model_path=MODEL_PATH)
    get_run_logger().info("Run MLflow enregistré : %s (voir http://127.0.0.1:5000)", run_id)
    return run_id


@task(name="run-mlflow-ui")
def run_mlflow_ui():
    get_run_logger().info("Interface MLflow sur http://127.0.0.1:5000 (Ctrl+C pour arrêter)")
    subprocess.run(  # nosec B603
        [
            PYTHON, "-m", "mlflow", "ui",
            "--backend-store-uri", f"sqlite:///{PROJECT_DIR / 'mlflow.db'}",
            "--host", "0.0.0.0", "--port", "5000",
        ],
        cwd=PROJECT_DIR,
        check=False,
    )


# ---------------------------------------------------------------------------
# Tasks - Docker (atelier 6)
# ---------------------------------------------------------------------------
@task(name="docker-build")
def docker_build():
    _run(["docker", "build", "-t", LOCAL_IMAGE, "."])
    _run(["docker", "images", IMAGE_NAME])


@task(name="docker-push")
def docker_push():
    _run(["docker", "tag", LOCAL_IMAGE, HUB_IMAGE])
    _run(["docker", "push", HUB_IMAGE])
    get_run_logger().info("Image publiée : https://hub.docker.com/r/%s/%s", DOCKER_USER, IMAGE_NAME)


@task(name="docker-run")
def docker_run():
    # Supprime l'ancien conteneur s'il existe, puis lance le nouveau
    _run(["docker", "rm", "-f", CONTAINER_NAME], allow_fail=True)
    _run(["docker", "run", "-d", "--name", CONTAINER_NAME, "-p", "8000:8000", LOCAL_IMAGE])
    _run(["docker", "ps", "--filter", f"name={CONTAINER_NAME}"])
    get_run_logger().info("API conteneurisée : http://127.0.0.1:8000/docs")


@task(name="docker-build-mlflow")
def docker_build_mlflow():
    _run(["docker", "build", "-f", "Dockerfile.mlflow", "-t", MLFLOW_IMAGE, "."])


@task(name="docker-run-mlflow")
def docker_run_mlflow():
    _run(["docker", "rm", "-f", MLFLOW_CONTAINER], allow_fail=True)
    _run([
        "docker", "run", "-d", "--name", MLFLOW_CONTAINER,
        "-p", "5000:5000", "-v", "mlflow_data:/mlflow", MLFLOW_IMAGE,
    ])
    get_run_logger().info(
        "Serveur MLflow conteneurisé : http://127.0.0.1:5000 "
        "(export MLFLOW_TRACKING_URI=http://127.0.0.1:5000 pour y envoyer les runs)"
    )


@task(name="docker-push-mlflow")
def docker_push_mlflow():
    _run(["docker", "tag", MLFLOW_IMAGE, HUB_MLFLOW_IMAGE])
    _run(["docker", "push", HUB_MLFLOW_IMAGE])


# ---------------------------------------------------------------------------
# Task - lancement de l'API FastAPI (atelier 4)
# ---------------------------------------------------------------------------
@task(name="run-api")
def run_api():
    get_run_logger().info("API sur http://127.0.0.1:8000/docs (Ctrl+C pour arrêter)")
    subprocess.run(  # nosec B603
        [PYTHON, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=PROJECT_DIR,
        check=False,
    )


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------
@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train():
    X_train, X_test, y_train, y_test = task_prepare_data()
    model = task_train_model(X_train, y_train)
    task_save_model(model)
    metrics = task_evaluate_model(model, X_test, y_test)
    task_log_mlflow(model, metrics, "train")


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    # On a besoin du jeu de test pour évaluer le modèle chargé
    _, X_test, _, y_test = task_prepare_data()
    model = task_load_model()
    task_evaluate_model(model, X_test, y_test)


@flow(name="all", log_prints=True)
def flow_all():
    fetch_repo()  # 0 - récupération du projet
    install_dependencies()  # 1
    flow_code()  # étapes code AVANT la data
    X_train, X_test, y_train, y_test = task_prepare_data()  # 2
    model = task_train_model(X_train, y_train)  # 3
    task_save_model(model)  # 4
    metrics = task_evaluate_model(model, X_test, y_test)  # 6
    task_log_mlflow(model, metrics, "all")  # 7 - suivi MLflow


@flow(name="api", log_prints=True)
def flow_api():
    run_api()


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    run_mlflow_ui()


@flow(name="cd", log_prints=True)
def flow_cd():
    """Déploiement continu : construire, publier puis lancer l'image Docker."""
    docker_build()
    docker_push()
    docker_run()


@flow(name="docker", log_prints=True)
def flow_docker():
    """Construire et lancer l'image en local, sans publier sur Docker Hub."""
    docker_build()
    docker_run()


@flow(name="mlflow-docker", log_prints=True)
def flow_mlflow_docker():
    """Excellence : construire, publier et lancer l'image du serveur MLflow."""
    docker_build_mlflow()
    docker_push_mlflow()
    docker_run_mlflow()


FLOWS = {
    "all": flow_all,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "code": flow_code,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "docker": flow_docker,
    "cd": flow_cd,
    "mlflow-docker": flow_mlflow_docker,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline MLOps Prefect")
    parser.add_argument("--flow", required=True, choices=FLOWS.keys())
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()