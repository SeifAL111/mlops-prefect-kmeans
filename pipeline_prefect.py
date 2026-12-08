import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task
from prefect.logging import get_run_logger

from model_pipeline import (
    EXPERIMENT_NAME,
    TRACKING_URI,
    configure_mlflow,
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "adult.data"
MODEL_PATH = "kmeans_model.joblib"
REPO_URL = "https://github.com/SeifAL111/mlops-prefect-kmeans.git"
REPO_BRANCH = "master"

DOCKER_IMAGE_NAME = "seifeddine_alaimi_4das_i9_mlops"
DOCKERHUB_REPO = "seifal111/seifeddine_alaimi_4das_i9_mlops"
DOCKER_TAG = "latest"
CONTAINER_NAME = "kmeans-api"


@task(name="0-fetch-project")
def task_fetch_project(
    repo_url: str = REPO_URL,
    target_dir: str = ".",
    branch: str = REPO_BRANCH,
) -> None:
    """Récupère ou met à jour le projet depuis le dépôt Git distant."""
    logger = get_run_logger()
    target = Path(target_dir)

    if (target / ".git").exists():
        subprocess.run(
            ["git", "-C", str(target), "pull", "origin", branch],
            check=True,
        )
        logger.info("Dépôt mis à jour (git pull origin %s) dans %s.", branch, target)
    else:
        subprocess.run(
            ["git", "clone", "-b", branch, repo_url, str(target)],
            check=True,
        )
        logger.info("Dépôt cloné depuis %s dans %s.", repo_url, target)


@task(name="1-install-dependencies")
def task_install_dependencies(requirements_file: str = "requirements.txt") -> None:
    """Installe les dépendances depuis requirements.txt."""
    logger = get_run_logger()
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", requirements_file],
        check=True,
    )
    logger.info("Dépendances vérifiées/installées depuis %s.", requirements_file)


@task(name="2-prepare-data")
def task_prepare_data(file_path: str = DATA_PATH):
    """Prépare et normalise les données."""
    return prepare_data(file_path)


@task(name="3-train-model")
def task_train_model(X_processed, n_clusters: int = 4):
    """Entraîne le modèle K-Means et loggue dans MLflow."""
    return train_model(X_processed, n_clusters=n_clusters, log_mlflow=True)


@task(name="4-save-model")
def task_save_model(model, filepath: str = MODEL_PATH) -> str:
    """Sauvegarde le modèle au format joblib et en artefact MLflow."""
    save_model(model, filepath, log_mlflow=True)
    return filepath


@task(name="5-load-model")
def task_load_model(filepath: str = MODEL_PATH):
    """Charge un modèle sauvegardé."""
    return load_model(filepath)


@task(name="6-evaluate-model")
def task_evaluate_model(model, X_processed, sample_size: int = 5000) -> float:
    """Évalue le modèle avec le score de silhouette et loggue dans MLflow."""
    return evaluate_model(model, X_processed[:sample_size], log_mlflow=True)


@task(name="7-start-api")
def task_start_api(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = True,
) -> None:
    """Lance le serveur FastAPI avec Uvicorn."""
    logger = get_run_logger()
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if reload:
        cmd.append("--reload")
    logger.info("Démarrage de FastAPI sur http://%s:%s ...", host, port)
    subprocess.run(cmd, check=True)


@task(name="8-start-mlflow-ui")
def task_start_mlflow_ui(
    backend_store_uri: str = TRACKING_URI,
    host: str = "0.0.0.0",
    port: int = 5000,
) -> None:
    """Lance l'interface MLflow avec le backend SQLite configuré."""
    logger = get_run_logger()
    configure_mlflow(tracking_uri=backend_store_uri, experiment_name=EXPERIMENT_NAME)
    cmd = [
        "mlflow",
        "ui",
        "--backend-store-uri",
        backend_store_uri,
        "--host",
        host,
        "--port",
        str(port),
    ]
    logger.info(
        "Démarrage de MLflow UI sur http://%s:%s (backend=%s) ...",
        host,
        port,
        backend_store_uri,
    )
    subprocess.run(cmd, check=True)


@task(name="9-docker-build")
def task_docker_build(
    image_name: str = DOCKER_IMAGE_NAME,
    tag: str = DOCKER_TAG,
    context_dir: str = ".",
) -> str:
    """Construit l'image Docker locale."""
    logger = get_run_logger()
    full_image = f"{image_name}:{tag}"
    logger.info("Construction de l'image Docker %s ...", full_image)
    subprocess.run(
        ["docker", "build", "-t", full_image, context_dir],
        check=True,
    )
    logger.info("Image %s construite avec succès.", full_image)
    return full_image


@task(name="10-docker-push")
def task_docker_push(
    source_image: str = f"{DOCKER_IMAGE_NAME}:{DOCKER_TAG}",
    dockerhub_repo: str = DOCKERHUB_REPO,
    tag: str = DOCKER_TAG,
) -> str:
    """Tague puis pousse l'image vers Docker Hub."""
    logger = get_run_logger()
    target_image = f"{dockerhub_repo}:{tag}"
    subprocess.run(["docker", "tag", source_image, target_image], check=True)
    logger.info("Push de l'image %s vers Docker Hub ...", target_image)
    subprocess.run(["docker", "push", target_image], check=True)
    logger.info("Image %s publiée sur Docker Hub.", target_image)
    return target_image


@task(name="11-docker-run")
def task_docker_run(
    image: str = f"{DOCKERHUB_REPO}:{DOCKER_TAG}",
    container_name: str = CONTAINER_NAME,
    host_port: int = 8000,
    container_port: int = 8000,
) -> None:
    """Redémarre proprement le conteneur FastAPI sur le port spécifié."""
    logger = get_run_logger()
    subprocess.run(
        ["docker", "rm", "-f", container_name],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.info(
        "Démarrage du conteneur %s (%s) sur %s:%s ...",
        container_name,
        image,
        host_port,
        container_port,
    )
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            f"{host_port}:{container_port}",
            image,
        ],
        check=True,
    )
    logger.info("Conteneur %s actif.", container_name)


@flow(name="all", log_prints=True)
def flow_all(
    file_path: str = DATA_PATH,
    n_clusters: int = 4,
    model_path: str = MODEL_PATH,
    fetch_repo: bool = False,
):
    """Exécute la récupération optionnelle puis les étapes 2, 3, 4 et 6."""
    if fetch_repo:
        task_fetch_project()
    X_scaled, _ = task_prepare_data(file_path)
    model = task_train_model(X_scaled, n_clusters=n_clusters)
    task_save_model(model, model_path)
    task_evaluate_model(model, X_scaled)


@flow(name="train", log_prints=True)
def flow_train(file_path: str = DATA_PATH, n_clusters: int = 4):
    """Prépare les données et entraîne le modèle."""
    X_scaled, _ = task_prepare_data(file_path)
    return task_train_model(X_scaled, n_clusters=n_clusters)


@flow(name="evaluate", log_prints=True)
def flow_evaluate(file_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    """Charge le modèle et l'évalue."""
    X_scaled, _ = task_prepare_data(file_path)
    model = task_load_model(model_path)
    return task_evaluate_model(model, X_scaled)


@flow(name="api", log_prints=True)
def flow_api(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = True,
):
    """Démarre l'API REST FastAPI."""
    task_start_api(host=host, port=port, reload=reload)


@flow(name="mlflow-ui", log_prints=True)
def flow_mlflow_ui(
    backend_store_uri: str = TRACKING_URI,
    host: str = "0.0.0.0",
    port: int = 5000,
):
    """Démarre l'interface utilisateur MLflow de manière automatisée."""
    task_start_mlflow_ui(
        backend_store_uri=backend_store_uri,
        host=host,
        port=port,
    )


@flow(name="build", log_prints=True)
def flow_build(
    image_name: str = DOCKER_IMAGE_NAME,
    tag: str = DOCKER_TAG,
    context_dir: str = ".",
):
    """Construit uniquement l'image Docker."""
    return task_docker_build(image_name=image_name, tag=tag, context_dir=context_dir)


@flow(name="run", log_prints=True)
def flow_run(
    image: str = f"{DOCKERHUB_REPO}:{DOCKER_TAG}",
    container_name: str = CONTAINER_NAME,
    host_port: int = 8000,
    container_port: int = 8000,
):
    """Lance ou redémarre le conteneur Docker."""
    task_docker_run(
        image=image,
        container_name=container_name,
        host_port=host_port,
        container_port=container_port,
    )


@flow(name="cd", log_prints=True)
def flow_cd(
    fetch_repo: bool = False,
    image_name: str = DOCKER_IMAGE_NAME,
    dockerhub_repo: str = DOCKERHUB_REPO,
    tag: str = DOCKER_TAG,
    container_name: str = CONTAINER_NAME,
    host_port: int = 8000,
    container_port: int = 8000,
):
    """Pipeline CD : mise à jour optionnelle du code, build, push Docker Hub et déploiement du conteneur."""
    if fetch_repo:
        task_fetch_project()
    local_image = task_docker_build(image_name=image_name, tag=tag, context_dir=".")
    remote_image = task_docker_push(
        source_image=local_image,
        dockerhub_repo=dockerhub_repo,
        tag=tag,
    )
    task_docker_run(
        image=remote_image,
        container_name=container_name,
        host_port=host_port,
        container_port=container_port,
    )


FLOWS = {
    "all": flow_all,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "api": flow_api,
    "mlflow-ui": flow_mlflow_ui,
    "build": flow_build,
    "run": flow_run,
    "cd": flow_cd,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect MLOps")
    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
        help="Nom du flow à exécuter (all, train, evaluate, api, mlflow-ui, build, run, cd)",
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
