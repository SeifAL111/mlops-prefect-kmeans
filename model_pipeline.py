import os

import joblib
import mlflow
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "kmeans_adult_k4"
FEATURES = [
    "age",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]


def configure_mlflow(
    tracking_uri: str = TRACKING_URI,
    experiment_name: str = EXPERIMENT_NAME,
) -> None:
    """Configure le tracking URI et l'expérience MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def prepare_data(file_path: str = "adult.data"):
    """Charge et prétraite le dataset Adult pour le clustering K-Means."""
    col_names = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education-num",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country",
        "income",
    ]

    df = pd.read_csv(file_path, names=col_names, sep=r"\s*,\s*", engine="python")
    X = df[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Données préparées et normalisées avec succès pour le K-Means !")
    return X_scaled, scaler


def _safe_log_artifact(filepath: str, artifact_path: str) -> None:
    """Envoie un artefact vers MLflow si le serveur accepte l'upload sans chemin /mlflow local."""
    if not os.path.exists(filepath):
        return
    try:
        mlflow.log_artifact(filepath, artifact_path=artifact_path)
    except Exception as exc:
        print(f"Avertissement artefact MLflow ({artifact_path}) ignoré : {exc}")


def _safe_push_to_elasticsearch(run_id: str | None) -> None:
    """Envoie le run MLflow vers Elasticsearch sans bloquer le pipeline."""
    if not run_id:
        return
    try:
        from es_logger import push_mlflow_run_to_elasticsearch

        push_mlflow_run_to_elasticsearch(run_id)
    except Exception as exc:
        print(f"Avertissement Elasticsearch (run={run_id}) ignoré : {exc}")


def train_model(
    X_processed,
    n_clusters: int = 4,
    random_state: int = 42,
    n_init: int = 10,
    log_mlflow: bool = True,
):
    """Entraîne un modèle K-Means et consigne paramètres et métriques dans MLflow + Elasticsearch."""
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    )
    kmeans.fit(X_processed)
    print(f"Modèle K-Means entraîné avec succès (k={n_clusters}).")

    if log_mlflow:
        configure_mlflow(tracking_uri=TRACKING_URI, experiment_name=EXPERIMENT_NAME)
        run_id = None
        with mlflow.start_run(run_name=f"kmeans_k{n_clusters}") as run:
            mlflow.log_param("n_clusters", n_clusters)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("n_init", n_init)
            mlflow.log_param("features", ", ".join(FEATURES))
            mlflow.log_param("n_samples", len(X_processed))
            mlflow.log_metric("inertia", float(kmeans.inertia_))
            run_id = run.info.run_id
        _safe_push_to_elasticsearch(run_id)

    return kmeans


def save_model(
    model,
    filepath: str = "kmeans_model.joblib",
    log_mlflow: bool = True,
) -> None:
    """Sauvegarde le modèle sur le disque et tente de l'ajouter comme artefact MLflow."""
    joblib.dump(model, filepath)
    print(f"Modèle sauvegardé dans : {filepath}")

    if log_mlflow:
        configure_mlflow(tracking_uri=TRACKING_URI, experiment_name=EXPERIMENT_NAME)
        active_run = mlflow.active_run()
        if active_run is not None:
            _safe_log_artifact(filepath, artifact_path="serialized_model")
        else:
            run_id = None
            with mlflow.start_run(run_name="save_model_artifact") as run:
                _safe_log_artifact(filepath, artifact_path="serialized_model")
                run_id = run.info.run_id
            _safe_push_to_elasticsearch(run_id)


def evaluate_model(
    model,
    X_processed,
    log_mlflow: bool = True,
) -> float:
    """Évalue le modèle de clustering (score de silhouette) et loggue la métrique."""
    labels = model.predict(X_processed)
    score = float(silhouette_score(X_processed, labels))
    print(f"Score de silhouette du clustering : {score:.4f}")

    if log_mlflow:
        configure_mlflow(tracking_uri=TRACKING_URI, experiment_name=EXPERIMENT_NAME)
        active_run = mlflow.active_run()
        if active_run is not None:
            mlflow.log_metric("silhouette_score", score)
            _safe_push_to_elasticsearch(active_run.info.run_id)
        else:
            run_id = None
            with mlflow.start_run(run_name="evaluate_kmeans") as run:
                mlflow.log_metric("silhouette_score", score)
                run_id = run.info.run_id
            _safe_push_to_elasticsearch(run_id)

    return score


def load_model(filepath: str = "kmeans_model.joblib"):
    """Charge un modèle sauvegardé depuis le disque."""
    model = joblib.load(filepath)
    print(f"Modèle chargé avec succès depuis : {filepath}")
    return model