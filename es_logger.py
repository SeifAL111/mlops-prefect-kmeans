import os
from datetime import datetime, timezone
from typing import Any
from elasticsearch import Elasticsearch
import mlflow


def push_mlflow_run_to_elasticsearch(
    run_id: str,
    es_url: str | None = None,
    index_name: str = "mlflow-metrics",
) -> None:
    es_url = es_url or os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)

    start_ms = run.info.start_time
    end_ms = run.info.end_time or start_ms
    duration_seconds = max(0.0, (end_ms - start_ms) / 1000.0)

    params: dict[str, Any] = dict(run.data.params)
    metrics: dict[str, Any] = dict(run.data.metrics)

    doc = {
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "project": "mlops-prefect-kmeans",
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "experiment_id": run.info.experiment_id,
        "experiment_name": experiment.name if experiment else "default",
        "status": run.info.status,
        "duration_seconds": duration_seconds,
        "metric_silhouette": metrics.get("silhouette_score"),
        "metric_inertia": metrics.get("inertia"),
        "param_n_clusters": params.get("n_clusters"),
        "param_random_state": params.get("random_state"),
        "params": params,
        "metrics": metrics,
    }

    es = Elasticsearch(es_url)
    es.index(index=index_name, id=run.info.run_id, document=doc)
