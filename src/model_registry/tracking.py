"""MLflow experiment tracking for NewsPulse-AI."""

from __future__ import annotations
import json, math, os, re
from collections.abc import Mapping
from typing import Any


def _json_safe(value: Any) -> Any:
    """Convert common Python and NumPy values into JSON-compatible values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass

    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except (ValueError, TypeError):
            pass

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if hasattr(value, "isoformat"):
        return value.isoformat()

    return str(value)


def _metric_key(value: str) -> str:
    """Normalize metric names for MLflow."""
    key = re.sub(r"[^a-zA-Z0-9_.\-/]", "_", value)
    return key[:250] or "metric"


def _flatten_metrics(
    values: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, float]:
    """Extract finite numeric metrics from nested evaluation dictionaries."""
    flattened: dict[str, float] = {}

    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)

        if isinstance(value, Mapping):
            flattened.update(_flatten_metrics(value, name))
            continue

        if isinstance(value, bool):
            continue

        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                flattened[_metric_key(name)] = number

    return flattened


class MlflowTracker:
    """Centralized MLflow experiment tracker.

    Configure MLFLOW_TRACKING_URI through the environment.
    A PostgreSQL-backed MLflow server can be used without exposing
    credentials in source code.
    """

    def __init__(self, experiment_name: str = "newspulse-forecasting",
                tracking_uri: str | None = None) -> None:
        if not experiment_name or not experiment_name.strip():
            raise ValueError("experiment_name must not be empty.")

        try:
            import mlflow
        except ImportError as exc:
            raise ImportError("MLflow is required. Install it with: pip install mlflow") from exc

        self.mlflow = mlflow
        self.experiment_name = experiment_name.strip()

        configured_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
        if configured_uri:
            self.mlflow.set_tracking_uri(configured_uri)

        experiment = self.mlflow.set_experiment(self.experiment_name)
        self.experiment_id = experiment.experiment_id

    @staticmethod
    def _log_parameters(parameters: Mapping[str, Any]) -> None:
        """Log scalar parameters without storing secrets or large objects."""
        import mlflow

        blocked = {
            "password",
            "secret",
            "token",
            "api_key",
            "access_key",
            "private_key",
            "database_url",
            "tracking_uri",
        }

        for key, value in parameters.items():
            normalized_key = str(key).lower()

            if any(part in normalized_key for part in blocked):
                continue

            if value is None or isinstance(value, (dict, list, tuple, set)):
                continue

            safe_value = str(value)
            mlflow.log_param(str(key)[:250], safe_value[:500])

    def log_evaluation(self, report: Mapping[str, Any], model_name: str = "forecasting-model",
                       parameters: Mapping[str, Any] | None = None, tags: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Log an evaluation report and return its MLflow run information.

        This method is compatible with the tracker interface used by
        src.evaluation.evaluator.
        """
        if not isinstance(report, Mapping):
            raise TypeError("report must be a mapping or dictionary.")

        if not model_name or not model_name.strip():
            raise ValueError("model_name must not be empty.")

        mlflow = self.mlflow
        metrics = _flatten_metrics(report)

        run_tags = {
            "project": "NewsPulse-AI",
            "model_name": model_name,
            "task": "forecasting_evaluation",
        }

        if tags:
            for key, value in tags.items():
                normalized_key = str(key).lower()
                if any(
                    blocked in normalized_key
                    for blocked in (
                        "password",
                        "secret",
                        "token",
                        "api_key",
                        "database_url",
                    )
                ):
                    continue
                if value is not None:
                    run_tags[str(key)[:250]] = str(value)[:500]

        active_run = mlflow.active_run()

        with mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=model_name,
            nested=active_run is not None,
            tags=run_tags,
        ) as run:
            if parameters:
                self._log_parameters(parameters)

            for key, value in metrics.items():
                mlflow.log_metric(key, value)

            safe_report = _json_safe(dict(report))
            mlflow.log_dict(safe_report, artifact_file="evaluation/report.json")

            mlflow.set_tag("evaluation_report_logged", "true")

            run_info = {
                "run_id": run.info.run_id,
                "experiment_id": run.info.experiment_id,
                "model_name": model_name,
                "metrics": metrics,
                "artifact_uri": run.info.artifact_uri,
            }

        return run_info
