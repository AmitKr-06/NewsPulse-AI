"""Serializable model metadata for NewsPulse-AI."""

from __future__ import annotations
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ModelMetadata:
    """Metadata describing a trained or registered model."""

    model_name: str
    task: str
    framework: str
    version: str | None = None
    run_id: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    model_uri: str | None = None
    data_reference: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not self.model_name or not self.model_name.strip():
            raise ValueError("model_name must not be empty.")

        if not self.task or not self.task.strip():
            raise ValueError("task must not be empty.")

        if not self.framework or not self.framework.strip():
            raise ValueError("framework must not be empty.")

        self.model_name = self.model_name.strip()
        self.task = self.task.strip()
        self.framework = self.framework.strip()

        blocked = (
            "password",
            "secret",
            "token",
            "api_key",
            "private_key",
            "database_url",
        )

        for collection_name in ("parameters", "tags"):
            collection = getattr(self, collection_name)
            filtered = {
                key: value
                for key, value in collection.items()
                if not any(
                    part in str(key).lower()
                    for part in blocked
                )
            }
            setattr(self, collection_name, filtered)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible metadata."""
        return asdict(self)


def save_metadata(metadata: ModelMetadata, path: str | Path) -> Path:
    """Save model metadata as JSON."""
    if not isinstance(metadata, ModelMetadata):
        raise TypeError("metadata must be a ModelMetadata instance.")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(destination.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(metadata.to_dict(), file, indent=4, ensure_ascii=False, allow_nan=False)

    temporary.replace(destination)
    return destination


def load_metadata(path: str | Path) -> ModelMetadata:
    """Load model metadata from a JSON file."""
    source = Path(path)

    if not source.exists():
        raise FileNotFoundError(f"Model metadata file does not exist: {source}")

    with source.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Model metadata JSON must contain an object.")

    allowed_fields = set(ModelMetadata.__dataclass_fields__)
    filtered = {
        key: value
        for key, value in data.items()
        if key in allowed_fields
    }

    return ModelMetadata(**filtered)
