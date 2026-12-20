"""MLflow Model Registry utilities for NewsPulse-AI."""

from __future__ import annotations
import os, mlflow
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


class ModelRegistry:
    """Manage registered models, versions, and aliases."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = (tracking_uri or os.getenv("MLFLOW_TRACKING_URI"))

        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def create_registered_model(self, name: str, description: str | None = None,
                                tags: dict[str, Any] | None = None) -> Any:
        """Get an existing registered model or create a new one."""
        if not name or not name.strip():
            raise ValueError("Model name must not be empty.")

        name = name.strip()

        try:
            return self.client.get_registered_model(name)

        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise

        safe_tags = {
            str(key): str(value)
            for key, value in (tags or {}).items()
            if value is not None
            and not any(
                blocked in str(key).lower()
                for blocked in (
                    "password",
                    "secret",
                    "token",
                    "api_key",
                    "private_key",
                    "database_url",
                )
            )
        }

        try:
            return self.client.create_registered_model(
                name=name,
                description=description,
                tags=safe_tags,
            )
        except MlflowException:
            # Another process may have created the model concurrently.
            return self.client.get_registered_model(name)

    def register_model_version(self, model_uri: str, name: str, description: str | None = None,
                               tags: dict[str, Any] | None = None, await_registration_for: int = 300) -> Any:
        """Register an MLflow model artifact as a new version."""
        if not model_uri or not model_uri.strip():
            raise ValueError("model_uri must not be empty.")

        if not name or not name.strip():
            raise ValueError("Model name must not be empty.")

        registered = self.create_registered_model(name)

        version = mlflow.register_model(
            model_uri=model_uri,
            name=registered.name,
            await_registration_for=await_registration_for,
        )

        if description:
            self.client.update_model_version(
                name=registered.name,
                version=version.version,
                description=description,
            )

        blocked = (
            "password",
            "secret",
            "token",
            "api_key",
            "private_key",
            "database_url",
        )

        for key, value in (tags or {}).items():
            if value is None:
                continue

            if any(part in str(key).lower() for part in blocked):
                continue

            self.client.set_model_version_tag(
                name=registered.name,
                version=version.version,
                key=str(key),
                value=str(value),
            )

        return self.client.get_model_version(
            name=registered.name,
            version=version.version,
        )

    def set_alias(self, name: str, alias: str, version: str | int) -> None:
        """Set an alias such as candidate, challenger, or champion."""
        if not name or not alias:
            raise ValueError("Model name and alias are required.")

        self.client.set_registered_model_alias(name=name, alias=alias, version=str(version))

    def get_by_alias(self, name: str, alias: str) -> Any:
        """Retrieve a model version by alias."""
        return self.client.get_model_version_by_alias(name=name, alias=alias)

    def list_versions(self, name: str) -> list[Any]:
        """Return registered versions ordered by version number."""
        if not name or not name.strip():
            raise ValueError("Model name must not be empty.")

        versions = self.client.search_model_versions(filter_string=f"name = '{name}'")

        return sorted(versions, key=lambda item: int(item.version))

    def list_registered_models(self) -> list[Any]:
        """List all registered models."""
        return list(self.client.search_registered_models())

    def delete_alias(self, name: str, alias: str) -> None:
        """Delete a registered model alias."""
        self.client.delete_registered_model_alias(name=name, alias=alias)
