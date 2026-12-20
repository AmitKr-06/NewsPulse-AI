import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.constants import (DEFAULT_DB_ECHO, DEFAULT_ENVIRONMENT, DEFAULT_FORECAST_FREQUENCY,
                           DEFAULT_FORECAST_HORIZON, DEFAULT_LOG_LEVEL, ENV_DATABASE_URL, 
                           ENV_DB_ECHO, ENV_ENVIRONMENT, ENV_FILE_PATH, ENV_LOG_LEVEL, PROJECT_ROOT)
from src.exception import ConfigError
from src.logger import get_logger


logger = get_logger(__name__)

# ENVIRONMENT CONFIGURATION
load_dotenv(dotenv_path=ENV_FILE_PATH)


# CONFIGURATION DATACLASS
@dataclass(frozen=True)
class Settings:
    """Central application configuration."""

    project_name: str
    project_root: Path

    environment: str
    log_level: str

    database_url: str
    db_echo: bool

    forecast_horizon: int
    forecast_frequency: str


# CONFIGURATION HELPERS
def _get_bool(value: Optional[str], default: bool = False) -> bool:
    """Convert an environment variable into a boolean."""

    if value is None:
        return default

    normalized = value.strip().lower()

    if normalized in ("true", "1", "yes", "on"):
        return True

    if normalized in ("false", "0", "no", "off"):
        return False

    raise ConfigError(f"Invalid boolean environment value: {value}")


def _get_required_string(name: str) -> str:
    """Read a required environment variable."""

    value = os.getenv(name)

    if not value or not value.strip():
        raise ConfigError(f"Required environment variable is missing: {name}")

    return value.strip()


# MAIN CONFIGURATION LOADER
def load_config() -> Settings:
    """Load and validate application settings."""

    database_url = _get_required_string(ENV_DATABASE_URL)

    if not database_url.startswith(("postgresql://", "postgresql+psycopg://")):
        raise ConfigError("DATABASE_URL must use PostgreSQL with Psycopg.")

    environment = os.getenv(ENV_ENVIRONMENT, DEFAULT_ENVIRONMENT).strip().lower()

    if environment not in ("development", "testing", "production"):
        raise ConfigError(f"Invalid application environment: {environment}")

    log_level = os.getenv(ENV_LOG_LEVEL, DEFAULT_LOG_LEVEL ).strip().upper()

    if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ConfigError(f"Invalid logging level: {log_level}")

    db_echo = _get_bool(os.getenv(ENV_DB_ECHO), default=DEFAULT_DB_ECHO)

    settings = Settings(
        project_name="NewsPulse-AI",
        project_root=PROJECT_ROOT,
        environment=environment,
        log_level=log_level,
        database_url=database_url,
        db_echo=db_echo,
        forecast_horizon=DEFAULT_FORECAST_HORIZON,
        forecast_frequency=DEFAULT_FORECAST_FREQUENCY,
    )

    logger.info("NewsPulse-AI configuration loaded successfully.")
    logger.info("Application environment: %s", settings.environment)

    return settings


# CACHED CONFIGURATION ACCESS
@lru_cache(maxsize=1)
def get_config() -> Settings:
    """Return cached project configuration."""

    return load_config()
