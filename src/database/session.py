"""Database engine and session management."""

from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_config

# Load centralized application configuration.
settings = get_config()

DATABASE_URL = settings.database_url

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing. " "Configure it in the project root .env file.")


# Create SQLAlchemy engine.
engine = create_engine(DATABASE_URL, echo=settings.db_echo, pool_pre_ping=True, pool_size=5, max_overflow=10)

# Create database session factory.
SessionLocal = sessionmaker(bind=engine, class_=Session, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """
    Provide a database session.

    The session is always closed after use.
    Suitable for FastAPI dependency injection.
    """
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


def check_connection() -> bool:
    """
    Check whether PostgreSQL is reachable.

    Returns:
        bool: True when the database connection succeeds.
    """

    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1")).scalar_one()

    return result == 1