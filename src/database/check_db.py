"""Database connection and schema verification utility."""

import argparse, sys

from sqlalchemy import inspect, text
from sqlalchemy.exc import SQLAlchemyError

from src.database.base import Base
from src.database.session import engine, check_connection

# Import models to register all tables in SQLAlchemy metadata.
from src.database import models  # noqa: F401
from src.logger import get_logger

logger = get_logger(__name__)


def check_database_connection() -> bool:
    """Verify PostgreSQL connectivity and display database information."""

    try:
        with engine.connect() as connection:
            database_name, database_user = connection.execute(
                text("SELECT current_database(), current_user")).one()
        logger.info("PostgreSQL connection successful.")

        print("\nDatabase connection successful.")
        print(f"Database: {database_name}")
        print(f"User: {database_user}")

        return True

    except SQLAlchemyError as exc:
        logger.exception("PostgreSQL connection failed.")
        print("\nDatabase connection failed.")
        print(f"Error: {exc}")

        return False


def create_database_tables() -> None:
    """
    Create registered tables that do not already exist.

    This is intended for initial development.
    Alembic migrations will manage future schema changes.
    """
    logger.info("Creating database tables if they do not exist.")
    Base.metadata.create_all(bind=engine)

    print("\nDatabase table creation completed.")


def verify_database_tables() -> bool:
    """Verify that all registered SQLAlchemy tables exist."""

    registered_tables = set(Base.metadata.tables.keys())

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    missing_tables = registered_tables - existing_tables

    print("\nRegistered SQLAlchemy tables:")
    for table_name in sorted(registered_tables):
        print(f"  - {table_name}")

    print("\nExisting PostgreSQL tables:")
    for table_name in sorted(existing_tables):
        if table_name in registered_tables:
            print(f"  - {table_name}")

    if missing_tables:
        print("\nMissing tables:")

        for table_name in sorted(missing_tables):
            print(f"  - {table_name}")

        logger.warning("Database schema verification failed. Missing tables: %s", sorted(missing_tables))

        return False

    print(f"\nAll {len(registered_tables)} registered tables " "are available in PostgreSQL.")

    logger.info("Database schema verification successful.")
    return True


def main() -> int:
    """Run database checks."""
    parser = argparse.ArgumentParser(description="NewsPulse-AI PostgreSQL database checker.")

    parser.add_argument("--create-tables", action="store_true", help="Create registered database tables before verification.")
    args = parser.parse_args()

    print("NewsPulse-AI Database Verification")

    try:
        if not check_database_connection():
            return 1
        if not check_connection():
            print("\nDatabase connectivity check failed.")
            return 1
        if args.create_tables:
            create_database_tables()
        if not verify_database_tables():
            return 1

        print("DATABASE VERIFICATION SUCCESSFUL")
        return 0

    except SQLAlchemyError as exc:
        logger.exception("Database verification failed.")

        print("\nDatabase verification error:")
        print(exc)

        return 1

    except Exception as exc:
        logger.exception("Unexpected database verification error.")

        print("\nUnexpected error:")
        print(exc)

        return 1

    finally:
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())