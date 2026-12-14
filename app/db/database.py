"""
Database connection setup.

Reads DATABASE_URL from the .env file and creates:
- engine:       the SQLAlchemy engine connected to PostgreSQL (pg8000 driver, SSL on)
- SessionLocal: a factory that creates a new database session per request
- Base:         the base class that every ORM model (table) inherits from
"""

import os
import ssl

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Load variables from the .env file into the environment
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Fail fast at startup if the database URL is missing or uses the wrong driver
if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing in .env")

if not DATABASE_URL.startswith("postgresql+pg8000://"):
    raise ValueError(
        "DATABASE_URL must start with postgresql+pg8000://"
    )

# Create the engine.
# - ssl_context: connect to PostgreSQL over SSL (needed for hosted databases)
# - pool_pre_ping: check a pooled connection is alive before using it
# - pool_recycle: replace connections older than 300 seconds to avoid stale ones
engine = create_engine(
    DATABASE_URL,
    connect_args={
        "ssl_context": ssl.create_default_context()
    },
    pool_pre_ping=True,
    pool_recycle=300
)

# Factory for database sessions; changes are saved only on an explicit commit()
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for all ORM models in app/db/models.py
Base = declarative_base()


def get_db():
    """
    FastAPI dependency that provides a database session to an endpoint.

    Opens a new session for each request and always closes it when the
    request finishes, even if an error occurs.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
