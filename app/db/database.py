
import os
import ssl

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing in .env")

if not DATABASE_URL.startswith("postgresql+pg8000://"):
    raise ValueError(
        "DATABASE_URL must start with postgresql+pg8000://"
    )

engine = create_engine(
    DATABASE_URL,
    connect_args={
        "ssl_context": ssl.create_default_context()
    },
    pool_pre_ping=True,
    pool_recycle=300
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()
