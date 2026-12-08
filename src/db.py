import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

# Load environment variables from .env file in project root
load_dotenv()


def get_database_url() -> str:
    """Fetch DATABASE_URL from environment and enforce the psycopg2 driver."""
    url = os.getenv("DATABASE_URL")
    if not url:
        raise ValueError(
            "DATABASE_URL is not set. Check your .env file or GitHub Secrets."
        )
    url = url.strip().strip('"').strip("'")
    # Normalize prefixes so SQLAlchemy always uses psycopg2-binary
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    elif url.startswith("postgresql+psycopg://"):
        url = url.replace("postgresql+psycopg://", "postgresql://", 1)
    return url


def get_engine() -> Engine:
    """Create a SQLAlchemy engine configured for Supabase Transaction Pooler."""
    return create_engine(
        get_database_url(),
        pool_pre_ping=True,
    )


def test_connection() -> None:
    """Verify live PostgreSQL connectivity and list our project tables."""
    engine = get_engine()
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version();")).scalar()
        tables = conn.execute(
            text(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name;
                """
            )
        ).scalars().all()
    print("Connected to PostgreSQL successfully!")
    print(f"Server: {version[:50]}...")
    print(f"Public tables found: {tables}")


if __name__ == "__main__":
    test_connection()