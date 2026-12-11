"""Postgres database initialization and schema lifecycle.

Responsibility:
- Load DATABASE_URL and optional POSTGRES_SCHEMA from environment.
- Load table/schema config from schema.json.
- Open a psycopg connection.
- Ensure the pgvector extension and required tables exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector


def load_schema_config() -> dict[str, Any]:
    """Load table/config metadata from the schema JSON file next to this module."""
    schema_path = Path(__file__).parent / "schema.json"
    with schema_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_connection_url(raw_url: str) -> str:
    """Return a connection URL suitable for the psycopg driver.

    Accepted inputs:
        postgresql+psycopg://...
        postgresql://...
        postgres://...
    """

    if raw_url.startswith("postgresql+psycopg://"):
        return raw_url

    if raw_url.startswith("postgresql://"):
        return raw_url.replace("postgresql://", "postgresql+psycopg://", 1)

    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql+psycopg://", 1)

    raise ValueError(
        "DATABASE_URL must use a postgresql:// or postgres:// URL."
    )


def connect(database_url: str) -> psycopg.Connection[Any]:
    """Open a raw psycopg connection and enable pgvector support."""
    # The driver expects the "postgresql://" form without the +psycopg dialect.
    psycopg_url = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    connection = psycopg.connect(psycopg_url)
    register_vector(connection)
    return connection


def ensure_schema(
    connection: psycopg.Connection[Any],
    schema_name: str,
    config: dict[str, Any],
) -> None:
    """Create the schema and tables if they do not already exist."""
    clients_table = config["clients"]["table"]
    documents_table = config["documents"]["table"]
    parent_chunks_table = config["parent_chunks"]["table"]
    chunks_table = config["chunks"]["table"]
    vectors_table = config["vectors"]["table"]
    memories_table = config["memories"]["table"]
    users_table = config["users"]["table"]
    client_users_table = config["client_users"]["table"]
    vector_dimensions = config["vectors"]["dimensions"]

    # Create the schema itself, using the connection's identifier quoting.
    safe_schema = psycopg.sql.Identifier(schema_name).as_string(connection)
    connection.execute(
        f"CREATE SCHEMA IF NOT EXISTS {safe_schema}"
    )

    # Enable the vector extension required by pgvector columns.
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")  # noqa: S608

    # Clients table: one row per tenant/user.
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{clients_table} (
            id TEXT PRIMARY KEY,
            name TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )

    # Documents table: one row per ingested document per client.
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{documents_table} (
            id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES {schema_name}.{clients_table}(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (client_id, document_id)
        )
        """
    )

    # Parent chunks table: larger document-level chunk storage.
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{parent_chunks_table} (
            id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES {schema_name}.{clients_table}(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )

    # Chunks table: child/segment chunks linked to a parent chunk.
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{chunks_table} (
            id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES {schema_name}.{clients_table}(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL,
            parent_chunk_id TEXT NOT NULL REFERENCES {schema_name}.{parent_chunks_table}(id) ON DELETE CASCADE,
            content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )

    # Vectors table: embeddings for chunks.
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{vectors_table} (
            id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES {schema_name}.{clients_table}(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL REFERENCES {schema_name}.{chunks_table}(id) ON DELETE CASCADE,
            embedding vector({vector_dimensions}) NOT NULL
        )
        """
    )

    # Older conversation turns retained for similarity-based recall.
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{memories_table} (
            id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL REFERENCES {schema_name}.{clients_table}(id) ON DELETE CASCADE,
            user_message TEXT NOT NULL,
            assistant_message TEXT NOT NULL,
            embedding vector({vector_dimensions}) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{users_table} (
            id TEXT PRIMARY KEY,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.{client_users_table} (
            client_id TEXT NOT NULL REFERENCES {schema_name}.{clients_table}(id) ON DELETE CASCADE,
            user_id TEXT NOT NULL REFERENCES {schema_name}.{users_table}(id) ON DELETE CASCADE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (client_id, user_id)
        )
        """
    )
    connection.execute(
        f"""
        CREATE INDEX IF NOT EXISTS {memories_table}_client_id_idx
        ON {schema_name}.{memories_table} (client_id)
        """
    )
    connection.execute(
        f"""
        CREATE INDEX IF NOT EXISTS {client_users_table}_user_id_idx
        ON {schema_name}.{client_users_table} (user_id)
        """
    )
