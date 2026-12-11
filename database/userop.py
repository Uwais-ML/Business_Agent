"""User and document operations on top of the Postgres database.

Responsibility:
- Add/delete a client (user/tenant).
- Add/delete documents for a client.
- Track documents by file_hash so unchanged files can be skipped.

This module assumes the database tables already exist, i.e. it is meant
to be used after schema.ensure_schema has run.
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from psycopg import Connection

from .schema import connect, ensure_schema, load_schema_config, normalize_connection_url
from .psycopg_helpers import as_jsonb
import os


class PostgresUserOp:
    """Thin wrapper for client/document operations.

    Public API is deliberately small and named after what it does:
        - add_client
        - client_exists
        - add_document
        - get_document_hash
        - delete_document
    """

    def __init__(self, database_url: str, *, schema_name: Optional[str] = None) -> None:
        self.database_url = normalize_connection_url(database_url)
        self.schema_name = schema_name or os.getenv("POSTGRES_SCHEMA", "public")
        self.config = load_schema_config()
        self._ensure_schema_once: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_connection(self) -> Connection[Any]:
        return connect(self.database_url)

    def _ensure_schema(self, connection: Connection[Any]) -> None:
        if not self._ensure_schema_once:
            ensure_schema(connection, self.schema_name, self.config)
            self._ensure_schema_once = True

    # ------------------------------------------------------------------
    # Clients
    # ------------------------------------------------------------------

    def add_client(self, client_id: str) -> None:
        """Insert a client row if it does not already exist.

        This is an idempotent 'register tenant' operation.
        """
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            connection.execute(
                f"""
                INSERT INTO {self.schema_name}.{self.config['clients']['table']} (id)
                VALUES (%s)
                ON CONFLICT (id) DO NOTHING
                """,
                (client_id,),
            )

    def client_exists(self, client_id: str) -> bool:
        """Return True if a client row already exists for this client_id."""
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT 1
                    FROM {self.schema_name}.{self.config['clients']['table']}
                    WHERE id = %s
                    """,
                    (client_id,),
                )
                return cursor.fetchone() is not None

    def list_clients(self) -> list[str]:
        """Return client IDs, with the most recently created clients first."""
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT id
                    FROM {self.schema_name}.{self.config['clients']['table']}
                    ORDER BY created_at DESC, id
                    """
                )
                return [row[0] for row in cursor.fetchall()]

    def create_client_for_user(
        self,
        client_id: str,
        user_id: str,
        role: str,
    ) -> bool:
        """Create a client or confirm the caller already has access to it."""
        clients_table = self.config["clients"]["table"]
        client_users_table = self.config["client_users"]["table"]
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO {self.schema_name}.{clients_table} (id)
                    VALUES (%s)
                    ON CONFLICT (id) DO NOTHING
                    RETURNING id
                    """,
                    (client_id,),
                )
                created = cursor.fetchone() is not None
                if created and role != "admin":
                    cursor.execute(
                        f"""
                        INSERT INTO {self.schema_name}.{client_users_table}
                            (client_id, user_id)
                        VALUES (%s, %s)
                        """,
                        (client_id, user_id),
                    )
                    return True

                if role == "admin":
                    return True

                cursor.execute(
                    f"""
                    SELECT 1
                    FROM {self.schema_name}.{client_users_table}
                    WHERE client_id = %s AND user_id = %s
                    """,
                    (client_id, user_id),
                )
                return cursor.fetchone() is not None

    def list_clients_for_user(self, user_id: str, role: str) -> list[str]:
        if role == "admin":
            return self.list_clients()

        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT clients.id
                    FROM {self.schema_name}.{self.config['clients']['table']} AS clients
                    JOIN {self.schema_name}.{self.config['client_users']['table']} AS access
                      ON access.client_id = clients.id
                    WHERE access.user_id = %s
                    ORDER BY clients.created_at DESC, clients.id
                    """,
                    (user_id,),
                )
                return [row[0] for row in cursor.fetchall()]

    def user_can_access_client(self, user_id: str, client_id: str) -> bool:
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT 1
                    FROM {self.schema_name}.{self.config['client_users']['table']}
                    WHERE user_id = %s AND client_id = %s
                    """,
                    (user_id, client_id),
                )
                return cursor.fetchone() is not None

    def get_user_by_email(self, email: str) -> dict[str, str] | None:
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT id, email, password_hash, role
                    FROM {self.schema_name}.{self.config['users']['table']}
                    WHERE email = %s
                    """,
                    (email,),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return {
                    "id": row[0],
                    "email": row[1],
                    "password_hash": row[2],
                    "role": row[3],
                }

    def get_user_by_id(self, user_id: str) -> dict[str, str] | None:
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT id, email, role
                    FROM {self.schema_name}.{self.config['users']['table']}
                    WHERE id = %s
                    """,
                    (user_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return {"id": row[0], "email": row[1], "role": row[2]}

    def create_user(
        self,
        email: str,
        password_hash: str,
        role: str,
        client_ids: list[str] | tuple[str, ...] = (),
    ) -> str:
        user_id = str(uuid4())
        users_table = self.config["users"]["table"]
        client_users_table = self.config["client_users"]["table"]
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO {self.schema_name}.{users_table}
                        (id, email, password_hash, role)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (user_id, email, password_hash, role),
                )
                for client_id in dict.fromkeys(client_ids):
                    cursor.execute(
                        f"""
                        INSERT INTO {self.schema_name}.{client_users_table}
                            (client_id, user_id)
                        SELECT id, %s
                        FROM {self.schema_name}.{self.config['clients']['table']}
                        WHERE id = %s
                        """,
                        (user_id, client_id),
                    )
                    if cursor.rowcount == 0:
                        raise ValueError(f"Client does not exist: {client_id}")
        return user_id

    def assign_client_to_user(self, user_id: str, client_id: str) -> bool:
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO {self.schema_name}.{self.config['client_users']['table']}
                        (client_id, user_id)
                    SELECT clients.id, users.id
                    FROM {self.schema_name}.{self.config['clients']['table']} AS clients
                    CROSS JOIN {self.schema_name}.{self.config['users']['table']} AS users
                    WHERE clients.id = %s AND users.id = %s
                    ON CONFLICT (client_id, user_id) DO NOTHING
                    """,
                    (client_id, user_id),
                )
                return cursor.rowcount > 0

    def remove_client_from_user(self, user_id: str, client_id: str) -> None:
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            connection.execute(
                f"""
                DELETE FROM {self.schema_name}.{self.config['client_users']['table']}
                WHERE user_id = %s AND client_id = %s
                """,
                (user_id, client_id),
            )

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def list_documents(self, client_id: str) -> list[dict[str, str]]:
        """Return document IDs and display names for one client."""
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT
                        document_id,
                        COALESCE(metadata ->> 'document_name', document_id)
                    FROM {self.schema_name}.{self.config['documents']['table']}
                    WHERE client_id = %s
                    ORDER BY created_at DESC, document_id
                    """,
                    (client_id,),
                )
                return [
                    {"document_id": row[0], "document_name": row[1]}
                    for row in cursor.fetchall()
                ]

    def add_document(
        self,
        client_id: str,
        document_id: str,
        file_hash: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Record that a client has ingested a document.

        If the same (client_id, document_id) pair already exists, the stored
        file_hash and updated_at timestamp are refreshed. Optional metadata is
        stored in the document's JSONB metadata column.
        """
        metadata_update = (
            ", metadata = EXCLUDED.metadata" if metadata is not None else ""
        )
        metadata_value = as_jsonb(metadata) if metadata is not None else as_jsonb({})

        with self._get_connection() as connection:
            self._ensure_schema(connection)
            connection.execute(
                f"""
                INSERT INTO {self.schema_name}.{self.config['documents']['table']}
                    (id, client_id, document_id, file_hash, metadata)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (client_id, document_id) DO UPDATE SET
                    file_hash = EXCLUDED.file_hash,
                    updated_at = NOW()
                    {metadata_update}
                """,
                (
                    f"{client_id}:{document_id}",
                    client_id,
                    document_id,
                    file_hash,
                    metadata_value,
                ),
            )

    def get_document_hash(self, client_id: str, document_id: str) -> Optional[str]:
        """Return the stored file_hash for a client's document, or None."""
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT file_hash
                    FROM {self.schema_name}.{self.config['documents']['table']}
                    WHERE client_id = %s AND document_id = %s
                    """,
                    (client_id, document_id),
                )
                row = cursor.fetchone()
                return row[0] if row else None

    def delete_document(self, client_id: str, document_id: str) -> None:
        """Delete all data associated with one client's document.

        Deletes are ordered so child records are removed before parent
        records: vectors -> chunks -> parent_chunks -> documents.
        """
        tables = {
            "vectors": self.config["vectors"]["table"],
            "chunks": self.config["chunks"]["table"],
            "parent_chunks": self.config["parent_chunks"]["table"],
            "documents": self.config["documents"]["table"],
        }

        with self._get_connection() as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                for table_name in ("vectors", "chunks", "parent_chunks", "documents"):
                    cursor.execute(
                        f"""
                        DELETE FROM {self.schema_name}.{tables[table_name]}
                        WHERE client_id = %s AND document_id = %s
                        """,
                        (client_id, document_id),
                    )

    def delete_client(self, client_id: str) -> None:
        """Delete a client and all data that belongs to that client.

        Due to ON DELETE CASCADE foreign keys, removing the client row also
        removes documents, parent_chunks, chunks, and vectors for that client.
        """
        with self._get_connection() as connection:
            self._ensure_schema(connection)
            connection.execute(
                f"""
                DELETE FROM {self.schema_name}.{self.config['clients']['table']}
                WHERE id = %s
                """,
                (client_id,),
            )


