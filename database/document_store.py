"""LangChain document store backed by the parent_chunks table.

Responsibility:
- Implements LangChain's BaseStore[str, Document] using parent_chunks.
- Stores documents by id and reads them back by id.
- Supports prefix-based key iteration for cleanup/discovery.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_core.stores import BaseStore

from .schema import connect, load_schema_config, normalize_connection_url
from .psycopg_helpers import as_jsonb
import os


class PostgresDocumentStore(BaseStore[str, Document]):
    """Document key/value store persisted in parent_chunks.

    Expected document metadata fields:
        - client_id
        - document_id
    """

    def __init__(self, database_url: str, *, schema_name: Optional[str] = None) -> None:
        self.database_url = normalize_connection_url(database_url)
        self.schema_name = schema_name or os.getenv("POSTGRES_SCHEMA", "public")
        self.config = load_schema_config()
        self.table = self.config["parent_chunks"]["table"]

    def _get_connection(self):
        return connect(self.database_url)

    def mget(self, keys: Sequence[str]) -> list[Optional[Document]]:
        """Return documents for the given ids, preserving key order."""
        if not keys:
            return []

        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT id, content, metadata
                    FROM {self.schema_name}.{self.table}
                    WHERE id = ANY(%s)
                    """,
                    (list(keys),),
                )
                rows = {row[0]: (row[1], row[2]) for row in cursor.fetchall()}

        return [
            Document(page_content=rows[key][0], metadata=rows[key][1])
            if key in rows
            else None
            for key in keys
        ]

    def mset(self, key_value_pairs: Sequence[tuple[str, Document]]) -> None:
        """Insert or update documents by id."""
        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                for key, document in key_value_pairs:
                    cursor.execute(
                        f"""
                        INSERT INTO {self.schema_name}.{self.table}
                            (id, client_id, document_id, content, metadata)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata
                        """,
                        (
                            key,
                            document.metadata["client_id"],
                            document.metadata["document_id"],
                            document.page_content,
                            as_jsonb(document.metadata),
                        ),
                    )

    def mdelete(self, keys: Sequence[str]) -> None:
        """Delete documents by id."""
        if not keys:
            return

        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    DELETE FROM {self.schema_name}.{self.table}
                    WHERE id = ANY(%s)
                    """,
                    (list(keys),),
                )

    def yield_keys(self, prefix: Optional[str] = None) -> Iterator[str]:
        """Iterate document ids, optionally filtered by prefix."""
        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                if prefix:
                    cursor.execute(
                        f"""
                        SELECT id
                        FROM {self.schema_name}.{self.table}
                        WHERE id LIKE %s
                        """,
                        (f"{prefix}%",),
                    )
                else:
                    cursor.execute(
                        f"SELECT id FROM {self.schema_name}.{self.table}"
                    )
                for (key,) in cursor.fetchall():
                    yield key


