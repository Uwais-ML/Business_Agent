"""LangChain vector store backed by the chunks and vectors tables.

Responsibility:
- Stores text chunks and their embeddings.
- Supports similarity search filtered by client_id and/or document_id.
- Deletes chunks by id or by client/document filter.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from .schema import connect, load_schema_config, normalize_connection_url
from .psycopg_helpers import as_jsonb
import os


class PostgresVectorStore(VectorStore):
    """Vector store persisted in chunks + vectors.

    Expected metadata fields per chunk:
        - client_id
        - document_id
        - doc_id      (used as parent_chunk_id)
    """

    def __init__(self, database_url: str, embedding: Any, *, schema_name: Optional[str] = None) -> None:
        self.database_url = normalize_connection_url(database_url)
        self.schema_name = schema_name or os.getenv("POSTGRES_SCHEMA", "public")
        self.config = load_schema_config()
        self.embedding = embedding
        self.chunks_table = self.config["chunks"]["table"]
        self.vectors_table = self.config["vectors"]["table"]
        # If a caller does not provide client_id/document_id in metadata, the
        # store falls back to these placeholders so inserts do not crash with
        # a KeyError. This exists so the code is easier to read and to debug.
        self._fallback_client_id = "__missing_client_id__"
        self._fallback_document_id = "__missing_document_id__"

    def _get_connection(self):
        return connect(self.database_url)

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Any,
        metadatas: Optional[list[dict]] = None,
        *,
        ids: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> PostgresVectorStore:
        vectorstore = cls(embedding=embedding, **kwargs)
        vectorstore.add_texts(texts, metadatas, ids=ids)
        return vectorstore

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[list[dict]] = None,
        *,
        ids: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> list[str]:
        """Store a batch of texts with their embeddings.

        Returns the ids of the stored chunks.
        """
        texts_list = list(texts)
        metadatas_list = metadatas or [{} for _ in texts_list]
        ids_list = ids or [str(uuid4()) for _ in texts_list]
        embeddings = self.embedding.embed_documents(texts_list)

        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                for chunk_id, text, metadata, embedding in zip(
                    ids_list, texts_list, metadatas_list, embeddings
                ):
                    cursor.execute(
                        f"""
                        INSERT INTO {self.schema_name}.{self.chunks_table}
                            (id, client_id, document_id, parent_chunk_id, content, metadata)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            chunk_id,
                            metadata["client_id"],
                            metadata["document_id"],
                            metadata.get("doc_id", chunk_id),
                            text,
                            as_jsonb(metadata),
                        ),
                    )
                    cursor.execute(
                        f"""
                        INSERT INTO {self.schema_name}.{self.vectors_table}
                            (id, client_id, document_id, chunk_id, embedding)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (
                            chunk_id,
                            metadata.get("client_id") or self._fallback_client_id,
                            metadata.get("document_id") or self._fallback_document_id,
                            chunk_id,
                            embedding,
                        ),
                    )

        return ids_list

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        """Return the k most similar chunks, optionally filtered per client/document."""
        filter_dict = kwargs.get("filter", {})
        client_id = filter_dict.get("client_id")
        document_id = filter_dict.get("document_id")
        query_embedding = self.embedding.embed_query(query)

        where_clauses = ["c.client_id = %s"]
        params = [client_id]

        if document_id is not None:
            where_clauses.append("c.document_id = %s")
            params.append(document_id)

        params.extend([query_embedding, k])

        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT c.content, c.metadata
                    FROM {self.schema_name}.{self.chunks_table} c
                    JOIN {self.schema_name}.{self.vectors_table} v
                        ON v.chunk_id = c.id
                    WHERE {' AND '.join(where_clauses)}
                    ORDER BY v.embedding <=> %s
                    LIMIT %s
                    """,
                    params,
                )
                rows = cursor.fetchall()

        return [
            Document(page_content=content, metadata=metadata)
            for content, metadata in rows
        ]

    def delete(
        self,
        ids: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> bool:
        """Delete chunks by id, or by client/document filter when ids are not provided."""
        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                if ids:
                    cursor.execute(
                        f"""
                        DELETE FROM {self.schema_name}.{self.chunks_table}
                        WHERE id = ANY(%s)
                        """,
                        (ids,),
                    )
                else:
                    filters = kwargs.get("filter", {})
                    if "document_id" in filters:
                        cursor.execute(
                            f"""
                            DELETE FROM {self.schema_name}.{self.chunks_table}
                            WHERE client_id = %s AND document_id = %s
                            """,
                            (
                                filters["client_id"],
                                filters["document_id"],
                            ),
                        )

        return True


from uuid import uuid4
