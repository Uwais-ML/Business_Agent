import os
from typing import Any

import psycopg

from RAG.embeddings import get_embeddings
from database.schema import connect


def retrieve_parent_chunks(
    connection: psycopg.Connection[Any],
    client_id: str,
    query_embedding: list[float],
    top_k: int = 5,
    schema_name: str = "public",
) -> list[dict[str, Any]]:
    schema = psycopg.sql.Identifier(schema_name)
    query = psycopg.sql.SQL(
        """
        SELECT
            p.id AS parent_id,
            p.document_id,
            p.content AS parent_content,
            p.metadata AS parent_metadata,
            MIN(v.embedding <=> %s::vector) AS best_distance
        FROM {}.vectors v
        JOIN {}.chunks c ON v.chunk_id = c.id
        JOIN {}.parent_chunks p ON c.parent_chunk_id = p.id
        WHERE v.client_id = %s
        GROUP BY p.id, p.document_id, p.content, p.metadata
        ORDER BY best_distance ASC
        LIMIT %s
        """
    ).format(schema, schema, schema)

    with connection.cursor() as cursor:
        cursor.execute(query, (query_embedding, client_id, top_k))
        rows = cursor.fetchall()

    return [
        {
            "parent_id": row[0],
            "document_id": row[1],
            "content": row[2],
            "metadata": row[3],
            "distance": float(row[4]),
        }
        for row in rows
    ]


def get_context(
    query: str,
    client_id: str,
    schema_name: str = "public",
) -> list[dict[str, Any]]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is required.")

    embeddings = get_embeddings()
    query_embedding = embeddings.embed_query(query)

    with connect(database_url) as connection:
        return retrieve_parent_chunks(
            connection,
            client_id,
            query_embedding,
            top_k=5,
            schema_name=schema_name,
        )
