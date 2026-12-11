import os
import uuid

import psycopg
from dotenv import load_dotenv

from RAG.embeddings import get_embeddings
from database.schema import connect, ensure_schema, load_schema_config


class MemoryManager:
    MAX_RESULTS = 3

    def __init__(
        self,
        database_url: str | None = None,
        schema_name: str | None = None,
    ):
        load_dotenv()
        database_url = database_url or os.getenv("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL is required for conversation memory.")

        self.database_url = database_url
        self.schema_name = schema_name or os.getenv("POSTGRES_SCHEMA", "public")
        self.config = load_schema_config()
        self.memories_table = self.config["memories"]["table"]

        threshold = os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.65")
        try:
            self.similarity_threshold = float(threshold)
        except ValueError as exc:
            raise ValueError(
                "MEMORY_SIMILARITY_THRESHOLD must be a number between 0.6 and 0.7."
            ) from exc
        if not 0.6 <= self.similarity_threshold <= 0.7:
            raise ValueError(
                "MEMORY_SIMILARITY_THRESHOLD must be between 0.6 and 0.7."
            )

        self.embeddings = get_embeddings()
        self._schema_ready = False

    def _ensure_schema(self, connection: psycopg.Connection) -> None:
        if not self._schema_ready:
            ensure_schema(connection, self.schema_name, self.config)
            connection.commit()
            self._schema_ready = True

    def save_turn(
        self,
        client_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        if not user_message.strip() or not assistant_message.strip():
            raise ValueError("Both messages are required to save a memory.")

        embedding = self.embeddings.embed_query(user_message)
        schema = psycopg.sql.Identifier(self.schema_name)
        table = psycopg.sql.Identifier(self.memories_table)
        statement = psycopg.sql.SQL(
            """
            INSERT INTO {}.{} (
                id,
                client_id,
                user_message,
                assistant_message,
                embedding
            )
            VALUES (%s, %s, %s, %s, %s::vector)
            """
        ).format(schema, table)

        with connect(self.database_url) as connection:
            self._ensure_schema(connection)
            connection.execute(
                statement,
                (
                    str(uuid.uuid4()),
                    client_id,
                    user_message,
                    assistant_message,
                    embedding,
                ),
            )

    def find_relevant_context(self, client_id: str, query: str) -> str:
        if not query.strip():
            raise ValueError("A query is required to search conversation memory.")

        query_embedding = self.embeddings.embed_query(query)
        schema = psycopg.sql.Identifier(self.schema_name)
        table = psycopg.sql.Identifier(self.memories_table)
        statement = psycopg.sql.SQL(
            """
            SELECT
                user_message,
                assistant_message,
                1.0 - (embedding <=> %s::vector) AS similarity
            FROM {}.{}
            WHERE client_id = %s
              AND 1.0 - (embedding <=> %s::vector) >= %s
            ORDER BY embedding <=> %s::vector, created_at DESC
            LIMIT %s
            """
        ).format(schema, table)

        with connect(self.database_url) as connection:
            self._ensure_schema(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    statement,
                    (
                        query_embedding,
                        client_id,
                        query_embedding,
                        self.similarity_threshold,
                        query_embedding,
                        self.MAX_RESULTS,
                    ),
                )
                memories = cursor.fetchall()

        return "\n\n".join(
            f"Earlier user message: {user_message}\n"
            f"Earlier assistant response: {assistant_message}"
            for user_message, assistant_message, _ in memories
        )