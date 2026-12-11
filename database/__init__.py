"""Database package.

Modules:
    schema      - Postgres initialization and schema/table setup.
    userop      - client and document operations.
    document_store - LangChain document store backed by parent_chunks.
    vector_store   - LangChain vector store backed by chunks + vectors.
"""

from .schema import ensure_schema, load_schema_config, normalize_connection_url
from .userop import PostgresUserOp
from .document_store import PostgresDocumentStore
from .vector_store import PostgresVectorStore
from .psycopg_helpers import as_jsonb

__all__ = [
    "ensure_schema",
    "load_schema_config",
    "normalize_connection_url",
    "PostgresUserOp",
    "PostgresDocumentStore",
    "PostgresVectorStore",
    "as_jsonb",
]
