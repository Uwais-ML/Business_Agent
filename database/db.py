"""Backward compatibility shim for existing imports from database.db."""

from __future__ import annotations

# Keep old import paths working while the codebase is split into clearer modules.
# Preferred imports are now:
#   from database import PostgresUserOp
#   from database import PostgresDocumentStore
#   from database import PostgresVectorStore
#   from database import ensure_schema

from database import (
    PostgresDocumentStore,
    PostgresUserOp,
    PostgresVectorStore,
    ensure_schema,
    load_schema_config,
    normalize_connection_url,
)


# Legacy alias kept so any existing code referencing PostgresDatabase can still
# resolve the name. If your code is using this directly, prefer PostgresUserOp
# for client/document operations instead.
class PostgresDatabase(PostgresUserOp):
    """Backward-compatible name for PostgresUserOp."""

    pass
