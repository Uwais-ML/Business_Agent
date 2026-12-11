"""Small psycopg-related helpers used across this database package.

Kept separate so the document and vector stores don't each re-import
psycopg internals in a way that is easy to miss.
"""

from __future__ import annotations

from psycopg.types.json import Jsonb


def as_jsonb(value: object) -> Jsonb:
    """Wrap a Python value for storage as Postgres JSONB."""
    return Jsonb(value)
