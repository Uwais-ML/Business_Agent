import os

from fastapi import HTTPException

from database.userop import PostgresUserOp


def get_user_op() -> PostgresUserOp:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(
            status_code=500, detail="DATABASE_URL is not configured."
        )
    return PostgresUserOp(database_url)
