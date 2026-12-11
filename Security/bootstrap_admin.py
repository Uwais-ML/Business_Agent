import os

from dotenv import load_dotenv

from Security.authentication import hash_password
from database.userop import PostgresUserOp


def main() -> None:
    load_dotenv()
    database_url = os.getenv("DATABASE_URL")
    email = os.getenv("BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
    password = os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "")
    if not database_url or not email or not password:
        raise SystemExit(
            "Set DATABASE_URL, BOOTSTRAP_ADMIN_EMAIL, and "
            "BOOTSTRAP_ADMIN_PASSWORD before bootstrapping."
        )
    if len(os.getenv("JWT_SECRET_KEY", "").encode("utf-8")) < 32:
        raise SystemExit("Set JWT_SECRET_KEY to a secret of at least 32 bytes.")
    if email.count("@") != 1 or any(character.isspace() for character in email):
        raise SystemExit("BOOTSTRAP_ADMIN_EMAIL must be a valid email address.")

    user_op = PostgresUserOp(database_url)
    if user_op.get_user_by_email(email) is not None:
        raise SystemExit(f"An account already exists for {email}.")
    user_id = user_op.create_user(email, hash_password(password), "admin")
    print(f"Administrator account created: {email} ({user_id})")


if __name__ == "__main__":
    main()
