import os
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import jwt

from Backend.app import app
from Backend.dependencies import get_user_op
from Security.authentication import (
    AuthenticatedUser,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)


class AuthenticationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        app.state.limiter.reset()
        self.user_op = Mock()
        app.dependency_overrides[get_user_op] = lambda: self.user_op
        self.addCleanup(app.dependency_overrides.clear)

    def test_password_hash_verifies_without_storing_plaintext(self) -> None:
        password = "secure test password"
        password_hash = hash_password(password)

        self.assertNotEqual(password_hash, password)
        self.assertTrue(verify_password(password, password_hash))
        self.assertFalse(verify_password("incorrect password", password_hash))
        with self.assertRaises(ValueError):
            hash_password("short")
        with self.assertRaises(ValueError):
            hash_password("x" * 73)

    def test_login_returns_signed_bearer_token(self) -> None:
        password = "secure test password"
        self.user_op.get_user_by_email.return_value = {
            "id": "test-user",
            "email": "user@example.com",
            "password_hash": hash_password(password),
            "role": "user",
        }
        with patch.dict(os.environ, {"JWT_SECRET_KEY": "s" * 32}):
            response = self.client.post(
                "/auth/token",
                json={"email": " User@Example.com ", "password": password},
            )
            token = response.json()["access_token"]
            payload = jwt.decode(
                token, "s" * 32, algorithms=["HS256"]
            )
            self.user_op.get_user_by_id.return_value = {
                "id": "test-user",
                "email": "user@example.com",
                "role": "user",
            }
            identity = self.client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["sub"], "test-user")
        self.assertEqual(identity.status_code, 200)
        self.assertEqual(identity.json()["email"], "user@example.com")
        self.user_op.get_user_by_email.assert_called_once_with("user@example.com")

    def test_login_is_limited_to_five_attempts_per_minute(self) -> None:
        self.user_op.get_user_by_email.return_value = None
        responses = [
            self.client.post(
                "/auth/token",
                json={"email": "unknown@example.com", "password": "no password"},
            )
            for _ in range(6)
        ]

        self.assertEqual(
            [response.status_code for response in responses],
            [401, 401, 401, 401, 401, 429],
        )

    def test_client_data_requires_authentication_and_is_tenant_scoped(self) -> None:
        with patch.dict(os.environ, {"JWT_SECRET_KEY": "s" * 32}):
            no_token = self.client.get("/documents", params={"client_id": "private"})
            token = create_access_token("test-user")

        self.user_op.user_can_access_client.return_value = False
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            id="test-user",
            email="user@example.com",
            role="user",
        )
        forbidden = self.client.get(
            "/documents",
            params={"client_id": "private"},
            headers={"Authorization": f"Bearer {token}"},
        )

        self.assertEqual(no_token.status_code, 401)
        self.assertEqual(forbidden.status_code, 403)
        self.user_op.client_exists.assert_not_called()

    def test_admin_can_create_users_with_assigned_clients(self) -> None:
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            id="test-admin",
            email="admin@example.com",
            role="admin",
        )
        self.user_op.create_user.return_value = "new-user"

        response = self.client.post(
            "/auth/users",
            json={
                "email": "STAFF@example.com",
                "password": "secure test password",
                "client_ids": ["client-a"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["role"], "user")
        args = self.user_op.create_user.call_args.args
        self.assertEqual(args[0], "staff@example.com")
        self.assertTrue(verify_password("secure test password", args[1]))
        self.assertEqual(args[2:], ("user", ["client-a"]))

    def test_standard_user_cannot_create_accounts(self) -> None:
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            id="test-user",
            email="user@example.com",
            role="user",
        )

        response = self.client.post(
            "/auth/users",
            json={
                "email": "staff@example.com",
                "password": "secure test password",
            },
        )

        self.assertEqual(response.status_code, 403)
        self.user_op.create_user.assert_not_called()


if __name__ == "__main__":
    unittest.main()
