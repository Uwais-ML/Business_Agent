import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from Backend.app import app
from Backend.dependencies import get_user_op
from Security.authentication import AuthenticatedUser, get_current_user
from Tools.Markdown_writer import create_draft


class MarkdownDraftApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.user_op = Mock()
        self.user_op.database_url = "postgresql://test"
        self.user_op.client_exists.return_value = True
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            id="test-admin",
            email="admin@example.com",
            role="admin",
        )
        app.dependency_overrides[get_user_op] = lambda: self.user_op
        self.addCleanup(app.dependency_overrides.clear)
        self.run_id = uuid4()
        self.client_id = f"draft-test-{uuid4()}"
        self.draft = create_draft(
            "Test Proposal",
            "# Test Proposal\n\nDraft content.",
            self.client_id,
            str(self.run_id),
        )

    def test_preview_is_scoped_to_its_request_and_client(self) -> None:
        draft_id = self.draft["draft_id"]
        response = self.client.get(
            f"/markdown-drafts/{draft_id}",
            params={
                "run_id": str(self.run_id),
                "client_id": self.client_id,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content"], "# Test Proposal\n\nDraft content.")

        other_client = self.client.get(
            f"/markdown-drafts/{draft_id}",
            params={
                "run_id": str(self.run_id),
                "client_id": "different-client",
            },
        )
        self.assertEqual(other_client.status_code, 404)

    def test_save_endpoint_indexes_only_after_explicit_request(self) -> None:
        chunker = Mock()

        with patch("Backend.app.Chunking", return_value=chunker):
            response = self.client.post(
                f"/markdown-drafts/{self.draft['draft_id']}/save",
                json={
                    "client_id": self.client_id,
                    "run_id": str(self.run_id),
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("saved and indexed", response.json()["message"])
        chunker.add_documents.assert_called_once()
        saved = self.client.get(
            "/markdown-drafts",
            params={
                "run_id": str(self.run_id),
                "client_id": self.client_id,
            },
        )
        self.assertTrue(saved.json()["drafts"][0]["saved"])


if __name__ == "__main__":
    unittest.main()
