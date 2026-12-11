import os
import unittest
from collections.abc import AsyncIterator
from contextlib import nullcontext
from typing import Any
from unittest.mock import Mock, patch

from Agent.Agent import Agent
from Memory.memory_manager import MemoryManager


class FakeEmbeddings:
    def embed_query(self, _query: str) -> list[float]:
        if not _query:
            raise ValueError("The test expects a non-empty embedding query.")
        return [0.0] * 1536


class FakeCursor:
    def __init__(self) -> None:
        self.rows = [
            ("high match", "relevant answer", 0.68),
            ("low match", "irrelevant answer", 0.64),
        ]
        self.query = ""
        self.parameters: tuple[object, ...] = ()

    def execute(self, statement: Any, parameters: tuple[object, ...]) -> None:
        self.query = statement.as_string(None)
        self.parameters = parameters
        threshold = parameters[3]
        self.rows = [row for row in self.rows if row[2] >= threshold]

    def fetchall(self) -> list[tuple[str, str, float]]:
        return self.rows


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self._cursor = cursor

    def cursor(self):
        return nullcontext(self._cursor)

    def commit(self) -> None:
        return None


class ConversationMemoryTests(unittest.IsolatedAsyncioTestCase):
    def test_similarity_threshold_must_stay_in_supported_range(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql://test",
                    "MEMORY_SIMILARITY_THRESHOLD": "0.59",
                },
            ),
            self.assertRaisesRegex(ValueError, "between 0.6 and 0.7"),
        ):
            MemoryManager()

    async def test_oldest_turn_is_archived_when_history_is_full(self) -> None:
        memory_manager = Mock()
        memory_manager.find_relevant_context.return_value = "matched memory"
        stream_arguments: list[dict[str, Any]] = []

        async def fake_stream(**kwargs: Any) -> AsyncIterator[str]:
            stream_arguments.append(kwargs)
            yield "new answer"

        with (
            patch("Agent.Agent.MemoryManager", return_value=memory_manager),
            patch("Agent.Agent.RAG.Retrieval.Streaming_LLM", side_effect=fake_stream),
        ):
            agent = Agent("client-1")
            for turn in range(agent.HISTORY_TURNS):
                agent.conversation_history.extend(
                    [
                        {"role": "user", "content": f"question {turn}"},
                        {"role": "assistant", "content": f"answer {turn}"},
                    ]
                )

            chunks = [
                chunk
                async for chunk in agent._stream_response(
                    "new question", agent.status
                )
            ]

        self.assertEqual(chunks, ["new answer"])
        memory_manager.save_turn.assert_called_once_with(
            "client-1", "question 0", "answer 0"
        )
        self.assertEqual(len(stream_arguments[0]["message_history"]), 20)
        self.assertEqual(
            stream_arguments[0]["message_history"][0]["content"], "question 0"
        )
        self.assertEqual(stream_arguments[0]["memory_context"], "matched memory")
        self.assertEqual(len(agent.conversation_history), 20)
        self.assertEqual(agent.conversation_history[0]["content"], "question 1")
        self.assertEqual(agent.conversation_history[-2]["content"], "new question")

    def test_memory_search_applies_configured_similarity_threshold(self) -> None:
        cursor = FakeCursor()
        connection = FakeConnection(cursor)

        with (
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql://test",
                    "MEMORY_SIMILARITY_THRESHOLD": "0.65",
                },
            ),
            patch("Memory.memory_manager.get_embeddings", return_value=FakeEmbeddings()),
            patch(
                "Memory.memory_manager.connect",
                return_value=nullcontext(connection),
            ),
            patch("Memory.memory_manager.ensure_schema"),
        ):
            manager = MemoryManager()
            context = manager.find_relevant_context("client-1", "new query")

        self.assertIn("client_id = %s", cursor.query)
        self.assertIn("1.0 - (embedding <=> %s::vector) >= %s", cursor.query)
        self.assertEqual(cursor.parameters[1], "client-1")
        self.assertEqual(cursor.parameters[3], 0.65)
        self.assertIn("high match", context)
        self.assertNotIn("low match", context)


if __name__ == "__main__":
    unittest.main()
