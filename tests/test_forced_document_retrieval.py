import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from RAG.Retrieval import Streaming_LLM


class FakeStream:
    def __init__(self, chunk: object) -> None:
        self.chunk = chunk

    def __aiter__(self):
        async def chunks():
            yield self.chunk

        return chunks()


class ForcedDocumentRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_model_round_must_retrieve_client_documents(self) -> None:
        tool_delta = SimpleNamespace(
            index=0,
            id="call-1",
            function=SimpleNamespace(
                name="retrieve_client_documents",
                arguments='{"query":"client project requirements"}',
            ),
        )
        tool_call_chunk = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=[tool_delta])
                )
            ]
        )
        answer_chunk = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="Grounded answer",
                        tool_calls=[],
                    )
                )
            ]
        )
        completion_requests: list[dict[str, object]] = []
        streams = [FakeStream(tool_call_chunk), FakeStream(answer_chunk)]

        async def create_completion(**request: object) -> FakeStream:
            completion_requests.append(request)
            return streams.pop(0)

        completions = SimpleNamespace(create=create_completion)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        @asynccontextmanager
        async def open_client():
            yield fake_client

        with (
            patch("RAG.Retrieval.AsyncOpenAI", side_effect=open_client),
            patch(
                "RAG.Retrieval.run_tool_call",
                new_callable=AsyncMock,
                return_value="Client requirements excerpt",
            ) as run_tool_call,
        ):
            response = [
                chunk
                async for chunk in Streaming_LLM(
                    query="How much should I charge?",
                    client_id="client-1",
                    message_history=[
                        {"role": "user", "content": "What does the client need?"}
                    ],
                )
            ]

        self.assertEqual(response, ["Grounded answer"])
        self.assertEqual(
            completion_requests[0]["tool_choice"],
            {
                "type": "function",
                "function": {"name": "retrieve_client_documents"},
            },
        )
        self.assertNotIn("tool_choice", completion_requests[1])
        self.assertIn(
            "Do not introduce yourself as ChatGPT",
            completion_requests[0]["messages"][0]["content"],
        )
        run_tool_call.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
