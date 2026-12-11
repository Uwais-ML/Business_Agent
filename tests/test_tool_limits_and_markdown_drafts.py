import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from RAG.Retrieval import Streaming_LLM
from Tools.Markdown_writer import (
    create_draft,
    get_draft,
    list_drafts,
    mark_draft_saved,
)


class FakeStream:
    def __init__(self, chunks: list[object]) -> None:
        self.chunks = chunks

    def __aiter__(self):
        async def iterate():
            for chunk in self.chunks:
                yield chunk

        return iterate()


def tool_call_chunk(tool_calls: list[tuple[int, str, str, str]]) -> object:
    deltas = [
        SimpleNamespace(
            index=index,
            id=call_id,
            function=SimpleNamespace(name=name, arguments=arguments),
        )
        for index, call_id, name, arguments in tool_calls
    ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=None, tool_calls=deltas)
            )
        ]
    )


class ToolLimitAndMarkdownDraftTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_tool_calls_are_capped_at_four_per_run(self) -> None:
        first_call = tool_call_chunk(
            [(0, "call-1", "retrieve_client_documents", '{"query":"requirements"}')]
        )
        second_call = tool_call_chunk(
            [
                (0, "call-2", "internet_search", '{"query":"hosting"}'),
                (
                    1,
                    "call-3",
                    "write_markdown_draft",
                    '{"title":"Plan","content":"# Plan"}',
                ),
                (2, "call-4", "internet_search", '{"query":"pricing"}'),
                (
                    3,
                    "call-5",
                    "write_markdown_draft",
                    '{"title":"Extra","content":"# Extra"}',
                ),
            ]
        )
        answer = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="Done", tool_calls=[])
                )
            ]
        )
        streams = [
            FakeStream([first_call]),
            FakeStream([second_call]),
            FakeStream([answer]),
        ]
        requests: list[dict[str, object]] = []

        async def create_completion(**request: object) -> FakeStream:
            requests.append(request)
            return streams.pop(0)

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )
        )

        @asynccontextmanager
        async def open_client():
            yield fake_client

        with (
            patch("RAG.Retrieval.AsyncOpenAI", side_effect=open_client),
            patch(
                "RAG.Retrieval.run_tool_call",
                new_callable=AsyncMock,
                return_value="tool result",
            ) as run_tool_call,
        ):
            response = [
                chunk
                async for chunk in Streaming_LLM(
                    query="Research and make a plan",
                    client_id="client-1",
                    run_id=str(uuid4()),
                )
            ]

        self.assertEqual(response, ["Done"])
        self.assertEqual(run_tool_call.await_count, 4)
        self.assertTrue(requests[1]["parallel_tool_calls"])
        self.assertNotIn("tools", requests[2])

    def test_markdown_draft_is_in_memory_until_explicitly_marked_saved(self) -> None:
        run_id = str(uuid4())
        draft = create_draft(
            title="Client Plan",
            content="# Client Plan\n\nDraft only.",
            client_id="client-1",
            run_id=run_id,
        )
        draft_id = str(draft["draft_id"])

        self.assertFalse(draft["saved"])
        self.assertEqual(len(list_drafts(run_id, "client-1")), 1)
        self.assertEqual(list_drafts(run_id, "client-2"), [])
        stored = get_draft(draft_id, run_id, "client-1")
        self.assertIsNotNone(stored)
        self.assertEqual(stored.content, "# Client Plan\n\nDraft only.")

        mark_draft_saved(
            draft_id,
            run_id,
            "client-1",
            "assistant-draft-test",
        )
        self.assertTrue(list_drafts(run_id, "client-1")[0]["saved"])


if __name__ == "__main__":
    unittest.main()
