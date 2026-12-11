import asyncio
from collections import deque
from collections.abc import AsyncIterator

import RAG.Retrieval
from Memory.memory_manager import MemoryManager


class Agent:

    HISTORY_TURNS = 10

    def __init__(self, client_id: str, schema_name: str = "public"):
        self.client_id = client_id
        self.schema_name = schema_name
        self.status = RAG.Retrieval.AgentStatus()
        self.memory_manager = MemoryManager(schema_name=schema_name)
        self._turn_lock = asyncio.Lock()
        self.conversation_history: deque[dict[str, str]] = deque(
            maxlen=self.HISTORY_TURNS * 2
        )

    def LLM_agent(
        self,
        query: str,
        status: RAG.Retrieval.AgentStatus | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[str]:
        self.status = status or RAG.Retrieval.AgentStatus()
        self.LLM = self._stream_response(query, self.status, run_id)
        return self.LLM

    async def _stream_response(
        self,
        query: str,
        status: RAG.Retrieval.AgentStatus,
        run_id: str | None = None,
    ) -> AsyncIterator[str]:
        async with self._turn_lock:
            history = list(self.conversation_history)
            memory_context = await asyncio.to_thread(
                self.memory_manager.find_relevant_context,
                self.client_id,
                query,
            )

            if len(history) >= self.HISTORY_TURNS * 2:
                user_message, assistant_message = history[:2]
                if (
                    user_message["role"] != "user"
                    or assistant_message["role"] != "assistant"
                ):
                    raise RuntimeError("Conversation history is not a complete turn.")

                await asyncio.to_thread(
                    self.memory_manager.save_turn,
                    self.client_id,
                    user_message["content"],
                    assistant_message["content"],
                )
                self.conversation_history.popleft()
                self.conversation_history.popleft()

            response_chunks = []
            stream = RAG.Retrieval.Streaming_LLM(
                query=query,
                client_id=self.client_id,
                schema_name=self.schema_name,
                status=status,
                message_history=history,
                memory_context=memory_context,
                run_id=run_id,
            )
            async for chunk in stream:
                response_chunks.append(chunk)
                yield chunk

            response = "".join(response_chunks)
            if response:
                self.conversation_history.extend(
                    [
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": response},
                    ]
                )


