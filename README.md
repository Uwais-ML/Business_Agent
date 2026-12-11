# Business Assistant

A FastAPI business assistant with streamed GPT-OSS 20B responses through Groq, per-client document retrieval, and optional web search.

## Project layout

- `Backend/` contains the FastAPI application and request models.
- `Frontend/` contains the browser interface, separate from the backend source.
- The FastAPI app currently serves `Frontend/` at `/` from the same origin as the API. This keeps the UI and API in separate folders without requiring a second development server.

## What it can do

- Chat through a browser interface at `/` and upload UTF-8 text or Markdown documents for the selected client.
- Manage previously used clients and their documents from the `Clients & documents` sidebar, including confirmed deletion.
- Stream assistant responses from `POST /llm/stream`.
- Keep the latest 10 user/assistant turns in active chat history and archive older turns in PostgreSQL for client-scoped semantic recall.
- Include archived conversation context only when its cosine similarity meets `MEMORY_SIMILARITY_THRESHOLD` (default `0.65`, allowed range `0.6`–`0.7`).
- Ingest UTF-8 text and Markdown files, split them into parent and child chunks, create 1536-dimensional embeddings through OpenRouter, and store them in PostgreSQL with pgvector.
- Search the active client's documents before answering each message and ground client-specific facts in the retrieved content.
- Search the web with Tavily when the assistant decides current public information is needed.
- Allow up to four tool calls per response, including multiple independent tools in one model turn.
- Show a per-request action trail for document retrieval, web search, Markdown drafting, and response generation.
- Create Markdown drafts in memory; save and index one for a client only after the user explicitly approves.
- Render assistant Markdown headings, lists, emphasis, links, tables, and `<br>` line breaks safely.

The original uploaded file is temporary; the extracted text, chunks, and embeddings are stored in the database. The latest conversation turns and unsaved Markdown drafts are in memory and are lost when the server restarts; archived turns persist in PostgreSQL and can be recalled for the same client when semantically relevant. Unsaved Markdown drafts expire after one hour.

## Setup

1. Use Python 3.10 or newer and PostgreSQL with the pgvector extension available.
2. Install dependencies:

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in the values. Use your Groq key for `OPENAI_API_KEY` and a separate OpenRouter key for `OPENAI_EMBEDDING_API_KEY`; `TAVILY_API_KEY` is only needed for web search. Keep `MEMORY_SIMILARITY_THRESHOLD` between `0.6` and `0.7`. Never commit `.env`.
4. Start the API (which also serves the separate frontend folder):

   ```sh
   uvicorn Backend.app:app --reload
   ```

5. Open <http://127.0.0.1:8000>.

The database schema and required tables are initialized by the application when it first connects. The PostgreSQL user must have permission to create the schema objects and the pgvector extension.

## API

- `POST /add_client` — JSON body with `client_id` and `client_name`.
- `GET /clients` — list previously created clients.
- `DELETE /clients/{client_id}` — permanently delete the client and its documents, chunks, vectors, archived memories, and in-memory chat history.
- `GET /documents?client_id=...` — list a client's documents.
- `DELETE /documents?client_id=...&document_id=...` — permanently delete one document and its indexed content.
- `POST /add_document` — multipart form fields `client_id`, `document_name`, `document_id`, and `file`. The client must exist first; the loader expects UTF-8 text or Markdown.
- `POST /llm/stream` — JSON body with `client_id`, `query`, and optional UUID `run_id`; returns a streamed plain-text response and `X-Run-ID`.
- `GET /llm/status?run_id=...` — current status and action steps for one request. `client_id` remains supported for legacy status polling.
- `GET /markdown-drafts?run_id=...&client_id=...` — list in-memory Markdown drafts created during a request.
- `GET /markdown-drafts/{draft_id}?run_id=...&client_id=...` — preview one draft.
- `POST /markdown-drafts/{draft_id}/save` — save and index a draft after explicit user approval; JSON body contains `client_id` and `run_id`.
- `GET /` — browser chat interface.

The sidebar's “Use client” action creates the client if it does not already exist.
