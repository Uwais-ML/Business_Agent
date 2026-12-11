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
- Show progress such as document retrieval, web search, and response generation in the frontend.
- Render assistant Markdown headings, lists, emphasis, links, tables, and `<br>` line breaks safely.

The original uploaded file is temporary; the extracted text, chunks, and embeddings are stored in the database. The latest conversation turns are in memory and are lost when the server restarts; archived turns persist in PostgreSQL and can be recalled for the same client when semantically relevant.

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
- `POST /llm/stream` — JSON body with `client_id` and `query`; returns a streamed plain-text response.
- `GET /llm/status?client_id=...` — current activity for the client's agent.
- `GET /` — browser chat interface.

The sidebar's “Use client” action creates the client if it does not already exist.
