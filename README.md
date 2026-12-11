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
4. Set `JWT_SECRET_KEY` to a unique secret of at least 32 bytes (for example, generate one with `openssl rand -hex 32`). Set `BOOTSTRAP_ADMIN_EMAIL` and `BOOTSTRAP_ADMIN_PASSWORD` to the initial administrator credentials. The password must be at least 12 bytes and no more than 72 bytes.
5. Create the initial administrator and database tables:

   ```sh
   python -m Security.bootstrap_admin
   ```

   This is a one-time operation. It will not overwrite an existing account.
6. Start the API (which also serves the separate frontend folder):

   ```sh
   uvicorn Backend.app:app --reload
   ```

7. Open <http://127.0.0.1:8000>.

The database schema and required tables are initialized by the application when it first connects. The PostgreSQL user must have permission to create the schema objects and the pgvector extension.

## Authentication and access

- All API routes except `POST /auth/token` require a signed JWT bearer token. The browser signs in with an administrator-created account and keeps the token in session storage.
- The initial administrator is bootstrapped from `.env`. Administrators create standard accounts with `POST /auth/users`; provide `email`, a password, and optional existing `client_ids`. For example:

  ```json
  {
    "email": "staff@example.com",
    "password": "a-long-unique-password",
    "client_ids": ["client-123"]
  }
  ```

- Administrators can grant another client later with `POST /auth/users/{user_id}/clients` and `{"client_id": "client-456"}`, or revoke that assignment with `DELETE /auth/users/{user_id}/clients/{client_id}`. Standard users can create clients; a new client is assigned only to its creator. Users can access only assigned clients, while administrators can access all clients. Deleting a client is administrator-only.
- Passwords are hashed with bcrypt. JWTs expire after `JWT_ACCESS_TOKEN_MINUTES` (60 by default); rotating `JWT_SECRET_KEY` invalidates existing tokens.
- The app limits requests by connecting IP: 60/minute for regular API routes, 10/minute for chat, and 5/minute for login. `RATE_LIMIT_STORAGE_URI=memory://` is suitable only for a single process. Set it to a Redis URL for shared limits across workers/instances; the Redis client dependency is included.
- Application rate limits are not protection against volumetric DDoS. Put the service behind a CDN/WAF or hosting provider's network-level DDoS protection. When behind a proxy, configure Uvicorn to trust forwarded headers only from that proxy; do not trust arbitrary client-supplied forwarding headers.

## API

- `POST /auth/token` — JSON body with `email` and `password`; returns a bearer token.
- `GET /auth/me` — current account identity and role.
- `POST /auth/users` — administrator-only account creation with optional existing `client_ids`.
- `POST /auth/users/{user_id}/clients` — administrator-only client access assignment.
- `DELETE /auth/users/{user_id}/clients/{client_id}` — administrator-only client access revocation.
- `POST /add_client` — create a client (assigned to the current user) or select a client the user already has access to; JSON body with `client_id` and `client_name`.
- `GET /clients` — list clients assigned to the current account (administrators see all clients).
- `DELETE /clients/{client_id}` — administrator-only permanent deletion of the client and its documents, chunks, vectors, archived memories, and in-memory chat history.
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
