import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from psycopg.errors import UniqueViolation
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv

from Agent.Agent import Agent
from Backend.dependencies import get_user_op
from Backend.Basemodels import (
    AddClientRequest,
    AssignClientRequest,
    CreateUserRequest,
    LLMRequest,
    LoginRequest,
    SaveMarkdownDraftRequest,
)
from RAG.Chunking import Chunking
from RAG.Retrieval import AgentStatus
from Security.authentication import (
    AuthenticatedUser,
    create_access_token,
    get_current_user,
    hash_password,
    require_admin,
    verify_password,
)
from Security.ddos import configure_rate_limiting
from Tools.Markdown_writer import get_draft, list_drafts, mark_draft_saved
from database.userop import PostgresUserOp

load_dotenv()
app = FastAPI()
limiter = configure_rate_limiting(app)
logger = logging.getLogger(__name__)
agents = {}
RUN_STATUS_TTL_SECONDS = 60 * 60


@dataclass
class RunStatus:
    client_id: str
    status: AgentStatus
    created_at: float


run_statuses: dict[str, RunStatus] = {}


def prune_run_statuses() -> None:
    cutoff = time.monotonic() - RUN_STATUS_TTL_SECONDS
    expired_ids = [
        run_id
        for run_id, run in run_statuses.items()
        if run.created_at < cutoff
    ]
    for run_id in expired_ids:
        del run_statuses[run_id]


async def require_client_access(
    client_id: str,
    current_user: AuthenticatedUser,
    user_op: PostgresUserOp,
) -> None:
    if current_user.role == "admin":
        return
    has_access = await run_in_threadpool(
        user_op.user_can_access_client, current_user.id, client_id
    )
    if not has_access:
        raise HTTPException(
            status_code=403, detail="You do not have access to this client."
        )


def normalize_email(email: str) -> str:
    normalized = email.strip().lower()
    if (
        len(normalized) > 254
        or normalized.count("@") != 1
        or any(character.isspace() for character in normalized)
        or normalized.startswith("@")
        or normalized.endswith("@")
    ):
        raise HTTPException(status_code=400, detail="A valid email address is required.")
    return normalized


@app.post("/auth/token")
@limiter.limit("5/minute")
async def login(
    request: Request,
    credentials: LoginRequest,
    user_op: PostgresUserOp = Depends(get_user_op),
):
    email = normalize_email(credentials.email)
    user = await run_in_threadpool(user_op.get_user_by_email, email)
    if user is None or not verify_password(
        credentials.password, user["password_hash"]
    ):
        raise HTTPException(
            status_code=401,
            detail="Email or password is incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "access_token": create_access_token(user["id"]),
        "token_type": "bearer",
    }


@app.get("/auth/me")
@limiter.limit("60/minute")
async def read_current_user(
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "role": current_user.role,
    }


@app.post("/auth/users")
@limiter.limit("10/minute")
async def create_user(
    request: Request,
    new_user: CreateUserRequest,
    _admin: AuthenticatedUser = Depends(require_admin),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    email = normalize_email(new_user.email)
    try:
        password_hash = hash_password(new_user.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        user_id = await run_in_threadpool(
            user_op.create_user,
            email,
            password_hash,
            "user",
            new_user.client_ids,
        )
    except UniqueViolation as exc:
        raise HTTPException(
            status_code=409, detail="An account with this email already exists."
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"user_id": user_id, "email": email, "role": "user"}


@app.post("/auth/users/{user_id}/clients")
@limiter.limit("60/minute")
async def assign_client(
    request: Request,
    user_id: str,
    assignment: AssignClientRequest,
    _admin: AuthenticatedUser = Depends(require_admin),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    if not await run_in_threadpool(user_op.client_exists, assignment.client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")
    if await run_in_threadpool(user_op.get_user_by_id, user_id) is None:
        raise HTTPException(status_code=404, detail="User does not exist.")
    await run_in_threadpool(
        user_op.assign_client_to_user, user_id, assignment.client_id
    )
    return {"message": "Client access assigned."}


@app.delete("/auth/users/{user_id}/clients/{client_id}")
@limiter.limit("60/minute")
async def revoke_client_access(
    request: Request,
    user_id: str,
    client_id: str,
    _admin: AuthenticatedUser = Depends(require_admin),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    if await run_in_threadpool(user_op.get_user_by_id, user_id) is None:
        raise HTTPException(status_code=404, detail="User does not exist.")
    if not await run_in_threadpool(user_op.client_exists, client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")
    await run_in_threadpool(user_op.remove_client_from_user, user_id, client_id)
    return {"message": "Client access revoked."}


@app.post("/add_client")
@limiter.limit("60/minute")
async def add_client(
    request: Request,
    payload: AddClientRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    client_id = payload.client_id.strip()
    if not client_id:
        raise HTTPException(status_code=400, detail="client_id cannot be empty.")
    has_access = await run_in_threadpool(
        user_op.create_client_for_user,
        client_id,
        current_user.id,
        current_user.role,
    )
    if not has_access:
        raise HTTPException(
            status_code=403, detail="You do not have access to this client."
        )
    return {"message": f"Client {client_id} added successfully."}


@app.get("/clients")
@limiter.limit("60/minute")
async def list_clients(
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    clients = await run_in_threadpool(
        user_op.list_clients_for_user, current_user.id, current_user.role
    )
    return {"clients": clients}


@app.delete("/clients/{client_id}")
@limiter.limit("60/minute")
async def delete_client(
    request: Request,
    client_id: str,
    _admin: AuthenticatedUser = Depends(require_admin),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    client_id = client_id.strip()
    if not client_id:
        raise HTTPException(status_code=400, detail="client_id cannot be empty.")

    if not await run_in_threadpool(user_op.client_exists, client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")

    await run_in_threadpool(user_op.delete_client, client_id)
    agents.pop(client_id, None)
    return {"message": f"Client {client_id} and its data were deleted."}


@app.get("/documents")
@limiter.limit("60/minute")
async def list_documents(
    request: Request,
    client_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    await require_client_access(client_id, current_user, user_op)
    if not await run_in_threadpool(user_op.client_exists, client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")
    documents = await run_in_threadpool(user_op.list_documents, client_id)
    return {"documents": documents}


@app.delete("/documents")
@limiter.limit("60/minute")
async def delete_document(
    request: Request,
    client_id: str,
    document_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    await require_client_access(client_id, current_user, user_op)
    if not await run_in_threadpool(user_op.client_exists, client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")
    document_hash = await run_in_threadpool(
        user_op.get_document_hash, client_id, document_id
    )
    if document_hash is None:
        raise HTTPException(status_code=404, detail="Document does not exist.")

    await run_in_threadpool(user_op.delete_document, client_id, document_id)
    return {"message": f"Document {document_id} was deleted."}


@app.post("/add_document")
@limiter.limit("60/minute")
async def add_document(
    request: Request,
    client_id: str = Form(...),
    document_name: str = Form(...),
    document_id: str = Form(...),
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    try:
        client_id = client_id.strip()
        document_name = document_name.strip()
        document_id = document_id.strip()

        if not client_id:
            raise HTTPException(status_code=400, detail="client_id cannot be empty.")
        if not document_id:
            raise HTTPException(status_code=400, detail="document_id cannot be empty.")
        if not document_name:
            raise HTTPException(status_code=400, detail="document_name cannot be empty.")
        if not file.filename:
            raise HTTPException(
                status_code=400, detail="The uploaded file has no filename."
            )

        await require_client_access(client_id, current_user, user_op)
        if not await run_in_threadpool(user_op.client_exists, client_id):
            raise HTTPException(
                status_code=404, detail=f"Client {client_id} does not exist."
            )

        with tempfile.TemporaryDirectory(prefix="business-agent-upload-") as temp_dir:
            file_path = Path(temp_dir) / "upload.txt"
            total_bytes = 0
            with file_path.open("wb") as saved_file:
                while content := await file.read(1024 * 1024):
                    saved_file.write(content)
                    total_bytes += len(content)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=400, detail="The uploaded file is empty."
                )

            chunker = Chunking(user_op.database_url)
            await run_in_threadpool(
                chunker.add_documents,
                client_id,
                [str(file_path)],
                document_ids=[document_id],
                document_names=[document_name],
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Document ingestion failed for client %s", client_id)
        raise HTTPException(
            status_code=500, detail="Document ingestion failed."
        ) from exc
    finally:
        await file.close()

    return {
        "message": (
            f"Document {document_id} added successfully for client {client_id}."
        )
    }


@app.post("/llm/stream")
@limiter.limit("10/minute")
async def llm_stream(
    request: Request,
    payload: LLMRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    client_id = payload.client_id.strip()
    query = payload.query.strip()
    if not client_id or not query:
        raise HTTPException(status_code=400, detail="Client ID and query are required.")
    await require_client_access(client_id, current_user, user_op)

    if client_id not in agents:
        agents[client_id] = Agent(client_id)
    agent = agents[client_id]

    prune_run_statuses()
    run_id = str(payload.run_id or uuid4())
    run_status = AgentStatus()
    run_status.update("thinking")
    run_statuses[run_id] = RunStatus(
        client_id=client_id,
        status=run_status,
        created_at=time.monotonic(),
    )

    async def stream_response():
        try:
            async for chunk in agent.LLM_agent(
                query,
                status=run_status,
                run_id=run_id,
            ):
                yield chunk
        except Exception:
            run_status.update("error")
            raise

    return StreamingResponse(
        stream_response(),
        media_type="text/plain",
        headers={"X-Run-ID": run_id},
    )


@app.get("/llm/status")
@limiter.limit("60/minute")
async def llm_status(
    request: Request,
    run_id: UUID | None = None,
    client_id: str | None = None,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    prune_run_statuses()
    if run_id is not None:
        run = run_statuses.get(str(run_id))
        if run is None:
            return {"status": "idle", "steps": []}
        await require_client_access(run.client_id, current_user, user_op)
        return {
            "status": run.status.current_status,
            "steps": run.status.history,
        }

    if client_id is None:
        raise HTTPException(
            status_code=400,
            detail="Provide run_id or client_id.",
        )
    await require_client_access(client_id, current_user, user_op)
    agent = agents.get(client_id)
    return {
        "status": agent.status.current_status if agent else "idle",
        "steps": agent.status.history if agent else [],
    }


@app.get("/markdown-drafts")
@limiter.limit("60/minute")
async def get_markdown_drafts(
    request: Request,
    run_id: UUID,
    client_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    await require_client_access(client_id, current_user, user_op)
    return {"drafts": list_drafts(str(run_id), client_id)}


@app.get("/markdown-drafts/{draft_id}")
@limiter.limit("60/minute")
async def get_markdown_draft(
    request: Request,
    draft_id: UUID,
    run_id: UUID,
    client_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    await require_client_access(client_id, current_user, user_op)
    draft = get_draft(str(draft_id), str(run_id), client_id)
    if draft is None:
        raise HTTPException(status_code=404, detail="Markdown draft not found.")
    return {
        "draft_id": draft.draft_id,
        "title": draft.title,
        "filename": draft.filename,
        "content": draft.content,
        "saved": draft.saved_document_id is not None,
    }


@app.post("/markdown-drafts/{draft_id}/save")
@limiter.limit("60/minute")
async def save_markdown_draft(
    request: Request,
    draft_id: UUID,
    payload: SaveMarkdownDraftRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    user_op: PostgresUserOp = Depends(get_user_op),
):
    draft_id_value = str(draft_id)
    run_id_value = str(payload.run_id)
    await require_client_access(payload.client_id, current_user, user_op)
    draft = get_draft(draft_id_value, run_id_value, payload.client_id)
    if draft is None:
        raise HTTPException(status_code=404, detail="Markdown draft not found.")

    document_id = f"assistant-draft-{draft_id_value}"
    if draft.saved_document_id:
        return {
            "message": "Markdown draft is already saved.",
            "document_id": draft.saved_document_id,
        }

    if not await run_in_threadpool(user_op.client_exists, payload.client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")

    with tempfile.TemporaryDirectory(prefix="business-agent-draft-") as temp_dir:
        file_path = Path(temp_dir) / draft.filename
        file_path.write_text(draft.content, encoding="utf-8")
        chunker = Chunking(user_op.database_url)
        await run_in_threadpool(
            chunker.add_documents,
            payload.client_id,
            [str(file_path)],
            document_ids=[document_id],
            document_names=[draft.filename],
        )

    saved_draft = mark_draft_saved(
        draft_id_value,
        run_id_value,
        payload.client_id,
        document_id,
    )
    if saved_draft is None:
        raise HTTPException(
            status_code=500,
            detail="Markdown draft expired before it could be marked saved.",
        )
    return {
        "message": "Markdown draft saved and indexed for this client.",
        "document_id": document_id,
        "filename": draft.filename,
    }


app.mount(
    "/",
    StaticFiles(
        directory=Path(__file__).resolve().parents[1] / "Frontend",
        html=True,
    ),
    name="frontend",
)
