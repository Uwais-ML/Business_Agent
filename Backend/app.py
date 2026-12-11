import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv

from Agent.Agent import Agent
from Backend.Basemodels import AddClientRequest, LLMRequest
from RAG.Chunking import Chunking
from database.userop import PostgresUserOp

load_dotenv()
app = FastAPI()
logger = logging.getLogger(__name__)
agents = {}


def get_user_op() -> PostgresUserOp:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(
            status_code=500, detail="DATABASE_URL is not configured."
        )
    return PostgresUserOp(database_url)


@app.post("/add_client")
async def add_client(request: AddClientRequest):
    user_op = get_user_op()
    await run_in_threadpool(user_op.add_client, request.client_id)
    return {"message": f"Client {request.client_id} added successfully."}


@app.get("/clients")
async def list_clients():
    user_op = get_user_op()
    clients = await run_in_threadpool(user_op.list_clients)
    return {"clients": clients}


@app.delete("/clients/{client_id}")
async def delete_client(client_id: str):
    client_id = client_id.strip()
    if not client_id:
        raise HTTPException(status_code=400, detail="client_id cannot be empty.")

    user_op = get_user_op()
    if not await run_in_threadpool(user_op.client_exists, client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")

    await run_in_threadpool(user_op.delete_client, client_id)
    agents.pop(client_id, None)
    return {"message": f"Client {client_id} and its data were deleted."}


@app.get("/documents")
async def list_documents(client_id: str):
    user_op = get_user_op()
    if not await run_in_threadpool(user_op.client_exists, client_id):
        raise HTTPException(status_code=404, detail="Client does not exist.")
    documents = await run_in_threadpool(user_op.list_documents, client_id)
    return {"documents": documents}


@app.delete("/documents")
async def delete_document(client_id: str, document_id: str):
    user_op = get_user_op()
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
async def add_document(
    client_id: str = Form(...),
    document_name: str = Form(...),
    document_id: str = Form(...),
    file: UploadFile = File(...),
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

        user_op = get_user_op()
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
async def llm_stream(request: LLMRequest):
    client_id = request.client_id.strip()
    query = request.query.strip()
    if not client_id or not query:
        raise HTTPException(status_code=400, detail="Client ID and query are required.")

    if client_id not in agents:
        agents[client_id] = Agent(client_id)
    agent = agents[client_id]
    return StreamingResponse(
        agent.LLM_agent(query),
        media_type="text/plain",
    )


@app.get("/llm/status")
async def llm_status(client_id: str):
    agent = agents.get(client_id)
    return {"status": agent.status.current_status if agent else "idle"}


app.mount(
    "/",
    StaticFiles(
        directory=Path(__file__).resolve().parents[1] / "Frontend",
        html=True,
    ),
    name="frontend",
)
