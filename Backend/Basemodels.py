from uuid import UUID

from pydantic import BaseModel, Field


class AddClientRequest(BaseModel):
    client_id:str
    client_name:str


class AddDocumentRequest(BaseModel):
    client_id:str
    document_name:str
    document_id:str


class DeleteDocumentRequest(BaseModel):
    client_id:str
    document_id:str


class DeleteClientRequest(BaseModel):
    client_id:str


class LLMRequest(BaseModel):
    client_id:str
    query:str
    run_id: UUID | None = None


class SaveMarkdownDraftRequest(BaseModel):
    client_id: str
    run_id: UUID


class LoginRequest(BaseModel):
    email: str
    password: str


class CreateUserRequest(BaseModel):
    email: str
    password: str
    client_ids: list[str] = Field(default_factory=list)


class AssignClientRequest(BaseModel):
    client_id: str