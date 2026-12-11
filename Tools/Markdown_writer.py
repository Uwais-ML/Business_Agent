import re
import threading
import time
import uuid
from dataclasses import dataclass


MAX_DRAFT_CHARS = 150_000
DRAFT_TTL_SECONDS = 60 * 60


@dataclass
class MarkdownDraft:
    draft_id: str
    run_id: str
    client_id: str
    title: str
    filename: str
    content: str
    created_at: float
    saved_document_id: str | None = None


_drafts: dict[str, MarkdownDraft] = {}
_drafts_lock = threading.Lock()


def _remove_expired_drafts() -> None:
    cutoff = time.monotonic() - DRAFT_TTL_SECONDS
    expired_ids = [
        draft_id
        for draft_id, draft in _drafts.items()
        if draft.created_at < cutoff
    ]
    for draft_id in expired_ids:
        del _drafts[draft_id]


def create_draft(
    title: str,
    content: str,
    client_id: str,
    run_id: str,
) -> dict[str, str | bool]:
    title = title.strip()
    content = content.strip()
    if not title:
        raise ValueError("A title is required for a Markdown draft.")
    if not content:
        raise ValueError("Markdown draft content cannot be empty.")
    if len(content) > MAX_DRAFT_CHARS:
        raise ValueError(
            f"Markdown draft content cannot exceed {MAX_DRAFT_CHARS} characters."
        )
    if not client_id.strip() or not run_id.strip():
        raise ValueError("A client and request are required for a Markdown draft.")

    draft_id = str(uuid.uuid4())
    safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "-", title).strip("-_").lower()
    filename = f"{(safe_title or 'business-document')[:64]}-{draft_id[:8]}.md"
    draft = MarkdownDraft(
        draft_id=draft_id,
        run_id=run_id,
        client_id=client_id,
        title=title,
        filename=filename,
        content=content,
        created_at=time.monotonic(),
    )

    with _drafts_lock:
        _remove_expired_drafts()
        _drafts[draft_id] = draft

    return {
        "draft_id": draft_id,
        "filename": filename,
        "title": title,
        "saved": False,
    }


def list_drafts(run_id: str, client_id: str) -> list[dict[str, str | bool]]:
    with _drafts_lock:
        _remove_expired_drafts()
        return [
            {
                "draft_id": draft.draft_id,
                "filename": draft.filename,
                "title": draft.title,
                "saved": draft.saved_document_id is not None,
            }
            for draft in _drafts.values()
            if draft.run_id == run_id and draft.client_id == client_id
        ]


def get_draft(
    draft_id: str,
    run_id: str,
    client_id: str,
) -> MarkdownDraft | None:
    with _drafts_lock:
        _remove_expired_drafts()
        draft = _drafts.get(draft_id)
        if (
            draft is None
            or draft.run_id != run_id
            or draft.client_id != client_id
        ):
            return None
        return draft


def mark_draft_saved(
    draft_id: str,
    run_id: str,
    client_id: str,
    document_id: str,
) -> MarkdownDraft | None:
    with _drafts_lock:
        _remove_expired_drafts()
        draft = _drafts.get(draft_id)
        if (
            draft is None
            or draft.run_id != run_id
            or draft.client_id != client_id
        ):
            return None
        draft.saved_document_id = document_id
        return draft
