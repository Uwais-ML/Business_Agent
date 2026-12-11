import hashlib
import os
from langchain_classic.document_loaders import TextLoader
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from RAG.embeddings import get_embeddings
from database.db import (
    PostgresDatabase,
    PostgresDocumentStore,
    PostgresVectorStore,
)


class PostgresParentDocumentRetriever(ParentDocumentRetriever):

  def add_documents(
      self, documents, ids=None, add_to_docstore=True, **kwargs
  ):
    child_documents, parent_documents = self._split_docs_for_adding(
        documents,
        ids,
        add_to_docstore=add_to_docstore,
    )
    if add_to_docstore:
      self.docstore.mset(parent_documents)
    self.vectorstore.add_documents(child_documents, **kwargs)


class Chunking:

  def __init__(
      self,
      database_url: str | None = None,
      parent_chunk_size: int = 2000,
      child_chunk_size: int = 400,
      chunk_overlap: int = 50,
  ):
    database_url = database_url or os.getenv("DATABASE_URL")
    if not database_url:
      raise ValueError("DATABASE_URL is required.")

    self.database = PostgresDatabase(database_url)
    self.embeddings = get_embeddings()
    self.docstore = PostgresDocumentStore(database_url)

    self.parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap * 2
    )
    self.child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=chunk_overlap
    )

  def _client_exists(self, client_id: str) -> bool:
    return self.database.client_exists(client_id)

  def get_client_retriever(self, client_id: str) -> ParentDocumentRetriever:
    self.database.add_client(client_id)
    vectorstore = PostgresVectorStore(
        self.database.database_url, self.embeddings
    )

    return PostgresParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=self.docstore,
        child_splitter=self.child_splitter,
        parent_splitter=self.parent_splitter,
    )

  def add_client(self, client_id: str):
    try:
      if self._client_exists(client_id):
        print(f"Client {client_id} already exists.")
        return
      self.get_client_retriever(client_id)
      print(f"Client {client_id} added successfully.")
    except Exception as e:
      print(f"Error occurred while adding client: {e}")

  def hash_strings(self, text: str) -> str:
    """Hashes a string using SHA-256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

  def add_documents(
      self,
      client_id: str,
      documents: list[str],
      document_ids: list[str] | None = None,
      document_names: list[str] | None = None,
  ):
    if not self._client_exists(client_id):
      raise ValueError(
          f"Client {client_id} does not exist. Please add the client first."
      )

    if document_ids is not None and len(document_ids) != len(documents):
      raise ValueError("document_ids must have one entry per document.")
    if document_names is not None and len(document_names) != len(documents):
      raise ValueError("document_names must have one entry per document.")

    retriever = self.get_client_retriever(client_id)

    for index, doc_path in enumerate(documents):
      document_id = (
          document_ids[index]
          if document_ids is not None
          else os.path.basename(doc_path)
      )
      document_name = (
          document_names[index]
          if document_names is not None
          else os.path.basename(doc_path)
      )
      loader = TextLoader(doc_path, encoding="utf-8")
      loaded_docs = loader.load()

      full_text = "".join([doc.page_content for doc in loaded_docs])
      file_hash = self.hash_strings(full_text)

      existing_hash = self.database.get_document_hash(client_id, document_id)
      if existing_hash == file_hash:
        continue
      if existing_hash:
        self.database.delete_document(client_id, document_id)

      for doc in loaded_docs:
        doc.metadata["document_id"] = document_id
        doc.metadata["file_hash"] = file_hash
        doc.metadata["client_id"] = client_id

      retriever.add_documents(loaded_docs)
      self.database.add_document(
          client_id,
          document_id,
          file_hash,
          metadata={"document_name": document_name},
      )

  def update_document(
      self, client_id: str, doc_path: str, document_id: str = None
  ):
    try:
      if not self._client_exists(client_id):
        print(
            f"Client {client_id} does not exist. Please add the client first."
        )
        return

      document_id = document_id or os.path.basename(doc_path)
      retriever = self.get_client_retriever(client_id)

      loader = TextLoader(doc_path, encoding="utf-8")
      loaded_docs = loader.load()
      full_text = "".join([d.page_content for d in loaded_docs])
      file_hash = self.hash_strings(full_text)

      existing_hash = self.database.get_document_hash(
          client_id, document_id
      )
      if existing_hash == file_hash:
        print(f"No changes detected in '{document_id}'. Skipping update.")
        return

      if existing_hash:
        retriever.vectorstore.delete(
            filter={
                "client_id": client_id,
                "document_id": document_id,
            }
        )
        self.database.delete_document(client_id, document_id)
        print(f"Removed old version of '{document_id}'.")

      for doc in loaded_docs:
        doc.metadata["document_id"] = document_id
        doc.metadata["file_hash"] = file_hash
        doc.metadata["client_id"] = client_id

      self.database.add_document(
          client_id, document_id, file_hash
      )
      retriever.add_documents(loaded_docs)
      print(
          f"Document '{document_id}' updated successfully for client"
          f" {client_id}."
      )
    except Exception as e:
      print(f"Error occurred while updating document: {e}")
