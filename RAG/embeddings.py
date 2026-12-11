import os

from langchain_openai import OpenAIEmbeddings


def get_embeddings():
    api_key = os.getenv("OPENAI_EMBEDDING_API_KEY")
    base_url = os.getenv("OPENAI_EMBEDDING_BASE_URL")
    model = os.getenv("OPENAI_EMBEDDING_MODEL")
    if not api_key or not base_url or not model:
        raise ValueError(
            "Set OPENAI_EMBEDDING_API_KEY, OPENAI_EMBEDDING_BASE_URL, "
            "and OPENAI_EMBEDDING_MODEL."
        )

    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=base_url,
        tiktoken_model_name=model.rsplit("/", 1)[-1],
    )
