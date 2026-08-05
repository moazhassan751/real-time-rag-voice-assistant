"""
Embedding Providers — LangChain Embedding Classes.

Wraps LangChain's ``HuggingFaceEmbeddings`` (384-dim) and
``OpenAIEmbeddings`` (1536-dim) behind a factory function, swappable
via the ``EMBEDDING_PROVIDER`` config variable.

Both classes implement LangChain's ``Embeddings`` interface with
``embed_documents()`` and ``embed_query()`` — these are consumed
directly by ``PineconeVectorStore`` and the retrieval chain.

Public API
----------
get_embeddings(settings) -> Embeddings
    Factory function that returns the correct LangChain embedding model.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from config import Settings
from src.logger import setup_logger

logger = setup_logger(__name__)


# ── Global Cache ─────────────────────────────────────────────────────────────
_EMBEDDINGS_CACHE = {}

# ── Factory ──────────────────────────────────────────────────────────────────

def get_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the correct LangChain embedding model based on config.

    Parameters
    ----------
    settings : Settings
        The application settings (from ``config.load_settings()``).

    Returns
    -------
    Embeddings
        A ready-to-use LangChain embedding model.

    Raises
    ------
    ValueError
        If the configured provider is not recognised.
    """
    provider = settings.embedding_provider

    if provider in _EMBEDDINGS_CACHE:
        return _EMBEDDINGS_CACHE[provider]

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        logger.info(
            f"Initialising HuggingFaceEmbeddings with model: "
            f"{settings.hf_embedding_model}"
        )
        emb = HuggingFaceEmbeddings(
            model_name=settings.hf_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"batch_size": 64, "normalize_embeddings": False},
        )
        _EMBEDDINGS_CACHE[provider] = emb
        return emb

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER='openai'."
            )
        logger.info(
            f"Initialising OpenAIEmbeddings with model: "
            f"{settings.openai_embedding_model}"
        )
        emb = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        _EMBEDDINGS_CACHE[provider] = emb
        return emb

    raise ValueError(
        f"Unknown embedding provider '{provider}'. "
        "Supported: 'huggingface', 'openai'."
    )
