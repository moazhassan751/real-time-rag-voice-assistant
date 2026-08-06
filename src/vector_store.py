"""
Pinecone Vector Store — LangChain ``PineconeVectorStore`` integration.

Wraps ``langchain-pinecone``'s ``PineconeVectorStore`` for all vector
operations. Preserves the dual-index strategy (384-dim for HuggingFace,
1536-dim for OpenAI) and auto-creates indexes if they don't exist.

Metadata-filtered deletion
--------------------------
LangChain's ``PineconeVectorStore.delete()`` works by vector IDs, not by
metadata filters. For "delete all chunks belonging to source X", we drop
down to the underlying Pinecone index (``vector_store._index``) which
supports ``delete(filter={...})``. Post-delete verification is preserved.

Public API
----------
get_vector_store(settings, embeddings) -> PineconeVectorStore
ingest_chunks(vector_store, chunks) -> int
delete_by_source(vector_store, source, dimension) -> bool
list_sources(vector_store, dimension) -> list[str]
get_index_stats(vector_store) -> dict
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from config import Settings
from src.logger import setup_logger

logger = setup_logger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
_DELETE_VERIFY_DELAY = 1.0  # Seconds to wait before verifying deletion

# ── Global Cache ─────────────────────────────────────────────────────────────
_VECTORSTORE_CACHE = {}


def _clean_metadata(metadata: dict) -> dict:
    """Remove or replace None values — Pinecone rejects null metadata fields."""
    cleaned = {}
    for k, v in metadata.items():
        if v is None:
            if k == "page_number":
                cleaned[k] = 0
            # else: drop other None fields silently
        else:
            cleaned[k] = v
    return cleaned


# ── Index Lifecycle ──────────────────────────────────────────────────────────

def _ensure_index_exists(settings: Settings) -> None:
    """Create the Pinecone serverless index if it doesn't already exist.

    Idempotent — if the index already exists, this is a no-op.
    """
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index_name = settings.active_pinecone_index
    dimension = settings.active_embedding_dimension

    existing = [idx.name for idx in pc.list_indexes()]
    if index_name in existing:
        logger.info("Pinecone index '%s' already exists.", index_name)
        return

    logger.info(
        "Creating Pinecone index '%s' (dim=%d, metric=%s).",
        index_name,
        dimension,
        settings.pinecone_metric,
    )
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric=settings.pinecone_metric,
        spec=ServerlessSpec(
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        ),
    )

    # Wait for index to become ready.
    start = time.time()
    timeout = 120
    while time.time() - start < timeout:
        desc = pc.describe_index(index_name)
        if desc.status.get("ready", False):
            logger.info("Index '%s' is ready.", index_name)
            return
        time.sleep(2)
    logger.warning(
        "Index '%s' did not become ready within %ds.", index_name, timeout
    )


# ── Factory ──────────────────────────────────────────────────────────────────

def get_vector_store(
    settings: Settings,
    embeddings: Embeddings,
) -> PineconeVectorStore:
    """Connect to the Pinecone index using the provided embeddings."""
    index_name = settings.active_pinecone_index
    
    if index_name in _VECTORSTORE_CACHE:
        return _VECTORSTORE_CACHE[index_name]

    _ensure_index_exists(settings)

    logger.info("Connecting to PineconeVectorStore index '%s'.", index_name)
    vs = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        pinecone_api_key=settings.pinecone_api_key,
        text_key="text",
    )
    _VECTORSTORE_CACHE[index_name] = vs
    return vs


# ── Ingestion ────────────────────────────────────────────────────────────────

def ingest_chunks(
    vector_store: PineconeVectorStore,
    chunks: list[dict],
    user_id: str,
) -> int:
    """Add document chunks to the vector store.

    Parameters
    ----------
    vector_store : PineconeVectorStore
        The LangChain Pinecone vector store.
    chunks : list[dict]
        Output of ``chunking.chunk_document``. Each dict must have
        ``"text"`` and ``"metadata"`` with ``"source"``,
        ``"chunk_index"``, and ``"page_number"``.
    user_id : str
        The user ID that owns these chunks.

    Returns
    -------
    int
        Number of documents ingested.
    """
    if not chunks:
        return 0

    documents: list[Document] = []
    ids: list[str] = []

    for chunk in chunks:
        meta = chunk["metadata"]
        # Deterministic ID: source filename + chunk index.
        # This makes re-indexing idempotent — upserting the same document
        # again overwrites rather than duplicates.
        doc_id = f"{meta['source']}_{meta['chunk_index']}"
        ids.append(doc_id)

        documents.append(
            Document(
                page_content=chunk["text"],
                metadata=_clean_metadata({
                    "source": meta["source"],
                    "chunk_index": meta["chunk_index"],
                    "page_number": meta.get("page_number"),
                    "user_id": user_id,
                }),
            )
        )

    vector_store.add_documents(documents=documents, ids=ids)
    source = chunks[0]["metadata"]["source"] if chunks else "unknown"
    logger.info("Ingested %d chunks for source '%s'.", len(documents), source)
    return len(documents)


# ── Deletion ─────────────────────────────────────────────────────────────────

def delete_by_source(
    vector_store: PineconeVectorStore,
    source: str,
    dimension: int,
    user_id: str,
) -> bool:
    """Delete ALL vectors associated with a source document.

    Uses the underlying Pinecone index's metadata-filter delete since
    LangChain's ``PineconeVectorStore.delete()`` does not support
    metadata filters natively.

    Parameters
    ----------
    vector_store : PineconeVectorStore
        The LangChain Pinecone vector store.
    source : str
        The source filename whose vectors should be deleted.
    dimension : int
        Vector dimension (for verification dummy vector).
    user_id : str
        The user ID that owns the document.

    Returns
    -------
    bool
        True if deletion was verified (zero vectors remain).
    """
    logger.info("Deleting all vectors for source '%s' (user: %s).", source, user_id)

    # Drop down to the raw Pinecone index for metadata-filtered deletion.
    index = vector_store._index
    index.delete(filter={"source": {"$eq": source}, "user_id": {"$eq": user_id}})

    # ── Verify deletion ──────────────────────────────────────────────
    time.sleep(_DELETE_VERIFY_DELAY)

    dummy_vector = [0.0] * dimension
    remaining = index.query(
        vector=dummy_vector,
        top_k=1,
        filter={"source": {"$eq": source}, "user_id": {"$eq": user_id}},
        include_metadata=True,
    )

    if remaining.matches:
        logger.warning(
            "Verification failed: %d vectors still remain for source '%s'. "
            "This may be due to eventual consistency — retry shortly.",
            len(remaining.matches),
            source,
        )
        return False

    logger.info("Verified: 0 vectors remain for source '%s'.", source)
    return True


# ── Metadata Queries ─────────────────────────────────────────────────────────

def list_sources(
    vector_store: PineconeVectorStore,
    dimension: int,
    user_id: str,
) -> list[str]:
    """Return the distinct source filenames currently in the index.

    Uses a zero-vector query with high top_k to discover sources.
    """
    index = vector_store._index
    dummy_vector = [0.0] * dimension
    response = index.query(
        vector=dummy_vector,
        top_k=10_000,
        filter={"user_id": {"$eq": user_id}},
        include_metadata=True,
    )

    sources: set[str] = set()
    for match in response.matches:
        if match.metadata and "source" in match.metadata:
            sources.add(match.metadata["source"])

    return sorted(sources)


def get_index_stats(vector_store: PineconeVectorStore) -> dict:
    """Return index statistics (vector count, dimension, etc.)."""
    index = vector_store._index
    stats = index.describe_index_stats()
    return {
        "total_vector_count": stats.total_vector_count,
        "dimension": stats.dimension,
        "index_name": getattr(vector_store, "_index_name", "unknown"),
    }
