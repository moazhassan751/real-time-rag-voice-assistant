"""
Retrieval — LangChain Retriever with Contextual Compression Re-ranking.

Uses ``PineconeVectorStore.as_retriever()`` as the base retriever, wrapped
with ``ContextualCompressionRetriever`` and ``FlashrankRerank`` for
cross-encoder re-ranking. This replaces the previous custom hybrid
cosine + Jaccard keyword re-ranker.

FlashrankRerank uses the ms-marco-MiniLM-L-12-v2 cross-encoder model
(runs locally, no API key needed) which produces higher-quality re-ranking
than the heuristic keyword-overlap approach.

Public API
----------
get_retriever(vector_store, top_k) -> BaseRetriever
    Returns a compression retriever with FlashrankRerank.
"""

from __future__ import annotations

from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank

from config import Settings
from src.logger import setup_logger

logger = setup_logger(__name__)

# ── Public API ───────────────────────────────────────────────────────────────

def get_retriever(
    vector_store,
    settings: Settings,
    top_k: int = 5,
    user_id: str = None,
) -> ContextualCompressionRetriever:
    """Build a retriever with CohereRerank re-ranking."""
    # We fetch a slightly larger pool for the reranker, e.g., 3x.
    fetch_k = top_k * 3

    search_kwargs = {"k": fetch_k}
    if user_id:
        search_kwargs["filter"] = {"user_id": {"$eq": user_id}}

    base_retriever = vector_store.as_retriever(
        search_kwargs=search_kwargs,
    )

    compressor = CohereRerank(
        cohere_api_key=settings.cohere_api_key,
        model="rerank-v4.0-pro",
        top_n=top_k,
    )

    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )

    logger.info(
        "Built CohereRerank Retriever: fetch_k=%d, rerank_top_n=%d",
        fetch_k,
        top_k,
    )
    return retriever
