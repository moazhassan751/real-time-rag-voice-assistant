"""
RAG Chain with Conversation Memory — LCEL + RunnableWithMessageHistory.

Composes the full LCEL pipeline (retriever → stuff documents → LLM) with
multi-turn conversation memory keyed by session ID. For voice calls via
Vapi, the session ID is the call ID; for Streamlit, it's the browser
session ID.

Uses ``RunnableWithMessageHistory`` (the modern LCEL-native approach) with
in-memory ``ChatMessageHistory`` per session.

Public API
----------
build_rag_chain(settings) -> RunnableWithMessageHistory
    End-to-end factory: embeddings → vector store → retriever → chain + memory.

invoke_chain(chain, query, session_id) -> dict
    Convenience wrapper to invoke the chain with session tracking.

get_session_history(session_id) -> BaseChatMessageHistory
    Returns or creates the message history for a session.
"""

from __future__ import annotations

from typing import Any

import json
from pathlib import Path
from typing import Any

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import Runnable

from config import Settings, load_settings
from src.embeddings import get_embeddings
from src.generator import get_llm, get_rag_chain
from src.retriever import get_retriever
from src.vector_store import get_vector_store
from src.logger import setup_logger

logger = setup_logger(__name__)


# ── Session Store ────────────────────────────────────────────────────────────

def _get_data_dir() -> Path:
    settings = load_settings()
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir

def _get_chats_dir() -> Path:
    chats_dir = _get_data_dir() / "chats"
    chats_dir.mkdir(parents=True, exist_ok=True)
    return chats_dir

def _get_registry_path() -> Path:
    return _get_data_dir() / "sessions.json"

def _load_registry() -> dict:
    reg_path = _get_registry_path()
    if reg_path.exists():
        try:
            with open(reg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def _save_registry(registry: dict) -> None:
    reg_path = _get_registry_path()
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

def register_session(user_id: str, session_id: str) -> None:
    """Register a session ID to a user ID."""
    registry = _load_registry()
    if user_id not in registry:
        registry[user_id] = []
    if session_id not in registry[user_id]:
        registry[user_id].append(session_id)
        _save_registry(registry)

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Return or create the persistent message history for a session."""
    chats_dir = _get_chats_dir()
    file_path = chats_dir / f"{session_id}.json"
    
    # Langchain handles reading/writing to this path automatically.
    return FileChatMessageHistory(str(file_path))

def clear_session_history(session_id: str) -> None:
    """Clear the message history for a session by deleting its file."""
    chats_dir = _get_chats_dir()
    file_path = chats_dir / f"{session_id}.json"
    if file_path.exists():
        file_path.unlink()
        logger.info("Cleared persistent chat history for session: %s", session_id)
        
    # Remove from registry
    registry = _load_registry()
    dirty = False
    for uid, sessions in registry.items():
        if session_id in sessions:
            sessions.remove(session_id)
            dirty = True
    if dirty:
        _save_registry(registry)

def list_active_sessions(user_id: str = None) -> list[str]:
    """Return all session IDs for a specific user, or all if None."""
    registry = _load_registry()
    if user_id:
        return registry.get(user_id, [])
    # Flatten all sessions if no user_id is provided
    return [sid for sessions in registry.values() for sid in sessions]


# ── Chain Builder ────────────────────────────────────────────────────────────

def build_rag_chain(
    settings: Settings,
    top_k: int | None = None,
    user_id: str = None,
) -> RunnableWithMessageHistory:
    """Build the complete LCEL RAG chain with conversation memory.

    This is the main factory that wires everything together:
    embeddings → vector store → retriever → LCEL chain → memory wrapper.

    Parameters
    ----------
    settings : Settings
        Application settings.
    top_k : int | None
        Override for retrieval top_k (defaults to ``settings.default_top_k``).
    user_id : str
        The user ID for document isolation.

    Returns
    -------
    RunnableWithMessageHistory
        A chain that accepts ``{"input": "query"}`` with a ``config``
        dict containing ``{"configurable": {"session_id": "..."}}``.
    """
    k = top_k or settings.default_top_k

    # 1. Embeddings
    embeddings = get_embeddings(settings)

    # 2. Vector Store
    vector_store = get_vector_store(settings, embeddings)

    # 3. Retriever (with CohereRerank)
    retriever = get_retriever(vector_store, settings=settings, top_k=k, user_id=user_id)

    # 4. LLM
    llm = get_llm(settings)

    # 5. RAG Chain (LCEL)
    rag_chain = get_rag_chain(llm, retriever)

    # 6. Wrap with message history
    chain_with_history = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    logger.info(
        "Built complete RAG chain with memory "
        "(provider=%s, llm=%s, top_k=%d)",
        settings.embedding_provider,
        settings.llm_provider,
        k,
    )
    return chain_with_history


# ── Invocation Helper ───────────────────────────────────────────────────────

def invoke_chain(
    chain: RunnableWithMessageHistory,
    query: str,
    session_id: str,
) -> dict[str, Any]:
    """Invoke the RAG chain with session tracking.

    Parameters
    ----------
    chain : RunnableWithMessageHistory
        The chain from ``build_rag_chain()``.
    query : str
        The user's question.
    session_id : str
        Session identifier for conversation memory.

    Returns
    -------
    dict
        Chain output with keys ``"input"``, ``"context"``, ``"answer"``.
    """
    config = {"configurable": {"session_id": session_id}}

    logger.info(
        "Invoking RAG chain — session=%s, query='%s'",
        session_id,
        query[:80],
    )

    result = chain.invoke({"input": query}, config=config)

    logger.info(
        "RAG chain completed — session=%s, answer_len=%d",
        session_id,
        len(result.get("answer", "")),
    )
    return result
