"""
Answer Generation — LangChain LCEL Chain.

Replaces direct Groq/OpenAI SDK calls with LangChain's ``ChatGroq`` /
``ChatOpenAI`` chat models composed into an LCEL retrieval chain using
``create_stuff_documents_chain`` and ``create_retrieval_chain``.

The grounding/hallucination-guardrail system prompt is preserved in a
``ChatPromptTemplate``.

Public API
----------
get_llm(settings) -> BaseChatModel
    Returns the correct LangChain chat model based on config.

get_rag_chain(llm, retriever) -> Runnable
    Builds the LCEL RAG chain (retriever + stuff-documents + prompt).
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.retrievers import BaseRetriever

from config import Settings
from src.logger import setup_logger

logger = setup_logger(__name__)


# ── System Prompt ────────────────────────────────────────────────────────────
# Preserves the same grounding instructions from the original generator.

SYSTEM_PROMPT = (
    "You are a knowledgeable voice assistant. Answer the user's question using ONLY "
    "the provided context. Follow these rules strictly:\n"
    "\n"
    "1. Base your answer entirely on the context below. Do NOT use prior "
    "knowledge or make assumptions beyond what the context states.\n"
    "2. If the user is just saying hello, greeting you, or making a conversational pleasantry, "
    "respond politely and ask how you can help them with their documents.\n"
    "3. If the context does not contain enough information to answer a specific "
    'question, respond with: "I cannot find the answer in the provided documents."\n'
    "4. Keep your answers EXTREMELY concise and conversational, as they will be spoken aloud "
    "by a voice assistant. Limit your response to 1-3 short sentences maximum.\n"
    "5. When possible, cite the source document name naturally in your answer "
    '(e.g. "According to report.pdf...").\n'
    "\n"
    "Context: {context}"
)


# ── LLM Factory ─────────────────────────────────────────────────────────────

def get_llm(settings: Settings) -> BaseChatModel:
    """Instantiate the correct LangChain chat model based on config.

    Parameters
    ----------
    settings : Settings
        Application settings from ``config.load_settings()``.

    Returns
    -------
    BaseChatModel
        A LangChain chat model (``ChatGroq`` or ``ChatOpenAI``).

    Raises
    ------
    ValueError
        If the configured provider is not recognised.
    """
    provider = settings.llm_provider

    if provider == "groq":
        from langchain_groq import ChatGroq

        logger.info("Initialising ChatGroq with model: %s", settings.groq_model)
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0.1,
            max_tokens=1024,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER='openai'."
            )
        logger.info("Initialising ChatOpenAI with model: %s", settings.openai_model)
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.1,
            max_tokens=1024,
        )

    raise ValueError(
        f"Unknown LLM provider '{provider}'. Supported: 'groq', 'openai'."
    )


# ── LCEL RAG Chain ───────────────────────────────────────────────────────────

def get_rag_chain(llm: BaseChatModel, retriever: BaseRetriever) -> Runnable:
    """Build the LCEL RAG chain: retriever → stuff documents → generate.

    Uses ``create_stuff_documents_chain`` to combine retrieved docs into
    the prompt context, and ``create_retrieval_chain`` to wire in the
    retriever. The chain accepts ``{"input": "user question"}`` and
    returns ``{"input": ..., "context": [...], "answer": "..."}``.

    Parameters
    ----------
    llm : BaseChatModel
        The LangChain chat model to use for generation.
    retriever : BaseRetriever
        The retriever (typically a ``ContextualCompressionRetriever``).

    Returns
    -------
    Runnable
        An LCEL chain that accepts ``{"input": str}`` and returns
        ``{"answer": str, "context": list[Document]}``.
    """
    # Build the prompt template with context placeholder.
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "Context:\n{context}\n\nQuestion: {input}\n\nAnswer:"),
    ])

    # create_stuff_documents_chain: takes the list of retrieved documents,
    # stuffs them into the {context} variable of the prompt.
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)

    # create_retrieval_chain: wires the retriever to the combine chain.
    # Input: {"input": "user question"}
    # Output: {"input": ..., "context": [...], "answer": "..."}
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

    logger.info("Built LCEL RAG chain: retriever → stuff_documents → LLM")
    return rag_chain
