"""
Text Chunking — LangChain RecursiveCharacterTextSplitter.

Replaces the previous custom three-tier chunking strategy with LangChain's
idiomatic ``RecursiveCharacterTextSplitter``. The splitter tries separators
in order (paragraphs → newlines → sentences → words → characters), which
replicates the same semantic-boundary-preserving behavior.

Same defaults as before: chunk_size=800, chunk_overlap=150.

Public API
----------
chunk_document(pages, chunk_size, overlap) -> list[dict]
    Takes the page list from document_loader and returns chunks with metadata.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.logger import setup_logger

logger = setup_logger(__name__)


# ── Public API ───────────────────────────────────────────────────────────────

def chunk_document(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    """Split a document's pages into overlapping, metadata-tagged chunks.

    Parameters
    ----------
    pages : list[dict]
        Output of ``document_loader.load_document`` — each dict has
        ``"text"`` and ``"metadata"`` (with ``"source"`` and ``"page"``).
    chunk_size : int
        Target maximum character length per chunk (default 800).
    overlap : int
        Number of characters to carry over between consecutive chunks
        (default 150). Must be less than ``chunk_size``.

    Returns
    -------
    list[dict]
        Each chunk dict::

            {
                "text": str,
                "metadata": {
                    "source": str,
                    "chunk_index": int,
                    "page_number": int | None
                }
            }

    Raises
    ------
    ValueError
        If ``overlap >= chunk_size`` or ``chunk_size < 1``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )

    source: str = pages[0]["metadata"]["source"] if pages else "unknown"

    # Convert input page dicts → LangChain Document objects.
    documents: list[Document] = []
    for page in pages:
        documents.append(
            Document(
                page_content=page["text"],
                metadata={
                    "source": page["metadata"]["source"],
                    "page_number": page["metadata"].get("page"),
                },
            )
        )

    # Use RecursiveCharacterTextSplitter with separators that mirror
    # the old three-tier strategy: paragraph → newline → sentence → word → char.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    split_docs: list[Document] = splitter.split_documents(documents)

    # Convert back to the project's standard chunk dict format,
    # adding a sequential chunk_index.
    all_chunks: list[dict] = []
    for i, doc in enumerate(split_docs):
        all_chunks.append({
            "text": doc.page_content,
            "metadata": {
                "source": doc.metadata.get("source", source),
                "chunk_index": i,
                "page_number": doc.metadata.get("page_number"),
            },
        })

    logger.info(
        f"Created {len(all_chunks)} chunks from {len(pages)} pages "
        f"of '{source}' using RecursiveCharacterTextSplitter"
    )
    return all_chunks
