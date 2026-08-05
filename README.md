# Real-Time RAG Voice Assistant

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C?logo=langchain&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-5.0%2B-000000?logo=pinecone&logoColor=white)
![Cohere](https://img.shields.io/badge/Cohere-V4%20Pro-34444A?logo=cohere&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Vapi](https://img.shields.io/badge/Vapi-Voice%20AI-7C3AED)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45%2B-FF4B4B?logo=streamlit&logoColor=white)

A production-grade **Retrieval-Augmented Generation (RAG)** voice assistant built on **LangChain**, **Pinecone**, and **Vapi.ai**. This system allows users to upload documents (PDF, TXT, DOCX) into secure, multi-tenant sandboxes and interact with their private knowledge bases via real-time voice calls or a web chat interface. The assistant retrieves relevant context, applies advanced cross-encoder re-ranking via Cohere V4 Pro, and generates grounded, ultra-low latency responses using Groq's LPU infrastructure.

The architecture strictly adheres to LangChain idiomatic patterns, leveraging LCEL chains, `PineconeVectorStore`, `ContextualCompressionRetriever`, and `RunnableWithMessageHistory` for robust multi-turn conversation memory.

---

## Key Features

### Performance & Architecture
- **Ultra-Low Latency Caching:** Global in-memory singleton caches for `HuggingFaceEmbeddings` and `PineconeVectorStore` eliminate instantiation delays on webhook calls, reducing API response times to < 1.5 seconds.
- **Idiomatic LCEL Pipeline:** Seamless integration of LangChain components (`create_retrieval_chain` + `create_stuff_documents_chain`) ensuring stream-ready, observable execution.
- **Swappable Providers:** Dynamic configuration via `.env` to toggle between HuggingFace/OpenAI for embeddings and Groq/OpenAI for LLM inference without code modifications.

### Retrieval & Generation
- **Cross-Encoder Re-Ranking:** Implements **Cohere's `rerank-v4.0-pro`** model to compress broad initial vector searches (k=15) down to highly accurate, semantically relevant contexts (k=5).
- **Conversation Memory:** Multi-turn context across voice or chat sessions managed natively by `RunnableWithMessageHistory`.
- **Dual Vector Indexes:** Supports dynamic swapping between 384-dimensional and 1536-dimensional Pinecone indexes based on the active embedding provider.

### Security & Multi-Tenancy
- **Tenant Isolation:** Enforces strict data segregation using Pinecone metadata filtering (`{"user_id": ...}`). Users operate within entirely private workspaces.
- **Idempotent Ingestion:** Deterministic chunk indexing ensures document updates overwrite existing vectors securely without duplication.

### Observability & UI
- **Real-Time Voice & Web Interfaces:** Bi-modal interaction via Vapi.ai (Deepgram STT + ElevenLabs TTS) and a comprehensive Streamlit dashboard.
- **Evaluation Metrics:** Custom SQLite-backed evaluator tracks retrieval relevance, faithfulness (LLM-as-a-Judge), and end-to-end latency breakdowns.
- **LangSmith Tracing:** Full integration for step-by-step tracing of latency, intermediate retrieved documents, and prompt/response pairs.

---

## Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Voice Interface** | Vapi.ai (Deepgram + ElevenLabs) | Real-time voice orchestration |
| **RAG Pipeline** | LangChain (LCEL) | End-to-end chain composition |
| **Embeddings** | `HuggingFaceEmbeddings` / `OpenAI` | Document & query vectorization |
| **Vector Database** | Pinecone (`PineconeVectorStore`) | Dual-index storage with metadata filtering |
| **Retrieval** | `ContextualCompressionRetriever` | Retrieve + cross-encoder re-rank via Cohere |
| **Generation** | Groq (`llama-3.1-8b-instant`) | Ultra-fast LLM inference |
| **State Management**| `RunnableWithMessageHistory` | Per-session conversation context |
| **Observability** | LangSmith + SQLite | Pipeline tracing and evaluation metrics |
| **Backend Services**| FastAPI + Uvicorn | High-performance API for webhooks |
| **Frontend UI** | Streamlit | Dashboard, document ingestion, and login |

---

## System Architecture

```mermaid
graph TD
    subgraph Clients["Clients"]
        Vapi["Vapi.ai (Voice)"]
        Streamlit["Streamlit (Web UI)"]
        Testing["curl / API (Testing)"]
    end

    subgraph Backend["FastAPI Backend (src/api.py)"]
        Webhook["POST /api/vapi/chat"]
        ChatAPI["POST /api/chat"]
    end

    subgraph LCEL["LCEL RAG Chain (src/rag_chain.py)"]
        Memory["RunnableWithMessageHistory"]
        RetrievalChain["create_retrieval_chain"]
        Retriever["ContextualCompressionRetriever<br>+ Cohere V4 Pro"]
        StuffDocs["create_stuff_documents_chain<br>+ ChatGroq"]
    end

    subgraph VectorDB["PineconeVectorStore"]
        Index["Dual-Index (384 / 1536)<br>Filter: {user_id: ID}"]
    end

    Vapi --> Webhook
    Streamlit --> Webhook
    Testing --> ChatAPI

    Webhook --> Memory
    ChatAPI --> Memory
    
    Memory --> RetrievalChain
    RetrievalChain --> Retriever
    RetrievalChain --> StuffDocs

    Retriever --> Index
    Index --> Retriever
```

---

## Setup & Installation

### Prerequisites
- Python 3.11+
- A [Pinecone](https://www.pinecone.io/) account (Requires 2 indexes: `rag-384` and `rag-1536`)
- A [Groq](https://console.groq.com/) API key
- A [Cohere](https://cohere.com/) API key (for V4 Pro Re-Ranking)
- *(Optional)* An [OpenAI](https://platform.openai.com/) API key
- *(Optional)* A [Vapi](https://vapi.ai/) account for the voice interface
- *(Optional)* A [LangSmith](https://smith.langchain.com/) account for observability

### Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/real-time-rag-voice-assistant.git
cd real-time-rag-voice-assistant

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Configure environment variables
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux

# 5. Populate .env with the necessary API keys
```

### Running the Services

**Service 1: Streamlit Frontend (Document Ingestion & Analytics)**
```bash
streamlit run app.py
```
*Accessible at `http://localhost:8501`. Requires User ID authentication to access tenant-specific documents.*

**Service 2: FastAPI Backend (Vapi Webhook Processing)**
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
*To expose locally for Vapi testing, utilize ngrok: `ngrok http 8000`.*

---

## Configuration Reference (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `PINECONE_API_KEY` | *(required)* | Pinecone API key |
| `GROQ_API_KEY` | *(required)* | Groq API key |
| `COHERE_API_KEY` | *(required)* | Cohere API key for V4 Pro Re-Ranking |
| `OPENAI_API_KEY` | *(optional)* | OpenAI API key |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (384-dim) or `openai` (1536-dim) |
| `LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `PINECONE_INDEX_384` | `rag-384` | Index name for HuggingFace embeddings |
| `PINECONE_INDEX_1536` | `rag-1536` | Index name for OpenAI embeddings |
| `VAPI_API_KEY` | *(optional)* | Vapi API key for voice integration |
| `LANGCHAIN_API_KEY` | *(optional)* | LangSmith API key for tracing |
| `LANGCHAIN_TRACING_V2` | `false` | Set to `true` to enable LangSmith tracing |
| `LANGCHAIN_PROJECT` | `rag-voice-assistant` | Project namespace in LangSmith |

---

## Documentation

For a comprehensive technical deep-dive into the codebase, singleton caching logic, LCEL structures, and multi-tenant security implementations, please refer to the [Project Documentation](PROJECT_DOCUMENTATION.md).

## License
This architecture was designed as an advanced implementation of low-latency RAG for real-time voice applications. It is open for adaptation and integration into enterprise environments.
