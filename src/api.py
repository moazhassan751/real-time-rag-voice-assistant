"""
FastAPI Backend — API endpoints for Vapi voice assistant integration.

Provides:
- POST /api/chat    — Vapi-compatible endpoint for real-time voice queries
- GET  /api/health  — Health check
- POST /api/end-call — Cleanup session memory when a Vapi call ends

The chat endpoint receives the transcribed query from Vapi, runs it
through the LCEL RAG chain (with conversation memory keyed by call ID),
and returns the answer text for Vapi's TTS to speak.

Run with:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import load_settings
from src.rag_chain import (
    build_rag_chain,
    clear_session_history,
    invoke_chain,
    list_active_sessions,
)
from src.logger import setup_logger

logger = setup_logger(__name__)


# ── Startup / Shutdown ──────────────────────────────────────────────────────

_settings = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for the FastAPI application."""
    global _settings
    logger.info("FastAPI starting — loading settings...")
    _settings = load_settings()
    logger.info(f"FastAPI Settings loaded -> Provider: {_settings.embedding_provider}, Index: {_settings.active_pinecone_index}")
    logger.info("Ready for requests.")

    yield

    logger.info("FastAPI shutting down.")


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Real-Time RAG Voice Assistant API",
    description="FastAPI backend for the Vapi voice assistant RAG pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ───────────────────────────────────────────────

class VapiFunction(BaseModel):
    name: str
    arguments: dict[str, Any] | str

class VapiToolCall(BaseModel):
    id: str
    type: str
    function: VapiFunction

class VapiCallInfo(BaseModel):
    """Vapi call metadata."""
    id: str

class VapiMessage(BaseModel):
    """Vapi webhook message payload."""
    type: str | None = None
    call: VapiCallInfo | None = None
    toolCalls: list[VapiToolCall] | None = None

    class Config:
        extra = "allow"

class VapiWebhookRequest(BaseModel):
    """Top-level Vapi webhook request."""
    message: VapiMessage

    class Config:
        extra = "allow"

class ChatRequest(BaseModel):
    """Simple chat request (for direct API testing)."""
    query: str
    session_id: str | None = None
    user_id: str | None = None

class ChatResponse(BaseModel):
    """Chat response."""
    answer: str
    session_id: str
    context_count: int = 0

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy", "service": "rag-voice-assistant"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Direct chat endpoint for testing (non-Vapi)."""
    if _settings is None:
        raise HTTPException(status_code=503, detail="Settings not initialised.")

    session_id = request.session_id or str(uuid.uuid4())
    query = request.query.strip()
    user_id = request.user_id

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    chain = build_rag_chain(_settings, user_id=user_id)
    if user_id:
        from src.rag_chain import register_session
        register_session(user_id, session_id)

    try:
        result = invoke_chain(chain, query, session_id)
        context_docs = result.get("context", [])

        return ChatResponse(
            answer=result.get("answer", "I could not generate an answer."),
            session_id=session_id,
            context_count=len(context_docs),
        )
    except Exception as exc:
        logger.error("Chat endpoint error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/vapi/chat")
async def vapi_chat(request: Request) -> dict[str, Any]:
    """Vapi-compatible webhook endpoint."""
    if _settings is None:
        raise HTTPException(status_code=503, detail="Settings not initialised.")

    payload = await request.json()
    message = payload.get("message", {})
    call = message.get("call", {})
    call_id = call.get("id", str(uuid.uuid4()))
    
    # Try to extract user_id from assistantOverrides
    user_id = None
    overrides = call.get("assistantOverrides", {})
    if overrides and "variableValues" in overrides:
        user_id = overrides["variableValues"].get("user_id")

    chain = build_rag_chain(_settings, user_id=user_id)

    transcript = ""
    tool_call_id = ""

    if message.get("type") == "tool-calls" and message.get("toolCalls"):
        tool_call = message["toolCalls"][0]
        tool_call_id = tool_call.get("id", "")
        args = tool_call.get("function", {}).get("arguments", {})
        
        if isinstance(args, str):
            import json
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
                
        transcript = args.get("transcript", "").strip()

    if not transcript:
        return {"results": [{"toolCallId": tool_call_id, "result": "I didn't catch that. Could you repeat?"}]}

    try:
        if user_id:
            from src.rag_chain import register_session
            register_session(user_id, call_id)

        import asyncio
        result = await asyncio.to_thread(invoke_chain, chain, transcript, call_id)
        answer = result.get("answer", "I could not find an answer in the documents.")

        return {
            "results": [
                {
                    "toolCallId": tool_call_id,
                    "result": answer,
                }
            ]
        }
    except Exception as exc:
        logger.error("Vapi chat error (call_id=%s): %s", call_id, exc, exc_info=True)
        return {
            "results": [
                {
                    "toolCallId": tool_call_id,
                    "result": "I encountered an error. Please try again.",
                }
            ]
        }


@app.post("/api/end-call")
async def end_call(call_id: str) -> dict[str, str]:
    """Clean up session memory when a call ends."""
    clear_session_history(call_id)
    return {"status": "session_cleared", "call_id": call_id}


@app.get("/api/sessions")
async def get_sessions() -> dict[str, list[str]]:
    """List all active conversation sessions."""
    return {"sessions": list_active_sessions()}


if __name__ == "__main__":
    import uvicorn
    import logging
    
    # Initialize our custom logger
    base_logger = setup_logger("uvicorn")
    
    # Hijack uvicorn loggers to use our file and console handlers
    for log_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(log_name)
        uvicorn_logger.handlers = base_logger.handlers
        uvicorn_logger.setLevel(base_logger.level)
        uvicorn_logger.propagate = False

    logger.info("Starting FastAPI server via Uvicorn...")
    # log_config=None prevents uvicorn from overriding our custom loggers
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, log_config=None)

