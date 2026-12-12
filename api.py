"""
A small HTTP API in front of the Bedrock + Chroma pipeline (FastAPI).

    uvicorn api:app --host 0.0.0.0 --port 8000

    GET  /health   -> {"ok": true}
    POST /ask      -> {"answer": ..., "sources": [...], "notes": [...]}
         body: {"question": "...", "history": [{"role": "user", "text": "..."}, ...]}
         header: x-api-key: <RAG_API_KEY>   (only if RAG_API_KEY is set)

Open http://localhost:8000/docs for an interactive page that documents and tests every route.
"""

import hmac
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import config
import safety
from rag_bedrock import answer_question, get_index

API_KEY = os.getenv("RAG_API_KEY", "")


@asynccontextmanager
async def lifespan(app):
    get_index()   # open the Chroma collection once, before the first request
    yield


app = FastAPI(title="Simple RAG Agent API", version="1.0", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    history: list[Message] = Field(default_factory=list, max_length=config.MAX_SAVED_MESSAGES)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(body: AskRequest, x_api_key: str = Header(default="")):
    if API_KEY and not hmac.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong x-api-key header.")

    check = safety.check_question(body.question)          # same guardrails as main.py
    if not check.allowed:
        raise HTTPException(status_code=400, detail=" ".join(check.notes))

    history = [m.model_dump() for m in body.history][-config.HISTORY_WINDOW:]
    result = answer_question(check.text, history)
    return {
        "answer": safety.check_answer(result["answer"]),
        "sources": result["sources"],
        "notes": check.notes + result["notes"],
    }
