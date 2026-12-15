"""FastAPI service. Indexes DOCS_DIR on startup and answers questions with cited sources."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import RagPipeline

DOCS_DIR = os.getenv("DOCS_DIR", "docs")
RETRIEVER = os.getenv("RETRIEVER", "tfidf")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipe = RagPipeline(retriever=RETRIEVER)
    try:
        state["chunks"] = pipe.index_directory(DOCS_DIR)
    except (FileNotFoundError, ValueError):
        state["chunks"] = 0
    state["pipe"] = pipe
    yield
    state.clear()


app = FastAPI(title="ragkit", version=__version__, lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=3, ge=1, le=10)


class IngestRequest(BaseModel):
    documents: dict[str, str] = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": state.get("chunks", 0), "retriever": RETRIEVER}


@app.post("/ingest")
def ingest(req: IngestRequest):
    n = state["pipe"].index(req.documents)
    state["chunks"] = n
    return {"chunks_indexed": n}


@app.post("/ask")
def ask(req: AskRequest):
    if not state.get("chunks"):
        raise HTTPException(409, "No documents indexed. POST /ingest or set DOCS_DIR.")
    a = state["pipe"].ask(req.question, req.k)
    return {"answer": a.answer, "mode": a.mode, "sources": a.sources}
