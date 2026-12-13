"""FastAPI app: JSON API plus a single-page UI at /."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .cli import DEFAULT_CORPUS
from .pipeline import Copilot, to_markdown

app = FastAPI(title="AI Due Diligence Copilot")
STATIC = Path(__file__).parent / "static"


@lru_cache(maxsize=1)
def copilot() -> Copilot:
    return Copilot(Path(os.environ.get("DD_CORPUS", DEFAULT_CORPUS)))


class AskIn(BaseModel):
    question: str
    doc_types: list[str] | None = None


class AssessIn(BaseModel):
    company: str = "Nordwerk Antriebstechnik GmbH"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    cp = copilot()
    return {"mode": cp.mode, "chunks": len(cp.index.chunks), "embedder": cp.index.embedder.name,
            "reranker": cp.reranker.name}


@app.post("/api/ask")
def ask(body: AskIn):
    return copilot().ask(body.question, doc_types=body.doc_types or None)


@app.post("/api/assess")
def assess(body: AssessIn):
    rep = copilot().assess(body.company)
    rep["markdown"] = to_markdown(rep, body.company)
    return rep
