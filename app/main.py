"""FastAPI application for QTEA-RAG."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer

from app.arbitration import arbitrate
from app.news import GNewsClient, NewsAPIError
from app.nli import NLIVerifier
from app.retrieval import HybridRetriever


ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "corpus.json"
STATIC_PATH = ROOT / "static"
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli"


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, min_length=1)
    publisher: str = Field(min_length=1)
    url: str = Field(min_length=1)
    date: str | None = None
    text: str = Field(min_length=1)
    original_source: str | None = None


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)


class AddCorpusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passages: list[Passage] = Field(min_length=1, max_length=500)


def _read_corpus() -> list[dict[str, Any]]:
    try:
        with CORPUS_PATH.open(encoding="utf-8") as corpus_file:
            corpus = json.load(corpus_file)
    except FileNotFoundError as error:
        raise RuntimeError(f"Corpus file not found: {CORPUS_PATH}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Corpus file contains invalid JSON: {CORPUS_PATH}") from error
    if not isinstance(corpus, list):
        raise RuntimeError("The corpus file must contain a JSON array.")
    return [Passage.model_validate(item).model_dump() for item in corpus]


@asynccontextmanager
async def lifespan(app: FastAPI):
    docs = _read_corpus()
    dense_model = SentenceTransformer(DENSE_MODEL_NAME)
    nli_model = NLIVerifier(NLI_MODEL_NAME)
    app.state.docs = docs
    app.state.retriever = HybridRetriever(dense_model, docs)
    app.state.dense_model = dense_model
    app.state.nli = nli_model
    app.state.news_client = GNewsClient(os.getenv("GNEWS_API_KEY"))
    app.state.corpus_lock = RLock()
    try:
        yield
    finally:
        app.state.news_client.close()


app = FastAPI(title="QTEA-RAG", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_PATH), name="static")


@app.get("/health")
def health() -> dict[str, Any]:
    docs = getattr(app.state, "docs", [])
    return {
        "status": "ok",
        "corpus_size": len(docs),
        "models_loaded": hasattr(app.state, "retriever") and hasattr(app.state, "nli"),
        "news_api_configured": bool(
            getattr(getattr(app.state, "news_client", None), "api_key", "")
        ),
    }


@app.post("/api/verify")
def verify_claim(request: VerifyRequest) -> dict[str, Any]:
    claim = request.claim.strip()
    if not claim:
        raise HTTPException(status_code=422, detail="Claim must not be empty.")
    if not app.state.news_client.api_key:
        raise HTTPException(
            status_code=503,
            detail="Live news search is not configured. Set the GNEWS_API_KEY environment variable.",
        )

    try:
        live_docs = app.state.news_client.search(claim, request.top_k)
    except NewsAPIError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    if not live_docs:
        return {
            "claim": claim,
            "source": "GNews",
            "result": arbitrate(claim, []),
        }

    live_retriever = HybridRetriever(app.state.dense_model, live_docs)
    retrieved = live_retriever.search(claim, request.top_k)
    nli_scores = app.state.nli.predict(
        [passage["text"] for passage in retrieved],
        claim,
    )
    for passage, scores in zip(retrieved, nli_scores, strict=True):
        passage["nli"] = scores
    return {"claim": claim, "source": "GNews", "result": arbitrate(claim, retrieved)}


@app.get("/api/corpus")
def get_corpus() -> dict[str, Any]:
    with app.state.corpus_lock:
        docs = list(app.state.docs)
    return {"count": len(docs), "passages": docs}


@app.post("/api/corpus")
def add_corpus(request: AddCorpusRequest) -> dict[str, Any]:
    with app.state.corpus_lock:
        current = list(app.state.docs)
        additions: list[dict[str, Any]] = []
        used_ids = {str(item["id"]) for item in current if item.get("id")}
        next_id = len(current) + 1
        for passage in request.passages:
            item = passage.model_dump()
            if not item["id"]:
                while f"passage-{next_id}" in used_ids:
                    next_id += 1
                item["id"] = f"passage-{next_id}"
                next_id += 1
            used_ids.add(str(item["id"]))
            additions.append(item)

        updated = current + additions
        app.state.retriever.set_docs(updated)
        app.state.docs = updated
    return {"count": len(updated), "added": len(additions), "passages": additions}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_PATH / "index.html")
