"""FastAPI application for QTEA-RAG."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer

from app.arbitration import arbitrate
from app.gdelt import (
    GDELTArchiveClient,
    GDELTClient,
    GDELTError,
    GDELT_GKG_START_YEAR,
    claim_years,
)
from app.nli import NLIVerifier
from app.retrieval import HybridRetriever


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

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
    app.state.gdelt_client = GDELTClient()
    app.state.gdelt_archive = GDELTArchiveClient(
        project_id=os.getenv("GDELT_BIGQUERY_PROJECT"),
        max_bytes_billed=int(os.getenv("GDELT_MAX_BYTES_BILLED", "10000000000")),
    )
    app.state.corpus_lock = RLock()
    try:
        yield
    finally:
        app.state.gdelt_client.close()
        app.state.gdelt_archive.close()


app = FastAPI(title="QTEA-RAG", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_PATH), name="static")


@app.get("/health")
def health() -> dict[str, Any]:
    docs = getattr(app.state, "docs", [])
    return {
        "status": "ok",
        "corpus_size": len(docs),
        "models_loaded": hasattr(app.state, "retriever") and hasattr(app.state, "nli"),
        "recent_news_search": "GDELT DOC API",
        "historical_search_configured": bool(
            getattr(getattr(app.state, "gdelt_archive", None), "configured", False)
        ),
    }


@app.post("/api/verify")
def verify_claim(request: VerifyRequest) -> dict[str, Any]:
    claim = request.claim.strip()
    if not claim:
        raise HTTPException(status_code=422, detail="Claim must not be empty.")
    years = sorted(set(claim_years(claim)))
    if len(years) > 3:
        raise HTTPException(
            status_code=422,
            detail="Historical search supports up to three distinct claim years per request.",
        )
    if any(year < GDELT_GKG_START_YEAR for year in years):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Historical GDELT article metadata is available from "
                f"{GDELT_GKG_START_YEAR}; this claim includes an earlier year."
            ),
        )
    if years and not app.state.gdelt_archive.configured:
        raise HTTPException(
            status_code=503,
            detail=(
                "This claim includes a year and needs GDELT historical search. Set "
                "GDELT_BIGQUERY_PROJECT and configure Google Application Default Credentials."
            ),
        )
    try:
        recent_docs = app.state.gdelt_client.search_recent(claim, request.top_k)
        archive_docs = []
        for year in years:
            archive_docs.extend(
                app.state.gdelt_archive.search_year(claim, year, request.top_k)
            )
    except GDELTError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    documents_by_url = {
        passage["url"]: passage for passage in [*archive_docs, *recent_docs]
    }
    live_docs = list(documents_by_url.values())
    source_name = (
        "GDELT DOC API + GKG archive" if years else "GDELT DOC API"
    )

    if not live_docs:
        result = arbitrate(claim, [])
        result["explanation"] = (
            "GDELT returned no usable article text for this search. The claim cannot "
            "be verified without evidence; check the search terms and historical "
            "BigQuery setup if the claim concerns an older event."
        )
        return {
            "claim": claim,
            "source": source_name,
            "result": result,
        }

    live_retriever = HybridRetriever(app.state.dense_model, live_docs)
    retrieved = live_retriever.search(claim, request.top_k)
    nli_scores = app.state.nli.predict(
        [passage["text"] for passage in retrieved],
        claim,
    )
    for passage, scores in zip(retrieved, nli_scores, strict=True):
        passage["nli"] = scores
    return {
        "claim": claim,
        "source": source_name,
        "result": arbitrate(claim, retrieved),
    }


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
