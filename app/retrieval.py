"""Hybrid BM25 and dense retrieval with reciprocal-rank fusion."""

import re
from threading import RLock
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RRF_K = 60


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Build and query lexical and dense indexes over a passage collection."""

    def __init__(
        self,
        model: SentenceTransformer,
        docs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.model = model
        self._lock = RLock()
        self.docs: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._embeddings = np.empty((0, 0), dtype=np.float32)
        self.set_docs(docs or [])

    def set_docs(self, docs: list[dict[str, Any]]) -> None:
        """Replace documents and rebuild both indexes."""
        cleaned_docs = []
        for doc in docs:
            cleaned = dict(doc)
            cleaned["text"] = re.sub(r"\s+", " ", str(cleaned.get("text", ""))).strip()
            cleaned_docs.append(cleaned)
        texts = [str(doc.get("text", "")) for doc in cleaned_docs]
        tokenized = [_tokenize(text) for text in texts]

        with self._lock:
            bm25 = BM25Okapi(tokenized) if tokenized else None
            if texts:
                embeddings = self.model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                embeddings = np.empty((0, 0), dtype=np.float32)
            self.docs = cleaned_docs
            self._bm25 = bm25
            self._embeddings = np.asarray(embeddings, dtype=np.float32)

    def search(self, query: str, k: int = 8) -> list[dict[str, Any]]:
        """Return the top passages with lexical, cosine, and fused scores."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if not query.strip():
            raise ValueError("query must not be empty")

        with self._lock:
            if not self.docs:
                return []

            query_tokens = _tokenize(query)
            bm25_scores = (
                np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
                if self._bm25 is not None
                else np.zeros(len(self.docs), dtype=np.float32)
            )
            query_embedding = np.asarray(
                self.model.encode(
                    [query],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )[0],
                dtype=np.float32,
            )
            dense_scores = self._embeddings @ query_embedding

            bm25_order = np.argsort(-bm25_scores, kind="stable")
            dense_order = np.argsort(-dense_scores, kind="stable")
            rrf_scores = np.zeros(len(self.docs), dtype=np.float32)
            for rank, index in enumerate(bm25_order, start=1):
                rrf_scores[index] += 1.0 / (_RRF_K + rank)
            for rank, index in enumerate(dense_order, start=1):
                rrf_scores[index] += 1.0 / (_RRF_K + rank)

            ordered_indices = np.argsort(-rrf_scores, kind="stable")[: min(k, len(self.docs))]
            results: list[dict[str, Any]] = []
            for index in ordered_indices:
                result = dict(self.docs[int(index)])
                result.update(
                    {
                        "bm25": float(bm25_scores[index]),
                        "relevance": float(dense_scores[index]),
                        "rrf": float(rrf_scores[index]),
                    }
                )
                results.append(result)
            return results
