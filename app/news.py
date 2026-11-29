"""GNews search API client and response normalization."""

import hashlib
import re
from typing import Any
from urllib.parse import urlparse

import httpx


GNEWS_SEARCH_URL = "https://gnews.io/api/v4/search"
GNEWS_MAX_ARTICLES = 10


class NewsAPIError(RuntimeError):
    """Raised when GNews cannot return a usable search response."""


class GNewsClient:
    def __init__(self, api_key: str | None, timeout: float = 20.0) -> None:
        self.api_key = api_key.strip() if api_key else ""
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def search(self, claim: str, top_k: int) -> list[dict[str, Any]]:
        """Search GNews and map articles into the application's passage schema."""
        if not self.api_key:
            raise NewsAPIError("GNews is not configured. Set the GNEWS_API_KEY environment variable.")

        query = re.sub(r"\s+", " ", claim).strip()[:200]
        params = {
            "q": query,
            "lang": "en",
            "max": min(max(top_k, 1), GNEWS_MAX_ARTICLES),
            "sortby": "relevance",
            "apikey": self.api_key,
        }
        try:
            response = self._client.get(GNEWS_SEARCH_URL, params=params)
        except httpx.TimeoutException as error:
            raise NewsAPIError("GNews request timed out. Please try again.") from error
        except httpx.RequestError as error:
            raise NewsAPIError("Could not connect to GNews. Please try again later.") from error

        if response.is_error:
            raise NewsAPIError(
                f"GNews returned HTTP {response.status_code}. Check the API key, plan access, and quota."
            )
        try:
            payload = response.json()
        except ValueError as error:
            raise NewsAPIError("GNews returned invalid JSON.") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("articles"), list):
            raise NewsAPIError("GNews response did not contain an articles list.")

        passages = []
        for article in payload["articles"]:
            if not isinstance(article, dict):
                continue
            url = article.get("url")
            source = article.get("source")
            source = source if isinstance(source, dict) else {}
            segments = [
                str(article.get(field) or "").strip()
                for field in ("title", "description", "content")
            ]
            text_parts = []
            seen_parts = set()
            for segment in segments:
                if segment and segment.casefold() not in seen_parts:
                    text_parts.append(segment)
                    seen_parts.add(segment.casefold())
            text = re.sub(r"\s+", " ", " ".join(text_parts)).strip()
            if not isinstance(url, str) or not url.startswith(("http://", "https://")) or not text:
                continue

            source_name = str(source.get("name") or "").strip()
            publisher = source_name or urlparse(url).hostname or "Unknown publisher"
            passage_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
            passages.append(
                {
                    "id": f"gnews-{passage_id}",
                    "publisher": publisher,
                    "url": url,
                    "date": article.get("publishedAt"),
                    "text": text,
                    "original_source": None,
                }
            )

        if payload["articles"] and not passages:
            raise NewsAPIError("GNews returned articles, but none contained usable text and source URLs.")
        return passages
