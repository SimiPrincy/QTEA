"""GDELT DOC search and historical GKG article lookup."""

import hashlib
import ipaddress
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from trafilatura.metadata import extract_metadata


GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_GKG_TABLE = "gdelt-bq.gdeltv2.gkg"
GDELT_GKG_START_YEAR = 2015
GDELT_DOC_MAX_RECORDS = 50
GDELT_ARCHIVE_CANDIDATES = 40
GDELT_MAX_BYTES_BILLED = 10_000_000_000
ARTICLE_MAX_BYTES = 2_000_000
ARTICLE_TIMEOUT = 8.0
ARTICLE_WORKERS = 5

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "did", "do", "does", "during", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "how", "i", "in", "into", "is",
    "it", "its", "may", "might", "near", "of", "on", "or", "our", "she",
    "should", "that", "the", "their", "them", "they", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "will", "with", "would",
}
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


class GDELTError(RuntimeError):
    """Raised when a GDELT endpoint or archive query fails."""


def claim_years(claim: str) -> list[int]:
    return [int(value) for value in _YEAR_RE.findall(claim)]


def _keywords(text: str, limit: int = 8) -> list[str]:
    normalized = re.sub(r"(?<=\w)['’]s\b", "", text.lower())
    words = re.findall(r"[a-z0-9]+", normalized)
    selected = []
    seen = set()
    for word in words:
        if word in _STOP_WORDS or (len(word) == 4 and word.isdigit()) or word in seen:
            continue
        seen.add(word)
        selected.append(word)
        if len(selected) == limit:
            break
    return selected or words[:limit]


def _make_passage(
    url: str,
    publisher: str | None,
    date_value: str | None,
    text: str,
) -> dict[str, Any]:
    normalized_url = url.strip()
    return {
        "id": f"gdelt-{hashlib.sha256(normalized_url.encode('utf-8')).hexdigest()[:16]}",
        "publisher": publisher or urlparse(normalized_url).hostname or "Unknown publisher",
        "url": normalized_url,
        "date": date_value,
        "text": re.sub(r"\s+", " ", text).strip(),
        "original_source": None,
    }


def _is_public_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
            return False
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except (OSError, ValueError):
        return False
    return bool(addresses) and all(
        ipaddress.ip_address(item[4][0]).is_global for item in addresses
    )


def _fetch_article_text(url: str) -> str:
    """Fetch a public article page safely and extract its readable text."""
    current_url = url
    headers = {"User-Agent": "QTEA-RAG/1.0 (news evidence retrieval)"}
    with httpx.Client(timeout=ARTICLE_TIMEOUT, follow_redirects=False) as client:
        for _ in range(4):
            if not _is_public_http_url(current_url):
                return ""
            try:
                with client.stream("GET", current_url, headers=headers) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            return ""
                        current_url = urljoin(current_url, location)
                        continue
                    if response.status_code != 200:
                        return ""
                    content_type = response.headers.get("content-type", "").lower()
                    if "html" not in content_type:
                        return ""
                    content = bytearray()
                    for chunk in response.iter_bytes():
                        content.extend(chunk)
                        if len(content) > ARTICLE_MAX_BYTES:
                            return ""
            except httpx.RequestError:
                return ""
            html = bytes(content).decode(response.encoding or "utf-8", errors="replace")
            extracted = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )
            if extracted:
                return extracted
            metadata = extract_metadata(html)
            title = metadata.title if metadata else None
            description = metadata.description if metadata else None
            return " ".join(part for part in (title, description) if part)
    return ""


def _enrich_passages(
    passages: list[dict[str, Any]],
    limit: int,
    *,
    require_text: bool,
) -> list[dict[str, Any]]:
    candidates = passages[:limit]
    with ThreadPoolExecutor(max_workers=ARTICLE_WORKERS) as executor:
        texts = list(executor.map(_fetch_article_text, [item["url"] for item in candidates]))

    enriched = []
    for passage, page_text in zip(candidates, texts, strict=True):
        if page_text:
            passage["text"] = page_text
        elif require_text:
            continue
        enriched.append(passage)
    return enriched


class GDELTClient:
    """Search the recent rolling window through the GDELT DOC API."""

    def __init__(self, timeout: float = 25.0) -> None:
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def search_recent(self, claim: str, top_k: int) -> list[dict[str, Any]]:
        keywords = _keywords(claim, limit=6)
        if not keywords:
            return []
        query = " OR ".join(f'"{word}"' if " " in word else word for word in keywords)
        params = {
            "query": query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": min(max(top_k * 3, top_k), GDELT_DOC_MAX_RECORDS),
            "sort": "HybridRel",
        }
        try:
            response = self._client.get(GDELT_DOC_URL, params=params)
        except httpx.TimeoutException as error:
            raise GDELTError("GDELT recent search timed out.") from error
        except httpx.RequestError as error:
            raise GDELTError("Could not connect to GDELT DOC API.") from error
        if response.is_error:
            raise GDELTError(f"GDELT DOC API returned HTTP {response.status_code}.")
        try:
            payload = response.json()
        except ValueError as error:
            raise GDELTError("GDELT DOC API returned invalid JSON.") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("articles"), list):
            raise GDELTError("GDELT DOC API response did not contain an articles list.")

        passages = []
        for article in payload["articles"]:
            if not isinstance(article, dict):
                continue
            url = article.get("url")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                continue
            date_value = article.get("seendate")
            if isinstance(date_value, str) and len(date_value) == 14:
                try:
                    date_value = datetime.strptime(date_value, "%Y%m%d%H%M%S").isoformat()
                except ValueError:
                    pass
            passages.append(
                _make_passage(
                    url,
                    article.get("domain"),
                    date_value if isinstance(date_value, str) else None,
                    str(article.get("title") or ""),
                )
            )
        return _enrich_passages(passages, top_k, require_text=False)


class GDELTArchiveClient:
    """Query historical GKG metadata in BigQuery and retrieve article pages."""

    def __init__(
        self,
        project_id: str | None,
        max_bytes_billed: int = GDELT_MAX_BYTES_BILLED,
    ):
        self.project_id = project_id.strip() if project_id else ""
        self.max_bytes_billed = max_bytes_billed
        self._client = None

    @property
    def configured(self) -> bool:
        return bool(self.project_id)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def _get_client(self):
        if not self.project_id:
            raise GDELTError(
                "Historical search needs GDELT BigQuery setup. Set GDELT_BIGQUERY_PROJECT "
                "and configure Google Application Default Credentials."
            )
        if self._client is None:
            try:
                from google.auth.exceptions import GoogleAuthError
                from google.cloud import bigquery

                self._client = bigquery.Client(project=self.project_id)
            except ImportError as error:
                raise GDELTError(
                    "Install google-cloud-bigquery to use historical GDELT search."
                ) from error
            except (GoogleAuthError, ValueError) as error:
                raise GDELTError(f"Could not initialize BigQuery: {error}") from error
        return self._client

    def search_year(self, claim: str, year: int, top_k: int) -> list[dict[str, Any]]:
        if year < GDELT_GKG_START_YEAR:
            raise GDELTError(
                f"GDELT's historical GKG article metadata starts in {GDELT_GKG_START_YEAR}; "
                "older years are not available through this integration."
            )
        keywords = _keywords(claim, limit=8)
        if not keywords:
            return []

        try:
            from google.api_core.exceptions import GoogleAPICallError
            from google.cloud import bigquery
        except ImportError as error:
            raise GDELTError(
                "Install google-cloud-bigquery to use historical GDELT search."
            ) from error

        start_date = year * 10000000000
        end_date = (year + 1) * 10000000000 - 1
        parameters = [
            bigquery.ScalarQueryParameter("start_date", "INT64", start_date),
            bigquery.ScalarQueryParameter("end_date", "INT64", end_date),
        ]
        predicates = []
        for index, keyword in enumerate(keywords):
            parameter_name = f"keyword_{index}"
            parameters.append(
                bigquery.ScalarQueryParameter(parameter_name, "STRING", f"%{keyword}%")
            )
            predicates.append(
                f"LOWER(CONCAT(COALESCE(V2Persons, ''), ' ', "
                f"COALESCE(V2Organizations, ''), ' ', COALESCE(V2Themes, ''), ' ', "
                f"COALESCE(DocumentIdentifier, ''))) LIKE @{parameter_name}"
            )

        query = f"""
            SELECT DATE, SourceCommonName, DocumentIdentifier
            FROM `{GDELT_GKG_TABLE}`
            WHERE DATE BETWEEN @start_date AND @end_date
              AND ({' OR '.join(predicates)})
            ORDER BY DATE DESC
            LIMIT {GDELT_ARCHIVE_CANDIDATES}
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=parameters,
            maximum_bytes_billed=self.max_bytes_billed,
        )
        try:
            rows = self._get_client().query(query, job_config=job_config).result(timeout=120)
        except (GDELTError, GoogleAPICallError, TimeoutError, ValueError) as error:
            if isinstance(error, GDELTError):
                raise
            raise GDELTError(f"Historical GDELT query failed: {error}") from error

        candidates = []
        for row in rows:
            url = row["DocumentIdentifier"]
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                continue
            raw_date = str(row["DATE"] or "")
            try:
                date_value = datetime.strptime(raw_date[:8], "%Y%m%d").date().isoformat()
            except ValueError:
                date_value = None
            candidates.append(
                _make_passage(
                    url,
                    row["SourceCommonName"],
                    date_value,
                    "",
                )
            )
        unique = list({item["url"]: item for item in candidates}.values())
        candidate_limit = min(max(top_k * 3, top_k), GDELT_ARCHIVE_CANDIDATES)
        return _enrich_passages(
            unique,
            candidate_limit,
            require_text=True,
        )[:top_k]
