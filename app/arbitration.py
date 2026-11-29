"""Temporal, independence-aware evidence arbitration and abstention."""

import math
import re
from collections import defaultdict
from datetime import datetime
from typing import Any
from urllib.parse import urlparse


# Decision thresholds are kept together so they can be reviewed and tuned.
RELEVANCE_CUTOFF = 0.25
MIN_INDEPENDENT_SOURCES = 2
MINORITY_CONFLICT_SHARE = 0.30
MOSTLY_NEUTRAL_SHARE = 0.50
MIN_CONFIDENCE = 0.60
MISSING_DATE_WEIGHT = 1.0
MIN_RECENCY_WEIGHT = 0.70
MIN_CLAIM_YEAR_WEIGHT = 0.25
NEAR_DUPLICATE_JACCARD = 0.60

_YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")
_WORD_RE = re.compile(r"[a-z0-9]+")


def temporal_weight(claim: str, date_value: str | None) -> tuple[float, str]:
    """Return a date relevance weight and a short explanation."""
    claim_years = [int(year) for year in _YEAR_RE.findall(claim)]
    passage_year_match = _YEAR_RE.search(date_value or "")
    if passage_year_match is None:
        return MISSING_DATE_WEIGHT, "Passage date is missing; neutral temporal weight applied."

    passage_year = int(passage_year_match.group(0))
    if claim_years:
        gap = min(abs(passage_year - year) for year in claim_years)
        if gap <= 1:
            return 1.0, f"Passage year {passage_year} is within 1 year of the claim's stated period."
        weight = max(MIN_CLAIM_YEAR_WEIGHT, math.exp(-(gap - 1) / 5))
        return weight, (
            f"Passage year {passage_year} is {gap} years from the nearest claim year; "
            f"temporal weight {weight:.2f}."
        )

    age = max(0, datetime.now().year - passage_year)
    weight = max(MIN_RECENCY_WEIGHT, math.exp(-age / 50))
    return weight, f"Passage year {passage_year}; mild recency weight {weight:.2f}."


def _domain(url: str | None) -> str:
    host = urlparse(url or "").hostname or ""
    return host.lower().removeprefix("www.")


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def _cluster_passages(passages: list[dict[str, Any]]) -> list[list[int]]:
    union_find = _UnionFind(len(passages))
    domain_owner: dict[str, int] = {}
    source_owner: dict[str, int] = {}
    id_owner: dict[str, int] = {}

    for index, passage in enumerate(passages):
        domain = _domain(passage.get("url"))
        if domain:
            if domain in domain_owner:
                union_find.union(index, domain_owner[domain])
            else:
                domain_owner[domain] = index

        original_source = str(passage.get("original_source") or "").strip().lower()
        if original_source:
            if original_source in source_owner:
                union_find.union(index, source_owner[original_source])
            else:
                source_owner[original_source] = index

        passage_id = str(passage.get("id") or "").strip().lower()
        if passage_id:
            if passage_id in id_owner:
                union_find.union(index, id_owner[passage_id])
            else:
                id_owner[passage_id] = index

    token_sets = [_tokens(str(passage.get("text", ""))) for passage in passages]
    for left in range(len(passages)):
        if not token_sets[left]:
            continue
        for right in range(left + 1, len(passages)):
            if not token_sets[right]:
                continue
            union = token_sets[left] | token_sets[right]
            similarity = len(token_sets[left] & token_sets[right]) / len(union)
            if similarity >= NEAR_DUPLICATE_JACCARD:
                union_find.union(left, right)

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(passages)):
        grouped[union_find.find(index)].append(index)
    return list(grouped.values())


def arbitrate(claim: str, passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Make a claim-level decision from retrieved passages with attached NLI scores."""
    evidence = [dict(passage) for passage in passages]
    clusters = _cluster_passages(evidence)
    cluster_representatives: list[int] = []
    for number, members in enumerate(clusters, start=1):
        cluster_id = f"cluster-{number}"
        for index in members:
            evidence[index]["cluster_id"] = cluster_id
            evidence[index]["repeated_reporting"] = len(members) > 1

        relevant_members = [
            index
            for index in members
            if float(evidence[index].get("relevance", 0.0)) >= RELEVANCE_CUTOFF
        ]
        if relevant_members:
            representative = max(
                relevant_members,
                key=lambda index: float(evidence[index].get("relevance", 0.0)),
            )
            cluster_representatives.append(representative)

    totals = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
    for index, passage in enumerate(evidence):
        weight, note = temporal_weight(claim, passage.get("date"))
        relevance = float(passage.get("relevance", 0.0))
        passage["temporal_weight"] = weight
        passage["temporal_note"] = note
        passage["below_relevance_cutoff"] = relevance < RELEVANCE_CUTOFF
        passage["included_in_decision"] = index in cluster_representatives
        if passage["included_in_decision"]:
            combined_weight = max(0.0, relevance) * weight
            scores = passage.get("nli", {})
            for signal in totals:
                totals[signal] += combined_weight * float(scores.get(signal, 0.0))

    total_mass = sum(totals.values())
    shares = (
        {signal: value / total_mass for signal, value in totals.items()}
        if total_mass > 0
        else {signal: 0.0 for signal in totals}
    )
    independent_source_count = len(cluster_representatives)
    support = shares["entailment"]
    refute = shares["contradiction"]
    neutral = shares["neutral"]

    if independent_source_count < MIN_INDEPENDENT_SOURCES or total_mass <= 0:
        decision = "Insufficient"
        confidence = max(support, refute)
        explanation = (
            f"Only {independent_source_count} independent relevant source(s) were found; "
            f"at least {MIN_INDEPENDENT_SOURCES} are required."
        )
    elif neutral >= MOSTLY_NEUTRAL_SHARE:
        decision = "Insufficient"
        confidence = max(support, refute)
        explanation = (
            f"Most weighted evidence is neutral ({neutral:.0%}), so it does not establish "
            "whether the claim is true or false."
        )
    elif min(support, refute) >= MINORITY_CONFLICT_SHARE:
        decision = "Conflicting"
        confidence = support + refute
        explanation = (
            f"Independent evidence supports the claim ({support:.0%}) and contradicts it "
            f"({refute:.0%}) at substantial levels."
        )
    elif support >= refute:
        decision = "Supported"
        confidence = support
        explanation = f"Weighted independent evidence favors the claim ({support:.0%} entailment)."
    else:
        decision = "Refuted"
        confidence = refute
        explanation = f"Weighted independent evidence contradicts the claim ({refute:.0%})."

    abstained = decision == "Insufficient"
    if not abstained and confidence < MIN_CONFIDENCE:
        decision = "Insufficient"
        abstained = True
        explanation = (
            f"Evidence favored a non-abstaining verdict, but confidence "
            f"({confidence:.0%}) is below the {MIN_CONFIDENCE:.0%} threshold."
        )

    return {
        "decision": decision,
        "confidence": round(float(confidence), 4),
        "abstained": abstained,
        "explanation": explanation,
        "signal_totals": {
            "weighted": {key: round(value, 6) for key, value in totals.items()},
            "shares": {key: round(value, 4) for key, value in shares.items()},
        },
        "independent_source_count": independent_source_count,
        "evidence": evidence,
    }
