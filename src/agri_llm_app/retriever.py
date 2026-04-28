"""Small offline retrieval baseline for symptom-to-diagnosis demos."""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass


def tokenize(text: str) -> list[str]:
    text = re.sub(r"\s+", "", text)
    tokens: list[str] = []
    for n in (1, 2, 3):
        if len(text) >= n:
            tokens.extend(text[i : i + n] for i in range(len(text) - n + 1))
    return tokens


@dataclass
class Diagnosis:
    name: str
    crop: str
    category: str
    symptom: str
    control: str
    score: float
    response_time_ms: float


class SymptomRetriever:
    def __init__(self, records: list[dict]):
        if not records:
            raise ValueError("records must not be empty")
        self.records = records
        self.doc_vectors: list[Counter[str]] = []
        self.doc_norms: list[float] = []
        self.idf: dict[str, float] = {}
        self._build_index()

    def _build_index(self) -> None:
        doc_freq: defaultdict[str, int] = defaultdict(int)
        raw_vectors: list[Counter[str]] = []

        for record in self.records:
            text = " ".join(
                [
                    record.get("crop", ""),
                    record.get("category", ""),
                    record.get("name", ""),
                    record.get("symptom", ""),
                ]
            )
            vector = Counter(tokenize(text))
            raw_vectors.append(vector)
            for token in vector:
                doc_freq[token] += 1

        doc_count = len(raw_vectors)
        self.idf = {token: math.log((doc_count + 1) / (freq + 1)) + 1.0 for token, freq in doc_freq.items()}

        for vector in raw_vectors:
            weighted = Counter({token: count * self.idf.get(token, 1.0) for token, count in vector.items()})
            self.doc_vectors.append(weighted)
            self.doc_norms.append(math.sqrt(sum(value * value for value in weighted.values())) or 1.0)

    def search(self, query: str, top_k: int = 3) -> list[Diagnosis]:
        start = time.perf_counter()
        query_vector = Counter(tokenize(query))
        weighted_query = Counter({token: count * self.idf.get(token, 1.0) for token, count in query_vector.items()})
        query_norm = math.sqrt(sum(value * value for value in weighted_query.values())) or 1.0

        scored: list[tuple[float, int]] = []
        for idx, doc_vector in enumerate(self.doc_vectors):
            dot = 0.0
            for token, value in weighted_query.items():
                dot += value * doc_vector.get(token, 0.0)
            scored.append((dot / (query_norm * self.doc_norms[idx]), idx))

        elapsed_ms = (time.perf_counter() - start) * 1000
        results: list[Diagnosis] = []
        for score, idx in sorted(scored, reverse=True)[:top_k]:
            record = self.records[idx]
            results.append(
                Diagnosis(
                    name=record["name"],
                    crop=record.get("crop", ""),
                    category=record.get("category", ""),
                    symptom=record["symptom"],
                    control=record["control"],
                    score=score,
                    response_time_ms=elapsed_ms,
                )
            )
        return results

    def diagnose(self, query: str) -> Diagnosis:
        return self.search(query, top_k=1)[0]
