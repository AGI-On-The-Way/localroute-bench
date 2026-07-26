"""Dependency-free local intent compiler and confidence-gated router."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("text"), str) or not isinstance(
                row.get("label"), str
            ):
                raise ValueError(f"{path}:{line_number}: text and label required")
            rows.append({"text": row["text"], "label": row["label"]})
    if not rows:
        raise ValueError(f"{path}: no examples")
    return rows


@dataclass(frozen=True)
class Prediction:
    label: str | None
    confidence: float
    route: str


class LocalClassifier:
    def __init__(self) -> None:
        self.label_docs: Counter[str] = Counter()
        self.token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocabulary: set[str] = set()
        self.total_docs = 0

    def fit(self, examples: Iterable[dict[str, str]]) -> "LocalClassifier":
        for example in examples:
            label = example["label"]
            tokens = tokenize(example["text"])
            self.label_docs[label] += 1
            self.token_counts[label].update(tokens)
            self.vocabulary.update(tokens)
            self.total_docs += 1
        if len(self.label_docs) < 2:
            raise ValueError("at least two labels are required")
        return self

    def probabilities(self, text: str) -> dict[str, float]:
        tokens = tokenize(text)
        scores: dict[str, float] = {}
        label_count = len(self.label_docs)
        vocab_size = max(1, len(self.vocabulary))
        for label, doc_count in self.label_docs.items():
            score = math.log((doc_count + 1) / (self.total_docs + label_count))
            counts = self.token_counts[label]
            denominator = sum(counts.values()) + vocab_size
            for token in tokens:
                score += math.log((counts[token] + 1) / denominator)
            scores[label] = score
        maximum = max(scores.values())
        weights = {label: math.exp(score - maximum) for label, score in scores.items()}
        total = sum(weights.values())
        return {label: weight / total for label, weight in weights.items()}


RULES = [
    ("delete", re.compile(r"\b(delete|remove|erase)\b.*\b(file|folder|record)\b", re.I)),
    ("search", re.compile(r"\b(search|find|look up)\b", re.I)),
    ("summarize", re.compile(r"\b(summarize|summary|tl;dr)\b", re.I)),
]


class Router:
    def __init__(self, model: LocalClassifier, confidence_threshold: float = 0.72):
        if not 0 < confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in (0, 1]")
        self.model = model
        self.confidence_threshold = confidence_threshold

    def predict(self, text: str) -> Prediction:
        for label, pattern in RULES:
            if pattern.search(text):
                return Prediction(label=label, confidence=1.0, route="rule")
        probabilities = self.model.probabilities(text)
        label, confidence = max(probabilities.items(), key=lambda item: item[1])
        if confidence < self.confidence_threshold:
            return Prediction(label=None, confidence=confidence, route="abstain")
        return Prediction(label=label, confidence=confidence, route="local_model")
