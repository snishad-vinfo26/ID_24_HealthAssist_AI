from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from healthassist.models import KnowledgeDocument, RetrievedSource


@dataclass
class LocalRAGIndex:
    documents: list[KnowledgeDocument]
    vocabulary: set[str]
    idf: dict[str, float]
    vectors: list[dict[str, float]]

    @classmethod
    def from_documents(cls, documents: list[KnowledgeDocument]) -> "LocalRAGIndex":
        texts = [f"{doc.title}. {doc.category}. {doc.content}" for doc in documents]
        tokenized = [_tokens(text) for text in texts]
        vocabulary = {token for tokens in tokenized for token in tokens}
        idf = _inverse_document_frequency(tokenized, vocabulary)
        vectors = [_tfidf_vector(tokens, idf) for tokens in tokenized]
        return cls(documents=documents, vocabulary=vocabulary, idf=idf, vectors=vectors)

    def search(self, query: str, top_k: int = 4) -> list[RetrievedSource]:
        query_vector = _tfidf_vector(_tokens(query), self.idf)
        scored = [
            (index, _cosine_similarity(query_vector, document_vector))
            for index, document_vector in enumerate(self.vectors)
        ]
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]

        sources: list[RetrievedSource] = []
        for index, score in ranked:
            doc = self.documents[index]
            if score <= 0:
                continue
            sources.append(
                RetrievedSource(
                    id=doc.id,
                    title=doc.title,
                    category=doc.category,
                    excerpt=_excerpt(doc.content, query),
                    score=score,
                )
            )
        return sources


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", text.lower())
    return [word for word in words if word not in STOP_WORDS and len(word) > 2]


def _inverse_document_frequency(tokenized_documents: list[list[str]], vocabulary: set[str]) -> dict[str, float]:
    document_count = len(tokenized_documents)
    idf: dict[str, float] = {}
    for token in vocabulary:
        containing = sum(1 for tokens in tokenized_documents if token in tokens)
        idf[token] = math.log((1 + document_count) / (1 + containing)) + 1
    return idf


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(token for token in tokens if token in idf)
    if not counts:
        return {}
    total = sum(counts.values())
    return {token: (count / total) * idf[token] for token, count in counts.items()}


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    shared = set(left).intersection(right)
    numerator = sum(left[token] * right[token] for token in shared)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _excerpt(content: str, query: str, max_chars: int = 320) -> str:
    lowered = content.lower()
    query_terms = [term for term in query.lower().split() if len(term) > 4]
    first_hit = next((lowered.find(term) for term in query_terms if lowered.find(term) >= 0), 0)
    start = max(first_hit - 80, 0)
    excerpt = content[start : start + max_chars].strip()
    if start > 0:
        excerpt = f"...{excerpt}"
    if len(content) > start + max_chars:
        excerpt = f"{excerpt}..."
    return excerpt


STOP_WORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "ask",
    "before",
    "but",
    "can",
    "for",
    "from",
    "has",
    "have",
    "how",
    "into",
    "not",
    "should",
    "the",
    "their",
    "then",
    "this",
    "use",
    "what",
    "when",
    "with",
    "your",
}
