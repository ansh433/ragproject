import math
import re
from collections import Counter

from config.settings import BM25_TOP_K
from core.enums import RetrievalMethod
from core.models import DocumentChunk, MetadataValue, RetrievalCandidate

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_./:\-\[\]]+")


class BM25Retriever:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than 0")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._tokenized_chunks = [tokenize(chunk.contextual_text) for chunk in chunks]
        self._term_frequencies = [
            Counter(tokens)
            for tokens in self._tokenized_chunks
        ]
        self._document_lengths = [len(tokens) for tokens in self._tokenized_chunks]
        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        self._inverse_document_frequencies = self._build_idf()

    def query(
        self,
        query: str,
        *,
        top_k: int = BM25_TOP_K,
        collection_name: str | None = None,
        where: dict[str, MetadataValue] | None = None,
    ) -> list[RetrievalCandidate]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        query_terms = tokenize(query)
        if not query_terms or not self.chunks:
            return []

        scored_candidates: list[tuple[DocumentChunk, float]] = []
        for chunk, term_frequencies, document_length in zip(
            self.chunks,
            self._term_frequencies,
            self._document_lengths,
            strict=True,
        ):
            if not _matches_filters(
                chunk,
                collection_name=collection_name,
                where=where,
            ):
                continue

            score = self._score(
                query_terms=query_terms,
                term_frequencies=term_frequencies,
                document_length=document_length,
            )
            if score > 0:
                scored_candidates.append((chunk, score))

        scored_candidates.sort(
            key=lambda item: (-item[1], item[0].chunk_id),
        )

        return [
            RetrievalCandidate(
                chunk=chunk,
                score=score,
                rank=rank,
                retrieval_method=RetrievalMethod.BM25,
            )
            for rank, (chunk, score) in enumerate(scored_candidates[:top_k], start=1)
        ]

    def _build_idf(self) -> dict[str, float]:
        document_count = len(self._tokenized_chunks)
        document_frequencies: Counter[str] = Counter()
        for tokens in self._tokenized_chunks:
            document_frequencies.update(set(tokens))

        return {
            term: math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequencies.items()
        }

    def _score(
        self,
        *,
        query_terms: list[str],
        term_frequencies: Counter[str],
        document_length: int,
    ) -> float:
        if self._average_document_length == 0:
            return 0.0

        score = 0.0
        for term in query_terms:
            frequency = term_frequencies.get(term, 0)
            if frequency == 0:
                continue

            idf = self._inverse_document_frequencies.get(term, 0.0)
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * document_length / self._average_document_length
            )
            score += idf * (frequency * (self.k1 + 1)) / denominator

        return score


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_PATTERN.finditer(text):
        token = _normalize_token(match.group(0))
        if token:
            tokens.append(token)

    return tokens


def _normalize_token(token: str) -> str:
    return token.casefold().strip("\"'`.,;!?(){}<>")


def _matches_filters(
    chunk: DocumentChunk,
    *,
    collection_name: str | None,
    where: dict[str, MetadataValue] | None,
) -> bool:
    if collection_name is not None and chunk.collection_name != collection_name:
        return False
    if where is None:
        return True

    return all(chunk.metadata.get(key) == value for key, value in where.items())
