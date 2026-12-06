from dataclasses import dataclass
from typing import Protocol

from config.settings import BM25_TOP_K, HYBRID_TOP_K, RRF_K, VECTOR_TOP_K
from core.enums import RetrievalMethod
from core.models import DocumentChunk, MetadataValue, RetrievalCandidate


class _VectorRetriever(Protocol):
    def query(
        self,
        query: str,
        *,
        collection_name: str,
        top_k: int,
        where: dict[str, MetadataValue] | None = None,
    ) -> list[RetrievalCandidate]:
        ...


class _KeywordRetriever(Protocol):
    def query(
        self,
        query: str,
        *,
        top_k: int,
        collection_name: str | None = None,
        where: dict[str, MetadataValue] | None = None,
    ) -> list[RetrievalCandidate]:
        ...


@dataclass
class _FusedCandidate:
    chunk: DocumentChunk
    score: float
    best_rank: int
    first_seen_order: int


class HybridRetriever:
    def __init__(
        self,
        *,
        vector_retriever: _VectorRetriever,
        keyword_retriever: _KeywordRetriever,
        rrf_k: int = RRF_K,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.keyword_retriever = keyword_retriever
        self.rrf_k = rrf_k

    def query(
        self,
        query: str,
        *,
        collection_name: str,
        vector_top_k: int = VECTOR_TOP_K,
        bm25_top_k: int = BM25_TOP_K,
        hybrid_top_k: int = HYBRID_TOP_K,
        where: dict[str, MetadataValue] | None = None,
    ) -> list[RetrievalCandidate]:
        vector_candidates = self.vector_retriever.query(
            query,
            collection_name=collection_name,
            top_k=vector_top_k,
            where=where,
        )
        keyword_candidates = self.keyword_retriever.query(
            query,
            collection_name=collection_name,
            top_k=bm25_top_k,
            where=where,
        )

        return reciprocal_rank_fusion(
            [vector_candidates, keyword_candidates],
            top_k=hybrid_top_k,
            rrf_k=self.rrf_k,
        )


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalCandidate]],
    *,
    top_k: int = HYBRID_TOP_K,
    rrf_k: int = RRF_K,
) -> list[RetrievalCandidate]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0")

    fused: dict[str, _FusedCandidate] = {}
    seen_order = 0

    for ranked_list in ranked_lists:
        seen_in_list: set[str] = set()
        for candidate in ranked_list:
            chunk_id = candidate.chunk.chunk_id
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)

            contribution = 1 / (rrf_k + candidate.rank)
            if chunk_id not in fused:
                fused[chunk_id] = _FusedCandidate(
                    chunk=candidate.chunk,
                    score=contribution,
                    best_rank=candidate.rank,
                    first_seen_order=seen_order,
                )
                seen_order += 1
            else:
                fused_candidate = fused[chunk_id]
                fused_candidate.score += contribution
                fused_candidate.best_rank = min(
                    fused_candidate.best_rank,
                    candidate.rank,
                )

    ranked_fused = sorted(
        fused.values(),
        key=lambda candidate: (
            -candidate.score,
            candidate.best_rank,
            candidate.first_seen_order,
            candidate.chunk.chunk_id,
        ),
    )

    return [
        RetrievalCandidate(
            chunk=fused_candidate.chunk,
            score=fused_candidate.score,
            rank=rank,
            retrieval_method=RetrievalMethod.HYBRID,
        )
        for rank, fused_candidate in enumerate(ranked_fused[:top_k], start=1)
    ]
