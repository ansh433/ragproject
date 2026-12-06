from typing import Protocol

from config.settings import RERANK_TOP_K
from core.models import MetadataValue, RetrievalCandidate, RetrievalResult
from retrieval.confidence_scorer import score_retrieval_confidence


class CandidateRetriever(Protocol):
    def query(
        self,
        query: str,
        *,
        collection_name: str,
        where: dict[str, MetadataValue] | None = None,
    ) -> list[RetrievalCandidate]:
        ...


class CandidateReranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        *,
        top_k: int = RERANK_TOP_K,
    ) -> list[RetrievalCandidate]:
        ...


class RetrievalPipeline:
    def __init__(
        self,
        *,
        retriever: CandidateRetriever,
        reranker: CandidateReranker | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker

    def query(
        self,
        query: str,
        *,
        collection_name: str,
        where: dict[str, MetadataValue] | None = None,
        rerank_top_k: int = RERANK_TOP_K,
        minimum_candidates: int | None = None,
        minimum_documents: int | None = None,
    ) -> RetrievalResult:
        candidates = self.retriever.query(
            query,
            collection_name=collection_name,
            where=where,
        )
        if self.reranker is not None:
            candidates = self.reranker.rerank(
                query,
                candidates,
                top_k=rerank_top_k,
            )

        confidence_kwargs: dict[str, int] = {}
        if minimum_candidates is not None:
            confidence_kwargs["minimum_candidates"] = minimum_candidates
        if minimum_documents is not None:
            confidence_kwargs["minimum_documents"] = minimum_documents

        confidence = score_retrieval_confidence(candidates, **confidence_kwargs)
        return RetrievalResult(
            query=query,
            candidates=candidates,
            confidence=confidence,
        )
