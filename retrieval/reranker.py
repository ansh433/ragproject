import math
from typing import Protocol

from config.settings import RERANK_TOP_K, RERANKER_BATCH_SIZE, RERANKER_MODEL
from core.enums import RetrievalMethod
from core.models import RetrievalCandidate


class RerankerClient(Protocol):
    model_name: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        ...


class CrossEncoderReranker:
    def __init__(
        self,
        *,
        model_name: str = RERANKER_MODEL,
        batch_size: int = RERANKER_BATCH_SIZE,
        device: str | None = None,
        model: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device)
        self.model = model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []

        pairs = [(query, text) for text in texts]
        raw_scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()

        return [float(score) for score in raw_scores]


class CandidateReranker:
    def __init__(
        self,
        *,
        client: RerankerClient | None = None,
    ) -> None:
        self.client = client or CrossEncoderReranker()

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        *,
        top_k: int = RERANK_TOP_K,
    ) -> list[RetrievalCandidate]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not candidates:
            return []

        raw_scores = self.client.score(
            query,
            [candidate.chunk.text for candidate in candidates],
        )
        if len(raw_scores) != len(candidates):
            raise ValueError("reranker returned a different number of scores")

        scored_candidates = [
            (candidate, _sigmoid(raw_score))
            for candidate, raw_score in zip(candidates, raw_scores, strict=True)
        ]
        scored_candidates.sort(
            key=lambda item: (
                -item[1],
                item[0].rank,
                item[0].chunk.chunk_id,
            )
        )

        return [
            RetrievalCandidate(
                chunk=candidate.chunk,
                score=score,
                rank=rank,
                retrieval_method=RetrievalMethod.RERANKER,
            )
            for rank, (candidate, score) in enumerate(
                scored_candidates[:top_k],
                start=1,
            )
        ]


def _sigmoid(value: float) -> float:
    if value >= 0:
        denominator = 1 + math.exp(-value)
        return 1 / denominator

    numerator = math.exp(value)
    return numerator / (1 + numerator)
