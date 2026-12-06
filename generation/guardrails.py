from config.settings import CONFIDENCE_THRESHOLD, FINAL_TOP_K
from core.models import Citation, GeneratedAnswer, RetrievalCandidate, RetrievalResult
from generation.llm_client import LLMClient
from generation.prompt_builder import build_answer_prompt, select_context_candidates
from retrieval.confidence_scorer import should_answer

LOW_CONFIDENCE_ANSWER = (
    "I do not have enough information in the knowledge base to answer this confidently."
)

UNCERTAIN_ANSWER_MARKERS = [
    "answer is not available",
    "do not have enough information",
    "don't have enough information",
    "do not know",
    "don't know",
    "not enough information",
    "not in the knowledge base",
]


def generate_answer(
    retrieval_result: RetrievalResult,
    *,
    llm_client: LLMClient,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    max_context_chunks: int = FINAL_TOP_K,
) -> GeneratedAnswer:
    if not should_answer(
        retrieval_result.confidence,
        threshold=confidence_threshold,
    ):
        return _escalation_answer(confidence=retrieval_result.confidence)

    context_candidates = select_context_candidates(
        retrieval_result.candidates,
        max_context_chunks=max_context_chunks,
    )
    citations = build_citations(context_candidates)
    if not citations:
        return _escalation_answer(confidence=retrieval_result.confidence)

    prompt = build_answer_prompt(
        retrieval_result,
        max_context_chunks=max_context_chunks,
    )
    answer = llm_client.generate(prompt).strip()
    if _should_escalate_generated_answer(answer):
        return _escalation_answer(confidence=retrieval_result.confidence)

    return GeneratedAnswer(
        answer=answer,
        citations=citations,
        confidence=retrieval_result.confidence,
        should_escalate=False,
    )


def build_citations(candidates: list[RetrievalCandidate]) -> list[Citation]:
    citations: list[Citation] = []
    seen_chunk_ids: set[str] = set()

    for candidate in sorted(candidates, key=lambda value: value.rank):
        chunk = candidate.chunk
        if chunk.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(chunk.chunk_id)

        source = chunk.metadata.get("source", chunk.document_id)
        title = chunk.metadata.get("title")
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source=str(source),
                title=title if isinstance(title, str) else None,
            )
        )

    return citations


def _should_escalate_generated_answer(answer: str) -> bool:
    if not answer.strip():
        return True

    normalized_answer = " ".join(answer.casefold().split())
    return any(marker in normalized_answer for marker in UNCERTAIN_ANSWER_MARKERS)


def _escalation_answer(*, confidence: float) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer=LOW_CONFIDENCE_ANSWER,
        citations=[],
        confidence=confidence,
        should_escalate=True,
    )
