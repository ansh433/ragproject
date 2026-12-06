from config.prompts import ANSWER_SYSTEM_PROMPT_V1
from config.settings import FINAL_TOP_K
from core.models import RetrievalCandidate, RetrievalResult


def build_answer_prompt(
    retrieval_result: RetrievalResult,
    *,
    max_context_chunks: int = FINAL_TOP_K,
) -> str:
    candidates = select_context_candidates(
        retrieval_result.candidates,
        max_context_chunks=max_context_chunks,
    )
    context = "\n\n".join(
        _format_context_candidate(index, candidate)
        for index, candidate in enumerate(candidates, start=1)
    )

    return "\n\n".join(
        [
            ANSWER_SYSTEM_PROMPT_V1,
            "Context:",
            context or "No context was retrieved.",
            f"Question: {retrieval_result.query}",
            "Answer with a concise response grounded only in the context.",
        ]
    )


def select_context_candidates(
    candidates: list[RetrievalCandidate],
    *,
    max_context_chunks: int = FINAL_TOP_K,
) -> list[RetrievalCandidate]:
    if max_context_chunks <= 0:
        raise ValueError("max_context_chunks must be greater than 0")

    return sorted(candidates, key=lambda candidate: candidate.rank)[:max_context_chunks]


def _format_context_candidate(index: int, candidate: RetrievalCandidate) -> str:
    chunk = candidate.chunk
    metadata = chunk.metadata
    title = metadata.get("title")
    source = metadata.get("source", chunk.document_id)
    section = metadata.get("section_path") or metadata.get("section")

    lines = [
        f"[{index}]",
        f"Chunk ID: {chunk.chunk_id}",
        f"Document ID: {chunk.document_id}",
        f"Source: {source}",
    ]
    if isinstance(title, str) and title:
        lines.append(f"Title: {title}")
    if isinstance(section, str) and section:
        lines.append(f"Section: {section}")

    lines.extend(
        [
            "Content:",
            chunk.text.strip(),
        ]
    )
    return "\n".join(lines)
