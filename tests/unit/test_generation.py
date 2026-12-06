import pytest

from core.enums import RetrievalMethod, SourceType
from core.models import DocumentChunk, RetrievalCandidate, RetrievalResult, SourceDocument
from generation.guardrails import LOW_CONFIDENCE_ANSWER, generate_answer
from generation.llm_client import GeminiLLMClient
from generation.prompt_builder import build_answer_prompt, select_context_candidates


class FakeLLMClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


class FakeGeminiResponse:
    text = "Generated from Gemini."


class FakeGeminiModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: dict[str, object],
    ) -> FakeGeminiResponse:
        self.calls.append(
            {
                "model": model,
                "contents": contents,
                "config": config,
            }
        )
        return FakeGeminiResponse()


class FakeGeminiClient:
    def __init__(self) -> None:
        self.models = FakeGeminiModels()


def test_generation_skips_llm_when_confidence_is_low() -> None:
    llm = FakeLLMClient("This should not be called.")
    result = RetrievalResult(
        query="How long do refunds take?",
        candidates=[_candidate("refunds")],
        confidence=0.2,
    )

    answer = generate_answer(result, llm_client=llm)

    assert answer.answer == LOW_CONFIDENCE_ANSWER
    assert answer.citations == []
    assert answer.should_escalate is True
    assert llm.prompts == []


def test_generation_builds_grounded_answer_and_code_owned_citations() -> None:
    llm = FakeLLMClient("Refunds usually take five to ten business days.")
    candidate = _candidate("refunds")
    result = RetrievalResult(
        query="How long do refunds take?",
        candidates=[candidate],
        confidence=0.9,
    )

    answer = generate_answer(result, llm_client=llm)

    assert answer.answer == "Refunds usually take five to ten business days."
    assert answer.should_escalate is False
    assert answer.confidence == 0.9
    assert len(answer.citations) == 1
    assert answer.citations[0].chunk_id == candidate.chunk.chunk_id
    assert answer.citations[0].source == "memory://refunds.md"
    assert "Refunds usually take five to ten business days." in llm.prompts[0]


def test_gemini_client_uses_configured_model_and_temperature() -> None:
    fake_client = FakeGeminiClient()
    llm = GeminiLLMClient(
        model="gemini-test",
        temperature=0.2,
        client=fake_client,
    )

    response = llm.generate("Answer from this context.")

    assert response == "Generated from Gemini."
    assert fake_client.models.calls == [
        {
            "model": "gemini-test",
            "contents": "Answer from this context.",
            "config": {"temperature": 0.2},
        }
    ]


def test_gemini_client_requires_api_key_without_injected_client() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLLMClient(api_key=None)


def test_prompt_uses_original_text_with_metadata_not_contextual_text() -> None:
    candidate = _candidate(
        "refunds",
        text="Refunds usually take five to ten business days.",
        contextual_text="Payments > Refunds: misleading duplicated prefix",
    )
    result = RetrievalResult(
        query="How long do refunds take?",
        candidates=[candidate],
        confidence=0.9,
    )

    prompt = build_answer_prompt(result)

    assert "Refunds usually take five to ten business days." in prompt
    assert "misleading duplicated prefix" not in prompt
    assert "Section: Payments > Refunds" in prompt


def test_generation_escalates_when_llm_returns_uncertain_answer() -> None:
    llm = FakeLLMClient("The answer is not available in the knowledge base.")
    result = RetrievalResult(
        query="How long do refunds take?",
        candidates=[_candidate("refunds")],
        confidence=0.9,
    )

    answer = generate_answer(result, llm_client=llm)

    assert answer.answer == LOW_CONFIDENCE_ANSWER
    assert answer.citations == []
    assert answer.should_escalate is True


def test_context_candidate_selection_respects_rank_and_limit() -> None:
    candidates = [
        _candidate("rank-three", rank=3),
        _candidate("rank-one", rank=1),
        _candidate("rank-two", rank=2),
    ]

    selected = select_context_candidates(candidates, max_context_chunks=2)

    assert [candidate.rank for candidate in selected] == [1, 2]


def test_context_candidate_selection_rejects_invalid_limit() -> None:
    with pytest.raises(ValueError, match="max_context_chunks"):
        select_context_candidates([], max_context_chunks=0)


def _candidate(
    label: str,
    *,
    score: float = 0.9,
    rank: int = 1,
    text: str = "Refunds usually take five to ten business days.",
    contextual_text: str | None = None,
) -> RetrievalCandidate:
    document = SourceDocument.from_text(
        source=f"memory://{label}.md",
        text=text,
        collection_name="demo",
        source_type=SourceType.MARKDOWN,
        title=label,
        metadata={
            "source": f"memory://{label}.md",
            "title": label,
            "section_path": "Payments > Refunds",
        },
    )
    chunk = DocumentChunk.from_document(
        document=document,
        text=text,
        contextual_text=contextual_text or text,
        chunk_index=0,
        metadata={
            "source": document.source,
            "title": label,
            "section_path": "Payments > Refunds",
        },
    )
    return RetrievalCandidate(
        chunk=chunk,
        score=score,
        rank=rank,
        retrieval_method=RetrievalMethod.RERANKER,
    )
