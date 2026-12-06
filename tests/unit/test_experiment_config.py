import pytest
from pydantic import ValidationError

from config import settings
from config.experiment import RAGConfig
from retrieval.vector_store import to_chroma_where


def test_defaults_reproduce_settings() -> None:
    config = RAGConfig()
    assert config.chunk.size == settings.CHUNK_SIZE
    assert config.chunk.overlap == settings.CHUNK_OVERLAP
    assert config.embed.model == settings.EMBEDDING_MODEL
    assert config.embed.instruction_text == settings.EMBEDDING_QUERY_INSTRUCTION
    assert config.retrieve.candidates_k == settings.HYBRID_TOP_K
    assert config.rerank.model == settings.RERANKER_MODEL
    assert config.rerank.top_n == settings.RERANK_TOP_K


def test_config_is_frozen() -> None:
    with pytest.raises(ValidationError):
        RAGConfig().chunk.size = 10  # type: ignore[misc]


def test_markdown_tables_require_pdfplumber() -> None:
    with pytest.raises(ValidationError):
        RAGConfig().with_overrides({"parse.tables": "markdown"})
    RAGConfig().with_overrides({"parse.parser": "pdfplumber", "parse.tables": "markdown"})


def test_index_key_ignores_query_time_knobs() -> None:
    base = RAGConfig()
    for overrides in (
        {"retrieve.mode": "bm25"},
        {"retrieve.candidates_k": 50},
        {"rerank.model": None},
        {"embed.query_instruction": False},
        {"query.scope": "company_year"},
    ):
        changed = base.with_overrides(overrides)
        assert changed.index_key() == base.index_key()
        assert changed.config_hash() != base.config_hash()


def test_index_key_changes_with_parse_chunk_and_embedding_model() -> None:
    base = RAGConfig()
    for overrides in (
        {"parse.parser": "pdfplumber"},
        {"chunk.size": 500},
        {"chunk.prefix": "filing"},
        {"embed.model": "BAAI/bge-small-en-v1.5"},
    ):
        assert base.with_overrides(overrides).index_key() != base.index_key()
    assert base.with_overrides({"embed.model": "BAAI/bge-small-en-v1.5"}).chunk_key() == base.chunk_key()
    assert base.collection_name == f"idx_{base.index_key()}" and len(base.index_key()) == 12


def test_final_k_follows_reranker() -> None:
    assert RAGConfig().final_k == settings.RERANK_TOP_K
    assert RAGConfig().with_overrides({"rerank.model": None}).final_k == settings.FINAL_TOP_K


def test_unknown_override_raises() -> None:
    with pytest.raises(KeyError):
        RAGConfig().with_overrides({"chunk.nope": 1})


def test_to_chroma_where() -> None:
    assert to_chroma_where(None) is None
    assert to_chroma_where({}) is None
    assert to_chroma_where({"company": "3M"}) == {"company": "3M"}
    assert to_chroma_where({"company": "3M", "year": 2018}) == {"$and": [{"company": "3M"}, {"year": 2018}]}
