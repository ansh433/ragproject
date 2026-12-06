"""One frozen config object that holds every knob of a RAG run.

Defaults reproduce today's ``config/settings.py`` values (the baseline). The
settings module is only read, never mutated: values flow into components as
keyword arguments via experiments/factory.py.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config import settings


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ParseConfig(_Frozen):
    parser: Literal["pypdf", "pdfplumber"] = "pypdf"
    tables: Literal["inline", "markdown"] = "inline"

    @model_validator(mode="after")
    def _tables_need_pdfplumber(self) -> "ParseConfig":
        if self.parser == "pypdf" and self.tables != "inline":
            raise ValueError("table mode 'markdown' requires parser 'pdfplumber'")
        return self


class ChunkConfig(_Frozen):
    strategy: Literal["recursive", "page", "section"] = "recursive"
    size: int = Field(default=settings.CHUNK_SIZE, gt=0, description="characters")
    overlap_ratio: float = Field(
        default=settings.CHUNK_OVERLAP / settings.CHUNK_SIZE, ge=0.0, lt=1.0
    )
    prefix: Literal["title", "none", "filing"] = "title"

    @property
    def overlap(self) -> int:
        return int(round(self.size * self.overlap_ratio))


class EmbedConfig(_Frozen):
    model: str = settings.EMBEDDING_MODEL
    query_instruction: bool = True
    batch_size: int = settings.EMBEDDING_BATCH_SIZE
    normalize: bool = settings.EMBEDDING_NORMALIZE

    @property
    def instruction_text(self) -> str:
        return settings.EMBEDDING_QUERY_INSTRUCTION if self.query_instruction else ""


class RetrieveConfig(_Frozen):
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    candidates_k: int = Field(default=settings.HYBRID_TOP_K, gt=0)
    rrf_k: int = settings.RRF_K


class QueryConfig(_Frozen):
    scope: Literal["all", "company_year"] = "all"


class RerankConfig(_Frozen):
    model: str | None = settings.RERANKER_MODEL
    top_n: int = Field(default=settings.RERANK_TOP_K, gt=0)
    batch_size: int = settings.RERANKER_BATCH_SIZE


class GenerateConfig(_Frozen):
    enabled: bool = False
    prompt_version: str = "V1"
    context_chunks: int = settings.FINAL_TOP_K
    model: str = settings.LLM_MODEL
    temperature: float = settings.LLM_TEMPERATURE
    confidence_threshold: float = settings.CONFIDENCE_THRESHOLD


class JudgeConfig(_Frozen):
    model: str = "gemini-2.5-pro"
    prompt_version: str = "J1"
    temperature: float = 0.0


INDEX_SECTIONS = ("parse", "chunk")


class RAGConfig(_Frozen):
    parse: ParseConfig = ParseConfig()
    chunk: ChunkConfig = ChunkConfig()
    embed: EmbedConfig = EmbedConfig()
    retrieve: RetrieveConfig = RetrieveConfig()
    query: QueryConfig = QueryConfig()
    rerank: RerankConfig = RerankConfig()
    generate: GenerateConfig = GenerateConfig()
    judge: JudgeConfig = JudgeConfig()

    # ---- identity -------------------------------------------------------
    def config_hash(self) -> str:
        return _hash(self.model_dump(mode="json"))[:12]

    def chunk_key(self) -> str:
        """Identity of the chunk set (parse + chunk fields)."""
        return _hash({section: getattr(self, section).model_dump(mode="json") for section in INDEX_SECTIONS})[:12]

    def index_key(self) -> str:
        """Identity of the vector index: parse + chunk + embedding-model fields."""
        payload = {section: getattr(self, section).model_dump(mode="json") for section in INDEX_SECTIONS}
        payload["embed"] = {
            "model": self.embed.model,
            "normalize": self.embed.normalize,
        }
        return _hash(payload)[:12]

    @property
    def collection_name(self) -> str:
        return f"idx_{self.index_key()}"

    @property
    def needs_vector_index(self) -> bool:
        return self.retrieve.mode in ("vector", "hybrid")

    @property
    def final_k(self) -> int:
        """How many chunks reach generation (and context_precision@final)."""
        return self.rerank.top_n if self.rerank.model else self.generate.context_chunks

    # ---- overrides --------------------------------------------------------
    def with_overrides(self, overrides: dict[str, Any]) -> "RAGConfig":
        data = self.model_dump(mode="json")
        for dotted, value in overrides.items():
            set_dotted(data, dotted, value)
        return RAGConfig.model_validate(data)

    def get(self, dotted: str) -> Any:
        node: Any = self
        for part in dotted.split("."):
            node = getattr(node, part)
        return node


def set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise KeyError(f"Unknown config section '{dotted}'")
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"Unknown config field '{dotted}'")
    node[parts[-1]] = value


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
