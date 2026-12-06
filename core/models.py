from typing import TypeAlias

from pydantic import BaseModel, Field

from core.enums import RetrievalMethod, SourceType
from core.hashing import make_chunk_id, make_content_hash, make_document_id

MetadataValue: TypeAlias = str | int | float | bool
Metadata: TypeAlias = dict[str, MetadataValue]


class SourceDocument(BaseModel):
    document_id: str = Field(min_length=1)
    content_hash: str = Field(min_length=1)
    collection_name: str = Field(min_length=1)
    source: str = Field(min_length=1)
    text: str
    source_type: SourceType = SourceType.UNKNOWN
    title: str | None = None
    metadata: Metadata = Field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        *,
        source: str,
        text: str,
        collection_name: str,
        source_type: SourceType = SourceType.UNKNOWN,
        title: str | None = None,
        metadata: Metadata | None = None,
    ) -> "SourceDocument":
        return cls(
            document_id=make_document_id(source),
            content_hash=make_content_hash(text),
            collection_name=collection_name,
            source=source,
            text=text,
            source_type=source_type,
            title=title,
            metadata=metadata or {},
        )


class DocumentChunk(BaseModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    collection_name: str = Field(min_length=1)
    text: str
    contextual_text: str
    chunk_index: int = Field(ge=0)
    metadata: Metadata = Field(default_factory=dict)

    @classmethod
    def from_document(
        cls,
        *,
        document: SourceDocument,
        text: str,
        chunk_index: int,
        contextual_text: str | None = None,
        embedding_model: str | None = None,
        metadata: Metadata | None = None,
    ) -> "DocumentChunk":
        chunk_metadata: Metadata = {
            **document.metadata,
            **(metadata or {}),
        }
        if embedding_model is not None:
            chunk_metadata["embedding_model"] = embedding_model

        return cls(
            chunk_id=make_chunk_id(document.document_id, text),
            document_id=document.document_id,
            collection_name=document.collection_name,
            text=text,
            contextual_text=contextual_text or text,
            chunk_index=chunk_index,
            metadata=chunk_metadata,
        )


class RetrievalCandidate(BaseModel):
    chunk: DocumentChunk
    score: float
    rank: int = Field(ge=1)
    retrieval_method: RetrievalMethod


class RetrievalResult(BaseModel):
    query: str = Field(min_length=1)
    candidates: list[RetrievalCandidate]
    confidence: float = Field(ge=0.0, le=1.0)


class Citation(BaseModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    title: str | None = None


class GeneratedAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    should_escalate: bool


class EvalExample(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str
    expected_chunk_ids: list[str]
    metadata: Metadata = Field(default_factory=dict)
