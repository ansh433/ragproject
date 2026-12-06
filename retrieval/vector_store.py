from collections import defaultdict
from pathlib import Path
from typing import TypeAlias

from chromadb import PersistentClient
from chromadb.config import Settings

from config.settings import CHROMA_DISTANCE_METRIC, CHROMA_INDEX_DIR, VECTOR_TOP_K
from core.enums import RetrievalMethod
from core.models import DocumentChunk, Metadata, MetadataValue, RetrievalCandidate
from ingestion.embedders.embedding_client import (
    EmbeddingClient,
    SentenceTransformerEmbeddingClient,
)

WhereFilter: TypeAlias = dict[str, MetadataValue]

CHUNK_TEXT_METADATA_KEY = "chunk_text"
CONTEXTUAL_TEXT_METADATA_KEY = "contextual_text"
RESERVED_METADATA_KEYS = {CHUNK_TEXT_METADATA_KEY, CONTEXTUAL_TEXT_METADATA_KEY}


class ChromaVectorStore:
    def __init__(
        self,
        *,
        index_dir: str | Path = CHROMA_INDEX_DIR,
        embedding_client: EmbeddingClient | None = None,
        distance_metric: str = CHROMA_DISTANCE_METRIC,
        client: object | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.embedding_client = embedding_client or SentenceTransformerEmbeddingClient()
        self.distance_metric = distance_metric
        self.client = client or PersistentClient(
            path=str(self.index_dir),
            settings=Settings(anonymized_telemetry=False),
        )

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        chunks_by_collection: dict[str, list[DocumentChunk]] = defaultdict(list)
        for chunk in chunks:
            chunks_by_collection[chunk.collection_name].append(chunk)

        for collection_name, collection_chunks in chunks_by_collection.items():
            collection = self._collection(collection_name)
            embeddings = self.embedding_client.embed_documents(
                [chunk.contextual_text for chunk in collection_chunks]
            )
            collection.upsert(
                ids=[chunk.chunk_id for chunk in collection_chunks],
                embeddings=embeddings,
                documents=[chunk.contextual_text for chunk in collection_chunks],
                metadatas=[
                    self._metadata_for_chroma(chunk)
                    for chunk in collection_chunks
                ],
            )

    def query(
        self,
        query: str,
        *,
        collection_name: str,
        top_k: int = VECTOR_TOP_K,
        where: WhereFilter | None = None,
    ) -> list[RetrievalCandidate]:
        collection = self._collection(collection_name)
        query_embedding = self.embedding_client.embed_query(query)
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=to_chroma_where(where),
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        candidates: list[RetrievalCandidate] = []
        for rank, (chunk_id, document, metadata, distance) in enumerate(
            zip(ids, documents, metadatas, distances, strict=True),
            start=1,
        ):
            chunk = self._chunk_from_chroma(
                chunk_id=chunk_id,
                contextual_text=document,
                metadata=metadata or {},
                collection_name=collection_name,
            )
            candidates.append(
                RetrievalCandidate(
                    chunk=chunk,
                    score=_cosine_distance_to_score(float(distance)),
                    rank=rank,
                    retrieval_method=RetrievalMethod.VECTOR,
                )
            )

        return candidates

    def delete_document(self, *, document_id: str, collection_name: str) -> None:
        collection = self._collection(collection_name)
        collection.delete(where={"document_id": document_id})

    def count(self, *, collection_name: str) -> int:
        return self._collection(collection_name).count()

    def _collection(self, collection_name: str):
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": self.distance_metric},
        )

    def _metadata_for_chroma(self, chunk: DocumentChunk) -> Metadata:
        return {
            **chunk.metadata,
            "embedding_model": self.embedding_client.model_name,
            CHUNK_TEXT_METADATA_KEY: chunk.text,
            CONTEXTUAL_TEXT_METADATA_KEY: chunk.contextual_text,
        }

    def _chunk_from_chroma(
        self,
        *,
        chunk_id: str,
        contextual_text: str,
        metadata: Metadata,
        collection_name: str,
    ) -> DocumentChunk:
        chunk_text = str(metadata.get(CHUNK_TEXT_METADATA_KEY, contextual_text))
        stored_contextual_text = str(
            metadata.get(CONTEXTUAL_TEXT_METADATA_KEY, contextual_text)
        )
        public_metadata = {
            key: value
            for key, value in metadata.items()
            if key not in RESERVED_METADATA_KEYS
        }

        return DocumentChunk(
            chunk_id=chunk_id,
            document_id=str(public_metadata["document_id"]),
            collection_name=str(public_metadata.get("collection_name", collection_name)),
            text=chunk_text,
            contextual_text=stored_contextual_text,
            chunk_index=int(public_metadata["chunk_index"]),
            metadata=public_metadata,
        )


def to_chroma_where(where: WhereFilter | None) -> dict | None:
    """Chroma accepts one key per where-clause; combine several with $and."""
    if not where:
        return None
    if len(where) == 1 or any(key.startswith("$") for key in where):
        return dict(where)
    return {"$and": [{key: value} for key, value in where.items()]}


def _cosine_distance_to_score(distance: float) -> float:
    return max(0.0, min(1.0, 1.0 - distance))
