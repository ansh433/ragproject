"""RAGConfig -> retrieval components. Heavy models are memoized by name."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

from config.experiment import RAGConfig
from config.settings import CHROMA_INDEX_DIR
from core.models import DocumentChunk, MetadataValue, RetrievalCandidate
from ingestion.embedders.embedding_client import EmbeddingClient, SentenceTransformerEmbeddingClient
from retrieval.bm25 import BM25Retriever
from retrieval.hybrid import HybridRetriever
from retrieval.pipeline import RetrievalPipeline
from retrieval.reranker import CandidateReranker, CrossEncoderReranker, RerankerClient

Where = dict[str, MetadataValue] | None


# ------------------------------------------------------------ model memo


def runtime_info() -> dict[str, object]:
    """Device and precision the models run with (logged in env.json).

    On a CUDA GPU the models run in fp16 unless RAG_FP16=0. Precision is a
    runtime setting, not part of RAGConfig: it changes scores only in the last
    digits and must not change config hashes across machines.
    """
    try:
        import torch

        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else None
    except ImportError:  # pragma: no cover
        cuda, name = False, None
    fp16 = cuda and os.environ.get("RAG_FP16", "1") != "0"
    return {"device": "cuda" if cuda else "cpu", "gpu": name, "fp16": fp16}


@lru_cache(maxsize=4)
def load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    if runtime_info()["fp16"]:
        model = model.half()
    return model


@lru_cache(maxsize=2)
def load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    if runtime_info()["fp16"]:
        model.model.half()
    return model


@lru_cache(maxsize=2)
def chroma_client(index_dir: str):
    from chromadb import PersistentClient
    from chromadb.config import Settings

    return PersistentClient(path=index_dir, settings=Settings(anonymized_telemetry=False))


# ------------------------------------------------------------ retrievers


class _VectorAdapter:
    def __init__(self, store, top_k: int) -> None:
        self.store = store
        self.top_k = top_k

    def query(self, query: str, *, collection_name: str, where: Where = None) -> list[RetrievalCandidate]:
        return self.store.query(query, collection_name=collection_name, top_k=self.top_k, where=where)


class _BM25Adapter:
    def __init__(self, bm25: BM25Retriever, top_k: int) -> None:
        self.bm25 = bm25
        self.top_k = top_k

    def query(self, query: str, *, collection_name: str, where: Where = None) -> list[RetrievalCandidate]:
        # BM25 holds only this index's chunks, so the collection filter is unnecessary.
        return self.bm25.query(query, top_k=self.top_k, where=where)


class _HybridAdapter:
    def __init__(self, hybrid: HybridRetriever, top_k: int) -> None:
        self.hybrid = hybrid
        self.top_k = top_k

    def query(self, query: str, *, collection_name: str, where: Where = None) -> list[RetrievalCandidate]:
        return self.hybrid.query(
            query,
            collection_name=collection_name,
            vector_top_k=self.top_k,
            bm25_top_k=self.top_k,
            hybrid_top_k=self.top_k,
            where=where,
        )


@dataclass
class Components:
    pipeline: RetrievalPipeline
    collection_name: str
    rerank_all_top_k: int


class ComponentFactory:
    """Builds components for a config. Override the loaders in tests with fakes."""

    def __init__(
        self,
        *,
        index_dir: str | Path = CHROMA_INDEX_DIR,
        embedder_loader: Callable[[str], object] = load_sentence_transformer,
        reranker_loader: Callable[[str], object] = load_cross_encoder,
        vector_store_builder: Callable[[EmbeddingClient], object] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.embedder_loader = embedder_loader
        self.reranker_loader = reranker_loader
        self.vector_store_builder = vector_store_builder
        self._bm25: dict[str, BM25Retriever] = {}

    def embedding_client(self, config: RAGConfig) -> EmbeddingClient:
        return SentenceTransformerEmbeddingClient(
            model_name=config.embed.model,
            batch_size=config.embed.batch_size,
            normalize_embeddings=config.embed.normalize,
            query_instruction=config.embed.instruction_text,
            model=self.embedder_loader(config.embed.model),
        )

    def vector_store(self, config: RAGConfig):
        client = self.embedding_client(config)
        if self.vector_store_builder is not None:
            return self.vector_store_builder(client)
        from retrieval.vector_store import ChromaVectorStore

        return ChromaVectorStore(
            index_dir=self.index_dir,
            embedding_client=client,
            client=chroma_client(str(self.index_dir)),
        )

    def bm25(self, config: RAGConfig, chunks: list[DocumentChunk]) -> BM25Retriever:
        key = config.chunk_key()
        if key not in self._bm25:
            self._bm25.clear()  # one BM25 index in memory at a time
            self._bm25[key] = BM25Retriever(chunks)
        return self._bm25[key]

    def reranker(self, config: RAGConfig) -> CandidateReranker | None:
        if not config.rerank.model:
            return None
        client: RerankerClient = CrossEncoderReranker(
            model_name=config.rerank.model,
            batch_size=config.rerank.batch_size,
            model=self.reranker_loader(config.rerank.model),
        )
        return CandidateReranker(client=client)

    def build(self, config: RAGConfig, chunks: list[DocumentChunk]) -> Components:
        k = config.retrieve.candidates_k
        mode = config.retrieve.mode
        if mode == "vector":
            retriever = _VectorAdapter(self.vector_store(config), k)
        elif mode == "bm25":
            retriever = _BM25Adapter(self.bm25(config, chunks), k)
        elif mode == "hybrid":
            retriever = _HybridAdapter(
                HybridRetriever(
                    vector_retriever=self.vector_store(config),
                    keyword_retriever=self.bm25(config, chunks),
                    rrf_k=config.retrieve.rrf_k,
                ),
                k,
            )
        else:  # pragma: no cover - guarded by the config Literal
            raise ValueError(mode)

        return Components(
            pipeline=RetrievalPipeline(retriever=retriever, reranker=self.reranker(config)),
            collection_name=config.collection_name,
            rerank_all_top_k=k,
        )
