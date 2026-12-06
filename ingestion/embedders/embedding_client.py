from typing import Protocol

from config.settings import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_NORMALIZE,
    EMBEDDING_QUERY_INSTRUCTION,
)


class EmbeddingClient(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class SentenceTransformerEmbeddingClient:
    def __init__(
        self,
        *,
        model_name: str = EMBEDDING_MODEL,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        normalize_embeddings: bool = EMBEDDING_NORMALIZE,
        query_instruction: str = EMBEDDING_QUERY_INSTRUCTION,
        device: str | None = None,
        model: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.query_instruction = query_instruction
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _to_float_vectors(vectors.tolist())

    def embed_query(self, text: str) -> list[float]:
        query_text = f"{self.query_instruction}{text}" if self.query_instruction else text
        vectors = self.embed_documents([query_text])
        return vectors[0]


def _to_float_vectors(vectors: list[list[float]]) -> list[list[float]]:
    return [[float(value) for value in vector] for vector in vectors]
