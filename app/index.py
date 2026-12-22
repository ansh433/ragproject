"""Filing index: one vector file per filing, built incrementally.

Every question is answered inside one company's filings for a year (see
eval.financebench.extract_scope / resolve_scope), so the search never needs the
whole collection at once: each filing's chunk vectors live in their own file,
are built the first time that filing is needed (or by `python -m app.ingest`),
and are rebuilt only when the PDF's content hash or the parse/chunk/embedding
settings change. A search ranks every chunk of the filings in scope.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from app.config import CHUNK, PARSE, QUERY_INSTRUCTION, Settings
from config.experiment import RAGConfig
from eval.financebench import DocInfo, list_pdfs, load_doc_info


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class FilingIndex:
    def __init__(self, settings: Settings, embedder: Embedder | None = None,
                 pdfs: list[Path] | None = None, doc_info: dict[str, DocInfo] | None = None):
        self.settings = settings
        self.config = RAGConfig().with_overrides({"parse": PARSE, "chunk": CHUNK})
        self.version = hashlib.sha256(json.dumps([PARSE, CHUNK, settings.embed_model], sort_keys=True).encode()).hexdigest()[:12]
        self.directory = settings.index_dir / self.version
        self.directory.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self.pdfs = {p.stem: p for p in (pdfs if pdfs is not None else list_pdfs())}
        self.doc_info = doc_info if doc_info is not None else load_doc_info()
        self._loaded: dict[str, tuple[np.ndarray, list[dict]]] = {}
        self._pages: dict[str, list[str]] = {}
        self._lock = threading.Lock()

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = SentenceEmbedder(self.settings.embed_model)
        return self._embedder

    # ------------------------------------------------------------ ingest

    def _paths(self, doc: str) -> tuple[Path, Path]:
        return self.directory / f"{doc}.npy", self.directory / f"{doc}.json"

    def is_indexed(self, doc: str) -> bool:
        vectors, meta = self._paths(doc)
        if not (vectors.exists() and meta.exists()):
            return False
        return json.loads(meta.read_text(encoding="utf-8")).get("pdf_sha256") == file_sha256(self.pdfs[doc])

    def ingest(self, docs: list[str], log: Callable[[str], None] = print) -> list[str]:
        """Index the filings that are new or changed; returns the ones it (re)built."""
        from experiments.corpus import build_chunks, ensure_parsed

        built = []
        for doc in docs:
            if doc not in self.pdfs:
                raise KeyError(f"no PDF for {doc}")
            with self._lock:
                if self.is_indexed(doc):
                    continue
                log(f"indexing {doc}")
                pdf = self.pdfs[doc]
                ensure_parsed(self.config.parse, pdfs=[pdf])
                chunks, _ = build_chunks(self.config, pdfs=[pdf], doc_info=self.doc_info)
                vectors = self.embedder.encode([c.contextual_text for c in chunks])
                records = [{"chunk_id": c.chunk_id, "doc_name": doc, "page_start": int(c.metadata["page_start"]),
                            "page_end": int(c.metadata["page_end"]), "text": c.text} for c in chunks]
                vec_path, meta_path = self._paths(doc)
                np.save(vec_path, vectors.astype(np.float32))
                meta_path.write_text(json.dumps({"pdf_sha256": file_sha256(pdf), "chunks": records}), encoding="utf-8")
                self._loaded.pop(doc, None)
                built.append(doc)
        return built

    # ------------------------------------------------------------ search

    def _load(self, doc: str) -> tuple[np.ndarray, list[dict]]:
        if doc not in self._loaded:
            vec_path, meta_path = self._paths(doc)
            self._loaded[doc] = (np.load(vec_path), json.loads(meta_path.read_text(encoding="utf-8"))["chunks"])
        return self._loaded[doc]

    def search(self, question: str, docs: list[str], k: int) -> list[dict]:
        """Every chunk of `docs`, ranked by cosine similarity to the question; the top k."""
        query = self.embedder.encode([QUERY_INSTRUCTION + question])[0]
        vectors, records = [], []
        for doc in docs:
            v, r = self._load(doc)
            vectors.append(v)
            records.extend(r)
        if not records:
            return []
        scores = np.concatenate(vectors) @ query
        order = np.argsort(-scores)[:k]
        return [{**records[i], "score": round(float(scores[i]), 5)} for i in order]

    def pages(self, doc: str) -> list[str]:
        if doc not in self._pages:
            from experiments.corpus import load_parsed

            self._pages[doc] = load_parsed(self.config.parse, doc).pages
        return self._pages[doc]
