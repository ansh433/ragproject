"""Build-or-reuse indexes keyed by RAGConfig.index_key().

Layout (all gitignored):
  data/processed/parsed/<parse_key>/<doc>.json   parsed pages, shared across chunk configs
  data/processed/<index_key>/chunks.jsonl        chunk set for this index
  data/processed/<index_key>/index_meta.json     counts + whether the vector index is complete
  data/indexes/chroma  (collection idx_<index_key>)  vectors
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from config.experiment import RAGConfig
from config.settings import PROCESSED_DATA_DIR
from core.models import DocumentChunk
from experiments import estimates
from experiments.corpus import PARSED_DIR, build_chunks, ensure_parsed, missing_parses, parse_cache_dir

EMBED_BATCH = 512
Log = Callable[[str], None]


@dataclass
class IndexPlan:
    index_key: str
    collection: str
    parse_status: str  # cached | parse
    chunk_status: str  # cached | build
    vector_status: str  # cached | build | partial | not-needed
    n_chunks: int
    chunks_exact: bool
    est_parse_s: float = 0.0
    est_embed_s: float = 0.0
    configs: list[str] = field(default_factory=list)

    @property
    def to_build(self) -> bool:
        return "build" in (self.chunk_status, self.vector_status) or self.vector_status == "partial"


@dataclass
class IndexHandle:
    chunks: list[DocumentChunk]
    collection: str
    meta: dict


class IndexCache:
    def __init__(
        self,
        *,
        factory,
        processed_dir: Path = PROCESSED_DATA_DIR,
        parsed_dir: Path = PARSED_DIR,
        pdfs: list[Path] | None = None,
        doc_info=None,
    ) -> None:
        self.factory = factory
        self.processed_dir = Path(processed_dir)
        self.parsed_dir = Path(parsed_dir)
        self._pdfs = pdfs
        self._doc_info = doc_info
        self._chunks_memo: tuple[str, list[DocumentChunk]] | None = None

    # ------------------------------------------------------------ paths

    def index_dir(self, config: RAGConfig) -> Path:
        return self.processed_dir / config.index_key()

    def _meta_path(self, config: RAGConfig) -> Path:
        return self.index_dir(config) / "index_meta.json"

    def read_meta(self, config: RAGConfig) -> dict:
        path = self._meta_path(config)
        return json.loads(path.read_text()) if path.exists() else {}

    def _write_meta(self, config: RAGConfig, meta: dict) -> None:
        self._meta_path(config).write_text(json.dumps(meta, indent=2))

    @property
    def pdfs(self) -> list[Path]:
        if self._pdfs is None:
            from eval.financebench import list_pdfs

            self._pdfs = list_pdfs()
        return self._pdfs

    # ------------------------------------------------------------ planning

    def plan(self, config: RAGConfig) -> IndexPlan:
        meta = self.read_meta(config)
        parse_missing = missing_parses(config.parse, self.pdfs, self.parsed_dir)
        corpus = estimates.CorpusStats.load(parse_cache_dir(config.parse, self.parsed_dir))
        if meta.get("chunks"):
            n_chunks, exact = int(meta["chunks"]), True
            mean_chars = float(meta.get("mean_chunk_chars", config.chunk.size * 0.85))
        else:
            n_chunks, mean_chars = estimates.estimate_chunks(config, corpus)
            exact = False

        if not config.needs_vector_index:
            vector_status = "not-needed"
        elif meta.get("vector_complete"):
            vector_status = "cached"
        elif meta.get("vector_count"):
            vector_status = "partial"
        else:
            vector_status = "build"

        remaining = n_chunks - int(meta.get("vector_count", 0))
        return IndexPlan(
            index_key=config.index_key(),
            collection=config.collection_name,
            parse_status="parse" if parse_missing else "cached",
            chunk_status="cached" if meta.get("chunks") else "build",
            vector_status=vector_status,
            n_chunks=n_chunks,
            chunks_exact=exact,
            est_parse_s=estimates.parse_seconds(config.parse.parser, corpus.pages) * len(parse_missing) / max(len(self.pdfs), 1),
            est_embed_s=estimates.embed_seconds(config, remaining, mean_chars) if vector_status in ("build", "partial") else 0.0,
        )

    # ------------------------------------------------------------ building

    def ensure(self, config: RAGConfig, *, log: Log = print) -> IndexHandle:
        ensure_parsed(config.parse, pdfs=self.pdfs, root=self.parsed_dir, log=log)
        self._ensure_corpus_stats(config)
        chunks = self._ensure_chunks(config, log=log)
        meta = self.read_meta(config)
        if config.needs_vector_index and not meta.get("vector_complete"):
            self._embed(config, chunks, log=log)
            meta = self.read_meta(config)
        return IndexHandle(chunks=chunks, collection=config.collection_name, meta=meta)

    def _ensure_corpus_stats(self, config: RAGConfig) -> None:
        cache = parse_cache_dir(config.parse, self.parsed_dir)
        path = cache / "corpus_stats.json"
        if path.exists():
            return
        pages = chars = 0
        for pdf in self.pdfs:
            data = json.loads((cache / f"{pdf.stem}.json").read_text())
            pages += len(data["pages"])
            chars += sum(len(page) for page in data["pages"])
        path.write_text(json.dumps({"documents": len(self.pdfs), "pages": pages, "chars": chars}))

    def _ensure_chunks(self, config: RAGConfig, *, log: Log) -> list[DocumentChunk]:
        key = config.index_key()
        if self._chunks_memo and self._chunks_memo[0] == key:
            return self._chunks_memo[1]

        directory = self.index_dir(config)
        chunks_path = directory / "chunks.jsonl"
        meta = self.read_meta(config)
        if chunks_path.exists() and meta.get("chunks"):
            log(f"reusing chunks {chunks_path}")
            with chunks_path.open(encoding="utf-8") as file:
                chunks = [DocumentChunk.model_validate_json(line) for line in file]
        else:
            log(f"chunking corpus for index {key} ({config.chunk.strategy}, size={config.chunk.size}, prefix={config.chunk.prefix})")
            started = time.time()
            chunks, stats = build_chunks(
                config,
                pdfs=self.pdfs,
                doc_info=self._doc_info,
                root=self.parsed_dir,
            )
            chunks = [chunk.model_copy(update={"collection_name": config.collection_name}) for chunk in chunks]
            directory.mkdir(parents=True, exist_ok=True)
            tmp = chunks_path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as file:
                for chunk in chunks:
                    file.write(chunk.model_dump_json() + "\n")
            tmp.replace(chunks_path)
            meta = {
                **meta,
                **stats,
                "index_key": key,
                "collection": config.collection_name,
                "config": {
                    "parse": config.parse.model_dump(mode="json"),
                    "chunk": config.chunk.model_dump(mode="json"),
                    "embed_model": config.embed.model,
                },
                "mean_chunk_chars": sum(len(chunk.contextual_text) for chunk in chunks) / max(len(chunks), 1),
                "chunk_seconds": round(time.time() - started, 1),
            }
            self._write_meta(config, meta)
            log(f"  {len(chunks)} chunks ({stats})")

        self._chunks_memo = (key, chunks)
        return chunks

    def _embed(self, config: RAGConfig, chunks: list[DocumentChunk], *, log: Log) -> None:
        store = self.factory.vector_store(config)
        collection = store._collection(config.collection_name)
        existing = set(collection.get(include=[])["ids"]) if collection.count() else set()
        todo = [chunk for chunk in chunks if chunk.chunk_id not in existing]
        log(f"embedding {len(todo)} chunks with {config.embed.model} into {config.collection_name} ({len(existing)} already present)")

        started = time.time()
        for start in range(0, len(todo), EMBED_BATCH):
            batch = todo[start : start + EMBED_BATCH]
            store.upsert_chunks(batch)
            done = start + len(batch)
            meta = self.read_meta(config)
            meta["vector_count"] = len(existing) + done
            self._write_meta(config, meta)
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0.0
            eta = (len(todo) - done) / rate if rate else 0.0
            log(f"  embedded {done}/{len(todo)}  {rate:.1f} chunks/s  eta {estimates.human_seconds(eta)}")

        meta = self.read_meta(config)
        meta["vector_count"] = collection.count()
        meta["vector_complete"] = meta["vector_count"] >= len(chunks)
        meta["embed_seconds"] = round(time.time() - started, 1)
        self._write_meta(config, meta)
