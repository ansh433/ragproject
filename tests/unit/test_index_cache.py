import json
from pathlib import Path

from config.experiment import RAGConfig
from eval.financebench import DocInfo
from experiments.corpus import parse_cache_dir
from experiments.index_cache import IndexCache


class FakeCollection:
    def __init__(self) -> None:
        self.ids: list[str] = []

    def count(self) -> int:
        return len(self.ids)

    def get(self, include=None):
        return {"ids": list(self.ids)}


class FakeStore:
    collections: dict[str, FakeCollection] = {}

    def __init__(self, fail_after: int | None = None) -> None:
        self.fail_after = fail_after
        self.upserted = 0

    def _collection(self, name: str) -> FakeCollection:
        return self.collections.setdefault(name, FakeCollection())

    def upsert_chunks(self, chunks) -> None:
        if self.fail_after is not None and self.upserted >= self.fail_after:
            raise RuntimeError("boom")
        for chunk in chunks:
            self._collection(chunk.collection_name).ids.append(chunk.chunk_id)
        self.upserted += len(chunks)


class FakeFactory:
    def __init__(self, store: FakeStore) -> None:
        self.store = store

    def vector_store(self, config):
        return self.store


def _setup(tmp_path: Path, config: RAGConfig, pages_per_doc: int = 3):
    pdfs = [tmp_path / "pdfs" / f"DOC{i}_2020_10K.pdf" for i in range(2)]
    parsed = tmp_path / "parsed"
    cache = parse_cache_dir(config.parse, parsed)
    cache.mkdir(parents=True)
    for pdf in pdfs:
        pages = [f"{pdf.stem} page {p} " + "word " * 100 for p in range(pages_per_doc)]
        (cache / f"{pdf.stem}.json").write_text(json.dumps(
            {"doc_name": pdf.stem, "pages": pages, "parser": "pypdf", "fallback_used": False, "errors": []}))
    info = {pdf.stem: DocInfo(pdf.stem, pdf.stem[:4], "10k", 2020) for pdf in pdfs}
    return pdfs, parsed, info


def test_build_then_reuse_and_namespacing(tmp_path: Path) -> None:
    FakeStore.collections = {}
    config = RAGConfig().with_overrides({"chunk.strategy": "page"})
    pdfs, parsed, info = _setup(tmp_path, config)
    store = FakeStore()
    cache = IndexCache(factory=FakeFactory(store), processed_dir=tmp_path / "processed", parsed_dir=parsed, pdfs=pdfs, doc_info=info)

    plan = cache.plan(config)
    assert plan.chunk_status == "build" and plan.vector_status == "build"

    handle = cache.ensure(config, log=lambda *_: None)
    assert len(handle.chunks) == 6
    assert handle.meta["vector_complete"] and handle.meta["chunks"] == 6
    assert (tmp_path / "processed" / config.index_key() / "chunks.jsonl").exists()
    assert set(FakeStore.collections) == {config.collection_name}
    assert all(chunk.collection_name == config.collection_name for chunk in handle.chunks)

    plan = cache.plan(config)
    assert (plan.chunk_status, plan.vector_status, plan.n_chunks, plan.chunks_exact) == ("cached", "cached", 6, True)

    fresh = IndexCache(factory=FakeFactory(FakeStore()), processed_dir=tmp_path / "processed", parsed_dir=parsed, pdfs=pdfs, doc_info=info)
    fresh.ensure(config, log=lambda *_: None)
    assert len(FakeStore.collections[config.collection_name].ids) == 6  # nothing re-embedded

    other = config.with_overrides({"embed.model": "BAAI/bge-small-en-v1.5"})
    cache.ensure(other, log=lambda *_: None)
    assert other.collection_name in FakeStore.collections and other.index_key() != config.index_key()


def test_bm25_only_config_needs_no_vectors(tmp_path: Path) -> None:
    FakeStore.collections = {}
    config = RAGConfig().with_overrides({"chunk.strategy": "page", "retrieve.mode": "bm25"})
    pdfs, parsed, info = _setup(tmp_path, config)
    cache = IndexCache(factory=FakeFactory(FakeStore()), processed_dir=tmp_path / "processed", parsed_dir=parsed, pdfs=pdfs, doc_info=info)
    assert cache.plan(config).vector_status == "not-needed"
    cache.ensure(config, log=lambda *_: None)
    assert FakeStore.collections == {}


def test_partial_embedding_resumes(tmp_path: Path, monkeypatch) -> None:
    FakeStore.collections = {}
    monkeypatch.setattr("experiments.index_cache.EMBED_BATCH", 2)
    config = RAGConfig().with_overrides({"chunk.strategy": "page"})
    pdfs, parsed, info = _setup(tmp_path, config)
    kwargs = {"processed_dir": tmp_path / "processed", "parsed_dir": parsed, "pdfs": pdfs, "doc_info": info}
    crashing = IndexCache(factory=FakeFactory(FakeStore(fail_after=2)), **kwargs)
    try:
        crashing.ensure(config, log=lambda *_: None)
    except RuntimeError:
        pass
    assert IndexCache(factory=None, **kwargs).plan(config).vector_status == "partial"

    IndexCache(factory=FakeFactory(FakeStore()), **kwargs).ensure(config, log=lambda *_: None)
    ids = FakeStore.collections[config.collection_name].ids
    assert len(ids) == 6 and len(set(ids)) == 6
