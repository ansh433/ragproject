from core.models import Metadata, SourceDocument


def build_chunk_metadata(
    *,
    document: SourceDocument,
    chunk_index: int,
) -> Metadata:
    metadata: Metadata = {
        **document.metadata,
        "document_id": document.document_id,
        "collection_name": document.collection_name,
        "source": document.source,
        "source_type": document.source_type.value,
        "chunk_index": chunk_index,
        "content_hash": document.content_hash,
    }
    if document.title is not None:
        metadata["title"] = document.title

    return metadata


def add_section_metadata(
    metadata: Metadata,
    *,
    section_path: str | None,
) -> Metadata:
    if section_path is None:
        return {**metadata}

    return {
        **metadata,
        "section_path": section_path,
        "section": section_path.split(" > ")[-1],
    }
