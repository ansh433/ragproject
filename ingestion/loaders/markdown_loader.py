from pathlib import Path

from config.settings import DEFAULT_COLLECTION_NAME
from core.enums import SourceType
from core.models import Metadata, SourceDocument

SUPPORTED_EXTENSIONS = {".md", ".txt"}


def load_markdown_or_text(
    path: str | Path,
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    metadata: Metadata | None = None,
) -> SourceDocument:
    file_path = Path(path).expanduser().resolve()
    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix}'. Expected one of: {supported}")

    text = file_path.read_text(encoding="utf-8")
    source_type = SourceType.MARKDOWN if suffix == ".md" else SourceType.TEXT
    file_metadata: Metadata = {
        "file_name": file_path.name,
        "file_extension": suffix,
    }
    file_metadata.update(metadata or {})

    return SourceDocument.from_text(
        source=str(file_path),
        text=text,
        collection_name=collection_name,
        source_type=source_type,
        title=file_path.stem,
        metadata=file_metadata,
    )
