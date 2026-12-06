from hashlib import sha256


def _sha256(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def make_document_id(source: str) -> str:
    return _sha256(source.strip())


def make_content_hash(text: str) -> str:
    return _sha256(text)


def make_chunk_id(document_id: str, chunk_text: str) -> str:
    return _sha256(f"{document_id}\n{chunk_text}")
