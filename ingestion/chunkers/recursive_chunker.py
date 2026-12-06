from config.settings import CHUNK_OVERLAP, CHUNK_SIZE

DEFAULT_SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " "]


def split_text(
    text: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    separators: list[str] | None = None,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    clean_text = text.strip()
    if not clean_text:
        return []

    split_units = _recursive_split(
        clean_text,
        chunk_size=chunk_size,
        separators=separators or DEFAULT_SEPARATORS,
    )
    return _merge_units(
        split_units,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def _recursive_split(
    text: str,
    *,
    chunk_size: int,
    separators: list[str],
) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        return _hard_split(text, chunk_size=chunk_size)

    separator = next((value for value in separators if value in text), None)
    if separator is None:
        return _hard_split(text, chunk_size=chunk_size)

    remaining_separators = separators[separators.index(separator) + 1 :]
    pieces = _split_and_keep_separator(text, separator)

    results: list[str] = []
    for piece in pieces:
        if not piece.strip():
            continue
        if len(piece) <= chunk_size:
            results.append(piece)
        else:
            results.extend(
                _recursive_split(
                    piece,
                    chunk_size=chunk_size,
                    separators=remaining_separators,
                )
            )

    return results


def _split_and_keep_separator(text: str, separator: str) -> list[str]:
    parts = text.split(separator)
    if len(parts) == 1:
        return [text]

    pieces: list[str] = []
    for index, part in enumerate(parts):
        if not part:
            continue
        if index == 0:
            if separator.startswith("\n"):
                pieces.append(part)
            else:
                pieces.append(f"{part}{separator}")
        elif separator.startswith("\n"):
            pieces.append(f"{separator}{part}")
        elif index < len(parts) - 1:
            pieces.append(f"{part}{separator}")
        else:
            pieces.append(part)

    return pieces


def _merge_units(
    units: list[str],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    chunks: list[str] = []
    current_units: list[str] = []
    current_length = 0

    for unit in units:
        unit_length = len(unit)
        if current_units and current_length + unit_length > chunk_size:
            chunks.append("".join(current_units).strip())
            current_units = _overlap_tail(current_units, chunk_overlap=chunk_overlap)
            current_length = sum(len(value) for value in current_units)
            if current_units and current_length + unit_length > chunk_size:
                current_units = []
                current_length = 0

        current_units.append(unit)
        current_length += unit_length

    if current_units:
        chunks.append("".join(current_units).strip())

    return [chunk for chunk in chunks if chunk]


def _overlap_tail(units: list[str], *, chunk_overlap: int) -> list[str]:
    if chunk_overlap == 0:
        return []

    tail: list[str] = []
    tail_length = 0
    for unit in reversed(units):
        unit_length = len(unit)
        if tail_length + unit_length > chunk_overlap:
            break
        tail.insert(0, unit)
        tail_length += unit_length

    return tail


def _hard_split(text: str, *, chunk_size: int) -> list[str]:
    return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]
