"""Index filings ahead of time (otherwise each filing is indexed the first time a question needs it).

  uv run python -m app.ingest --company 3M --year 2022
  uv run python -m app.ingest --doc BOEING_2022_10K
  uv run python -m app.ingest --all            # every filing (hours on CPU)

Already indexed filings whose PDF has not changed are skipped.
"""

from __future__ import annotations

import argparse

from app.config import get_settings
from app.index import FilingIndex


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company")
    parser.add_argument("--year", type=int)
    parser.add_argument("--doc", action="append", default=[])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    index = FilingIndex(get_settings())
    docs = list(args.doc)
    if args.all:
        docs = sorted(index.pdfs)
    elif args.company:
        docs += sorted(d for d, info in index.doc_info.items() if info.company == args.company
                       and args.year in (None, info.year) and d in index.pdfs)
    if not docs:
        parser.error("nothing selected: give --company [--year], --doc or --all")
    built = index.ingest(docs)
    print(f"{len(built)} filing(s) indexed, {len(docs) - len(built)} already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
