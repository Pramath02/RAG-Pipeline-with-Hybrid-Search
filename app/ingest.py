"""Index every supported file in a folder: python -m app.ingest data/sample_docs"""

import sys
from pathlib import Path

from app.config import get_settings
from app.ingestion.parser import UnreadableFileError, UnsupportedFileError
from app.pipeline import RagPipeline


def main() -> int:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print("Usage: python -m app.ingest <folder>", file=sys.stderr)
        return 2
    pipeline, failures = RagPipeline(get_settings()), 0
    try:
        for path in sorted(p for p in Path(sys.argv[1]).rglob("*") if p.is_file()):
            if path.name.startswith("."):
                continue
            try:
                result = pipeline.ingest(path.name, path.read_bytes())
                print(f"{result.status:<10} {result.source} ({result.chunks} chunks)")
            except (UnsupportedFileError, UnreadableFileError) as exc:
                failures += 1
                print(f"skipped    {path.name}: {exc}", file=sys.stderr)
    finally:
        pipeline.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
