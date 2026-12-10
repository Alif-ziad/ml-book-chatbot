"""Extract the book, render figure images, build chunks and the vector index.

Usage:  python scripts/build_index.py
(The API also builds the index on first start if it is missing or the PDF has changed.)
"""
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.retrieval import Retriever  # noqa: E402

t = time.time()
r = Retriever.build()
counts = collections.Counter(c.type for c in r.chunks)
missing = [c.label for c in r.chunks if c.type == "figure" and not c.extra.get("described")]
print(f"Built {len(r.chunks)} chunks {dict(counts)} in {time.time() - t:.1f}s -> {settings.processed_dir}")
if missing:
    print("Figures without a description in data/figure_descriptions.json:", ", ".join(missing))
