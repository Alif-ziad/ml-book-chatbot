"""Print what the extractor finds on each page (the task's tip: look at extraction before building the rest).

Usage:  python scripts/show_extraction.py            # every block, short
        python scripts/show_extraction.py 18 33      # full text of the blocks on PDF pages 18 and 33
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from app.config import settings  # noqa: E402
from app.extract import parse_document  # noqa: E402

blocks = parse_document(settings.book_path, settings.figures_dir)
pages = {int(a) for a in sys.argv[1:]}
for b in blocks:
    if pages and b.page not in pages:
        continue
    head = f"p{b.page:>2} {b.type:7} {b.label:16} [{b.section[:40]}]"
    body = b.text if pages else b.text[:110].replace("\n", " | ")
    print(head, "::", body)
    if pages and b.type == "figure":
        print("        words inside:", b.extra.get("figure_text"))
print(f"\n{len(blocks)} blocks:", {t: sum(1 for b in blocks if b.type == t) for t in ("text", "table", "figure", "formula")})
