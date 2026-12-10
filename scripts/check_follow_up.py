"""Call the follow-up for "No" answers live, with the real model, and save what happens.

In normal use the follow-up only runs when the model's first reply says "No", cites a table and
leaves `true_instead` empty, which Gemini rarely does. This script gives the follow-up such a first
answer directly, so its live behaviour can be checked: what the model replies, and whether that
sentence passes the support checks and is added to the answer.

Run (uses LLM_PROVIDER from .env or the environment):
    python scripts/check_follow_up.py --out follow_up_live_gemini
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import rag  # noqa: E402
from app.config import settings  # noqa: E402
from app.retrieval import Retriever  # noqa: E402

CASES = [  # question, a first answer without the alternative, the table it cites
    ("Does ridge regression set weights to exactly zero?",
     "No, ridge regression does not set weights exactly to zero.", "Table 3.5.1"),
    ("Does ridge regression set weights to exactly zero?",
     "No, ridge regression does not set weights exactly to zero.", "Table 3.5.1"),
    ("Does ridge regression set weights to exactly zero?",
     "No, ridge regression does not set weights exactly to zero.", "Table 3.5.1"),
    ("Does lasso have a direct formula?", "No, lasso has no direct formula.", "Table 3.5.1"),
    ("Does ordinary least squares handle correlated features well?",
     "No, ordinary least squares handles correlated features poorly.", "Table 3.5.1"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="follow_up_live")
    ap.add_argument("--pause", type=float, default=3.0)
    args = ap.parse_args()

    retriever = Retriever.load_or_build()
    rows = []
    for question, answer, label in CASES:
        hits = retriever.search(question, settings.top_k)
        n = next(i for i, h in enumerate(hits, 1) if h.chunk.label == label)
        alt, usage = rag._ask_alternative(rag.build_user_prompt(question, hits), answer)
        final = rag._build_answer(rag.Reply(in_book=True, answer=answer, true_instead=alt, used=[n]), hits)
        rows.append({"question": question, "first_answer": answer, "follow_up_reply": alt,
                     "added": final["answer"] != answer, "final_answer": final["answer"],
                     "provider": usage.get("provider"), "model": usage.get("model")})
        print(f"{question}\n  follow-up: {alt!r}\n  added: {rows[-1]['added']}\n")
        time.sleep(args.pause)

    out = ROOT / "tests" / f"{args.out}.json"
    out.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    print(f"{sum(r['added'] for r in rows)} of {len(rows)} follow-ups added -> {out}")


if __name__ == "__main__":
    main()
