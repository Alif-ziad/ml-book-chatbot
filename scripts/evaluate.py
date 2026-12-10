"""Run every question in tests/questions.json through the chatbot and score the results.

Scoring (automatic, then checked by hand for TEST_REPORT.md):
- answer:  for book questions, every group in "must_include" must have at least one of its phrases
           in the answer (case-insensitive); for not-in-book questions the answer must be
           "I don't know" with no sources.
- source:  at least one returned source is on one of the expected pages (and has the expected
           table/figure label when one is given).

Usage:  python scripts/evaluate.py            (needs an LLM key in .env)
        python scripts/evaluate.py --via-http http://127.0.0.1:8000   (test a running server)
Writes tests/results.json and tests/results.md.
"""
import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("\u2010", "-"), ("\u2011", "-"), ("−", "-"), ("–", "-"), ("’", "'"), ("\u202f", " "), ("\u00a0", " ")):
        s = s.replace(a, b)
    return " ".join(s.lower().split())


def score(q: dict, res: dict) -> dict:
    answer, sources = res.get("answer", ""), res.get("sources", [])
    idk = answer.lower().startswith("i don't know") and not sources
    if not q["in_book"]:
        return {"answer_ok": idk, "source_ok": not sources}
    a = norm(answer)
    answer_ok = not idk and all(any(norm(alt) in a for alt in group) for group in q.get("must_include", []))
    pages_ok = any(s["page"] in q.get("pages", []) for s in sources)
    label_ok = ("label" not in q) or any(s.get("label") == q["label"] for s in sources)
    return {"answer_ok": answer_ok, "source_ok": pages_ok and label_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--via-http", default="")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    ap.add_argument("--rescore", action="store_true", help="re-score tests/<out>.json without calling the model")
    ap.add_argument("--out", default="results", help="name of the output files in tests/ (results.md, results.json)")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between questions (free-tier rate limits)")
    args = ap.parse_args()

    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    if args.only:
        keep = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in keep]

    if args.rescore:  # score saved answers again (after changing questions.json), without calling the model
        saved = {r["id"]: r for r in json.loads((ROOT / "tests" / f"{args.out}.json").read_text(encoding="utf-8"))}
        rows = []
        for q in questions:
            r = saved[q["id"]]
            rows.append({**q, "result": r["result"], **score(q, r["result"]), "seconds": r["seconds"]})
        write_reports(rows, args.out)
        return

    if args.via_http:
        import httpx

        def ask(text):
            r = httpx.post(args.via_http.rstrip("/") + "/ask", json={"question": text}, timeout=120)
            return r.json() if r.status_code == 200 else {"answer": f"HTTP {r.status_code}: {r.text}", "sources": []}
    else:
        from app.rag import answer_question
        from app.retrieval import Retriever
        retriever = Retriever.load_or_build()

        def ask(text):
            return answer_question(text, retriever)

    rows = []
    for q in questions:
        t = time.perf_counter()
        try:
            res = ask(q["question"])
        except Exception as e:  # noqa: BLE001
            res = {"answer": f"ERROR: {e}", "sources": []}
        secs = round(time.perf_counter() - t, 2)
        s = score(q, res)
        rows.append({**q, "result": res, **s, "seconds": secs})
        mark = "ok " if s["answer_ok"] and s["source_ok"] else "XX "
        print(f"{mark}{q['id']:3} answer={'ok' if s['answer_ok'] else 'WRONG'} source={'ok' if s['source_ok'] else 'WRONG'} "
              f"{secs:5.1f}s | {res['answer'][:110]!r}")
        time.sleep(args.pause)

    write_reports(rows, args.out)

def write_reports(rows, out):
    (ROOT / "tests" / f"{out}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    cats = ["text", "table", "figure", "calculation", "not_in_book"]
    lines = ["| Category | Questions | Answer correct | Source correct |", "|---|---|---|---|"]
    for c in cats:
        rs = [r for r in rows if r["category"] == c]
        if rs:
            lines.append(f"| {c} | {len(rs)} | {sum(r['answer_ok'] for r in rs)} | {sum(r['source_ok'] for r in rs)} |")
    lines.append(f"| **all** | {len(rows)} | {sum(r['answer_ok'] for r in rows)} | {sum(r['source_ok'] for r in rows)} |")
    lines += ["", "| ID | Type | Question | Answer (shortened) | Sources | Answer ok | Source ok |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        src = "; ".join(f"{s.get('label') or s['type']} p{s['page']}" for s in r["result"].get("sources", [])) or "-"
        ans = r["result"]["answer"].replace("\n", " ").replace("|", "/")
        ans = ans if len(ans) < 220 else ans[:217] + "..."
        lines.append(f"| {r['id']} | {r['category']} | {r['question']} | {ans} | {src} | "
                     f"{'yes' if r['answer_ok'] else 'NO'} | {'yes' if r['source_ok'] else 'NO'} |")
    (ROOT / "tests" / f"{out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok = sum(r["answer_ok"] and r["source_ok"] for r in rows)
    print(f"\n{ok}/{len(rows)} fully correct. Wrote tests/{out}.md and tests/{out}.json")



if __name__ == "__main__":
    main()
