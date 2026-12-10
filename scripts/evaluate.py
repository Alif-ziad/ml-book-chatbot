"""Run every question in tests/questions.json through the chatbot and score the results.

Automatic scoring (a first filter; TEST_REPORT.md uses the manual review, see below):
- answer:  for book questions, every group in "must_include" must have at least one of its phrases
           in the answer, and no phrase in "must_not_include" may appear (this catches answers such as
           "It is false that k-NN and kernel SVM are slow"). For not-in-book questions the answer must
           be "I don't know" with no sources.
- source:  at least one returned source must match one entry of "sources" in questions.json, with
           the page and the label on the SAME source entry (a label of "" or no label = any label).

Manual review: tests/<out>_manual.json, written by a person after reading every answer
({"C2": {"ok": false, "note": "..."}, ...}). It is shown in its own column and never mixed with
the automatic scores.

Usage:  python scripts/evaluate.py --out results_x            (needs an LLM key in .env)
        python scripts/evaluate.py --via-http http://127.0.0.1:8000 --out results_x
        python scripts/evaluate.py --only C2,C3 --repeat 5 --out repeats_x   (every attempt is kept)
        python scripts/evaluate.py --rescore --out results_x  (score saved answers again)
        python scripts/evaluate.py --resume --out results_x   (ask again only what failed with an HTTP/quota error)

Results are saved after every question. A free-quota error stops the run (the rest would fail the same way).
"""
import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("‐", "-"), ("‑", "-"), ("−", "-"), ("–", "-"), ("’", "'"), (" ", " "), (" ", " ")):
        s = s.replace(a, b)
    return " ".join(s.lower().split())


def expected_sources(q: dict) -> list[dict]:
    if q.get("sources"):
        return q["sources"]
    return [{"page": p, "label": q.get("label", "")} for p in q.get("pages", [])]


def source_matches(src: dict, exp: dict) -> bool:
    return src.get("page") == exp["page"] and (not exp.get("label") or src.get("label") == exp["label"])


def score(q: dict, res: dict) -> dict:
    answer, sources = res.get("answer", ""), res.get("sources", [])
    idk = answer.lower().startswith("i don't know") and not sources
    if not q["in_book"]:
        return {"answer_ok": idk, "source_ok": not sources}
    a = norm(answer)
    answer_ok = (not idk
                 and all(any(norm(alt) in a for alt in group) for group in q.get("must_include", []))
                 and not any(norm(bad) in a for bad in q.get("must_not_include", [])))
    source_ok = any(source_matches(s, e) for s in sources for e in expected_sources(q))
    return {"answer_ok": answer_ok, "source_ok": source_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--via-http", default="")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    ap.add_argument("--repeat", type=int, default=1, help="ask each question this many times (all attempts are kept)")
    ap.add_argument("--rescore", action="store_true", help="re-score tests/<out>.json without calling the model")
    ap.add_argument("--resume", action="store_true", help="keep saved answers; ask again those that were service errors")
    ap.add_argument("--out", default="results", help="name of the output files in tests/ (results.md, results.json)")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between questions (free-tier rate limits)")
    args = ap.parse_args()

    questions = json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8"))
    if args.only:
        keep = args.only.split(",")
        questions = [q for k in keep for q in questions if q["id"] == k]

    if args.rescore:  # score saved answers again (after changing questions.json), without calling the model
        saved = json.loads((ROOT / "tests" / f"{args.out}.json").read_text(encoding="utf-8"))
        by_id = {q["id"]: q for q in questions}
        rows = [{**by_id[r["id"]], "attempt": r.get("attempt", 1), "result": r["result"],
                 **score(by_id[r["id"]], r["result"]), "seconds": r["seconds"]} for r in saved if r["id"] in by_id]
        write_reports(rows, args.out)
        return

    if args.via_http:
        import httpx

        def ask(text):
            r = httpx.post(args.via_http.rstrip("/") + "/ask", json={"question": text}, timeout=180)
            return r.json() if r.status_code == 200 else {"answer": f"HTTP {r.status_code}: {r.text}", "sources": []}
    else:
        from app.rag import answer_question
        from app.retrieval import Retriever
        retriever = Retriever.load_or_build()

        def ask(text):
            return answer_question(text, retriever)

    def service_error(res):
        return res.get("answer", "").startswith(("HTTP 5", "ERROR:"))

    saved = {}
    out_json = ROOT / "tests" / f"{args.out}.json"
    if args.resume and out_json.exists():
        saved = {(r["id"], r.get("attempt", 1)): r for r in json.loads(out_json.read_text(encoding="utf-8"))
                 if not service_error(r["result"])}

    rows = []
    stop = False
    for q in questions:
        for attempt in range(1, args.repeat + 1):
            if (q["id"], attempt) in saved:
                rows.append({**saved[(q["id"], attempt)], **{k: v for k, v in q.items()}})
                continue
            if stop:
                continue
            t = time.perf_counter()
            try:
                res = ask(q["question"])
            except Exception as e:  # noqa: BLE001
                res = {"answer": f"ERROR: {e}", "sources": []}
            secs = round(time.perf_counter() - t, 2)
            s = score(q, res)
            rows.append({**q, "attempt": attempt, "result": res, **s, "seconds": secs})
            mark = "ok " if s["answer_ok"] and s["source_ok"] else "XX "
            print(f"{mark}{q['id']:3} #{attempt} answer={'ok' if s['answer_ok'] else 'WRONG'} "
                  f"source={'ok' if s['source_ok'] else 'WRONG'} {secs:5.1f}s | {res['answer'][:110]!r}", flush=True)
            write_reports(rows, args.out, quiet=True)
            if "quota" in res["answer"]:
                print("Free quota used up: stopping. Run again later with --resume.")
                stop = True
                continue
            time.sleep(args.pause)

    write_reports(rows, args.out)


def write_reports(rows, out, quiet=False):
    (ROOT / "tests" / f"{out}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    manual_p = ROOT / "tests" / f"{out}_manual.json"
    manual = json.loads(manual_p.read_text(encoding="utf-8")) if manual_p.exists() else {}
    repeated = any(r.get("attempt", 1) > 1 for r in rows)

    def man(r):
        m = manual.get(f"{r['id']}#{r.get('attempt', 1)}") or (manual.get(r["id"]) if not repeated else None)
        return "-" if not m else ("yes" if m.get("ok") else "NO") + (f" ({m['note']})" if m.get("note") else "")

    cats = ["text", "table", "figure", "calculation", "not_in_book"]
    lines = ["| Category | Questions | Auto: answer | Auto: source | Manual: answer correct |", "|---|---|---|---|---|"]
    for c in cats:
        rs = [r for r in rows if r["category"] == c]
        if rs:
            m = [man(r) for r in rs]
            lines.append(f"| {c} | {len(rs)} | {sum(r['answer_ok'] for r in rs)} | {sum(r['source_ok'] for r in rs)} | "
                         f"{sum(x.startswith('yes') for x in m) if manual else '-'} |")
    m_all = [man(r) for r in rows]
    lines.append(f"| **all** | {len(rows)} | {sum(r['answer_ok'] for r in rows)} | {sum(r['source_ok'] for r in rows)} | "
                 f"{sum(x.startswith('yes') for x in m_all) if manual else '-'} |")
    lines += ["", "| ID | Try | Type | Question | Answer (shortened) | Sources | Auto: answer | Auto: source | Manual |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        src = "; ".join(f"{s.get('label') or s['type']} p{s['page']}" for s in r["result"].get("sources", [])) or "-"
        ans = r["result"]["answer"].replace("\n", " ").replace("|", "/")
        ans = ans if len(ans) < 220 else ans[:217] + "..."
        lines.append(f"| {r['id']} | {r.get('attempt', 1)} | {r['category']} | {r['question']} | {ans} | {src} | "
                     f"{'yes' if r['answer_ok'] else 'NO'} | {'yes' if r['source_ok'] else 'NO'} | {man(r)} |")
    (ROOT / "tests" / f"{out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok = sum(r["answer_ok"] and r["source_ok"] for r in rows)
    if not quiet:
        print(f"\n{ok}/{len(rows)} pass the automatic check. Wrote tests/{out}.md and tests/{out}.json")


if __name__ == "__main__":
    main()
