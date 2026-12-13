"""Command line interface: `ddcopilot ask "..."`, `ddcopilot assess`, `ddcopilot serve`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "nordwerk"


def main(argv=None):
    p = argparse.ArgumentParser(prog="ddcopilot", description="AI Due Diligence Copilot")
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="folder of .md/.txt/.pdf files")
    p.add_argument("--offline", action="store_true", help="never call the Claude API")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer one question with citations")
    a.add_argument("question")
    a.add_argument("--doc-type", action="append", help="filter: annual_report, loan_agreement, ...")
    a.add_argument("--json", action="store_true")
    s = sub.add_parser("assess", help="generate a full risk/opportunity assessment")
    s.add_argument("--company", default="Nordwerk Antriebstechnik GmbH")
    s.add_argument("--out", type=Path, help="write the Markdown report here")
    s.add_argument("--json", action="store_true")
    srv = sub.add_parser("serve", help="start the web UI")
    srv.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "serve":
        import os

        import uvicorn

        os.environ["DD_CORPUS"] = str(args.corpus)
        if args.offline:
            os.environ["OFFLINE"] = "1"
        uvicorn.run("ddcopilot.web:app", host="127.0.0.1", port=args.port)
        return

    from .pipeline import Copilot, to_markdown

    cp = Copilot(args.corpus, offline=args.offline)
    if args.cmd == "ask":
        res = cp.ask(args.question, doc_types=args.doc_type)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        print(f"\n{res['answer']}\n\nconfidence: {res['confidence']}   mode: {res['mode']}\n")
        print("retrieved (hybrid BM25 + dense -> RRF -> rerank):")
        for h in res["sources"]:
            print(f"  {h['id']:<42} bm25#{h['bm25_rank']} dense#{h['dense_rank']} rerank={h['rerank']}")
    else:
        rep = cp.assess(args.company)
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return
        md = to_markdown(rep, args.company)
        if args.out:
            args.out.write_text(md, encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            print(md)


if __name__ == "__main__":
    main()
