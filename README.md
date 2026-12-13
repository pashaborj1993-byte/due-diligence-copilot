# AI Due Diligence Copilot

**A RAG system for M&A and credit due diligence.** Point it at a data room (annual reports, investor presentations, loan agreements, market studies) and it answers analyst questions and writes a structured risk and opportunity assessment in which every claim is backed by a cited source passage.

Built with hybrid search (BM25 + dense embeddings fused with Reciprocal Rank Fusion), multi-query expansion, reranking, and the Claude API with JSON-schema structured outputs. It runs fully offline too, so you can clone it and see it work in under a minute without an API key.

![Full assessment view](docs/screenshot-assessment.png)

## What it does

| Feature | How |
|---|---|
| **Hybrid retrieval** | BM25 catches exact terms ("3.25x", "change of control"); dense vectors catch paraphrases ("biggest client" → "largest customer"). Results are fused with Reciprocal Rank Fusion. |
| **Query expansion** | With Claude: three rewrites in data-room vocabulary. Offline: an analyst glossary ("litigation" → claim, provision, infringement). |
| **Reranking** | With Claude: a listwise LLM reranker scores every candidate 0–10 in one call. Offline: a deterministic coverage + phrase-match reranker. |
| **Source-backed answers** | Every answer and every risk/opportunity cites passage IDs like `annual_report_2025#3`. Click a citation in the UI to jump to the passage. |
| **Citation validation** | Citations that point outside the retrieved evidence are stripped, and any claim left without a valid source is dropped and counted. Hallucinated sources become visible, not hidden. |
| **DD checklist** | The assessment runs ten targeted searches (leverage & covenants, customer concentration, litigation, guidance, change of control…) so evidence comes from every document type. |
| **Computed checks** | A deterministic covenant-headroom check reads reported leverage from the annual report and the covenant ceiling from the loan agreement, then calculates how far EBITDA can fall before a breach. No LLM arithmetic. |
| **Metadata filters** | Restrict a question to `annual_report`, `loan_agreement`, `investor_presentation` or `market_report`. |

## Architecture

```mermaid
flowchart LR
    D[Data room<br/>.md .txt .pdf] --> C[Structure-aware chunking<br/>headings, intact tables,<br/>front-matter metadata]
    C --> B[BM25 index]
    C --> E[Dense embeddings]
    Q[Question] --> X[Query expansion]
    X --> B & E
    B --> F[Reciprocal Rank Fusion]
    E --> F
    F --> R[Reranker<br/>Claude or heuristic]
    R --> G[Claude: structured JSON<br/>answer or assessment]
    G --> V[Citation validator]
    C --> K[Covenant headroom check]
    V --> O[Report + UI]
    K --> O
```

## Quick start

```bash
git clone https://github.com/pashaborj1993-byte/due-diligence-copilot
cd due-diligence-copilot
pip install -e ".[dev]"

# Works immediately, no key needed (offline mode)
ddcopilot ask "How close is net leverage to the covenant limit?"
ddcopilot assess --out report.md
ddcopilot serve            # http://127.0.0.1:8000

# Analyst-grade answers with Claude
export ANTHROPIC_API_KEY=sk-ant-...
ddcopilot assess --company "Nordwerk Antriebstechnik GmbH"
```

Use your own documents with `--corpus path/to/folder`. Markdown front matter (`doc_type`, `period`, `company`) becomes filterable metadata; PDFs are read with `pypdf`.

Example output: [`examples/nordwerk-assessment-offline.md`](examples/nordwerk-assessment-offline.md)

```
$ ddcopilot ask "How close is net leverage to the covenant limit?"

... Net leverage (net debt / EBITDA) must not exceed 3.25x ... [facility_agreement_summary#2]
Net leverage (net debt / EBITDA) rose to 3.0x from 2.3x. [annual_report_2025#3] ...

retrieved (hybrid BM25 + dense -> RRF -> rerank):
  facility_agreement_summary#2               bm25#0 dense#0 rerank=0.7275
  annual_report_2025#3                       bm25#2 dense#1 rerank=0.6367
```

## Retrieval evaluation

`python eval/run_eval.py` scores each retrieval stage on 15 labelled analyst questions (`--k 1` for hit@1), many of them deliberately worded differently from the documents ("Is there any pending litigation?" when the filing says "patent infringement claim"). Results on the bundled corpus, offline components, k = 3:

| System | hit@1 | hit@3 | MRR@3 |
|---|---|---|---|
| BM25 only | 0.60 | 0.80 | 0.70 |
| Dense only (local LSA) | 0.73 | 0.87 | 0.80 |
| Hybrid (RRF) | 0.67 | 0.87 | 0.77 |
| Hybrid + rerank | 0.67 | 0.87 | 0.77 |
| **+ query expansion + rerank** | **0.93** | **1.00** | **0.97** |

Fusion alone does not beat the better single retriever on this small corpus; the big gain comes from query expansion feeding the reranker, which closes the vocabulary gaps BM25 and LSA both miss. Run `python eval/run_eval.py --claude` to measure the Claude reranker on the same set, or set `EMBEDDER=fastembed` (`pip install ".[neural]"`) to swap in a neural embedding model. The corpus is small, so treat these numbers as a regression check rather than a benchmark.

## How Claude is used

All calls go through [`ddcopilot/llm.py`](ddcopilot/llm.py) using the official `anthropic` SDK:

- Model `claude-opus-5-5` by default (override with `CLAUDE_MODEL`).
- **Structured outputs** (`output_config.format` with a JSON schema), so reports always parse; no regex over prose.
- **Effort per task:** `low` for query rewriting and reranking, `medium` for Q&A, `high` for the full assessment.
- **Server-side refusal fallbacks** enabled (`fallbacks: "default"`), plus explicit handling of `refusal`, `max_tokens`, rate-limit and connection errors. On any error the pipeline falls back to offline mode and says so in the response instead of failing.

## Project layout

```
ddcopilot/
  docs.py        loading + structure-aware chunking (tables never split)
  retrieval.py   BM25, LSA / FastEmbed embedders, hybrid index, RRF, rerankers
  llm.py         Claude client (structured outputs, fallbacks, error handling)
  pipeline.py    Copilot: expand → retrieve → rerank → generate → validate; covenant check
  web.py         FastAPI API + single-page UI
  cli.py         ddcopilot ask | assess | serve
data/nordwerk/   sample data room (fictional company)
eval/            labelled questions + retrieval evaluation
tests/           pytest suite (offline, includes a mocked-Claude test)
```

## API

| Endpoint | Body | Returns |
|---|---|---|
| `GET /api/health` | | mode, chunk count, embedder, reranker |
| `POST /api/ask` | `{"question": "...", "doc_types": ["loan_agreement"]}` | answer, citations, confidence, ranked sources with BM25/dense/rerank scores |
| `POST /api/assess` | `{"company": "..."}` | executive summary, key metrics, risks, opportunities, open questions, computed checks, Markdown |

## Notes

- **Sample data is fictional.** Nordwerk Antriebstechnik GmbH, its customers and all figures were invented for this demo.
- Not investment advice. The tool supports an analyst; it does not replace one.
- The in-memory index rebuilds in milliseconds for a data room of this size. For thousands of documents, swap `HybridIndex` for a vector database with sparse + dense support (Qdrant, Weaviate, OpenSearch); the pipeline only depends on `search()` returning ranked hits.

## License

MIT
