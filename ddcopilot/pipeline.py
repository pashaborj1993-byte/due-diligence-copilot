"""Due-diligence pipeline: retrieve -> rerank -> generate source-backed answers
and structured risk/opportunity assessments -> validate every citation."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .docs import load_corpus
from .llm import ClaudeLLM, LLMError, get_llm
from .retrieval import ClaudeReranker, HeuristicReranker, Hit, HybridIndex, fuse, stem, tokenize

# The fixed checklist an analyst works through. Each item becomes one hybrid
# search so the assessment draws evidence from every relevant document type.
DD_CHECKLIST = {
    "Revenue and growth": "revenue growth trend segments order backlog",
    "Profitability": "EBITDA margin decline drivers costs",
    "Leverage and covenants": "net debt net leverage covenant maximum headroom",
    "Cash flow and capex": "free cash flow capital expenditure investment",
    "Customer concentration": "largest customer share of revenue concentration price-down",
    "Legal and litigation": "patent claim provision legal risk",
    "Operations and energy": "energy costs plant restructuring operational risk",
    "Market and competition": "market growth CAGR competition price pressure",
    "Guidance and outlook": "guidance outlook FY2026 expectations",
    "Change of control and terms": "change of control dividend restriction margin ratchet",
}

# Analyst glossary used for offline query expansion: maps everyday wording to the
# vocabulary that filings and loan documents actually use. With an API key,
# Claude writes the query variants instead.
GLOSSARY = {
    "litigation": "legal claim lawsuit provision patent infringement",
    "lawsuit": "legal claim provision",
    "dividend": "dividends distributions payout",
    "dividends": "distributions payout",
    "profitability": "EBITDA margin net income",
    "profit": "EBITDA margin net income",
    "debt": "net debt leverage facility",
    "loan": "facility agreement term loan revolving",
    "loans": "facility agreement lenders",
    "sold": "change of control acquires shares",
    "acquisition": "change of control",
    "asian": "chinese",
    "competitors": "competition competitive landscape manufacturers",
    "client": "customer",
    "clients": "customers",
    "factory": "plant",
    "electricity": "energy",
    "fx": "currency foreign-currency hedges",
}

RISK_WORDS = {"decline", "declined", "fell", "contracted", "breach", "default", "debt",
              "increased", "higher", "costs", "concessions", "unfounded", "infringement",
              "claim", "provision", "pressure", "concentration", "price-down", "delayed",
              "ambitious", "risk", "exposed", "disadvantage", "below", "cancel"}
OPP_WORDS = {"growth", "grew", "fastest", "won", "framework", "expansion", "capacity",
             "backlog", "cagr", "accelerates", "intake", "book-to-bill"}

SYSTEM = """You are a senior due-diligence analyst at a mid-market M&A advisory firm.
You work only from the evidence passages provided. Every factual statement must be
supported by at least one passage id in its citations. Prefer exact figures, periods
and units from the passages. Point out where documents interact (for example a
leverage figure in one document versus a covenant threshold in another). If the
evidence does not cover something, say so instead of guessing."""


def _sentences(text: str) -> list[str]:
    """Prose sentences and bullet items; table rows are skipped (tables are
    handled as metrics, not as narrative evidence)."""
    out = []
    for block in re.split(r"\n(?=\s*[-*] )|\n\s*\n", text):
        lines = [ln for ln in block.splitlines() if not ln.lstrip().startswith("|")]
        prose = re.sub(r"\s+", " ", " ".join(lines)).strip().lstrip("-* ").strip()
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", prose) if len(s.split()) > 4]
    return out


@dataclass
class Copilot:
    corpus_dir: Path
    offline: bool = False
    candidates: int = 20
    top_k: int = 6
    index: HybridIndex = field(init=False)
    llm: ClaudeLLM | None = field(init=False)

    def __post_init__(self):
        self.index = HybridIndex(load_corpus(Path(self.corpus_dir)))
        self.llm = get_llm(self.offline)
        self.reranker = ClaudeReranker(self.llm) if self.llm else HeuristicReranker()

    @property
    def mode(self) -> str:
        return f"claude:{self.llm.model}" if self.llm else "offline"

    # ------------------------------------------------------------------ retrieval
    def expand(self, query: str) -> list[str]:
        """Multi-query expansion: the original query plus rewrites in the
        documents' own vocabulary."""
        if self.llm:
            try:
                out = self.llm.json(
                    "Rewrite search queries for a due-diligence document search engine.",
                    f"Give 3 alternative search queries for: {query}\nUse the vocabulary of annual "
                    "reports, loan agreements, investor presentations and market studies.",
                    {"type": "object", "additionalProperties": False, "required": ["queries"],
                     "properties": {"queries": {"type": "array", "items": {"type": "string"}}}},
                    effort="low", max_tokens=2000)
                return [query] + out["queries"][:3]
            except LLMError:
                pass
        return expand_with_glossary(query)

    def retrieve(self, query: str, k: int | None = None, doc_types: list[str] | None = None) -> list[Hit]:
        allow = (lambda c: c.meta.get("doc_type") in doc_types) if doc_types else None
        queries = self.expand(query)
        hits = fuse([self.index.search(q, k=self.candidates, allow=allow) for q in queries], self.candidates)
        # The LLM reranker judges against the analyst's own question; the
        # heuristic one also scores term coverage of the expanded variants.
        expanded = " ".join(queries)
        try:
            rq = query if isinstance(self.reranker, ClaudeReranker) else expanded
            return self.reranker.rerank(rq, hits, k or self.top_k)
        except LLMError:
            return HeuristicReranker().rerank(expanded, hits, k or self.top_k)

    # ------------------------------------------------------------------ Q&A
    def ask(self, question: str, doc_types: list[str] | None = None) -> dict:
        hits = self.retrieve(question, doc_types=doc_types)
        evidence = {h.chunk.id: h for h in hits}
        if self.llm:
            schema = {"type": "object", "additionalProperties": False,
                      "required": ["answer", "citations", "confidence"],
                      "properties": {
                          "answer": {"type": "string"},
                          "citations": {"type": "array", "items": {"type": "string"}},
                          "confidence": {"type": "string", "enum": ["high", "medium", "low"]}}}
            try:
                out = self.llm.json(SYSTEM, f"{_evidence_block(hits)}\n\n<question>{question}</question>\n"
                                    "Answer concisely. Cite passage ids inline like [annual_report_2025#3].",
                                    schema)
                out["citations"] = [c for c in out["citations"] if c in evidence]
                return {"question": question, **out, "sources": [h.to_dict() for h in hits], "mode": self.mode}
            except LLMError as e:
                fallback_note = str(e)
        else:
            fallback_note = None
        ans, cites = _extractive_answer(" ".join(expand_with_glossary(question)), hits)
        return {"question": question, "answer": ans, "citations": cites,
                "confidence": "medium" if cites else "low",
                "sources": [h.to_dict() for h in hits], "mode": "offline",
                **({"note": f"fell back to offline mode: {fallback_note}"} if fallback_note else {})}

    # ------------------------------------------------------------------ assessment
    def assess(self, company: str = "the target company") -> dict:
        evidence: dict[str, Hit] = {}
        coverage: dict[str, list[str]] = {}
        for topic, query in DD_CHECKLIST.items():
            hits = self.retrieve(query, k=3)
            coverage[topic] = [h.chunk.id for h in hits]
            for h in hits:
                evidence.setdefault(h.chunk.id, h)
        hits = list(evidence.values())
        report = None
        if self.llm:
            try:
                report = self.llm.json(
                    SYSTEM,
                    f"{_evidence_block(hits)}\n\nWrite a due-diligence assessment of {company}. "
                    "Rate each risk low/medium/high by likely impact on valuation or financing. "
                    "Include cross-document findings.",
                    ASSESSMENT_SCHEMA, effort="high", max_tokens=32000)
                report["mode"] = self.mode
            except LLMError as e:
                report = None
                note = str(e)
        if report is None:
            report = _offline_assessment(hits)
            if self.llm:
                report["note"] = f"fell back to offline mode: {note}"
        report = validate_citations(report, set(evidence))
        report["computed_checks"] = covenant_headroom(self.index.chunks)
        report["coverage"] = coverage
        report["sources"] = {cid: h.chunk.to_dict() for cid, h in evidence.items()}
        return report


ITEM = {"type": "object", "additionalProperties": False,
        "required": ["title", "severity", "detail", "citations"],
        "properties": {"title": {"type": "string"},
                       "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                       "detail": {"type": "string"},
                       "citations": {"type": "array", "items": {"type": "string"}}}}
ASSESSMENT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["executive_summary", "key_metrics", "risks", "opportunities", "open_questions"],
    "properties": {
        "executive_summary": {"type": "string"},
        "key_metrics": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "value", "period", "citations"],
            "properties": {"name": {"type": "string"}, "value": {"type": "string"},
                           "period": {"type": "string"},
                           "citations": {"type": "array", "items": {"type": "string"}}}}},
        "risks": {"type": "array", "items": ITEM},
        "opportunities": {"type": "array", "items": ITEM},
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
}


def expand_with_glossary(query: str) -> list[str]:
    lookup = {stem(k): v for k, v in GLOSSARY.items()}
    extra = list(dict.fromkeys(lookup[t] for t in tokenize(query) if t in lookup))
    return [query] + ([f"{query} {' '.join(extra)}"] if extra else [])


def _find(chunks, pattern: str, skip: str | None = None):
    rx = re.compile(pattern, re.I | re.S)
    for c in chunks:
        for sent in re.split(r"(?<=[.!?])\s+|\n", c.text):
            if skip and re.search(skip, sent, re.I):
                continue
            m = rx.search(sent)
            if m:
                return float(m.group(1).replace(",", "")), c.id
    return None, None


def covenant_headroom(chunks) -> list[dict]:
    """Deterministic cross-document check (no LLM): compare reported net
    leverage with the covenant ceiling from the facility agreement, and work out
    how far EBITDA could fall before a breach. Numbers come straight from the
    documents and every input is cited."""
    limit, lim_src = _find(chunks, r"net leverage[^.]*?not exceed\s*(\d+(?:\.\d+)?)x")
    actual, act_src = _find(chunks, r"net leverage[^.]*?(?:rose|fell|increased|decreased|was|of|at)\s*(?:to\s*)?(\d+(?:\.\d+)?)x",
                            skip=r"not exceed|exceeds|below")
    debt, debt_src = _find(chunks, r"net debt[^.]*?EUR\s*([\d.,]+)\s*million")
    if limit is None or actual is None:
        return []
    check = {"name": "Net leverage covenant headroom", "covenant_max": f"{limit:.2f}x",
             "reported": f"{actual:.2f}x", "headroom": f"{limit - actual:.2f}x",
             "citations": list(dict.fromkeys(c for c in (lim_src, act_src) if c)),
             "status": "breach" if actual > limit else "tight" if (limit - actual) / limit < 0.15 else "ok"}
    if debt:
        ebitda = debt / actual
        floor = debt / limit
        check["detail"] = (f"With net debt of EUR {debt:.1f}m, EBITDA of about EUR {ebitda:.1f}m implies "
                           f"{actual:.2f}x. EBITDA falling below EUR {floor:.1f}m "
                           f"(-{(1 - floor / ebitda) * 100:.1f}%) at constant debt would breach {limit:.2f}x.")
        if debt_src not in check["citations"]:
            check["citations"].append(debt_src)
    return [check]


def _evidence_block(hits: list[Hit]) -> str:
    return "<evidence>\n" + "\n\n".join(
        f'<passage id="{h.chunk.id}" document="{h.chunk.title}" '
        f'type="{h.chunk.meta.get("doc_type", "")}" period="{h.chunk.meta.get("period", "")}">\n'
        f"{h.chunk.text}\n</passage>" for h in hits) + "\n</evidence>"


def validate_citations(report: dict, valid_ids: set[str]) -> dict:
    """Drop citations that point outside the retrieved evidence, then drop any
    claim left with no valid citation. Counts what was removed so hallucinated
    sources are visible rather than silently hidden."""
    removed = 0
    for key in ("key_metrics", "risks", "opportunities"):
        kept = []
        for item in report.get(key, []):
            good = [c for c in item.get("citations", []) if c in valid_ids]
            removed += len(item.get("citations", [])) - len(good)
            if good:
                kept.append({**item, "citations": good})
            else:
                removed += 1
        report[key] = kept
    report["citation_check"] = {"removed": removed, "valid_sources": len(valid_ids)}
    return report


def _extractive_answer(question: str, hits: list[Hit], n: int = 3) -> tuple[str, list[str]]:
    q = set(tokenize(question))
    scored = []
    for rank, h in enumerate(hits):
        for s in _sentences(h.chunk.text):
            overlap = len(q & set(tokenize(s)))
            if overlap:
                scored.append((overlap - rank * 0.15, s, h.chunk.id))
    scored.sort(key=lambda x: -x[0])
    picked, cites = [], []
    for _, s, cid in scored[:n]:
        picked.append(f"{s} [{cid}]")
        cites.append(cid)
    if not picked:
        return "The documents provided do not answer this question.", []
    return " ".join(picked), list(dict.fromkeys(cites))


NUM_RE = re.compile(r"(EUR\s?[\d.,]+\s?(?:million|billion)?|[\d.,]+\s?%|[\d.,]+x)")


def _offline_assessment(hits: list[Hit]) -> dict:
    risks, opps, metrics, seen = [], [], [], set()
    for h in hits:
        for s in _sentences(h.chunk.text):
            toks = set(tokenize(s))
            if s in seen:
                continue
            seen.add(s)
            r, o = len(toks & RISK_WORDS), len(toks & OPP_WORDS)
            item = {"title": s[:70].rstrip(" ,.") + ("…" if len(s) > 70 else ""), "detail": s,
                    "citations": [h.chunk.id]}
            if r >= o and r:
                risks.append({**item, "severity": "high" if r >= 3 else "medium" if r == 2 else "low"})
            elif o:
                opps.append({**item, "severity": "medium" if o >= 2 else "low"})
            if NUM_RE.search(s) and len(metrics) < 8 and h.chunk.meta.get("doc_type") != "market_report":
                metrics.append({"name": s[:60].rstrip(" ,.") + "…", "value": NUM_RE.search(s).group(0),
                                "period": h.chunk.meta.get("period", ""), "citations": [h.chunk.id]})
    order = {"high": 0, "medium": 1, "low": 2}
    risks.sort(key=lambda x: order[x["severity"]])
    opps.sort(key=lambda x: order[x["severity"]])
    summary = ("Offline extractive summary (set ANTHROPIC_API_KEY for an analyst-grade report). "
               f"Found {len(risks)} risk signals and {len(opps)} opportunity signals across "
               f"{len({h.chunk.doc_id for h in hits})} documents. Top risk: "
               + (risks[0]["detail"] if risks else "none found") + " Top opportunity: "
               + (opps[0]["detail"] if opps else "none found"))
    return {"executive_summary": summary, "key_metrics": metrics, "risks": risks[:8],
            "opportunities": opps[:6],
            "open_questions": ["Which findings need confirmation from management or the data room?"],
            "mode": "offline"}


def to_markdown(report: dict, company: str) -> str:
    lines = [f"# Due diligence assessment: {company}", "", f"_Mode: {report.get('mode')}_", "",
             "## Executive summary", "", report["executive_summary"], "", "## Key metrics", "",
             "| Metric | Value | Period | Source |", "|---|---|---|---|"]
    for m in report["key_metrics"]:
        lines.append(f"| {m['name']} | {m['value']} | {m['period']} | {', '.join(m['citations'])} |")
    for key, label in (("risks", "Risks"), ("opportunities", "Opportunities")):
        lines += ["", f"## {label}", ""]
        for it in report[key]:
            lines.append(f"- **[{it['severity'].upper()}] {it['title']}**: {it['detail']} "
                         f"_({', '.join(it['citations'])})_")
    lines += ["", "## Open questions", ""] + [f"- {q}" for q in report["open_questions"]]
    for c in report.get("computed_checks", []):
        lines += ["", f"## Computed check: {c['name']}", "",
                  f"Status: **{c['status'].upper()}**. Reported {c['reported']} vs covenant max "
                  f"{c['covenant_max']} (headroom {c['headroom']}). {c.get('detail', '')} "
                  f"_({', '.join(c['citations'])})_"]
    cc = report["citation_check"]
    lines += ["", f"_Citation check: {cc['removed']} unsupported citations/claims removed; "
              f"{cc['valid_sources']} evidence passages available._"]
    return "\n".join(lines) + "\n"
