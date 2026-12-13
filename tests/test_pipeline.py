from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ddcopilot.docs import load_corpus, window
from ddcopilot.pipeline import Copilot, covenant_headroom, validate_citations
from ddcopilot.retrieval import BM25, HybridIndex, fuse, tokenize

CORPUS = Path(__file__).resolve().parent.parent / "data" / "nordwerk"


@pytest.fixture(scope="module")
def copilot():
    return Copilot(CORPUS, offline=True)


def test_chunking_keeps_tables_intact():
    chunks = load_corpus(CORPUS)
    table_chunks = [c for c in chunks if "| Revenue | 412.6" in c.text]
    assert len(table_chunks) == 1
    assert "| Order backlog | 390.0" in table_chunks[0].text


def test_window_splits_long_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(6))
    parts = window(text, max_words=150)
    assert len(parts) > 1 and all(parts)


def test_bm25_prefers_exact_terms():
    docs = [tokenize("covenant net leverage 3.25x"), tokenize("market growth wind energy")]
    scores = BM25(docs).scores(tokenize("covenant leverage"))
    assert scores[0] > scores[1] == 0


def test_hybrid_returns_candidates_from_both_retrievers():
    index = HybridIndex(load_corpus(CORPUS))
    hits = index.search("maximum net leverage covenant", k=5)
    assert hits[0].chunk.doc_id == "facility_agreement_summary"
    assert hits[0].bm25_rank is not None and hits[0].dense_rank is not None


def test_fuse_merges_lists():
    index = HybridIndex(load_corpus(CORPUS))
    a, b = index.search("dividend", k=5), index.search("distributions", k=5)
    fused = fuse([a, b], k=5)
    assert len({h.chunk.id for h in fused}) == len(fused)


def test_offline_ask_cites_retrieved_sources(copilot):
    res = copilot.ask("Is there any pending litigation?")
    assert "patent" in res["answer"].lower()
    ids = {s["id"] for s in res["sources"]}
    assert res["citations"] and set(res["citations"]) <= ids


def test_doc_type_filter(copilot):
    res = copilot.ask("net leverage", doc_types=["loan_agreement"])
    assert {s["meta"]["doc_type"] for s in res["sources"]} == {"loan_agreement"}


def test_validate_citations_removes_hallucinated_sources():
    report = {"key_metrics": [], "opportunities": [],
              "risks": [{"title": "a", "severity": "high", "detail": "x", "citations": ["real#1", "fake#9"]},
                        {"title": "b", "severity": "low", "detail": "y", "citations": ["fake#2"]}]}
    out = validate_citations(report, {"real#1"})
    assert [r["title"] for r in out["risks"]] == ["a"]
    assert out["risks"][0]["citations"] == ["real#1"]
    assert out["citation_check"]["removed"] == 3  # two bad ids + one claim with none left


def test_covenant_headroom_is_computed_from_documents():
    [check] = covenant_headroom(load_corpus(CORPUS))
    assert check["covenant_max"] == "3.25x" and check["reported"] == "3.00x"
    assert check["status"] == "tight"
    assert "45.5" in check["detail"]


def test_assessment_with_mocked_claude(copilot, monkeypatch):
    class FakeLLM:
        model = "fake"

        def json(self, system, user, schema, **kw):
            if "queries" in schema["properties"]:
                return {"queries": []}
            if "scores" in schema["properties"]:
                return {"scores": []}
            return {"executive_summary": "ok", "open_questions": [],
                    "key_metrics": [{"name": "Revenue", "value": "EUR 412.6m", "period": "FY2025",
                                     "citations": ["annual_report_2025#2"]}],
                    "risks": [{"title": "made up", "severity": "high", "detail": "z",
                               "citations": ["not_a_doc#1"]}],
                    "opportunities": []}

    cp = Copilot(CORPUS, offline=True)
    cp.llm = FakeLLM()
    rep = cp.assess("Nordwerk")
    assert rep["risks"] == []  # hallucinated citation stripped
    assert rep["key_metrics"][0]["citations"] == ["annual_report_2025#2"]


def test_web_api(monkeypatch):
    monkeypatch.setenv("OFFLINE", "1")
    from ddcopilot import web

    web.copilot.cache_clear()
    client = TestClient(web.app)
    assert client.get("/api/health").json()["mode"] == "offline"
    r = client.post("/api/ask", json={"question": "Who is the largest customer?"}).json()
    assert "Kessler" in r["answer"]
    rep = client.post("/api/assess", json={}).json()
    assert rep["risks"] and rep["markdown"].startswith("# Due diligence")
    assert client.get("/").status_code == 200
