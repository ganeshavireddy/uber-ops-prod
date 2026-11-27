import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai_engine.llm.llm_provider import LLMProvider
from ai_engine.llm.structured_output import build_grounded_report
from ai_engine.rag.citation_validator import validate_citations_and_numbers
from ai_engine.rag.hybrid_retriever import HybridRAGRetriever


def test_hybrid_retriever_preserves_and_ranks_docs():
    retriever = HybridRAGRetriever(use_semantic=False)
    assert len(retriever.docs) >= 13
    docs, live = retriever.retrieve(
        "How should we handle Rain surge and safety in Times Square?",
        context_data={"pickup": "Times Square", "weather": "Rain", "traffic": 0.85, "hour": 18, "demand": 210},
        top_k=4,
    )
    ids = [d["id"] for d in docs]
    assert "sop-weather-safety" in ids
    assert any(d["id"] == "live-telemetry" for d in live)


def test_rag_ingest_and_metadata_filter():
    retriever = HybridRAGRetriever(use_semantic=False)
    retriever.add_document(
        {
            "id": "sop-test-bridge",
            "title": "Queensboro Bridge Maintenance",
            "category": "Traffic Management",
            "tags": ["bridge", "queens"],
            "content": "Route Astoria units through Midtown Tunnel during bridge lane closures.",
        }
    )
    docs, _ = retriever.retrieve("Queensboro bridge lane closures", top_k=3, category_filter="Traffic Management")
    assert all(d["category"] == "Traffic Management" for d in docs)


def test_citation_validator_and_llm_fallback():
    docs = [{"id": "sop-surge-pricing", "content": "Surge activates at 1.5x during Rain."}]
    val = validate_citations_and_numbers("Activate 1.5x surge [sop-surge-pricing].", docs, [1.5])
    assert "sop-surge-pricing" in val["valid_citations"]
    assert val["numeric_faithfulness"] == 1.0

    llm = LLMProvider(api_key="")
    res = llm.invoke([{"role": "user", "content": "test"}], fallback_text="fallback-ok")
    assert res.used_fallback is True
    assert res.content == "fallback-ok"

    rep = build_grounded_report("q", "summary", {"hotspots": [], "operational_risks": ["Rain"]}, docs, confidence=0.85)
    assert rep.confidence == 0.85
