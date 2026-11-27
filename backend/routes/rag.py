from fastapi import APIRouter, Depends

from ai_engine.rag.hybrid_retriever import get_hybrid_retriever
from backend.core.security import Principal, get_current_principal, rate_limit_dependency, require_role
from backend.schemas.api import RagIngestRequest, RagQueryRequest

router = APIRouter(tags=["RAG"], dependencies=[Depends(rate_limit_dependency)])


@router.post("/api/v1/rag/query")
async def query_rag(
    req: RagQueryRequest,
    _: Principal = Depends(get_current_principal),
):
    retriever = get_hybrid_retriever()
    docs, live_docs = retriever.retrieve(
        query=req.query,
        context_data=req.context_data,
        top_k=req.top_k,
        category_filter=req.category,
    )
    return {
        "query": req.query,
        "retrieved_count": len(docs),
        "documents": docs,
        "live_documents": live_docs,
    }


@router.post("/api/v1/rag/ingest")
async def ingest_rag_document(
    req: RagIngestRequest,
    _: Principal = Depends(require_role("operator", "admin")),
):
    retriever = get_hybrid_retriever()
    doc = retriever.add_document(req.model_dump())
    return {"status": "ingested", "document_id": doc["id"], "total_documents": len(retriever.docs)}


@router.get("/api/v1/rag/sources")
async def list_rag_sources(_: Principal = Depends(get_current_principal)):
    retriever = get_hybrid_retriever()
    sources = retriever.list_sources()
    return {"count": len(sources), "sources": sources}
