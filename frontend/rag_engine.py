"""
Hybrid RAG wrapper for the Streamlit sidebar quick Co-Pilot.
Delegates to `ai_engine.rag.hybrid_retriever` (FAISS + BM25 + RRF) when available,
and falls back cleanly to local TF-IDF + metadata boosting if `ai_engine` is absent.
"""

from typing import Any, Dict, List, Optional, Tuple

try:
    from ai_engine.rag.hybrid_retriever import get_hybrid_retriever

    _USE_AI_ENGINE_RAG = True
except Exception:
    _USE_AI_ENGINE_RAG = False

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ops_knowledge_base import OPS_KNOWLEDGE_DOCS


class OpsRAGEngine:
    def __init__(self, docs: Optional[List[Dict[str, Any]]] = None):
        self.docs = docs or OPS_KNOWLEDGE_DOCS
        if _USE_AI_ENGINE_RAG:
            self._hybrid = get_hybrid_retriever(use_semantic=False)
        else:
            self._hybrid = None
            self._corpus = [
                f"{d['title']} | {d['category']} | {' '.join(d['tags'])} | {d['content']}"
                for d in self.docs
            ]
            self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), lowercase=True)
            self._doc_matrix = self._vectorizer.fit_transform(self._corpus)

    def retrieve(
        self,
        query: str,
        context_data: Optional[Dict[str, Any]] = None,
        top_k: int = 4,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        context_data = context_data or {}
        if self._hybrid is not None:
            return self._hybrid.retrieve(query=query, context_data=context_data, top_k=top_k)

        query_vec = self._vectorizer.transform([f"{query} {context_data.get('pickup', '')} {context_data.get('weather', '')}"])
        scores = cosine_similarity(query_vec, self._doc_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        retrieved = []
        for idx in top_indices:
            doc_copy = dict(self.docs[idx])
            doc_copy["score"] = round(float(scores[idx]), 3)
            retrieved.append(doc_copy)
        return retrieved, []


_ENGINE_INSTANCE = None


def get_rag_engine() -> OpsRAGEngine:
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = OpsRAGEngine()
    return _ENGINE_INSTANCE
