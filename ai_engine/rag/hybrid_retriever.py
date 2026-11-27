"""
Hybrid RAG Retriever combining Semantic Embeddings (Sentence Transformers + FAISS),
BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), operational-state boosting,
metadata filtering, deduplication, and context compression.
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from ai_engine.rag.knowledge_base import OPS_KNOWLEDGE_DOCS
from backend.core.logging_config import logger


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class HybridRAGRetriever:
    """Hybrid FAISS + BM25 + RRF retriever with operational-state awareness."""

    def __init__(self, docs: Optional[List[Dict[str, Any]]] = None, use_semantic: Optional[bool] = None) -> None:
        self.docs: List[Dict[str, Any]] = [dict(d) for d in (docs or OPS_KNOWLEDGE_DOCS)]
        env_sem = os.getenv("ENABLE_SEMANTIC_RAG", "true").lower() == "true"
        self.use_semantic = env_sem if use_semantic is None else use_semantic
        self._embedder = None
        self._faiss_index = None
        self._bm25 = None
        self._semantic_ready = False
        self._rebuild_indices()

    def _doc_text(self, doc: Dict[str, Any]) -> str:
        return f"{doc['title']} | {doc['category']} | {' '.join(doc.get('tags', []))} | {doc['content']}"

    def _rebuild_indices(self) -> None:
        corpus_tokens = [_tokenize(self._doc_text(d)) for d in self.docs]
        self._bm25 = BM25Okapi(corpus_tokens)

        if not self.use_semantic:
            self._semantic_ready = False
            return

        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".hf_cache"))
            os.makedirs(cache_dir, exist_ok=True)
            if self._embedder is None:
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2", cache_folder=cache_dir)
            texts = [self._doc_text(d) for d in self.docs]
            embeddings = self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            emb_f32 = np.asarray(embeddings, dtype=np.float32)
            index = faiss.IndexFlatIP(emb_f32.shape[1])
            index.add(emb_f32)
            self._faiss_index = index
            self._semantic_ready = True
        except Exception as exc:
            logger.warning(f"Semantic FAISS index unavailable ({exc}); using BM25 + TF-IDF hybrid fallback.")
            self._semantic_ready = False

    def add_document(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """Ingest or update an operational document and refresh retrieval indices."""
        existing_ids = {d["id"]: i for i, d in enumerate(self.docs)}
        if doc["id"] in existing_ids:
            self.docs[existing_ids[doc["id"]]] = dict(doc)
        else:
            self.docs.append(dict(doc))
        self._rebuild_indices()
        return doc

    def list_sources(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": d["id"],
                "title": d["title"],
                "category": d["category"],
                "tags": d.get("tags", []),
            }
            for d in self.docs
        ]

    @staticmethod
    def _compress_snippet(content: str, query_tokens: List[str], max_sentences: int = 3) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content) if s.strip()]
        if len(sentences) <= max_sentences:
            return content
        qset = set(query_tokens)
        scored = []
        for idx, sent in enumerate(sentences):
            stoks = set(_tokenize(sent))
            overlap = len(qset & stoks)
            scored.append((overlap, -idx, sent))
        scored.sort(reverse=True)
        chosen = sorted(scored[:max_sentences], key=lambda x: -x[1])
        return " ".join(c[2] for c in chosen)

    @staticmethod
    def build_live_context_docs(context_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not context_data:
            return []
        docs: List[Dict[str, Any]] = []
        if any(k in context_data for k in ("pickup", "hour", "weather", "traffic", "demand")):
            docs.append(
                {
                    "id": "live-telemetry",
                    "title": f"Live NYC Telemetry ({context_data.get('pickup', 'Citywide')})",
                    "category": "Live Telemetry",
                    "tags": ["live", "telemetry", "weather", "traffic"],
                    "content": (
                        f"Hour: {context_data.get('hour', 'N/A')}:00. "
                        f"Weather: {context_data.get('weather', 'N/A')}. "
                        f"Traffic Congestion: {int(float(context_data.get('traffic', 0) or 0) * 100)}%. "
                        f"Active Events: {context_data.get('events', 0)}. "
                        f"Zone Demand: {context_data.get('demand', 'N/A')} rides/hr. "
                        f"Surge: {context_data.get('surge', 1.0)}x."
                    ),
                    "score": 1.0,
                }
            )
        if context_data.get("top_zones"):
            top_str = ", ".join(
                f"{z.get('zone', z.get('Zone'))} ({z.get('predicted_demand', z.get('Demand'))} rides/hr)"
                for z in context_data["top_zones"][:5]
            )
            docs.append(
                {
                    "id": "live-hotspots",
                    "title": "Live Citywide Top Demand Hotspots",
                    "category": "Live Forecast",
                    "tags": ["hotspots", "forecast", "citywide"],
                    "content": f"Top NYC demand zones: {top_str}.",
                    "score": 1.0,
                }
            )
        return docs

    def retrieve(
        self,
        query: str,
        context_data: Optional[Dict[str, Any]] = None,
        top_k: int = 4,
        category_filter: Optional[str] = None,
        compress: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        context_data = context_data or {}
        live_docs = self.build_live_context_docs(context_data)
        query_tokens = _tokenize(f"{query} {context_data.get('pickup', '')} {context_data.get('weather', '')}")

        # 1. BM25 scores & ranks
        bm25_scores = self._bm25.get_scores(query_tokens)
        bm25_order = np.argsort(bm25_scores)[::-1]
        bm25_rank = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        # 2. Semantic FAISS (or TF-IDF fallback) scores & ranks
        if self._semantic_ready and self._embedder is not None and self._faiss_index is not None:
            q_emb = self._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            sims, indices = self._faiss_index.search(np.asarray(q_emb, dtype=np.float32), len(self.docs))
            sem_rank = {int(idx): rank + 1 for rank, idx in enumerate(indices[0]) if idx >= 0}
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            mat = vec.fit_transform([self._doc_text(d) for d in self.docs])
            qvec = vec.transform([query])
            sims = cosine_similarity(qvec, mat).flatten()
            sem_order = np.argsort(sims)[::-1]
            sem_rank = {int(idx): rank + 1 for rank, idx in enumerate(sem_order)}

        # 3. Reciprocal Rank Fusion (k=60) + Operational-State Boosting + Metadata Filter
        rrf_k = 60.0
        traffic_val = float(context_data.get("traffic", 0) or 0)
        weather_val = str(context_data.get("weather", "")).lower()
        events_val = int(context_data.get("events", 0) or 0)
        hour_val = int(context_data.get("hour", 12) or 12)
        pickup_val = str(context_data.get("pickup", "")).lower()

        candidates = []
        for idx, doc in enumerate(self.docs):
            if category_filter and doc["category"].lower() != category_filter.lower():
                continue

            rrf_score = (1.0 / (rrf_k + bm25_rank.get(idx, len(self.docs)))) + (
                1.0 / (rrf_k + sem_rank.get(idx, len(self.docs)))
            )

            boost = 0.0
            did = doc["id"]
            tags = [t.lower() for t in doc.get("tags", [])]
            if traffic_val >= 0.75 and did == "sop-high-traffic":
                boost += 0.02
            if weather_val in ("rain", "snow", "storm") and did == "sop-weather-safety":
                boost += 0.025
            if (weather_val in ("rain", "snow") or hour_val >= 22 or hour_val < 4) and did == "sop-surge-pricing":
                boost += 0.015
            if events_val >= 3 and did == "sop-events-dispatch":
                boost += 0.018
            if pickup_val and any(pickup_val in t or t in pickup_val for t in tags):
                boost += 0.025

            final_score = round(float(rrf_score + boost), 5)
            item = dict(doc)
            if compress:
                item["content"] = self._compress_snippet(item["content"], query_tokens)
            item["score"] = final_score
            item["retrieval_mode"] = "faiss+bm25+rrf" if self._semantic_ready else "tfidf+bm25+rrf"
            candidates.append(item)

        candidates.sort(key=lambda d: d["score"], reverse=True)

        # Deduplicate by id
        seen = set()
        deduped = []
        for c in candidates:
            if c["id"] not in seen:
                seen.add(c["id"])
                deduped.append(c)
            if len(deduped) >= top_k:
                break

        return deduped, live_docs


_RETRIEVER_INSTANCE: Optional[HybridRAGRetriever] = None


def get_hybrid_retriever(use_semantic: Optional[bool] = None) -> HybridRAGRetriever:
    global _RETRIEVER_INSTANCE
    if _RETRIEVER_INSTANCE is None:
        _RETRIEVER_INSTANCE = HybridRAGRetriever(use_semantic=use_semantic)
    return _RETRIEVER_INSTANCE
