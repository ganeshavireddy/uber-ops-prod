import os
from typing import Any, Dict, List, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag_engine import get_rag_engine


def _format_offline_rag_fallback(
    user_input: str,
    retrieved_docs: List[Dict[str, Any]],
    live_docs: List[Dict[str, Any]],
    reason: str,
) -> str:
    """Provide grounded RAG SOP guidance even when Groq API key is missing or unreachable."""
    lines = [f"⚠️ *LLM unavailable ({reason}) — showing retrieved Ops RAG guidance:*\n"]
    if live_docs:
        lines.append(f"**Live Snapshot:** {live_docs[0]['content']}\n")
    lines.append("**Relevant Operations Playbooks:**")
    for doc in retrieved_docs[:3]:
        lines.append(f"- **{doc['title']}** ({doc['category']}): {doc['content']}")
    return "\n".join(lines)


def get_llm_response(
    user_input: str,
    context_data: Dict[str, Any],
    chat_history: Optional[List[Dict[str, str]]] = None,
    return_metadata: bool = False,
):
    """
    RAG-powered Ops Co-Pilot response generator.
    Retrieves relevant NYC zone/SOP knowledge + live dashboard telemetry,
    injects multi-turn conversation history, and invokes Groq Llama 3.3 70B.
    """
    rag_engine = get_rag_engine()
    retrieved_docs, live_docs = rag_engine.retrieve(user_input, context_data=context_data, top_k=4)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or "paste" in api_key.lower():
        fallback = _format_offline_rag_fallback(
            user_input, retrieved_docs, live_docs, "GROQ_API_KEY not configured"
        )
        if return_metadata:
            return {"answer": fallback, "sources": retrieved_docs + live_docs}
        return fallback

    try:
        chat = ChatGroq(
            temperature=0.3,
            groq_api_key=api_key,
            model_name="llama-3.3-70b-versatile",
        )
    except Exception as e:
        fallback = _format_offline_rag_fallback(
            user_input, retrieved_docs, live_docs, f"AI init error: {e}"
        )
        if return_metadata:
            return {"answer": fallback, "sources": retrieved_docs + live_docs}
        return fallback

    live_context_block = "\n".join(
        [f"[{d['title']}]\n{d['content']}" for d in live_docs]
    ) or "No live telemetry provided."

    retrieved_kb_block = "\n\n".join(
        [
            f"[{d['id']} | {d['title']} | relevance={d['score']}]\n{d['content']}"
            for d in retrieved_docs
        ]
    )

    system_prompt = f"""You are the Ops Co-Pilot for the Uber NYC Operations Command Center.
Use the retrieved LIVE TELEMETRY and NYC OPERATIONS KNOWLEDGE BASE below to give concise, actionable, data-driven fleet recommendations.

=== LIVE TELEMETRY ===
{live_context_block}

=== RETRIEVED OPERATIONS KNOWLEDGE BASE ===
{retrieved_kb_block}

RULES:
- Ground every recommendation in the live metrics and retrieved playbooks above; cite specific numbers (demand, traffic %, surge, zone names).
- Do not invent metrics not present in the context. If a metric is "N/A" (e.g., user hasn't clicked Calculate Prediction yet), mention it briefly and advise clicking "Calculate Prediction".
- Keep responses concise (3-5 bullet points max) and focused on dispatch, staging, surge, or driver safety."""

    messages: List[Any] = [SystemMessage(content=system_prompt)]

    # Include recent multi-turn memory (last 6 messages)
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if not content:
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=user_input))

    try:
        response = chat.invoke(messages)
        answer = response.content
    except Exception as e:
        answer = _format_offline_rag_fallback(
            user_input, retrieved_docs, live_docs, f"API connection error: {e}"
        )

    if return_metadata:
        return {"answer": answer, "sources": live_docs + retrieved_docs}
    return answer
