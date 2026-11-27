"""Real evaluation metrics computation (precision, recall, faithfulness, relevance, tool accuracy)."""

from typing import Any, Dict, List


def compute_retrieval_metrics(retrieved_ids: List[str], expected_ids: List[str]) -> Dict[str, float]:
    if not expected_ids:
        return {"precision": 1.0 if not retrieved_ids else 0.5, "recall": 1.0}
    ret_set = set(retrieved_ids)
    exp_set = set(expected_ids)
    hits = len(ret_set & exp_set)
    precision = round(hits / max(1, len(ret_set)), 3)
    recall = round(hits / max(1, len(exp_set)), 3)
    return {"precision": precision, "recall": recall}


def compute_answer_relevance(answer: str, expected_keywords: List[str], expect_refusal: bool) -> float:
    low = (answer or "").lower()
    if expect_refusal:
        return 1.0 if ("cannot" in low or "specialized" in low or "unrelated" in low) else 0.0
    if not expected_keywords:
        return 1.0 if len(low) > 20 else 0.0
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return round(hits / len(expected_keywords), 3)


def compute_tool_selection_accuracy(selected_agents: List[str], expected_agents: List[str]) -> float:
    if not expected_agents:
        return 1.0 if not selected_agents else 0.5
    sel = set(selected_agents)
    exp = set(expected_agents)
    return round(len(sel & exp) / len(exp), 3)
