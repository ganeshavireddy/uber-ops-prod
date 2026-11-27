"""Validates RAG citations and numerical grounding against verified telemetry and docs."""

import re
from typing import Any, Dict, List


def validate_citations_and_numbers(
    answer_text: str,
    retrieved_docs: List[Dict[str, Any]],
    verified_numbers: List[float],
) -> Dict[str, Any]:
    doc_ids = {d["id"] for d in retrieved_docs}
    cited_ids = re.findall(r"\[([a-z0-9\-]+)\]", answer_text or "")
    valid_citations = [cid for cid in cited_ids if cid in doc_ids]
    invalid_citations = [cid for cid in cited_ids if cid not in doc_ids]

    # Check numbers in answer against verified numbers + numbers appearing in retrieved SOPs
    allowed_nums = {round(float(n), 2) for n in verified_numbers}
    for d in retrieved_docs:
        for num_str in re.findall(r"\b\d+(?:\.\d+)?\b", d.get("content", "")):
            allowed_nums.add(round(float(num_str), 2))
    # Common structural numbers (e.g., 36 zones, 24 hours, 3 hours)
    allowed_nums.update({1.0, 2.0, 3.0, 4.0, 5.0, 24.0, 36.0})

    answer_nums = [float(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", answer_text or "")]
    grounded_count = sum(1 for n in answer_nums if round(n, 2) in allowed_nums or int(round(n)) in {int(round(a)) for a in allowed_nums})
    faithfulness = round(grounded_count / max(1, len(answer_nums)), 3) if answer_nums else 1.0

    return {
        "valid_citations": sorted(set(valid_citations)),
        "invalid_citations": sorted(set(invalid_citations)),
        "numeric_faithfulness": faithfulness,
        "total_numbers_checked": len(answer_nums),
    }
