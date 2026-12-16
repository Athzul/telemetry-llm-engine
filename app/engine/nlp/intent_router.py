"""Rule-based NLP intent router for telemetry queries.

Routes incoming natural-language questions to the right deterministic
computation path before LLM narrative synthesis.
"""

from enum import Enum
import re
from typing import Optional


class QueryIntent(str, Enum):
    COMPARISON = "comparison"
    AVERAGE = "average"
    EFFICIENCY = "efficiency"
    TIME_SNAPSHOT = "time_snapshot"
    GENERAL_ANALYSIS = "general_analysis"


_COMPARISON_KEYWORDS = (
    "compare", "comparison", "vs", "versus", "difference between",
    "bandingkan", "perbandingan", "komparasi",
)

_AVERAGE_KEYWORDS = (
    "average", "avg", "mean", "rata-rata", "rerata", "rata rata",
)

_EFFICIENCY_KEYWORDS = (
    "efficiency", "specific flow", "mw per", "flow per mw", "ranking",
    "most efficient", "efisiensi", "paling efisien", "hemat",
)


def classify_intent(question: str) -> QueryIntent:
    """Classify a user's question into a structured ``QueryIntent``."""
    q = (question or "").lower().strip()

    if any(kw in q for kw in _EFFICIENCY_KEYWORDS):
        return QueryIntent.EFFICIENCY

    if any(kw in q for kw in _COMPARISON_KEYWORDS):
        return QueryIntent.COMPARISON

    if any(kw in q for kw in _AVERAGE_KEYWORDS):
        return QueryIntent.AVERAGE

    if re.search(r"\b(?:at|jam|pukul|@)\s*\d{1,2}[:.]\d{2}\b", q):
        return QueryIntent.TIME_SNAPSHOT

    return QueryIntent.GENERAL_ANALYSIS


def detect_trending_mode(question: str) -> Optional[str]:
    """Detect whether the user wants top-5 peaks, bottom-5 lows, or both."""
    q = (question or "").lower()
    wants_top = any(w in q for w in ("top 5", "top five", "highest", "peak", "peaks", "tertinggi", "puncak"))
    wants_bottom = any(w in q for w in ("bottom 5", "lowest", "minimum", "terendah"))

    if wants_top and wants_bottom:
        return "both"
    if wants_top:
        return "top"
    if wants_bottom:
        return "bottom"
    return None
