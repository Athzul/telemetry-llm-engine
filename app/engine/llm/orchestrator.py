"""Hybrid Deterministic + Local LLM Analytics Orchestrator.

Pipeline architecture:
  1. NLP Intent Routing & Bilingual Date/Time Extraction
  2. Deterministic Statistical Aggregation (zero numerical hallucination)
  3. Threshold Policy & Mandatory Verbatim SOP Guardrail Detection
  4. Token-Budgeted Prompt Construction + Concurrency-Controlled Ollama Synthesis
  5. Graceful Offline Fallback (returns deterministic report if Ollama is offline)
"""

import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional

from ..guardrails.policy_checker import build_mandatory_sop_block, detect_policy_alerts
from ..nlp.date_parser import (
    detect_time_specific_request,
    extract_date_month_year_filters,
    extract_date_range_filters,
    find_closest_time_row,
)
from ..nlp.intent_router import QueryIntent, classify_intent, detect_trending_mode
from ..preprocessing.converters import detect_unit_from_name, safe_float
from ..stats.aggregator import DataStatsBuilder
from .formatter import build_parameter_report
from .ollama_client import OllamaClient

logger = logging.getLogger(__name__)

# Pre-compiled domain abbreviation expansions for natural-language parameter matching
_ABBREVIATION_EXPANSIONS = (
    (re.compile(r"\bTB\b"), "THRUST BEARING"),
    (re.compile(r"\bGB\b"), "GUIDE BEARING"),
    (re.compile(r"\bTEMP\b"), "TEMPERATURE"),
    (re.compile(r"\bTX\b"), "TRANSFORMER"),
    (re.compile(r"\bGEN\b"), "GENERATOR"),
    (re.compile(r"\bEXC\b"), "EXCITATION"),
    (re.compile(r"\bVOLT\b"), "VOLTAGE"),
    (re.compile(r"\bCURR\b"), "CURRENT"),
    (re.compile(r"\bFREQ\b"), "FREQUENCY"),
    (re.compile(r"\bRPM\b"), "ROTATION SPEED"),
    (re.compile(r"\bMW\b"), "ACTIVE POWER"),
    (re.compile(r"\bMVAR\b"), "REACTIVE POWER"),
)

_DEFAULT_REFERENCE_KNOWLEDGE = """\
INDUSTRIAL ROTATING EQUIPMENT DIAGNOSTIC PRINCIPLES:
1. Bearings (Thrust & Guide): Rising temperatures indicate lubrication degradation,
   cooling-water restriction, or mechanical misalignment.
2. Stator & Transformer Windings: Thermal stress correlates with electrical load
   and cooling-air outlet efficiency.
3. Efficiency: Lower specific flow rate (m³/s per MW) at comparable load indicates
   better hydraulic/mechanical conversion efficiency.
"""


class HybridLLMAnalyzer:
    """Main orchestrator combining deterministic time-series analytics with local LLM synthesis."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        ai_enabled: bool = True,
        client: Optional[OllamaClient] = None,
    ):
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "mistral:latest")
        self.ai_enabled = ai_enabled
        self._client = client or OllamaClient(model_name=self.model_name)
        self._ai_semaphore = threading.Semaphore(
            int(os.getenv("OLLAMA_MAX_CONCURRENT", "2"))
        )
        self.reference_knowledge = _DEFAULT_REFERENCE_KNOWLEDGE

    def test_connection(self) -> bool:
        if not self.ai_enabled:
            return False
        return self._client.test_connection()

    # ── Natural-language entity resolution ────────────────────────────────────

    @staticmethod
    def _normalize_query(text: str) -> str:
        norm = re.sub(r"[^A-Z0-9\s]", " ", (text or "").upper())
        for pattern, replacement in _ABBREVIATION_EXPANSIONS:
            norm = pattern.sub(replacement, norm)
        return re.sub(r"\s+", " ", norm).strip()

    @staticmethod
    def _extract_requested_units(text: str) -> List[str]:
        units = re.findall(r"\b(?:unit|turbine|asset|gen|machine)\s*(\d+)\b", text or "", flags=re.IGNORECASE)
        return sorted(set(units), key=int)

    def resolve_target_parameters(
        self,
        headers: List[str],
        user_question: str,
        per_param: Dict[str, Any],
    ) -> List[str]:
        """Resolve which telemetry channels in ``per_param`` match the user's question."""
        norm_q = self._normalize_query(user_question)
        requested_units = self._extract_requested_units(user_question)

        # Match keywords from channel names against normalized query
        scored: List[tuple[int, str]] = []
        stop_words = {"UNIT", "TURBINE", "ASSET", "THE", "AND", "FOR", "OF", "IN", "ON", "AT", "TO"}

        for param_name in per_param.keys():
            param_unit = detect_unit_from_name(param_name)
            if requested_units and param_unit not in requested_units:
                continue

            norm_param = self._normalize_query(param_name)
            tokens = [t for t in norm_param.split() if len(t) >= 3 and t not in stop_words]
            hits = sum(1 for tok in tokens if tok in norm_q)
            if hits > 0:
                scored.append((hits, param_name))

        if scored:
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [name for _, name in scored[:12]]

        # Fallback: if user named specific units, return their channels; otherwise top 6 channels
        if requested_units:
            unit_matches = [p for p in per_param.keys() if detect_unit_from_name(p) in requested_units]
            if unit_matches:
                return unit_matches[:12]

        return list(per_param.keys())[:6]

    # ── Specialized deterministic handlers ────────────────────────────────────

    def _build_efficiency_summary(self, per_param: Dict[str, Any]) -> str:
        """Rank units deterministically by specific flow rate (m³/s per MW)."""
        unit_mw: Dict[str, float] = {}
        unit_flow: Dict[str, float] = {}

        for name, pstats in per_param.items():
            unit_no = pstats.get("unit")
            if not unit_no or pstats.get("avg") is None:
                continue
            upper = name.upper()
            if "ACTIVE POWER" in upper or ("MW" in upper and "MVAR" not in upper):
                unit_mw[unit_no] = pstats["avg"]
            elif "FLOW RATE" in upper:
                unit_flow[unit_no] = pstats["avg"]

        rankings = []
        for unit_no, avg_mw in unit_mw.items():
            avg_flow = unit_flow.get(unit_no)
            if avg_flow and avg_mw > 0:
                specific_flow = avg_flow / avg_mw
                rankings.append((specific_flow, unit_no, avg_mw, avg_flow))

        if not rankings:
            return "No paired Active Power (MW) and Flow Rate (m³/s) channels found for efficiency ranking."

        rankings.sort(key=lambda x: x[0])
        lines = ["## Efficiency Ranking (Lower Specific Flow = Higher Efficiency)", ""]
        for rank, (spec_flow, unit_no, avg_mw, avg_flow) in enumerate(rankings, 1):
            lines.append(
                f"{rank}. **Unit {unit_no}** — `{spec_flow:.3f} m³/s per MW` "
                f"(Avg Power: `{avg_mw:.2f} MW`, Avg Flow: `{avg_flow:.2f} m³/s`)"
            )
        return "\n".join(lines)

    def _build_time_snapshot(
        self,
        headers: List[str],
        rows: List[List[Any]],
        time_str: str,
        target_params: List[str],
    ) -> str:
        """Extract exact (or nearest) sensor snapshot for a requested clock time."""
        row_idx, actual_time, is_exact = find_closest_time_row(rows, time_str)
        if row_idx is None:
            return f"No telemetry row found near `{time_str}`."

        row = rows[row_idx]
        header_to_idx = {h: i for i, h in enumerate(headers)}
        match_note = "exact match" if is_exact else f"nearest to {time_str}"
        lines = [f"## Telemetry Snapshot at `{actual_time}` ({match_note})", ""]

        for param in target_params:
            col_idx = header_to_idx.get(param)
            if col_idx is not None and col_idx < len(row):
                val = safe_float(row[col_idx])
                val_str = f"{val:.2f}" if val is not None else str(row[col_idx])
                lines.append(f"- **{param}:** `{val_str}`")
        return "\n".join(lines)

    # ── Prompt engineering & controlled LLM synthesis ─────────────────────────

    def _build_history_section(self, conversation_history: Optional[List[Dict[str, Any]]]) -> str:
        if not conversation_history:
            return ""
        recent = conversation_history[-4:]
        lines = []
        for msg in recent:
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            if len(content) > 400:
                content = content[:400] + "..."
            label = "User" if msg.get("role") == "user" else "Assistant"
            lines.append(f"{label}: {content}")

        if not lines:
            return ""
        block = "\nRECENT CONVERSATION HISTORY:\n" + "\n".join(lines) + "\n"
        if len(block) > 800:
            block = block[:800] + "\n...[history truncated]\n"
        return block

    def _generate_llm_narrative(
        self,
        deterministic_report: str,
        user_question: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        mandatory_sop_text: str = "",
    ) -> Dict[str, Any]:
        """Synthesize technical insights from deterministic stats using Ollama."""
        if not self.test_connection():
            return {
                "narrative": "Deterministic analysis complete. (Local Ollama server is offline — showing computed metrics only.)",
                "llm_status": "offline_fallback",
                "prompt_chars": 0,
            }

        inject_ref = os.getenv("OLLAMA_INJECT_REFERENCE", "0") == "1"
        reference_section = f"\nTECHNICAL REFERENCE:\n{self.reference_knowledge}\n" if inject_ref else ""

        history_section = self._build_history_section(conversation_history)

        # Prompt-size budgeting to keep CPU/GPU latency predictable
        max_data_chars = int(os.getenv("MAX_PROMPT_DATA_CHARS", "2000"))
        truncated = False
        payload = deterministic_report
        if len(payload) > max_data_chars:
            payload = payload[:max_data_chars]
            truncated = True
        truncation_note = "\n[... metrics truncated to fit prompt budget ...]" if truncated else ""

        # Mandatory Verbatim Guardrail Injection
        guardrail_section = ""
        guardrail_task = ""
        num_predict_override = None

        if mandatory_sop_text:
            guardrail_section = (
                "CRITICAL GUARDRAIL — MANDATORY COMPLIANCE:\n"
                "Active threshold violations were detected in the telemetry below.\n"
                "You MUST reproduce the following SOP block VERBATIM at the end of your response\n"
                "without summarizing, altering, or omitting any item:\n\n"
                "--- BEGIN MANDATORY SOP ---\n"
                f"{mandatory_sop_text}\n"
                "--- END MANDATORY SOP ---\n"
            )
            guardrail_task = (
                "\n5. MANDATORY: Append the exact MANDATORY SOP block above verbatim at the end of your response."
            )
            extra_tokens = max(256, len(mandatory_sop_text) // 3)
            num_predict_override = min(1024, 300 + extra_tokens)

        prompt = (
            "You are a senior industrial reliability & telemetry AI engineer.\n"
            f"{reference_section}"
            f"{guardrail_section}\n"
            "Below are pre-computed, exact deterministic statistics from sensor telemetry:\n\n"
            f"{payload}{truncation_note}\n"
            f"{history_section}\n"
            f"User Question: {user_question}\n\n"
            "Instructions:\n"
            "1. Provide a concise, technical diagnostic narrative interpreting the metrics above.\n"
            "2. Highlight any parameters approaching or exceeding ALARM/TRIP thresholds.\n"
            "3. Do NOT invent or recalculate numbers; rely strictly on the computed values provided.\n"
            "4. Use prior conversation history if the user is asking a follow-up question."
            f"{guardrail_task}\n\n"
            "Output Format:\n"
            "**DIAGNOSTIC SUMMARY:**\n"
            "[Your analysis]\n\n"
            "**RECOMMENDED ACTIONS:**\n"
            "[Actionable engineering recommendations]\n"
        )

        acquired = self._ai_semaphore.acquire(timeout=120)
        if not acquired:
            return {
                "narrative": "Server busy processing other LLM requests. Please retry shortly.",
                "llm_status": "concurrency_limit",
                "prompt_chars": len(prompt),
            }

        try:
            text, reason = self._client.generate(prompt, num_predict=num_predict_override)
        finally:
            self._ai_semaphore.release()

        if text:
            return {"narrative": text, "llm_status": "ok", "prompt_chars": len(prompt)}

        error_messages = {
            "stale_timeout": "LLM generation timed out (stale token watchdog triggered).",
            "http_timeout": "Ollama HTTP request timed out.",
            "http_error": "Ollama returned an HTTP error (model may be loading or out of memory).",
            "connection_error": "Unable to connect to Ollama server.",
            "empty_response": "Ollama returned an empty response.",
        }
        return {
            "narrative": error_messages.get(reason, "LLM synthesis failed; deterministic metrics remain valid."),
            "llm_status": reason,
            "prompt_chars": len(prompt),
        }

    # ── Public entry point ────────────────────────────────────────────────────

    def analyze(
        self,
        data: Dict[str, Any],
        user_question: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        alert_rules: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run the full Hybrid Deterministic + LLM analysis pipeline.

        Returns a structured dictionary containing:
            - ``intent``: classified QueryIntent value
            - ``filter_info``: applied date/time filter summary
            - ``target_parameters``: resolved sensor channels
            - ``alerts_triggered``: count of triggered threshold rules
            - ``deterministic_report``: exact Markdown statistics & SOP blocks
            - ``ai_narrative``: LLM-generated diagnostic narrative (or offline fallback)
            - ``llm_status``: ``ok`` | ``offline_fallback`` | error reason
            - ``combined_markdown``: full rendered Markdown response
        """
        headers = data.get("headers") or []
        rows = data.get("rows") or []

        if not headers or not rows:
            return {
                "intent": QueryIntent.GENERAL_ANALYSIS.value,
                "filter_info": "",
                "target_parameters": [],
                "alerts_triggered": 0,
                "deterministic_report": "No telemetry data available to analyze.",
                "ai_narrative": "",
                "llm_status": "skipped",
                "combined_markdown": "No telemetry data available to analyze.",
            }

        intent = classify_intent(user_question)
        trending_mode = detect_trending_mode(user_question)

        # Parse natural-language temporal filters
        date_range, month_range, year_range = extract_date_range_filters(user_question)
        date_filter, month_filter, year_filter = extract_date_month_year_filters(user_question)
        time_specific = detect_time_specific_request(user_question)

        stats_kwargs: Dict[str, Any] = {}
        if date_range:
            stats_kwargs["start_date"], stats_kwargs["end_date"] = date_range
        elif month_range:
            stats_kwargs["start_month"], stats_kwargs["end_month"], stats_kwargs["start_year"] = month_range
        elif year_range:
            stats_kwargs["start_year"], stats_kwargs["end_year"] = year_range
        else:
            stats_kwargs["date_filter"] = date_filter
            stats_kwargs["month_filter"] = month_filter
            stats_kwargs["year_filter"] = year_filter

        stats_bundle = DataStatsBuilder.build_stats(headers, rows, **stats_kwargs)
        per_param = stats_bundle["per_param"]
        filter_info = stats_bundle["filter_info"]

        if not per_param:
            msg = f"No telemetry rows matched the filter ({filter_info or 'none'})."
            return {
                "intent": intent.value,
                "filter_info": filter_info,
                "target_parameters": [],
                "alerts_triggered": 0,
                "deterministic_report": msg,
                "ai_narrative": "",
                "llm_status": "skipped",
                "combined_markdown": msg,
            }

        target_params = self.resolve_target_parameters(headers, user_question, per_param)

        # Evaluate deterministic threshold policy guardrails
        triggered = detect_policy_alerts(per_param, target_params, alert_rules)
        mandatory_sop = build_mandatory_sop_block(triggered)

        sections: List[str] = []
        if filter_info:
            sections.append(f"> {filter_info} (`{stats_bundle['filtered_row_count']}` rows)")
        if mandatory_sop:
            sections.append(mandatory_sop)

        if intent == QueryIntent.EFFICIENCY:
            sections.append(self._build_efficiency_summary(per_param))
        elif intent == QueryIntent.TIME_SNAPSHOT and time_specific:
            sections.append(self._build_time_snapshot(headers, rows, time_specific, target_params))
        else:
            for param_name in target_params:
                pstats = per_param.get(param_name)
                if pstats:
                    sections.append(build_parameter_report(param_name, pstats, trending_mode=trending_mode))

        deterministic_report = "\n\n".join(sections)

        llm_result = self._generate_llm_narrative(
            deterministic_report=deterministic_report,
            user_question=user_question,
            conversation_history=conversation_history,
            mandatory_sop_text=mandatory_sop,
        )

        combined = f"{deterministic_report}\n\n---\n\n## AI Diagnostic Insights\n\n{llm_result['narrative']}"

        return {
            "intent": intent.value,
            "filter_info": filter_info,
            "target_parameters": target_params,
            "alerts_triggered": len(triggered),
            "deterministic_report": deterministic_report,
            "ai_narrative": llm_result["narrative"],
            "llm_status": llm_result["llm_status"],
            "combined_markdown": combined,
        }
