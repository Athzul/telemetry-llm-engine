"""Deterministic threshold guardrail & mandatory SOP policy checker.

Evaluates user-configured alert rules against computed parameter statistics.
When triggered, produces a deterministic Markdown SOP block that is both
prepended to the report and injected into the LLM prompt as a mandatory
verbatim guardrail.
"""

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple


def detect_policy_alerts(
    per_param: Dict[str, Dict[str, Any]],
    target_params: Optional[List[str]],
    alert_rules: Optional[List[Dict[str, Any]]],
) -> List[Tuple[Dict[str, Any], str, Optional[str], float, str]]:
    """Scan ``per_param`` against active threshold rules.

    Each rule dict should contain:
        - ``parameter``: substring match on sensor channel name
        - ``threshold``: numeric threshold
        - ``comparison``: ``>`` | ``>=`` | ``<`` | ``<=``
        - ``unit`` (optional): specific asset/unit ID
        - ``first_line_action``: immediate operator checklist / SOP
        - ``engineering_action``: deeper diagnostic escalation steps
    """
    if not alert_rules:
        return []

    triggered = []
    target_set = set(target_params) if target_params else None

    for rule in alert_rules:
        rule_param = str(rule.get("parameter", "")).upper()
        if not rule_param:
            continue
        threshold = float(rule["threshold"])
        op = rule.get("comparison", ">")
        rule_unit = rule.get("unit")

        for param_name, pstats in per_param.items():
            if target_set is not None and param_name not in target_set:
                continue
            if rule_param not in param_name.upper():
                continue
            if rule_unit is not None:
                param_unit = pstats.get("unit")
                if param_unit and str(param_unit) != str(rule_unit):
                    continue

            top5 = pstats.get("top_5", [])
            bottom5 = pstats.get("bottom_5", [])
            if not top5:
                continue

            max_val = float(top5[0]["value"])
            min_val = float(bottom5[0]["value"]) if bottom5 else max_val

            exceeded = False
            if op == ">" and max_val > threshold:
                exceeded = True
            elif op == ">=" and max_val >= threshold:
                exceeded = True
            elif op == "<" and min_val < threshold:
                exceeded = True
            elif op == "<=" and min_val <= threshold:
                exceeded = True

            if not exceeded:
                continue

            actual_val = min_val if op in ("<", "<=") else max_val
            actual_time = (
                bottom5[0].get("time", "-") if op in ("<", "<=") and bottom5
                else top5[0].get("time", "-")
            )
            triggered.append((rule, param_name, pstats.get("unit"), actual_val, actual_time))

    triggered.sort(key=lambda item: (item[1], str(item[2] or "")))
    return triggered


def build_mandatory_sop_block(
    triggered_alerts: List[Tuple[Dict[str, Any], str, Optional[str], float, str]],
) -> str:
    """Format triggered alerts into a structured Markdown SOP block."""
    if not triggered_alerts:
        return ""

    grouped: OrderedDict = OrderedDict()
    for rule, param_name, unit_no, actual_val, actual_time in triggered_alerts:
        key = (rule["parameter"], rule["threshold"], rule.get("comparison", ">"))
        grouped.setdefault(key, {"rule": rule, "matches": []})
        grouped[key]["matches"].append((param_name, unit_no, actual_val, actual_time))

    lines = ["## ⚠️ MANDATORY OPERATING RECOMMENDATIONS (THRESHOLD EXCEEDED)", ""]
    for (_, threshold, op), entry in grouped.items():
        rule = entry["rule"]
        lines.append(f"### Rule: `{rule['parameter']}` ({op} {threshold})")
        for param_name, unit_no, actual_val, actual_time in entry["matches"]:
            unit_label = f"Unit {unit_no}" if unit_no else "Plant-wide"
            lines.append(f"- **{param_name}** ({unit_label}): `{actual_val:.2f}` at `{actual_time}`")
        if rule.get("first_line_action"):
            lines.append(f"- **First-Line Action:** {rule['first_line_action']}")
        if rule.get("engineering_action"):
            lines.append(f"- **Engineering Escalation:** {rule['engineering_action']}")
        lines.append("")

    return "\n".join(lines).strip()
