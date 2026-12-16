"""Deterministic Markdown report formatter for telemetry statistics.

Builds structured, human-readable & LLM-friendly parameter blocks with
alarm/trip margin deltas so the LLM never has to compute arithmetic.
"""

import re
from typing import Any, Dict, Optional

from ..config_loader import LIMITS, PARAMETER_MATRIX


def normalize_base_name(header_name: str) -> str:
    """Strip leading asset/unit prefix (e.g. 'Unit 1 ') and normalize spaces."""
    s = str(header_name or "").strip()
    s = re.sub(r"^\s*(?:unit|turbine|asset|gen|machine)\s*\d+\s*", "", s, flags=re.IGNORECASE).strip()
    return re.sub(r"\s+", " ", s).strip()


def get_matrix_for_param(param_name: str) -> Dict[str, bool]:
    """Look up display/metric flags for a parameter from ``PARAMETER_MATRIX``."""
    base = normalize_base_name(param_name).upper()
    if base in PARAMETER_MATRIX:
        return PARAMETER_MATRIX[base]
    for key, cfg in PARAMETER_MATRIX.items():
        if key in base or base in key:
            return cfg
    return {
        "max": True, "min": True, "avg": True,
        "alarm": False, "trip": False,
        "delta_alarm": False, "delta_trip": False,
    }


def limits_for_header(header_name: str) -> Optional[Dict[str, Any]]:
    """Look up configured alarm/trip thresholds for a header name."""
    base = normalize_base_name(header_name).upper()
    if base in LIMITS:
        return LIMITS[base]
    for key, val in LIMITS.items():
        ku = key.upper()
        if ku in base or base in ku:
            return val
    return None


def limit_status_for_value(value: Optional[float], limits: Optional[Dict[str, Any]]) -> Optional[str]:
    """Evaluate a reading against alarm/trip bounds -> 'TRIP' | 'ALARM' | 'OK' | None."""
    if value is None or limits is None:
        return None
    alarm = limits.get("alarm")
    trip = limits.get("trip")
    if alarm is None and trip is None:
        return None
    if trip is not None and value >= float(trip):
        return "TRIP"
    if alarm is not None and value >= float(alarm):
        return "ALARM"
    return "OK"


def build_parameter_report(
    param_name: str,
    stats: Dict[str, Any],
    trending_mode: Optional[str] = None,
) -> str:
    """Build a deterministic Markdown summary block for one telemetry channel."""
    matrix = get_matrix_for_param(param_name)
    limits = limits_for_header(param_name)
    unit_suffix = f" {limits['unit']}" if limits and limits.get("unit") else ""

    lines = [f"### {param_name}"]

    if not trending_mode:
        if matrix.get("max") and stats.get("max") is not None:
            lines.append(f"- **Max:** {stats['max']:.2f}{unit_suffix} (at `{stats['max_time']}`)")
            if matrix.get("delta_alarm") and limits and limits.get("alarm") is not None:
                delta_a = stats["max"] - float(limits["alarm"])
                lines.append(f"- **Delta to Alarm ({limits['alarm']}{unit_suffix}):** {delta_a:+.2f}{unit_suffix}")
            if matrix.get("delta_trip") and limits and limits.get("trip") is not None:
                delta_t = stats["max"] - float(limits["trip"])
                lines.append(f"- **Delta to Trip ({limits['trip']}{unit_suffix}):** {delta_t:+.2f}{unit_suffix}")

        if matrix.get("min") and stats.get("min") is not None:
            lines.append(f"- **Min:** {stats['min']:.2f}{unit_suffix} (at `{stats['min_time']}`)")

        if matrix.get("avg") and stats.get("avg") is not None:
            lines.append(
                f"- **Average:** {stats['avg']:.2f}{unit_suffix} "
                f"(std: {stats.get('std', 0.0):.2f}, n={stats.get('valid_count', stats.get('count', 0))})"
            )

        status = limit_status_for_value(stats.get("max"), limits)
        if status:
            lines.append(f"- **Threshold Status:** `{status}`")

    if trending_mode in ("top", "both") and stats.get("top_5"):
        lines.append("**Top 5 Highest Readings:**")
        for rank, item in enumerate(stats["top_5"], 1):
            lines.append(f"{rank}. `{item['value']:.2f}{unit_suffix}` at `{item['time']}`")

    if trending_mode in ("bottom", "both") and stats.get("bottom_5"):
        lines.append("**Top 5 Lowest Readings:**")
        for rank, item in enumerate(stats["bottom_5"], 1):
            lines.append(f"{rank}. `{item['value']:.2f}{unit_suffix}` at `{item['time']}`")

    return "\n".join(lines)
