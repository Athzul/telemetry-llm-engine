"""Pure conversion and sensor-identifier extraction helpers.

All functions are pure (no side-effects, no global state) for easy unit testing.
"""

import re
from typing import Optional


def safe_float(val) -> Optional[float]:
    """Convert an arbitrary value to float, returning None on failure.

    Handles both dot and comma decimal separators (e.g. '74,5' -> 74.5).
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s == "":
        return None
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def is_mvar_col(header_name: str) -> bool:
    """Return True if the column header represents a reactive power (MVAR) channel."""
    return "MVAR" in str(header_name).upper()


def detect_unit_from_name(name: str) -> Optional[str]:
    """Extract the asset/unit identifier from a telemetry header name.

    Examples:
        'Unit 1 Thrust Bearing Temp' -> '1'
        'Turbine 3 Active Power (MW)' -> '3'
        'TX2 Transformer Winding Temp' -> '2'
        'Ambient Temperature' -> None
    """
    text = str(name or "").strip()

    match = re.match(r"^(?:unit|turbine|asset|gen|machine)\s*(\d+)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1)

    tx_match = re.search(r"\b(?:TX|TR|MTR|STR)(\d+)\b", text, flags=re.IGNORECASE)
    if tx_match:
        return tx_match.group(1)

    return None


def get_lower_limit_for_average(param_name: str) -> Optional[float]:
    """Return an operational floor for computing averages to exclude idle/offline zeros.

    Returns None when all valid values should be included.
    """
    upper = str(param_name).upper()
    if "EXCITATION" in upper or "PHASE CURRENT" in upper:
        return 5.0
    if "VOLTAGE" in upper:
        return 1.0
    if "FLOW RATE" in upper:
        return 0.0
    return None
