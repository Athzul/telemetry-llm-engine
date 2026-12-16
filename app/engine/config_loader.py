"""Externalized threshold and sensor matrix loader.

Loads generic equipment monitoring thresholds from ``config/thresholds.json``
(or the path specified by ``THRESHOLDS_CONFIG_PATH``).
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "thresholds.json"


def load_threshold_config(
    config_path: str | Path | None = None,
) -> Tuple[Dict[str, Dict[str, bool]], Dict[str, Dict[str, Any]]]:
    """Load ``(PARAMETER_MATRIX, LIMITS)`` from a JSON configuration file."""
    path = Path(config_path or os.getenv("THRESHOLDS_CONFIG_PATH", _DEFAULT_CONFIG_PATH))
    if not path.exists():
        return {}, {}
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("parameter_matrix", {}), payload.get("limits", {})


PARAMETER_MATRIX, LIMITS = load_threshold_config()
