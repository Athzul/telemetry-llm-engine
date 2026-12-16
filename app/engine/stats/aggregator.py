"""Deterministic statistical aggregator for industrial time-series telemetry.

Computes exact per-channel statistics (max, min, mean, std, top-5, bottom-5)
with sensor-fault outlier filtering before any context is sent to the LLM.
This prevents numerical hallucination in downstream LLM synthesis.
"""

import statistics
from typing import Any, Dict, List, Optional

from ..preprocessing.converters import (
    detect_unit_from_name,
    get_lower_limit_for_average,
    is_mvar_col,
    safe_float,
)
from ..preprocessing.filters import filter_rows_by_date

# Sensor channels where extreme readings (>= 200 °C or PLC overflow values like 32768/65534)
# indicate sensor faults rather than real thermal measurements.
_TEMP_SENSOR_KEYWORDS = (
    "BEARING", "WINDING", "COOLING AIR", "TEMP", "THERMAL",
)
_SENSOR_FAULT_CUTOFF = 200.0


class DataStatsBuilder:
    """Pure, stateless statistical engine for tabular telemetry rows."""

    @staticmethod
    def build_stats(
        headers: List[str],
        rows: List[List[Any]],
        *,
        month_filter: Optional[int] = None,
        date_filter: Optional[str] = None,
        year_filter: Optional[int] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_month: Optional[int] = None,
        end_month: Optional[int] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute deterministic per-parameter statistics over filtered rows."""
        mw_index_by_unit: Dict[str, List[int]] = {}
        mvar_index_by_unit: Dict[str, List[int]] = {}

        for col_idx, name in enumerate(headers):
            name_upper = str(name).upper()
            unit_no = detect_unit_from_name(name)
            if unit_no is None:
                continue
            if "MW" in name_upper and not is_mvar_col(name):
                mw_index_by_unit.setdefault(unit_no, []).append(col_idx)
            if is_mvar_col(name):
                mvar_index_by_unit.setdefault(unit_no, []).append(col_idx)

        if not headers or not rows:
            return {
                "per_param": {},
                "mw_index_by_unit": mw_index_by_unit,
                "mvar_index_by_unit": mvar_index_by_unit,
                "filtered_row_count": 0,
                "filter_info": "",
            }

        filtered_rows, filter_info = filter_rows_by_date(
            rows,
            start_date=start_date,
            end_date=end_date,
            start_month=start_month,
            end_month=end_month,
            start_year=start_year,
            end_year=end_year,
            date_filter=date_filter,
            month_filter=month_filter,
            year_filter=year_filter,
        )

        if not filtered_rows:
            return {
                "per_param": {},
                "mw_index_by_unit": mw_index_by_unit,
                "mvar_index_by_unit": mvar_index_by_unit,
                "filtered_row_count": 0,
                "filter_info": filter_info,
            }

        per_param: Dict[str, Dict[str, Any]] = {}

        for col_idx in range(1, len(headers)):
            param_name = str(headers[col_idx])
            param_upper = param_name.upper()
            is_temp = any(kw in param_upper for kw in _TEMP_SENSOR_KEYWORDS)
            lower_limit = get_lower_limit_for_average(param_name)

            entries = []
            for row_idx, row in enumerate(filtered_rows):
                if col_idx >= len(row):
                    continue
                val = safe_float(row[col_idx])
                if val is None:
                    continue
                # Filter out common PLC/SCADA sensor-fault overflow artifacts
                if is_temp and (val >= _SENSOR_FAULT_CUTOFF or val < -20.0):
                    continue
                entries.append({
                    "value": val,
                    "time": str(row[0]),
                    "row_index": row_idx,
                })

            if not entries:
                continue

            sorted_desc = sorted(entries, key=lambda x: x["value"], reverse=True)
            sorted_asc = sorted(entries, key=lambda x: x["value"])

            values_for_avg = [
                e["value"] for e in entries
                if lower_limit is None or e["value"] >= lower_limit
            ]
            avg_val = (
                sum(values_for_avg) / len(values_for_avg)
                if values_for_avg
                else None
            )
            std_val = (
                statistics.stdev(values_for_avg)
                if len(values_for_avg) > 1
                else 0.0
            )

            per_param[param_name] = {
                "col_index": col_idx,
                "unit": detect_unit_from_name(param_name),
                "count": len(entries),
                "valid_count": len(values_for_avg),
                "lower_limit": lower_limit,
                "max": sorted_desc[0]["value"],
                "max_time": sorted_desc[0]["time"],
                "max_row_index": sorted_desc[0]["row_index"],
                "min": sorted_asc[0]["value"],
                "min_time": sorted_asc[0]["time"],
                "min_row_index": sorted_asc[0]["row_index"],
                "avg": avg_val,
                "std": std_val,
                "top_5": sorted_desc[:5],
                "bottom_5": sorted_asc[:5],
            }

        return {
            "per_param": per_param,
            "mw_index_by_unit": mw_index_by_unit,
            "mvar_index_by_unit": mvar_index_by_unit,
            "filtered_row_count": len(filtered_rows),
            "filter_info": filter_info,
        }
