"""Unified date/time row filtering for time-series telemetry tables.

Expects ``row[0]`` to be a timestamp string in ``DD/MM/YYYY HH:MM:SS``,
``DD/MM/YYYY HH:MM``, or ISO ``YYYY-MM-DD HH:MM:SS`` format.
"""

from datetime import date, datetime
import logging
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

MONTH_NAMES_EN = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _parse_row_date(time_str: str) -> Optional[date]:
    """Parse the date portion of a row timestamp supporting DD/MM/YYYY and YYYY-MM-DD."""
    date_part = str(time_str).strip().split()[0]
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(date_part, fmt).date()
        except ValueError:
            continue
    return None


def filter_rows_by_date(
    rows: List,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    start_month: Optional[int] = None,
    end_month: Optional[int] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    date_filter: Optional[str] = None,
    month_filter: Optional[int] = None,
    year_filter: Optional[int] = None,
) -> Tuple[List, str]:
    """Filter telemetry rows by date/range criteria and return ``(filtered_rows, summary)``.

    Priority (first matching branch wins):
        1. ``start_date`` + ``end_date`` (DD/MM/YYYY)
        2. ``start_month`` + ``end_month`` + ``start_year``
        3. ``start_year`` + ``end_year``
        4. ``date_filter`` (DD/MM/YYYY)
        5. ``month_filter`` and/or ``year_filter``
    """
    filtered_rows: List = []

    if start_date and end_date:
        try:
            start_dt = datetime.strptime(start_date, "%d/%m/%Y").date()
            end_dt = datetime.strptime(end_date, "%d/%m/%Y").date()
        except ValueError:
            logger.warning("Invalid date range format: %s - %s", start_date, end_date)
            return rows, ""

        for row in rows:
            if not row:
                continue
            row_dt = _parse_row_date(str(row[0]))
            if row_dt and start_dt <= row_dt <= end_dt:
                filtered_rows.append(row)

        return filtered_rows, f"Filtered by date range: {start_date} to {end_date}"

    if start_month and end_month and start_year:
        target_end_year = end_year if end_year is not None else start_year
        for row in rows:
            if not row:
                continue
            row_dt = _parse_row_date(str(row[0]))
            if not row_dt:
                continue
            if (start_year, start_month) <= (row_dt.year, row_dt.month) <= (target_end_year, end_month):
                filtered_rows.append(row)

        s_name = MONTH_NAMES_EN[start_month - 1]
        e_name = MONTH_NAMES_EN[end_month - 1]
        return filtered_rows, f"Filtered by month range: {s_name} {start_year} to {e_name} {target_end_year}"

    if start_year and end_year:
        for row in rows:
            if not row:
                continue
            row_dt = _parse_row_date(str(row[0]))
            if row_dt and start_year <= row_dt.year <= end_year:
                filtered_rows.append(row)

        return filtered_rows, f"Filtered by year range: {start_year} to {end_year}"

    if date_filter is not None:
        try:
            target_dt = datetime.strptime(date_filter, "%d/%m/%Y").date()
        except ValueError:
            return rows, ""

        for row in rows:
            if not row:
                continue
            row_dt = _parse_row_date(str(row[0]))
            if row_dt == target_dt:
                filtered_rows.append(row)

        return filtered_rows, f"Filtered by date: {date_filter}"

    if month_filter is not None or year_filter is not None:
        for row in rows:
            if not row:
                continue
            row_dt = _parse_row_date(str(row[0]))
            if not row_dt:
                continue
            if month_filter is not None and row_dt.month != month_filter:
                continue
            if year_filter is not None and row_dt.year != year_filter:
                continue
            filtered_rows.append(row)

        parts = []
        if month_filter is not None:
            parts.append(f"month={MONTH_NAMES_EN[month_filter - 1]}")
        if year_filter is not None:
            parts.append(f"year={year_filter}")
        return filtered_rows, f"Filtered by {', '.join(parts)}"

    return rows, ""
