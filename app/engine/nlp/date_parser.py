"""Bilingual (English + Indonesian) natural-language date & time parser.

Extracts date ranges, month ranges, year ranges, single dates, and specific
clock times from user queries before running deterministic aggregation.
"""

import re
from datetime import datetime
from typing import List, Optional, Tuple

_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "januari": 1, "februari": 2, "maret": 3, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "oktober": 10, "desember": 12,
}

_MONTH_PATTERNS = {
    name: re.compile(r"\b" + re.escape(name) + r"\b")
    for name in _MONTH_MAP
}

_MONTH_REGEX_GROUP = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))


def extract_date_range_filters(
    question: str,
) -> Tuple[Optional[Tuple[str, str]], Optional[Tuple[int, int, int]], Optional[Tuple[int, int]]]:
    """Parse range-style filters: ``(date_range, month_range, year_range)``."""
    q = (question or "").lower()
    date_range = None
    month_range = None
    year_range = None

    # 1. Numeric DD/MM/YYYY - DD/MM/YYYY or DD-MM-YYYY to DD-MM-YYYY
    m = re.search(
        r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\s*(?:-|–|to|sampai|hingga|s/d)\s*(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b",
        q,
    )
    if m:
        d1, mo1, y1, d2, mo2, y2 = m.groups()
        date_range = (f"{d1.zfill(2)}/{mo1.zfill(2)}/{y1}", f"{d2.zfill(2)}/{mo2.zfill(2)}/{y2}")
        return date_range, None, None

    # 2. ISO YYYY-MM-DD to YYYY-MM-DD
    m_iso = re.search(
        r"\b(\d{4})-(\d{2})-(\d{2})\s*(?:-|–|to|sampai|s/d)\s*(\d{4})-(\d{2})-(\d{2})\b",
        q,
    )
    if m_iso:
        y1, mo1, d1, y2, mo2, d2 = m_iso.groups()
        date_range = (f"{d1}/{mo1}/{y1}", f"{d2}/{mo2}/{y2}")
        return date_range, None, None

    # 3. Month range: "January - March 2026" / "Januari sampai Maret 2026"
    m_month = re.search(
        rf"\b({_MONTH_REGEX_GROUP})\s*(?:-|–|to|sampai|hingga|s/d)\s*({_MONTH_REGEX_GROUP})\s+(\d{{4}})\b",
        q,
    )
    if m_month:
        mo1_name, mo2_name, yr = m_month.groups()
        month_range = (_MONTH_MAP[mo1_name], _MONTH_MAP[mo2_name], int(yr))
        return None, month_range, None

    # 4. Year range: "2024-2026" or "2024 to 2026"
    m_year = re.search(r"\b(20\d{2})\s*(?:-|–|to|sampai|s/d)\s*(20\d{2})\b", q)
    if m_year:
        y1, y2 = int(m_year.group(1)), int(m_year.group(2))
        if y1 <= y2:
            year_range = (y1, y2)

    return date_range, month_range, year_range


def extract_date_month_year_filters(
    question: str,
) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """Parse single-point filters: ``(date_filter, month_filter, year_filter)``."""
    q = (question or "").lower()

    # DD/MM/YYYY or DD-MM-YYYY
    m_date = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", q)
    if m_date:
        d, mo, y = m_date.groups()
        return f"{d.zfill(2)}/{mo.zfill(2)}/{y}", None, None

    # ISO YYYY-MM-DD
    m_iso = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", q)
    if m_iso:
        y, mo, d = m_iso.groups()
        return f"{d}/{mo}/{y}", None, None

    # Named month + optional year
    month_val = None
    for name, num in _MONTH_MAP.items():
        if _MONTH_PATTERNS[name].search(q):
            month_val = num
            break

    year_val = None
    m_yr = re.search(r"\b(20\d{2})\b", q)
    if m_yr:
        year_val = int(m_yr.group(1))

    return None, month_val, year_val


def detect_time_specific_request(question: str) -> Optional[str]:
    """Detect if the user asks for a specific timestamp/clock hour (e.g. 'at 14:00')."""
    q = (question or "").lower()
    m = re.search(r"\b(?:at|jam|pukul|@)\s*(\d{1,2})[:.](\d{2})\b", q)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}"
    return None


def find_closest_time_row(
    rows: List[List],
    target_time_str: str,
) -> Tuple[Optional[int], Optional[str], bool]:
    """Locate the row index whose clock time is closest to ``target_time_str`` (HH:MM)."""
    try:
        target_dt = datetime.strptime(target_time_str, "%H:%M")
        target_minutes = target_dt.hour * 60 + target_dt.minute
    except ValueError:
        return None, None, False

    best_idx = None
    best_time = None
    best_diff = float("inf")

    for idx, row in enumerate(rows):
        if not row:
            continue
        parts = str(row[0]).strip().split()
        if len(parts) < 2:
            continue
        hm = parts[1].split(":")
        if len(hm) < 2:
            continue
        try:
            row_minutes = int(hm[0]) * 60 + int(hm[1])
        except ValueError:
            continue
        diff = abs(row_minutes - target_minutes)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx
            best_time = str(row[0])
            if diff == 0:
                return best_idx, best_time, True

    return best_idx, best_time, best_diff == 0
