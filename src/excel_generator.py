from __future__ import annotations

import datetime as dt
import io
import re
from pathlib import Path
from typing import Iterator

import openpyxl

# Non-leap reference year guarantees exact 365 days (1 Jan -> 31 Dec).
REFERENCE_YEAR = 2025

MONTH_ABBR = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}

ABBR_TO_MONTH = {v.lower(): k for k, v in MONTH_ABBR.items()}
ABBR_TO_MONTH.update(
    {
        "january": 1,
        "february": 2,
        "march": 3,
        "april": 4,
        "may": 5,
        "june": 6,
        "july": 7,
        "august": 8,
        "september": 9,
        "sept": 9,
        "october": 10,
        "november": 11,
        "december": 12,
    }
)

DAYS_IN_MONTH = {
    1: 31,
    2: 28,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}

_FILENAME_RE = re.compile(
    r"^day_(\d{3})_(\d{2})_([A-Za-z]+)\.xlsx$", re.IGNORECASE
)
_FLEX_DATE_RE = re.compile(r"(\d{1,2})\s*[-_ ]\s*([A-Za-z]+)", re.IGNORECASE)
_PROFIT_RE = re.compile(r"(?:Rs\.?\s*)?(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_INLINE_DATE_RE = re.compile(r"Date\s*:\s*([^,\n]+)", re.IGNORECASE)
_INLINE_PROFIT_RE = re.compile(r"Profit\s*:\s*(.+)$", re.IGNORECASE)


def to_day_of_year(month: int, day: int) -> int:
    """Convert (month, day) in a 365-day non-leap year to 1..365."""
    d = dt.date(REFERENCE_YEAR, month, day)
    return d.timetuple().tm_yday


def from_day_of_year(day_of_year: int) -> tuple[int, int]:
    """Convert 1..365 to (month, day) in a 365-day non-leap year."""
    if not 1 <= day_of_year <= 365:
        raise ValueError(f"day_of_year must be between 1 and 365, got {day_of_year}")
    d = dt.date(REFERENCE_YEAR, 1, 1) + dt.timedelta(days=day_of_year - 1)
    return d.month, d.day


def format_date_label(month: int, day: int) -> str:
    """Format month and day like '1 Jan' or '31 Dec'."""
    return f"{day} {MONTH_ABBR[month]}"


def format_filename(day_of_year: int, month: int, day: int) -> str:
    """Canonical Excel filename for Google Drive metadata indexing."""
    return f"day_{day_of_year:03d}_{day:02d}_{MONTH_ABBR[month]}.xlsx"


def iter_year_days() -> Iterator[tuple[int, int, int, str, str, int]]:
    """Yield (day_of_year, month, day, date_label, file_name, profit) for all 365 days."""
    current = dt.date(REFERENCE_YEAR, 1, 1)
    for idx in range(1, 366):
        month, day = current.month, current.day
        yield (
            idx,
            month,
            day,
            format_date_label(month, day),
            format_filename(idx, month, day),
            idx,
        )
        current += dt.timedelta(days=1)


def build_excel_bytes(date_label: str, profit: int) -> bytes:
    """Build an in-memory .xlsx workbook containing Date and Profit."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "ProfitData"
    ws["A1"] = "Date"
    ws["B1"] = "Profit"
    ws["A2"] = date_label
    ws["B2"] = f"Rs. {profit}"
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 14

    buffer = io.BytesIO()
    wb.save(buffer)
    wb.close()
    return buffer.getvalue()


def parse_profit_value(raw_value: object) -> int:
    """Parse profit values such as 'Rs. 28', 'Rs.28', or 28 into an integer."""
    if isinstance(raw_value, (int, float)):
        return int(round(raw_value))
    text = str(raw_value).strip()
    match = _PROFIT_RE.search(text)
    if not match:
        raise ValueError(f"Could not parse profit from value: {raw_value!r}")
    return int(round(float(match.group(1))))


def parse_excel_bytes(raw_bytes: bytes, fallback_filename: str = "") -> tuple[str, int]:
    """Read Date and Profit from an uploaded .xlsx file."""
    wb = openpyxl.load_workbook(
        io.BytesIO(raw_bytes), data_only=True, read_only=True
    )
    try:
        ws = wb.active
        rows = [
            [cell for cell in row if cell is not None]
            for row in ws.iter_rows(values_only=True)
        ]
        rows = [row for row in rows if row]
    finally:
        wb.close()

    if not rows:
        raise ValueError(f"Workbook {fallback_filename!r} is empty")

    # Case 1: Standard tabular Excel (Row 1: Date | Profit, Row 2: 1 Jan | Rs. 1)
    if len(rows) >= 2 and len(rows[0]) >= 2 and len(rows[1]) >= 2:
        header_a = str(rows[0][0]).strip().lower()
        header_b = str(rows[0][1]).strip().lower()
        if "date" in header_a and "profit" in header_b:
            date_label = str(rows[1][0]).strip()
            profit = parse_profit_value(rows[1][1])
            return date_label, profit

    # Case 2: Key-value rows or single-cell text like "Date: 1 Jan, Profit: Rs. 1"
    flat_text = " ".join(str(cell).strip() for row in rows for cell in row)
    date_match = _INLINE_DATE_RE.search(flat_text)
    profit_match = _INLINE_PROFIT_RE.search(flat_text)
    if date_match and profit_match:
        return date_match.group(1).strip(), parse_profit_value(profit_match.group(1))

    # Case 3: First two cells without headers
    if len(rows[0]) >= 2:
        return str(rows[0][0]).strip(), parse_profit_value(rows[0][1])

    raise ValueError(
        f"Unsupported Excel layout in {fallback_filename!r}: {rows[:3]!r}"
    )


def parse_date_from_filename(file_name: str) -> tuple[int, int, int] | None:
    """Extract (day_of_year, month, day) from an Excel filename."""
    match = _FILENAME_RE.match(file_name.strip())
    if match:
        day_of_year = int(match.group(1))
        day = int(match.group(2))
        month = ABBR_TO_MONTH.get(match.group(3).lower())
        if month and 1 <= day_of_year <= 365:
            return day_of_year, month, day

    stem = Path(file_name).stem
    flex_match = _FLEX_DATE_RE.search(stem)
    if flex_match:
        day = int(flex_match.group(1))
        month = ABBR_TO_MONTH.get(flex_match.group(2).lower())
        if month and 1 <= day <= DAYS_IN_MONTH[month]:
            return to_day_of_year(month, day), month, day

    return None


def generate_local_excel_files(output_dir: str | Path) -> list[Path]:
    """Create all 365 individual .xlsx files locally."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    created_paths: list[Path] = []
    for _, _, _, date_label, file_name, profit in iter_year_days():
        file_path = target_dir / file_name
        file_path.write_bytes(build_excel_bytes(date_label, profit))
        created_paths.append(file_path)
    return created_paths
