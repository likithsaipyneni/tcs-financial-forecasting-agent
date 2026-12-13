"""Fiscal-period helpers shared by the collector and the tools.

TCS reports on an April–March fiscal year:
    Q1 = Apr–Jun, Q2 = Jul–Sep, Q3 = Oct–Dec, Q4 = Jan–Mar.
FY27 therefore runs from 1 Apr 2026 to 31 Mar 2027.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}

_QFY_PATTERN = re.compile(r"\bQ\s?([1-4])\s*[-' ]?\s*FY\s*'?\s*(20)?(\d{2})\b", re.IGNORECASE)
_FY_RANGE_PATTERN = re.compile(r"\bQ([1-4])\s+(20\d{2})-(\d{2})\b", re.IGNORECASE)


@dataclass(frozen=True, order=True)
class FiscalQuarter:
    """A TCS fiscal quarter, e.g. Q2 FY27."""

    fy: int  # four-digit fiscal year (FY27 -> 2027)
    q: int

    @property
    def label(self) -> str:
        return f"Q{self.q} FY{self.fy % 100:02d}"

    @property
    def end_date(self) -> date:
        month = {1: 6, 2: 9, 3: 12, 4: 3}[self.q]
        year = self.fy if self.q == 4 else self.fy - 1
        day = 30 if month in (6, 9) else 31
        return date(year, month, day)

    def next(self) -> "FiscalQuarter":
        return FiscalQuarter(self.fy + 1, 1) if self.q == 4 else FiscalQuarter(self.fy, self.q + 1)

    def previous(self) -> "FiscalQuarter":
        return FiscalQuarter(self.fy - 1, 4) if self.q == 1 else FiscalQuarter(self.fy, self.q - 1)

    @classmethod
    def from_period_end(cls, year: int, month: int) -> "FiscalQuarter":
        """Map a quarter-end month (Mar/Jun/Sep/Dec) to a fiscal quarter."""
        q = {6: 1, 9: 2, 12: 3, 3: 4}.get(month)
        if q is None:
            raise ValueError(f"Not a quarter-end month: {month}")
        fy = year if q == 4 else year + 1
        return cls(fy, q)

    @classmethod
    def from_call_month(cls, year: int, month: int) -> "FiscalQuarter":
        """Results calls happen in the month after quarter end (Jan/Apr/Jul/Oct)."""
        prev_month = 12 if month == 1 else month - 1
        prev_year = year - 1 if month == 1 else year
        # Snap to nearest preceding quarter end.
        while prev_month not in (3, 6, 9, 12):
            prev_month -= 1
            if prev_month == 0:
                prev_month, prev_year = 12, prev_year - 1
        return cls.from_period_end(prev_year, prev_month)

    @classmethod
    def parse(cls, label: str) -> "FiscalQuarter":
        m = _QFY_PATTERN.search(label)
        if not m:
            raise ValueError(f"Cannot parse fiscal quarter from {label!r}")
        return cls(2000 + int(m.group(3)), int(m.group(1)))


def parse_month_year(text: str) -> tuple[int, int] | None:
    """Parse strings like 'Oct 2026' / 'Sep 2025' -> (year, month)."""
    m = re.search(r"([A-Za-z]{3})[a-z]*\s+(\d{4})", text or "")
    if not m or m.group(1).lower() not in MONTHS:
        return None
    return int(m.group(2)), MONTHS[m.group(1).lower()]


_PERIOD_ENDED_PATTERN = re.compile(
    r"(?:quarter|three months)[\w\s,&-]{0,40}?ended\s+(?:on\s+)?([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})",
    re.IGNORECASE,
)


def detect_quarter_from_text(text: str, head_chars: int = 15000) -> FiscalQuarter | None:
    """
    Detect the fiscal quarter a transcript/report covers from its opening text.

    Priority:
      1. Explicit "quarter ... ended <Month> <day>, <year>" (exchange cover letter / intro).
      2. Majority vote over "Q2 FY27"-style mentions.
    """
    head = text[:head_chars]

    m = _PERIOD_ENDED_PATTERN.search(head)
    if m and m.group(1)[:3].lower() in MONTHS:
        try:
            return FiscalQuarter.from_period_end(int(m.group(3)), MONTHS[m.group(1)[:3].lower()])
        except ValueError:
            pass

    votes: Counter[FiscalQuarter] = Counter()
    for m in _QFY_PATTERN.finditer(head):
        votes[FiscalQuarter(2000 + int(m.group(3)), int(m.group(1)))] += 1
    for m in _FY_RANGE_PATTERN.finditer(head):
        votes[FiscalQuarter(int(m.group(2)) + 1, int(m.group(1)))] += 1
    if votes:
        return votes.most_common(1)[0][0]
    return None
