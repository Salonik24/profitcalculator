from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class DayRecord:
    """Represents a single day's Excel file metadata and extracted profit."""

    day_of_year: int
    month: int
    day: int
    date_label: str
    profit: int
    file_name: str
    file_id: Optional[str] = None
    source: str = "google_drive"


@dataclass(frozen=True)
class DateRangePlan:
    """Resolved date-range query plan."""

    start_month: int
    start_day: int
    end_month: int
    end_day: int
    operation: str = "sum"  # sum | avg | min | max | count | list
    router_used: str = "deterministic"


@dataclass(frozen=True)
class TokenUsage:
    """Token consumption metrics for a single query."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_naive_tokens: int = 0
    provider: str = "deterministic"
    model: str = "rule-based"

    @property
    def tokens_saved(self) -> int:
        return max(0, self.estimated_naive_tokens - self.total_tokens)


@dataclass
class QueryResult:
    """Complete RAG execution result with retrieved Excel records and token metrics."""

    query: str
    answer: str
    plan: DateRangePlan
    records: list[DayRecord] = field(default_factory=list)
    computed_value: float | int = 0
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    error: Optional[str] = None
