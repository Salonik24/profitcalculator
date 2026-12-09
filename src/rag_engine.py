from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional

from src.drive_client import ExcelStore
from src.excel_generator import (
    ABBR_TO_MONTH,
    DAYS_IN_MONTH,
    format_date_label,
    from_day_of_year,
    to_day_of_year,
)
from src.models import DateRangePlan, DayRecord, QueryResult, TokenUsage
from src.token_counter import count_tokens, estimate_naive_rag_tokens

COMPACT_SYSTEM_PROMPT = (
    'Return JSON only for 365-day non-leap date range & op '
    '(sum|avg|min|max|count|list): {"s":"MM-DD","e":"MM-DD","op":"sum"}'
)

_ORDINAL_MAP = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
}

_MONTH_NAMES_PATTERN = (
    r"january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec"
)

_DATE_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_NAMES_PATTERN})\b",
    re.IGNORECASE,
)
_DATE_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_NAMES_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_MONTH_ONLY_RE = re.compile(rf"\b({_MONTH_NAMES_PATTERN})\b", re.IGNORECASE)


def _detect_operation(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ("average", "avg", "mean")):
        return "avg"
    if any(w in q for w in ("maximum", "max", "highest", "peak", "best")):
        return "max"
    if any(w in q for w in ("minimum", "min", "lowest", "worst")):
        return "min"
    if any(w in q for w in ("how many days", "number of days", "count")):
        return "count"
    if any(w in q for w in ("list", "show all", "breakdown")):
        return "list"
    return "sum"


def _extract_explicit_dates(query: str) -> list[tuple[int, int]]:
    """Find ordered (month, day) mentions preserving their position in text."""
    found: list[tuple[int, int, int]] = []
    used_spans: list[tuple[int, int]] = []

    for m in _DATE_DAY_MONTH_RE.finditer(query):
        day = int(m.group(1))
        month = ABBR_TO_MONTH[m.group(2).lower()]
        if 1 <= day <= DAYS_IN_MONTH[month]:
            found.append((m.start(), month, day))
            used_spans.append(m.span())

    for m in _DATE_MONTH_DAY_RE.finditer(query):
        span = m.span()
        if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in used_spans):
            continue
        month = ABBR_TO_MONTH[m.group(1).lower()]
        day = int(m.group(2))
        if 1 <= day <= DAYS_IN_MONTH[month]:
            found.append((m.start(), month, day))
            used_spans.append(span)

    found.sort(key=lambda item: item[0])
    return [(month, day) for _, month, day in found]


def parse_query_deterministic(query: str) -> Optional[DateRangePlan]:
    """Resolve common natural-language date range queries using 0 LLM tokens."""
    q = query.strip()
    ql = q.lower()
    op = _detect_operation(q)

    # 1. Explicit two-date range (e.g., "1st to 7th Jan", "from March 10 to March 20")
    explicit_dates = _extract_explicit_dates(q)
    if len(explicit_dates) >= 2:
        (sm, sd), (em, ed) = explicit_dates[0], explicit_dates[1]
        if to_day_of_year(sm, sd) > to_day_of_year(em, ed):
            sm, sd, em, ed = em, ed, sm, sd
        return DateRangePlan(sm, sd, em, ed, op, "deterministic")

    # Handle "1st to 7th January" where month only appears on the second day
    shared_month_range = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:to|-|through|until|and)\s*"
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_NAMES_PATTERN})\b",
        ql,
    )
    if shared_month_range:
        d1 = int(shared_month_range.group(1))
        d2 = int(shared_month_range.group(2))
        month = ABBR_TO_MONTH[shared_month_range.group(3).lower()]
        max_d = DAYS_IN_MONTH[month]
        if 1 <= d1 <= max_d and 1 <= d2 <= max_d:
            sd, ed = min(d1, d2), max(d1, d2)
            return DateRangePlan(month, sd, month, ed, op, "deterministic")

    # 2. Month-scoped relative ranges ("first week of March", "last 5 days of Feb")
    month_match = _MONTH_ONLY_RE.search(ql)
    if month_match and not explicit_dates:
        month = ABBR_TO_MONTH[month_match.group(1).lower()]
        max_d = DAYS_IN_MONTH[month]

        m_first_n = re.search(r"\bfirst\s+(\d+)\s+days?\b", ql)
        if m_first_n:
            n = min(max_d, max(1, int(m_first_n.group(1))))
            return DateRangePlan(month, 1, month, n, op, "deterministic")

        m_last_n = re.search(r"\blast\s+(\d+)\s+days?\b", ql)
        if m_last_n:
            n = min(max_d, max(1, int(m_last_n.group(1))))
            return DateRangePlan(month, max_d - n + 1, month, max_d, op, "deterministic")

        if "last week" in ql:
            return DateRangePlan(month, max(1, max_d - 6), month, max_d, op, "deterministic")

        m_week_ord = re.search(
            r"\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+week\b", ql
        )
        m_week_num = re.search(r"\bweek\s*(\d+)\b", ql)
        if m_week_ord or m_week_num:
            w = (
                _ORDINAL_MAP[m_week_ord.group(1)]
                if m_week_ord
                else int(m_week_num.group(1))
            )
            sd = min(max_d, (w - 1) * 7 + 1)
            ed = min(max_d, w * 7)
            return DateRangePlan(month, sd, month, ed, op, "deterministic")

        # Whole month query
        return DateRangePlan(month, 1, month, max_d, op, "deterministic")

    # 3. Single explicit date ("profit on 15 Aug")
    if len(explicit_dates) == 1:
        m, d = explicit_dates[0]
        return DateRangePlan(m, d, m, d, op, "deterministic")

    # 4. Year-level weeks / N-days
    if "last week" in ql:
        sm, sd = from_day_of_year(359)
        return DateRangePlan(sm, sd, 12, 31, op, "deterministic")

    m_first_n_year = re.search(r"\bfirst\s+(\d+)\s+days?\b", ql)
    if m_first_n_year:
        n = min(365, max(1, int(m_first_n_year.group(1))))
        em, ed = from_day_of_year(n)
        return DateRangePlan(1, 1, em, ed, op, "deterministic")

    m_last_n_year = re.search(r"\blast\s+(\d+)\s+days?\b", ql)
    if m_last_n_year:
        n = min(365, max(1, int(m_last_n_year.group(1))))
        sm, sd = from_day_of_year(366 - n)
        return DateRangePlan(sm, sd, 12, 31, op, "deterministic")

    m_year_week = re.search(
        r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\s+week\b", ql
    )
    if m_year_week:
        w = _ORDINAL_MAP[m_year_week.group(1)]
        sdoy = (w - 1) * 7 + 1
        edoy = min(365, w * 7)
        sm, sd = from_day_of_year(sdoy)
        em, ed = from_day_of_year(edoy)
        return DateRangePlan(sm, sd, em, ed, op, "deterministic")

    m_week_n = re.search(r"\bweek\s+(\d{1,2})\b", ql)
    if m_week_n:
        w = max(1, min(53, int(m_week_n.group(1))))
        sdoy = min(365, (w - 1) * 7 + 1)
        edoy = min(365, w * 7)
        sm, sd = from_day_of_year(sdoy)
        em, ed = from_day_of_year(edoy)
        return DateRangePlan(sm, sd, em, ed, op, "deterministic")

    # 5. Quarters & Halves
    if re.search(r"\b(q1|first quarter|1st quarter)\b", ql):
        return DateRangePlan(1, 1, 3, 31, op, "deterministic")
    if re.search(r"\b(q2|second quarter|2nd quarter)\b", ql):
        return DateRangePlan(4, 1, 6, 30, op, "deterministic")
    if re.search(r"\b(q3|third quarter|3rd quarter)\b", ql):
        return DateRangePlan(7, 1, 9, 30, op, "deterministic")
    if re.search(r"\b(q4|fourth quarter|4th quarter)\b", ql):
        return DateRangePlan(10, 1, 12, 31, op, "deterministic")
    if re.search(r"\b(h1|first half)\b", ql):
        return DateRangePlan(1, 1, 6, 30, op, "deterministic")
    if re.search(r"\b(h2|second half)\b", ql):
        return DateRangePlan(7, 1, 12, 31, op, "deterministic")

    # 6. Full year
    if any(
        phrase in ql
        for phrase in ("entire year", "whole year", "full year", "all year", "365 days")
    ):
        return DateRangePlan(1, 1, 12, 31, op, "deterministic")

    # 7. Day / File N ("day 45", "file 100")
    m_day_num = re.search(r"\b(?:day|file)\s+#?(\d{1,3})\b", ql)
    if m_day_num:
        doy = int(m_day_num.group(1))
        if 1 <= doy <= 365:
            m, d = from_day_of_year(doy)
            return DateRangePlan(m, d, m, d, op, "deterministic")

    return None


def _parse_mm_dd(mm_dd: str) -> tuple[int, int]:
    parts = mm_dd.strip().split("-")
    if len(parts) != 2:
        raise ValueError(f"Expected MM-DD, got {mm_dd!r}")
    month = int(parts[0])
    day = int(parts[1])
    if not (1 <= month <= 12 and 1 <= day <= DAYS_IN_MONTH[month]):
        raise ValueError(f"Invalid non-leap calendar date: {mm_dd!r}")
    return month, day


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"LLM did not return JSON: {raw_text!r}")
    return json.loads(cleaned[start : end + 1])


class LLMClient:
    """Thin multi-provider wrapper (Gemini or OpenAI) returning text + exact token counts."""

    def __init__(
        self,
        provider: str = "gemini",
        api_key: str = "",
        model: str = "",
    ):
        self.provider = provider.lower().strip()
        self.api_key = api_key.strip()
        if self.provider == "gemini":
            self.model = model.strip() or "gemini-2.5-flash"
        elif self.provider == "openai":
            self.model = model.strip() or "gpt-4o-mini"
        else:
            self.model = "rule-based"

    def is_configured(self) -> bool:
        if self.provider == "gemini":
            return bool(self.api_key or os.getenv("GEMINI_API_KEY"))
        if self.provider == "openai":
            return bool(self.api_key or os.getenv("OPENAI_API_KEY"))
        return False

    def complete(self, system_prompt: str, user_prompt: str, max_output_tokens: int = 80) -> tuple[str, int, int, int]:
        if self.provider == "gemini":
            from google import genai
            from google.genai import types

            key = self.api_key or os.getenv("GEMINI_API_KEY", "")
            client = genai.Client(api_key=key)
            config_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": 0.0,
                "max_output_tokens": max_output_tokens,
            }
            if max_output_tokens <= 80:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            resp = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            text = resp.text or ""
            meta = getattr(resp, "usage_metadata", None)
            prompt_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
            comp_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
            total_tok = int(getattr(meta, "total_token_count", 0) or (prompt_tok + comp_tok))
            if total_tok == 0:
                prompt_tok = count_tokens(system_prompt) + count_tokens(user_prompt)
                comp_tok = count_tokens(text)
                total_tok = prompt_tok + comp_tok
            return text, prompt_tok, comp_tok, total_tok

        if self.provider == "openai":
            from openai import OpenAI

            key = self.api_key or os.getenv("OPENAI_API_KEY", "")
            client = OpenAI(api_key=key)
            resp = client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                max_tokens=max_output_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            total_tok = int(getattr(usage, "total_tokens", 0) or (prompt_tok + comp_tok))
            return text, prompt_tok, comp_tok, total_tok

        raise ValueError(f"Unsupported LLM provider: {self.provider!r}")


def _compute_aggregation(records: list[DayRecord], operation: str) -> float | int:
    if not records:
        return 0
    profits = [r.profit for r in records]
    if operation == "sum":
        return sum(profits)
    if operation == "avg":
        return round(sum(profits) / len(profits), 2)
    if operation == "max":
        return max(profits)
    if operation == "min":
        return min(profits)
    if operation == "count":
        return len(profits)
    return sum(profits)


def _format_deterministic_answer(
    plan: DateRangePlan, records: list[DayRecord], value: float | int
) -> str:
    if not records:
        return "No matching Excel files were found for the requested date range."

    start_label = format_date_label(plan.start_month, plan.start_day)
    end_label = format_date_label(plan.end_month, plan.end_day)
    range_str = (
        start_label
        if start_label == end_label
        else f"{start_label} to {end_label}"
    )

    if plan.operation == "sum":
        return (
            f"Total profit from **{range_str}** ({len(records)} files retrieved): "
            f"**Rs. {value:,}**"
        )
    if plan.operation == "avg":
        return (
            f"Average daily profit from **{range_str}** ({len(records)} files retrieved): "
            f"**Rs. {value}**"
        )
    if plan.operation == "max":
        best = max(records, key=lambda r: r.profit)
        return (
            f"Maximum profit from **{range_str}**: **Rs. {best.profit:,}** "
            f"(on {best.date_label}, `{best.file_name}`)"
        )
    if plan.operation == "min":
        worst = min(records, key=lambda r: r.profit)
        return (
            f"Minimum profit from **{range_str}**: **Rs. {worst.profit:,}** "
            f"(on {worst.date_label}, `{worst.file_name}`)"
        )
    if plan.operation == "count":
        return f"Retrieved **{len(records)}** Excel files for **{range_str}**."
    total = sum(r.profit for r in records)
    return (
        f"Retrieved **{len(records)}** Excel files for **{range_str}** "
        f"(Combined Profit: **Rs. {total:,}**)."
    )


class RAGEngine:
    """Minimum-token RAG engine backed by Google Drive (or local demo) Excel files."""

    def __init__(self, store: ExcelStore, llm_client: Optional[LLMClient] = None):
        self.store = store
        self.llm_client = llm_client

    def _route_with_compact_llm(self, query: str) -> tuple[DateRangePlan, int, int, int]:
        if not self.llm_client or not self.llm_client.is_configured():
            raise RuntimeError(
                "This query requires the LLM router, but no Gemini/OpenAI API key is configured. "
                "Add an API key in the sidebar or rephrase using an explicit date range."
            )
        raw, pt, ct, tt = self.llm_client.complete(
            COMPACT_SYSTEM_PROMPT, query, max_output_tokens=64
        )
        payload = _extract_json_object(raw)
        sm, sd = _parse_mm_dd(payload["s"])
        em, ed = _parse_mm_dd(payload["e"])
        if to_day_of_year(sm, sd) > to_day_of_year(em, ed):
            sm, sd, em, ed = em, ed, sm, sd
        op = str(payload.get("op", "sum")).lower()
        if op not in {"sum", "avg", "min", "max", "count", "list"}:
            op = "sum"
        return DateRangePlan(sm, sd, em, ed, op, "compact_llm"), pt, ct, tt

    def query(self, user_query: str, mode: str = "hybrid") -> QueryResult:
        """Execute a natural-language query using the chosen token-optimization mode.

        Modes:
          - 'hybrid': 0-token deterministic date parser first, Compact LLM Router fallback.
          - 'compact_llm': Always uses the ~90-token Compact LLM Router + Python Drive retrieval.
          - 'naive_rag': Baseline comparison mode that passes retrieved Excel contents to the LLM.
        """
        t0 = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        provider = self.llm_client.provider if self.llm_client else "deterministic"
        model = self.llm_client.model if self.llm_client else "rule-based"

        # Step 1: Resolve date range plan
        plan: Optional[DateRangePlan] = None
        if mode in ("hybrid", "naive_rag"):
            plan = parse_query_deterministic(user_query)

        if plan is None:
            if mode == "hybrid" and (not self.llm_client or not self.llm_client.is_configured()):
                raise RuntimeError(
                    "Could not resolve date range deterministically and no LLM API key is configured. "
                    "Please enter a Gemini or OpenAI API key in the sidebar for open-ended queries."
                )
            plan, pt, ct, tt = self._route_with_compact_llm(user_query)
            prompt_tokens += pt
            completion_tokens += ct
            total_tokens += tt
        else:
            if mode == "hybrid":
                provider = "deterministic"
                model = "zero-token-router"

        # Step 2: Retrieve ONLY matching .xlsx files from Google Drive / Local Store
        start_doy = to_day_of_year(plan.start_month, plan.start_day)
        end_doy = to_day_of_year(plan.end_month, plan.end_day)
        records = self.store.retrieve_range(start_doy, end_doy)
        value = _compute_aggregation(records, plan.operation)
        naive_est = estimate_naive_rag_tokens(user_query, len(records))

        # Step 3: Answer generation
        if mode == "naive_rag":
            if not self.llm_client or not self.llm_client.is_configured():
                raise RuntimeError(
                    "Naive RAG comparison mode requires a configured Gemini or OpenAI API key."
                )
            context_lines = "\n".join(
                f"{r.file_name}: Date: {r.date_label}, Profit: Rs. {r.profit}"
                for r in records
            )
            naive_sys = (
                "You are a financial assistant. Answer the user's question accurately "
                "using ONLY the provided daily Excel records."
            )
            naive_user = f"Records:\n{context_lines}\n\nQuestion: {user_query}"
            answer, pt2, ct2, tt2 = self.llm_client.complete(
                naive_sys, naive_user, max_output_tokens=180
            )
            prompt_tokens += pt2
            completion_tokens += ct2
            total_tokens += tt2
            naive_est = total_tokens
        else:
            answer = _format_deterministic_answer(plan, records, value)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return QueryResult(
            query=user_query,
            answer=answer,
            plan=plan,
            records=records,
            computed_value=value,
            token_usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_naive_tokens=naive_est,
                provider=provider,
                model=model,
            ),
            latency_ms=elapsed_ms,
        )
