from __future__ import annotations

import io
from pathlib import Path

import openpyxl

from src.drive_client import LocalExcelStore
from src.excel_generator import build_excel_bytes, iter_year_days, parse_excel_bytes
from src.rag_engine import LLMClient, RAGEngine


class _FakeLLMClient(LLMClient):
    """Deterministic stub for testing Compact LLM and Naive RAG token accounting."""

    def __init__(self, response_text: str, prompt_tok: int, comp_tok: int):
        super().__init__(provider="gemini", api_key="test-key", model="gemini-test")
        self._response_text = response_text
        self._prompt_tok = prompt_tok
        self._comp_tok = comp_tok

    def is_configured(self) -> bool:
        return True

    def complete(
        self, system_prompt: str, user_prompt: str, max_output_tokens: int = 80
    ) -> tuple[str, int, int, int]:
        return (
            self._response_text,
            self._prompt_tok,
            self._comp_tok,
            self._prompt_tok + self._comp_tok,
        )


def test_iter_year_days_and_excel_roundtrip():
    days = list(iter_year_days())
    assert len(days) == 365
    assert days[0][3:] == ("1 Jan", "day_001_01_Jan.xlsx", 1)
    assert days[-1][3:] == ("31 Dec", "day_365_31_Dec.xlsx", 365)

    raw = build_excel_bytes("1 Jan", 1)
    date_label, profit = parse_excel_bytes(raw, "day_001_01_Jan.xlsx")
    assert date_label == "1 Jan"
    assert profit == 1


def test_parse_inline_excel_format():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Date: 7 Jan, Profit: Rs. 7"
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()

    date_label, profit = parse_excel_bytes(buf.getvalue(), "day_007_07_Jan.xlsx")
    assert date_label == "7 Jan"
    assert profit == 7


def test_first_week_query_exact_rs_28(tmp_path: Path):
    store = LocalExcelStore(data_dir=tmp_path / "excel_files", auto_generate=True)
    assert len(store.list_index()) == 365

    engine = RAGEngine(store=store)
    res = engine.query("Give me the total profit for the first week of the year.", mode="hybrid")
    assert res.computed_value == 28
    assert len(res.records) == 7
    assert "Rs. 28" in res.answer
    assert res.token_usage.total_tokens == 0


def test_various_date_ranges(tmp_path: Path):
    store = LocalExcelStore(data_dir=tmp_path / "excel_files", auto_generate=True)
    engine = RAGEngine(store=store)

    march_res = engine.query("Give me the total profit from 10 March to 20 March.", mode="hybrid")
    assert len(march_res.records) == 11
    assert march_res.computed_value == 814

    feb_res = engine.query("What is the total profit in February?", mode="hybrid")
    assert len(feb_res.records) == 28
    assert feb_res.computed_value == 1274

    q4_avg = engine.query("What is the average profit in Q4?", mode="hybrid")
    assert len(q4_avg.records) == 92
    assert q4_avg.computed_value == 319.5

    last7 = engine.query("Give me the total profit for the last 7 days of the year.", mode="hybrid")
    assert len(last7.records) == 7
    assert last7.computed_value == 2534

    single = engine.query("What is the profit on 15 Aug?", mode="hybrid")
    assert len(single.records) == 1
    assert single.computed_value == 227

    full_year = engine.query("Total profit for the entire year", mode="hybrid")
    assert len(full_year.records) == 365
    assert full_year.computed_value == 66795


def test_compact_llm_router_and_token_counter(tmp_path: Path):
    store = LocalExcelStore(data_dir=tmp_path / "excel_files", auto_generate=True)
    fake_llm = _FakeLLMClient('{"s":"01-01","e":"01-07","op":"sum"}', prompt_tok=72, comp_tok=18)
    engine = RAGEngine(store=store, llm_client=fake_llm)

    res = engine.query("How much profit did we earn right after New Year's Day?", mode="compact_llm")
    assert res.computed_value == 28
    assert res.plan.router_used == "compact_llm"
    assert res.token_usage.prompt_tokens == 72
    assert res.token_usage.completion_tokens == 18
    assert res.token_usage.total_tokens == 90
    assert res.token_usage.tokens_saved > 0
