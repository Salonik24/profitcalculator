from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.drive_client import (
    GoogleDriveExcelStore,
    LocalExcelStore,
    load_google_credentials,
    parse_service_account_json,
)
from src.models import QueryResult
from src.rag_engine import LLMClient, RAGEngine

load_dotenv()

st.set_page_config(
    page_title="365-Day Google Drive Excel RAG",
    page_icon="📊",
    layout="wide",
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


def _get_service_account_from_secrets() -> Optional[dict[str, Any]]:
    try:
        if "gcp_service_account" in st.secrets:
            return dict(st.secrets["gcp_service_account"])
    except Exception:
        pass
    return None


def _get_oauth_token_from_secrets() -> Optional[dict[str, Any]]:
    try:
        if "gcp_oauth_token" in st.secrets:
            return dict(st.secrets["gcp_oauth_token"])
    except Exception:
        pass
    return None


def _init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []  # list[QueryResult]
    if "session_tokens" not in st.session_state:
        st.session_state.session_tokens = 0
    if "session_saved_tokens" not in st.session_state:
        st.session_state.session_saved_tokens = 0
    if "uploaded_sa_dict" not in st.session_state:
        st.session_state.uploaded_sa_dict = None
    if "drive_folder_id" not in st.session_state:
        st.session_state.drive_folder_id = _get_secret("GOOGLE_DRIVE_FOLDER_ID", "")
    if "upload_status" not in st.session_state:
        st.session_state.upload_status = ""


def _build_store(source_choice: str):
    if source_choice == "Google Drive":
        sa_info = st.session_state.uploaded_sa_dict or _get_service_account_from_secrets()
        oauth_token_info = _get_oauth_token_from_secrets()
        sa_file = _get_secret(
            "GOOGLE_SERVICE_ACCOUNT_FILE", "credentials/service_account.json"
        )
        oauth_file = _get_secret(
            "GOOGLE_OAUTH_CLIENT_FILE", "credentials/client_secrets.json"
        )
        creds = load_google_credentials(
            service_account_info=sa_info,
            service_account_file=sa_file,
            oauth_client_file=oauth_file,
            oauth_token_info=oauth_token_info,
        )
        return GoogleDriveExcelStore(
            credentials=creds, folder_id=st.session_state.drive_folder_id
        )
    return LocalExcelStore(data_dir=Path("data/excel_files"), auto_generate=True)


def _render_sidebar() -> tuple[str, str, str, str]:
    with st.sidebar:
        st.header("Configuration")

        default_has_drive = bool(
            st.session_state.uploaded_sa_dict
            or _get_service_account_from_secrets()
            or _get_oauth_token_from_secrets()
            or Path("credentials/service_account.json").exists()
            or Path("token.json").exists()
        )
        source_options = ["Google Drive", "Local Demo (.xlsx)"]
        source_choice = st.radio(
            "Excel Data Source",
            options=source_options,
            index=0 if default_has_drive else 1,
            help="Use Google Drive for the live 365-file Drive RAG, or Local Demo to test without Drive credentials.",
        )

        if source_choice == "Google Drive":
            entered_folder_id = st.text_input(
                "Google Drive Folder ID",
                value=st.session_state.drive_folder_id,
                placeholder="Leave blank to auto-create folder on upload",
            )
            st.session_state.drive_folder_id = entered_folder_id.strip()
            uploaded_sa = st.file_uploader(
                "Upload Service Account JSON (optional)",
                type=["json"],
                help="Or configure [gcp_service_account] in .streamlit/secrets.toml.",
            )
            if uploaded_sa is not None:
                st.session_state.uploaded_sa_dict = parse_service_account_json(
                    uploaded_sa.getvalue()
                )
                st.success("Service Account JSON loaded.")

            if st.button("Upload 365 Excel Files to Drive", use_container_width=True):
                try:
                    store = _build_store("Google Drive")
                    prog = st.progress(0, text="Preparing 365 Excel files...")

                    def _on_progress(done: int, total: int, fname: str) -> None:
                        prog.progress(done / total, text=f"[{done}/{total}] {fname}")

                    summary = store.upload_all_365_excel_files(
                        progress_callback=_on_progress
                    )
                    st.session_state.drive_folder_id = summary["folder_id"]
                    st.session_state.upload_status = (
                        f"Drive sync complete! Folder ID: `{summary['folder_id']}` "
                        f"(Uploaded: {summary['uploaded']}, Skipped: {summary['skipped']})"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Drive upload failed: {exc}")

            if st.session_state.upload_status:
                st.success(st.session_state.upload_status)

        st.divider()
        st.subheader("Token Optimization & LLM")

        mode_labels = {
            "hybrid": "Hybrid Zero + Compact LLM (Min Tokens)",
            "compact_llm": "Compact LLM Router (~90 tokens/query)",
            "naive_rag": "Naive RAG Baseline (Comparison)",
        }
        mode = st.selectbox(
            "RAG Strategy",
            options=list(mode_labels.keys()),
            format_func=lambda k: mode_labels[k],
            index=0,
        )

        provider = st.selectbox(
            "LLM Provider",
            options=["gemini", "openai"],
            format_func=lambda p: "Google Gemini" if p == "gemini" else "OpenAI",
        )
        default_key = (
            _get_secret("GEMINI_API_KEY")
            if provider == "gemini"
            else _get_secret("OPENAI_API_KEY")
        )
        api_key = st.text_input(
            f"{provider.upper()} API Key",
            value=default_key,
            type="password",
            help="Required for Compact LLM / Naive RAG modes and open-ended Hybrid fallback.",
        )

        st.divider()
        if st.button("Reset Session Counters", use_container_width=True):
            st.session_state.history = []
            st.session_state.session_tokens = 0
            st.session_state.session_saved_tokens = 0
            st.rerun()

    return source_choice, mode, provider, api_key


def _render_token_metrics() -> None:
    last: Optional[QueryResult] = (
        st.session_state.history[-1] if st.session_state.history else None
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Last Query Tokens",
        last.token_usage.total_tokens if last else 0,
        help="Total prompt + completion tokens consumed by the last query.",
    )
    c2.metric(
        "Prompt / Completion",
        f"{last.token_usage.prompt_tokens} / {last.token_usage.completion_tokens}"
        if last
        else "0 / 0",
    )
    c3.metric(
        "Saved vs Naive RAG",
        last.token_usage.tokens_saved if last else 0,
        help="Tokens saved compared to sending retrieved Excel rows directly to an LLM.",
    )
    c4.metric(
        "Session Total Tokens",
        st.session_state.session_tokens,
    )
    c5.metric(
        "Files Retrieved (Last)",
        len(last.records) if last else 0,
        help="Exact .xlsx files downloaded and parsed out of 365.",
    )


def _render_result_card(res: QueryResult, idx: int) -> None:
    with st.chat_message("user"):
        st.write(res.query)

    with st.chat_message("assistant"):
        st.markdown(res.answer)
        st.caption(
            f"Tokens: **{res.token_usage.total_tokens}** "
            f"(Prompt: {res.token_usage.prompt_tokens}, Completion: {res.token_usage.completion_tokens}) | "
            f"Saved vs Naive RAG: **~{res.token_usage.tokens_saved} tokens** | "
            f"Router: `{res.plan.router_used}` ({res.token_usage.model}) | "
            f"Latency: {res.latency_ms} ms"
        )
        if res.records:
            with st.expander(
                f"Retrieved Excel Evidence ({len(res.records)} files)",
                expanded=(idx == len(st.session_state.history) - 1),
            ):
                df = pd.DataFrame(
                    [
                        {
                            "Day #": r.day_of_year,
                            "File Name": r.file_name,
                            "Date": r.date_label,
                            "Profit (Rs.)": r.profit,
                            "Source": r.source,
                            "File ID / Path": r.file_id or "",
                        }
                        for r in res.records
                    ]
                )
                st.dataframe(df, use_container_width=True, hide_index=True)
                if len(res.records) <= 31 and res.plan.operation == "sum":
                    terms = " + ".join(str(r.profit) for r in res.records)
                    st.code(f"{terms} = Rs. {res.computed_value}", language="text")


def main() -> None:
    _init_session_state()
    source_choice, mode, provider, api_key = _render_sidebar()

    st.title("365-Day Google Drive Excel RAG")
    st.caption(
        "Metadata-indexed retrieval over 365 individual `.xlsx` files (`1 Jan` = Rs. 1 ... `31 Dec` = Rs. 365) "
        "engineered for **100% arithmetic accuracy with minimum token consumption**."
    )

    _render_token_metrics()
    st.divider()

    st.markdown("**Quick Test Queries:**")
    examples = [
        "Give me the total profit for the first week of the year.",
        "Give me the total profit from 10 March to 20 March.",
        "What is the total profit in February?",
        "What is the average profit in Q4?",
        "Give me the total profit for the last 7 days of the year.",
    ]
    btn_cols = st.columns(len(examples))
    selected_example: Optional[str] = None
    for col, ex in zip(btn_cols, examples):
        if col.button(ex, use_container_width=True):
            selected_example = ex

    for i, item in enumerate(st.session_state.history):
        _render_result_card(item, i)

    typed_query = st.chat_input(
        "Ask about profit for any date range (e.g., 'total profit for the first week of the year')..."
    )
    active_query = selected_example or typed_query

    if active_query:
        try:
            store = _build_store(source_choice)
            llm = LLMClient(provider=provider, api_key=api_key)
            engine = RAGEngine(store=store, llm_client=llm)
            with st.spinner(f"Retrieving matching Excel files from {source_choice}..."):
                result = engine.query(active_query, mode=mode)
            st.session_state.history.append(result)
            st.session_state.session_tokens += result.token_usage.total_tokens
            st.session_state.session_saved_tokens += result.token_usage.tokens_saved
            st.rerun()
        except Exception as exc:
            st.error(f"Query failed: {exc}")

    if st.session_state.history:
        with st.expander("Session Token Audit Log"):
            audit_df = pd.DataFrame(
                [
                    {
                        "Query": h.query,
                        "Router": h.plan.router_used,
                        "Files": len(h.records),
                        "Result": h.computed_value,
                        "Prompt Tokens": h.token_usage.prompt_tokens,
                        "Completion Tokens": h.token_usage.completion_tokens,
                        "Total Tokens": h.token_usage.total_tokens,
                        "Est. Naive Tokens": h.token_usage.estimated_naive_tokens,
                        "Tokens Saved": h.token_usage.tokens_saved,
                    }
                    for h in st.session_state.history
                ]
            )
            st.dataframe(audit_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
