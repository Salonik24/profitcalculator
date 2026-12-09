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
)
from src.models import QueryResult
from src.rag_engine import LLMClient, RAGEngine

load_dotenv()

st.set_page_config(
    page_title="ProfitAI",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="expanded",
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


def _build_store(source_choice: str):
    if source_choice == "Google Drive":
        sa_info = _get_service_account_from_secrets()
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
            credentials=creds, folder_id=_get_secret("GOOGLE_DRIVE_FOLDER_ID")
        )
    return LocalExcelStore(data_dir=Path("data/excel_files"), auto_generate=True)


def _apply_styles() -> None:
    st.markdown("""
    <style>
      .block-container {max-width: 790px; padding-top: 3.5rem; padding-bottom: 2rem;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.16);}
      [data-testid="stSidebar"] .stButton button {border-radius: 9px;}
      [data-testid="stChatMessage"] {background: transparent; padding: .65rem 0;}
      [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {line-height: 1.65;}
      [data-testid="stChatInput"] {border-radius: 20px;}
      .stButton button {border-radius: 12px; min-height: 2.7rem;}
      .stButton button p {white-space: normal; overflow-wrap: anywhere;}
      .welcome {text-align: center; margin: clamp(3rem, 13vh, 9rem) 0 1.5rem;}
      .welcome h1 {font-size: clamp(1.7rem, 4vw, 2.2rem); font-weight: 600; letter-spacing: -.035em; padding: 0;}
      .welcome p {opacity: .72; font-size: .95rem; margin-top: .55rem;}
      .appname {font-size: 1.15rem; font-weight: 650; letter-spacing: -.02em; margin-bottom: .6rem;}
      @media (max-width: 640px) {.block-container {padding-top: 3rem;} .welcome {margin-top: 3rem;}}
    </style>
    """, unsafe_allow_html=True)


MODES = {
    "hybrid": "Hybrid (minimum tokens)",
    "compact_llm": "Compact LLM",
    "naive_rag": "Naive RAG baseline",
}


def _render_sidebar() -> tuple[str, str, str, str]:
    has_drive = bool(_get_secret("GOOGLE_DRIVE_FOLDER_ID") and (
        _get_service_account_from_secrets() or _get_oauth_token_from_secrets()
        or Path(_get_secret("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials/service_account.json")).exists()
        or Path("token.json").exists()
        or Path(_get_secret("GOOGLE_OAUTH_CLIENT_FILE", "credentials/client_secrets.json")).exists()
    ))
    with st.sidebar:
        st.markdown("### ProfitAI")
        if st.button("＋ New chat", use_container_width=True):
            st.session_state.history = []
            st.session_state.session_tokens = 0
            st.session_state.session_saved_tokens = 0
            st.rerun()
        st.caption("This conversation")
        if st.session_state.history:
            st.write(st.session_state.history[0].query[:65])
        else:
            st.caption("No messages yet")
        st.divider()
        with st.expander("Settings", expanded=False):
            choices = ["Google Drive", "Local Demo (.xlsx)"]
            source = st.selectbox("Data source", choices, index=0 if has_drive else 1)
            mode = st.selectbox("Retrieval strategy", list(MODES), format_func=MODES.get)
            provider = st.selectbox("LLM provider", ["gemini", "openai"], format_func=lambda x: "Gemini" if x == "gemini" else "OpenAI")
            st.caption("Drive credentials and API keys are configured on the server.")
            if source == "Google Drive" and not has_drive:
                st.warning("Google Drive credentials or folder ID are missing.")
    key = _get_secret("GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY")
    return source, mode, provider, key


def _render_result(res: QueryResult, show_user: bool = True) -> None:
    if show_user:
        with st.chat_message("user"):
            st.write(res.query)
    with st.chat_message("assistant"):
        st.markdown(res.answer)
        usage = res.token_usage
        st.caption(f"{usage.total_tokens:,} tokens · {len(res.records)} files retrieved · {res.latency_ms} ms")
        with st.expander("Sources & token details", expanded=False):
            st.write(f"Input: {usage.prompt_tokens} · Output: {usage.completion_tokens} · Total: {usage.total_tokens}")
            st.caption(f"Router: {res.plan.router_used} · Model: {usage.model}")
            st.caption(f"Estimated tokens saved vs. naive RAG: {usage.tokens_saved}")
            if res.records:
                st.dataframe(pd.DataFrame([
                    {"Date": r.date_label, "Profit (Rs.)": r.profit, "File": r.file_name}
                    for r in res.records
                ]), use_container_width=True, hide_index=True)
                if len(res.records) <= 31 and res.plan.operation == "sum":
                    terms = " + ".join(str(r.profit) for r in res.records)
                    st.code(f"{terms} = Rs. {res.computed_value}", language="text")


def main() -> None:
    _apply_styles()
    _init_session_state()
    source, mode, provider, api_key = _render_sidebar()
    st.markdown('<div class="appname">ProfitAI</div>', unsafe_allow_html=True)
    st.caption("Google Drive • 365 daily profit records" if source == "Google Drive" else "Local demo • 365 daily profit records")
    welcome = st.empty()
    example = None
    if not st.session_state.history:
        with welcome.container():
            st.markdown('<div class="welcome"><h1>What can I help you with?</h1><p>Ask a question about your daily profit data.</p></div>', unsafe_allow_html=True)
            left, right = st.columns(2)
            if left.button("Profit in the first week", use_container_width=True):
                example = "Give me the total profit for the first week of the year."
            if right.button("Total profit in February", use_container_width=True):
                example = "What is the total profit in February?"
    for result in st.session_state.history:
        _render_result(result)
    query = st.chat_input("Ask anything about your profit data") or example
    if query and query.strip():
        welcome.empty()
        with st.chat_message("user"):
            st.write(query)
        try:
            with st.spinner("Retrieving profit data…"):
                store = _build_store(source)
                llm = LLMClient(provider=provider, api_key=api_key)
                engine = RAGEngine(store=store, llm_client=llm)
                result = engine.query(query, mode=mode)
            st.session_state.history.append(result)
            st.session_state.session_tokens += result.token_usage.total_tokens
            st.session_state.session_saved_tokens += result.token_usage.tokens_saved
            _render_result(result, show_user=False)
        except Exception:
            with st.chat_message("assistant"):
                st.error("I couldn't complete that query. Check the data source and server credentials, then try again.")
    with st.sidebar:
        st.caption(f"Session tokens: {st.session_state.session_tokens:,}")


if __name__ == "__main__":
    main()
