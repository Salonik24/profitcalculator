# 365-Day Google Drive Excel RAG System (Streamlit)

A token-optimized Retrieval-Augmented Generation (RAG) system built with **Google Drive**, **365 individual `.xlsx` files** (`1 Jan` -> `Rs. 1` through `31 Dec` -> `Rs. 365`), and **Streamlit**, featuring a live per-query **Token Counter**.

## Architecture: Why This Achieves 100% Accuracy with Minimum Tokens

Standard vector-chunking RAG struggles on date-range aggregation queries (`"first week of the year"`) because:
1. Semantic similarity does not guarantee retrieving all 7 consecutive daily files.
2. Passing 7 to 365 Excel files into an LLM prompt consumes hundreds to tens of thousands of tokens and risks LLM arithmetic errors.

Instead, this system uses **Metadata-Indexed Drive Retrieval + Hybrid Compact Routing**:

1. **Zero-Token Metadata Index**: Queries Google Drive `files.list` metadata (`day_001_01_Jan.xlsx` ... `day_365_31_Dec.xlsx`) without embedding or downloading irrelevant files (`0` LLM tokens).
2. **Hybrid Ultra-Compact Query Router**:
   - **Hybrid Mode (Default — Minimum Tokens)**: Resolves explicit & relative date ranges (`first week of the year`, `10 March to 20 March`, `Q4`, `February`, `last 7 days`) deterministically (`0` LLM tokens), falling back to a ~65-token **Compact LLM Router** (`{"s":"MM-DD","e":"MM-DD","op":"sum"}`, ~90 total tokens) only for open-ended queries.
   - **Compact LLM Mode**: Always routes natural-language queries through Gemini / OpenAI using ~90 tokens regardless of range size.
   - **Naive RAG Comparison Mode**: Lets you compare against sending retrieved Excel rows directly to the LLM.
3. **Targeted Google Drive Excel Retrieval & Exact Python Aggregation**: Downloads and parses (`openpyxl`) **only** the matching `.xlsx` files (e.g., 7 files for Jan 1–7) and computes `sum / avg / min / max` deterministically in Python (`1 + 2 + 3 + 4 + 5 + 6 + 7 = Rs. 28`).

---

## Project Structure

- `app.py` — Streamlit web application with chat UI, live token counter, retrieved Excel evidence table, and Google Drive uploader.
- `src/excel_generator.py` — Generates and parses all 365 individual `.xlsx` files (`Date`, `Profit`).
- `src/drive_client.py` — Google Drive API v3 client (Service Account & OAuth 2.0) + Local `.xlsx` Demo Store.
- `src/rag_engine.py` — Hybrid / Compact LLM / Naive RAG pipeline (`Gemini` & `OpenAI` support).
- `src/token_counter.py` — Exact API + `tiktoken` token accounting and Naive RAG savings estimator.
- `scripts/upload_365_files.py` — CLI to generate and upload all 365 `.xlsx` files to Google Drive.
- `tests/test_rag.py` — Automated pytest suite.

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Google Drive Credentials
Choose either option:
- **Option A — Service Account (Recommended for Streamlit Cloud)**:
  1. In Google Cloud Console, enable the **Google Drive API**.
  2. Create a Service Account and download its JSON key to `credentials/service_account.json`.
  3. Create a Google Drive folder (or let the app create one), and share it with the Service Account's `client_email` (Editor permission) if using an existing folder.
- **Option B — OAuth 2.0 Desktop Client (Local personal Drive)**:
  1. Download OAuth Client ID JSON to `credentials/client_secrets.json`.
  2. Run the upload script once to authorize in your browser.

### 3. Generate & Upload the 365 Excel Files to Google Drive
Using CLI:
```bash
python scripts/upload_365_files.py
```
Or click **"Upload 365 Excel Files to Drive"** directly inside the Streamlit sidebar.

*(To generate locally without Drive yet: `python scripts/upload_365_files.py --local-only`)*

### 4. Run Streamlit Locally
```bash
streamlit run app.py
```

### 5. Host on Streamlit Community Cloud
1. Push this repository to GitHub (`.gitignore` already excludes `.env`, `credentials/`, `token.json`, and `.streamlit/secrets.toml`).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io/) pointing to `app.py`.
3. Under **App Settings -> Secrets**, paste the contents of `.streamlit/secrets.toml.example` with your `GEMINI_API_KEY` (or `OPENAI_API_KEY`), `GOOGLE_DRIVE_FOLDER_ID`, and `[gcp_service_account]` credentials.

---

## Run Tests
```bash
pytest -v
```
