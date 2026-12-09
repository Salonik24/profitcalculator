from __future__ import annotations

import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

from src.excel_generator import (
    format_date_label,
    generate_local_excel_files,
    iter_year_days,
    build_excel_bytes,
    parse_date_from_filename,
    parse_excel_bytes,
)
from src.models import DayRecord

SCOPES = ["https://www.googleapis.com/auth/drive"]
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
FOLDER_MIME = "application/vnd.google-apps.folder"


class ExcelStore(Protocol):
    """Abstract store interface shared by Google Drive and Local Demo Store."""

    source_name: str

    def list_index(self) -> list[DayRecord]:
        ...

    def retrieve_range(self, start_doy: int, end_doy: int) -> list[DayRecord]:
        ...


class LocalExcelStore:
    """Local 365-file .xlsx store used for offline verification or demo mode."""

    source_name = "local_excel"

    def __init__(self, data_dir: str | Path = "data/excel_files", auto_generate: bool = True):
        self.data_dir = Path(data_dir)
        if auto_generate:
            existing = list(self.data_dir.glob("*.xlsx")) if self.data_dir.exists() else []
            if len(existing) < 365:
                generate_local_excel_files(self.data_dir)

    def list_index(self) -> list[DayRecord]:
        records: list[DayRecord] = []
        if not self.data_dir.exists():
            return records
        for path in sorted(self.data_dir.glob("*.xlsx")):
            parsed = parse_date_from_filename(path.name)
            if not parsed:
                continue
            doy, month, day = parsed
            records.append(
                DayRecord(
                    day_of_year=doy,
                    month=month,
                    day=day,
                    date_label=format_date_label(month, day),
                    profit=0,
                    file_name=path.name,
                    file_id=str(path),
                    source=self.source_name,
                )
            )
        records.sort(key=lambda r: r.day_of_year)
        return records

    def retrieve_range(self, start_doy: int, end_doy: int) -> list[DayRecord]:
        index = self.list_index()
        targets = [r for r in index if start_doy <= r.day_of_year <= end_doy]
        results: list[DayRecord] = []
        for item in targets:
            raw_bytes = (self.data_dir / item.file_name).read_bytes()
            date_label, profit = parse_excel_bytes(raw_bytes, item.file_name)
            results.append(
                DayRecord(
                    day_of_year=item.day_of_year,
                    month=item.month,
                    day=item.day,
                    date_label=date_label,
                    profit=profit,
                    file_name=item.file_name,
                    file_id=item.file_id,
                    source=self.source_name,
                )
            )
        return results


def load_google_credentials(
    service_account_info: Optional[dict[str, Any]] = None,
    service_account_file: Optional[str | Path] = None,
    oauth_client_file: Optional[str | Path] = None,
    token_file: str | Path = "token.json",
    oauth_token_info: Optional[dict[str, Any]] = None,
):
    """Build Google Drive credentials from Service Account or OAuth 2.0 client."""
    if service_account_info:
        return service_account.Credentials.from_service_account_info(
            service_account_info, scopes=SCOPES
        )

    if service_account_file and Path(service_account_file).exists():
        return service_account.Credentials.from_service_account_file(
            str(service_account_file), scopes=SCOPES
        )

    if oauth_token_info:
        creds = Credentials.from_authorized_user_info(oauth_token_info, SCOPES)
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
        return creds

    token_path = Path(token_file)
    creds: Optional[Credentials] = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    if creds and creds.valid:
        return creds

    if oauth_client_file and Path(oauth_client_file).exists():
        flow = InstalledAppFlow.from_client_secrets_file(
            str(oauth_client_file), SCOPES
        )
        creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    raise FileNotFoundError(
        "No valid Google Drive credentials found. Provide a Service Account JSON "
        "or an OAuth client_secrets.json file."
    )


class GoogleDriveExcelStore:
    """Google Drive-backed store that indexes metadata and retrieves only matching .xlsx files."""

    source_name = "google_drive"

    def __init__(self, credentials: Any, folder_id: str = ""):
        self.credentials = credentials
        self.folder_id = folder_id.strip()
        self._thread_local = threading.local()

    def _service(self):
        if not hasattr(self._thread_local, "service"):
            self._thread_local.service = build(
                "drive", "v3", credentials=self.credentials, cache_discovery=False
            )
        return self._thread_local.service

    def ensure_folder(self, folder_name: str = "Profit_365_Excel_RAG") -> str:
        """Return configured folder_id, or find/create a Drive folder by name."""
        if self.folder_id:
            return self.folder_id

        svc = self._service()
        safe_name = folder_name.replace("'", "\\'")
        query = (
            f"name = '{safe_name}' and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        resp = svc.files().list(q=query, fields="files(id, name)", pageSize=5).execute()
        files = resp.get("files", [])
        if files:
            self.folder_id = files[0]["id"]
            return self.folder_id

        created = (
            svc.files()
            .create(
                body={"name": folder_name, "mimeType": FOLDER_MIME},
                fields="id",
            )
            .execute()
        )
        self.folder_id = created["id"]
        return self.folder_id

    def _list_raw_drive_files(self) -> list[dict[str, Any]]:
        if not self.folder_id:
            raise ValueError("Google Drive folder_id is not set.")

        svc = self._service()
        files: list[dict[str, Any]] = []
        page_token: Optional[str] = None
        query = f"'{self.folder_id}' in parents and trashed = false"

        while True:
            resp = (
                svc.files()
                .list(
                    q=query,
                    fields="nextPageToken, files(id, name, mimeType)",
                    pageSize=1000,
                    pageToken=page_token,
                )
                .execute()
            )
            files.extend(resp.get("files", []))
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return files

    def list_index(self) -> list[DayRecord]:
        """Fetch Drive metadata only (0 LLM tokens, 0 file downloads)."""
        raw_files = self._list_raw_drive_files()
        records: list[DayRecord] = []
        for f in raw_files:
            name = f.get("name", "")
            parsed = parse_date_from_filename(name)
            if not parsed:
                continue
            doy, month, day = parsed
            records.append(
                DayRecord(
                    day_of_year=doy,
                    month=month,
                    day=day,
                    date_label=format_date_label(month, day),
                    profit=0,
                    file_name=name,
                    file_id=f["id"],
                    source=self.source_name,
                )
            )
        records.sort(key=lambda r: r.day_of_year)
        return records

    def _download_single_file(self, item: DayRecord) -> DayRecord:
        assert item.file_id is not None
        for attempt in range(4):
            try:
                svc = self._service()
                request = svc.files().get_media(fileId=item.file_id)
                buffer = io.BytesIO()
                downloader = MediaIoBaseDownload(buffer, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
                date_label, profit = parse_excel_bytes(
                    buffer.getvalue(), item.file_name
                )
                return DayRecord(
                    day_of_year=item.day_of_year,
                    month=item.month,
                    day=item.day,
                    date_label=date_label,
                    profit=profit,
                    file_name=item.file_name,
                    file_id=item.file_id,
                    source=self.source_name,
                )
            except HttpError as exc:
                if exc.resp.status in (429, 500, 502, 503) and attempt < 3:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        raise RuntimeError(f"Failed to download {item.file_name} after retries")

    def retrieve_range(self, start_doy: int, end_doy: int) -> list[DayRecord]:
        """Download and parse ONLY the Excel files matching [start_doy, end_doy]."""
        index = self.list_index()
        targets = [r for r in index if start_doy <= r.day_of_year <= end_doy]
        if not targets:
            return []

        results: list[DayRecord] = []
        max_workers = min(6, len(targets))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(self._download_single_file, item) for item in targets]
            for fut in as_completed(futures):
                results.append(fut.result())

        results.sort(key=lambda r: r.day_of_year)
        return results

    def upload_all_365_excel_files(
        self,
        folder_name: str = "Profit_365_Excel_RAG",
        max_workers: int = 4,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> dict[str, Any]:
        """Upload all 365 individual .xlsx files to Google Drive, skipping duplicates."""
        folder_id = self.ensure_folder(folder_name)
        existing_names = {f["name"] for f in self._list_raw_drive_files()}

        all_days = list(iter_year_days())
        to_upload = [d for d in all_days if d[4] not in existing_names]
        skipped = len(all_days) - len(to_upload)
        uploaded = 0

        if progress_callback and skipped:
            progress_callback(skipped, 365, f"Skipped {skipped} existing files")

        def _upload_one(day_tuple: tuple[int, int, int, str, str, int]) -> str:
            _, _, _, date_label, file_name, profit = day_tuple
            xlsx_bytes = build_excel_bytes(date_label, profit)
            for attempt in range(5):
                try:
                    svc = self._service()
                    media = MediaIoBaseUpload(
                        io.BytesIO(xlsx_bytes), mimetype=XLSX_MIME, resumable=False
                    )
                    svc.files().create(
                        body={"name": file_name, "parents": [folder_id]},
                        media_body=media,
                        fields="id",
                    ).execute()
                    return file_name
                except HttpError as exc:
                    if exc.resp.status in (429, 500, 502, 503) and attempt < 4:
                        time.sleep(0.75 * (2**attempt))
                        continue
                    raise
            raise RuntimeError(f"Upload failed for {file_name}")

        if to_upload:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_upload_one, item) for item in to_upload]
                for fut in as_completed(futures):
                    fname = fut.result()
                    uploaded += 1
                    if progress_callback:
                        progress_callback(skipped + uploaded, 365, fname)

        return {
            "folder_id": folder_id,
            "total": 365,
            "uploaded": uploaded,
            "skipped": skipped,
        }


def parse_service_account_json(raw_json: str | bytes) -> dict[str, Any]:
    if isinstance(raw_json, bytes):
        raw_json = raw_json.decode("utf-8")
    return json.loads(raw_json)
