"""CLI script to generate and upload all 365 Excel files to Google Drive."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running directly as `python scripts/upload_365_files.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drive_client import GoogleDriveExcelStore, load_google_credentials  # noqa: E402
from src.excel_generator import generate_local_excel_files  # noqa: E402


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Generate 365 daily profit .xlsx files and upload them to Google Drive."
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Only generate the 365 .xlsx files locally in data/excel_files.",
    )
    parser.add_argument(
        "--folder-id",
        default=os.getenv("GOOGLE_DRIVE_FOLDER_ID", ""),
        help="Existing Google Drive Folder ID (optional; creates folder if omitted).",
    )
    parser.add_argument(
        "--folder-name",
        default="Profit_365_Excel_RAG",
        help="Google Drive folder name to create/reuse if --folder-id is not given.",
    )
    parser.add_argument(
        "--service-account",
        default=os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials/service_account.json"),
        help="Path to Google Service Account JSON key.",
    )
    parser.add_argument(
        "--oauth-client",
        default=os.getenv("GOOGLE_OAUTH_CLIENT_FILE", "credentials/client_secrets.json"),
        help="Path to Google OAuth 2.0 client_secrets.json.",
    )
    args = parser.parse_args()

    local_paths = generate_local_excel_files(ROOT / "data" / "excel_files")
    print(f"Generated {len(local_paths)} local Excel files in data/excel_files/")

    if args.local_only:
        return

    creds = load_google_credentials(
        service_account_file=args.service_account,
        oauth_client_file=args.oauth_client,
    )
    store = GoogleDriveExcelStore(creds, folder_id=args.folder_id)

    def _progress(done: int, total: int, label: str) -> None:
        print(f"[{done:3d}/{total}] {label}")

    summary = store.upload_all_365_excel_files(
        folder_name=args.folder_name,
        progress_callback=_progress,
    )
    print("\nUpload complete!")
    print(f"Google Drive Folder ID: {summary['folder_id']}")
    print(f"Uploaded: {summary['uploaded']}, Skipped existing: {summary['skipped']}")


if __name__ == "__main__":
    main()
