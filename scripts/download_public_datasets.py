from __future__ import annotations
from pathlib import Path
import csv
import ssl
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "raw" / "manifests" / "selected_datasets.csv"
OUT_DIR = ROOT / "data" / "raw" / "tenders"

OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

def read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"dataset_id", "filename", "title", "url", "best_for"}
    if not rows:
        raise ValueError("Manifest is empty.")
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    return rows

def fetch_file(url: str, out_path: Path, retries: int = 3, timeout: int = 60) -> tuple[bool, str]:
    ssl_ctx = ssl.create_default_context()
    headers = {"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*;q=0.8"}
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise ValueError("Downloaded file is empty.")
            if not (data.startswith(b"%PDF") or b"/Type /Catalog" in data[:2048]):
                raise ValueError("Response does not look like a valid PDF.")
            out_path.write_bytes(data)
            return True, ""
        except Exception as e:
            last_error = f"Attempt {attempt}/{retries}: {e}"
            time.sleep(2)
    return False, last_error

def main():
    rows = read_manifest(MANIFEST)
    print(f"Manifest: {MANIFEST}")
    print(f"Target folder: {OUT_DIR}")
    print(f"Datasets to download: {len(rows)}\n")
    success_count = 0
    failed = []

    for row in rows:
        dataset_id = row["dataset_id"].strip()
        filename = row["filename"].strip()
        title = row["title"].strip()
        url = row["url"].strip()
        out_path = OUT_DIR / filename

        print(f"[{dataset_id}] {title}")
        print(f"URL: {url}")
        print(f"Saving to: {out_path}")

        if out_path.exists() and out_path.stat().st_size > 0:
            print("Status: already exists, skipping.\n")
            success_count += 1
            continue

        ok, err = fetch_file(url, out_path)
        if ok:
            print("Status: downloaded successfully.\n")
            success_count += 1
        else:
            print(f"Status: FAILED -> {err}\n")
            failed.append((filename, url, err))

    print("=" * 80)
    print(f"Downloaded: {success_count}/{len(rows)}")
    if failed:
        print("\nFailed downloads:")
        for filename, url, err in failed:
            print(f"- {filename}")
            print(f"  URL: {url}")
            print(f"  Error: {err}")
    else:
        print("All datasets downloaded successfully.")

if __name__ == "__main__":
    main()
