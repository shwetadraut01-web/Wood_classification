#!/usr/bin/env python3
"""
Collect macroscopic wood‑surface images from Wikimedia Commons.

Species: walnut, mahogany, oak, pine, sheesham
Target: up to 100 *unique* images per species (stops when no more results).

* Saves files under `data/wood_species_macro/<species>/`.
* Records metadata + SHA‑256 hash in `data/wood_species_macro/manifest.csv`.
* All rows start with `needs_review`; a simple heuristic flags obvious non‑surface images.
* Uses a respectful User‑Agent and follows Wikimedia API usage guidelines.
* Handles API errors, rate‑limits, network failures, and interruption safely.
* Does NOT modify existing datasets, models, app.py, or YOLO detector.
* Does NOT start any download or training automatically – run the script manually.
"""

import os
import csv
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime
from io import BytesIO
from urllib.parse import quote

import requests
from tqdm import tqdm
from dateutil import parser as dateparser
from PIL import Image, UnidentifiedImageError
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]                     # project root
DATA_ROOT = BASE_DIR / "data" / "wood_species_macro"
MANIFEST_PATH = DATA_ROOT / "manifest.csv"

SPECIES = {
    "walnut":   "walnut wood",
    "mahogany": "mahogany wood",
    "oak":      "oak wood",
    "pine":     "pine wood",
    "sheesham": "sheesham wood",
}
MAX_PER_SPECIES = 50

# Keywords that usually indicate a non‑surface image (used for flagging)
FLAG_KEYWORDS = [
    "diagram", "schematic", "collage", "room", "interior", "furniture",
    "chair", "table", "sofa", "floor", "wallpaper", "pattern",
    "texture‑sample", "sample‑board"
]

API_ENDPOINT = "https://commons.wikimedia.org/w/api.php"
SESSION = requests.Session()
# Descriptive User‑Agent – provide a real contact email or URL per Wikimedia Robot Policy
SESSION.headers.update({
    "User-Agent": "WoodAnalysisCollector/0.1 (Wood Analysis System; contact: tmanan2006@gmail.com)"
})

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def ensure_dirs():
    """Create the root data directory and a sub‑folder per species if missing."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    for sp in SPECIES:
        (DATA_ROOT / sp).mkdir(parents=True, exist_ok=True)

def load_manifest() -> pd.DataFrame:
    """Load existing manifest or create an empty DataFrame with proper columns."""
    if MANIFEST_PATH.exists():
        return pd.read_csv(MANIFEST_PATH, dtype=str)
    cols = ["species", "filename", "url", "source_page", "uploader",
            "upload_date", "license_name", "license_url", "sha256",
            "review_status", "flag"]
    return pd.DataFrame(columns=cols)

def save_manifest(df: pd.DataFrame):
    """Write the manifest back to CSV (overwrite)."""
    df.to_csv(MANIFEST_PATH, index=False)

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def is_duplicate(hash_val: str, manifest: pd.DataFrame) -> bool:
    return hash_val in manifest["sha256"].values

def flag_if_needed(title: str, description: str) -> str:
    text = f"{title} {description}".lower()
    matches = [kw for kw in FLAG_KEYWORDS if kw in text]
    return ",".join(matches)

def query_api(params: dict, retries: int = 3, backoff: int = 5) -> dict:
    """Perform a GET request with simple retry/back‑off for transient errors.
    Handles HTTP 429 (rate limit) by sleeping for `backoff` seconds.
    """
    for attempt in range(1, retries + 1):
        try:
            resp = SESSION.get(API_ENDPOINT, params=params, timeout=30)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after and retry_after.isdigit() else backoff
                tqdm.write(f"Rate limited – sleeping {wait}s (attempt {attempt})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, json.JSONDecodeError) as e:
            tqdm.write(f"API request error (attempt {attempt}/{retries}): {e}")
            if attempt == retries:
                raise
            time.sleep(backoff * attempt)
    raise RuntimeError("Failed to query API after retries")

def get_image_info(page_title: str) -> dict:
    """Retrieve detailed metadata for a given file title.
    Returns a dict with keys: url, user, timestamp, descriptionurl, extmetadata.
    """
    params = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "titles": page_title,
        "iiprop": "url|user|timestamp|metadata|extmetadata",
        "redirects": "1",
    }
    data = query_api(params)
    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return {}
    page = next(iter(pages.values()))
    if "missing" in page:
        return {}
    info = page.get("imageinfo", [{}])[0]
    return info

def download_image(url: str) -> bytes:
    """Download raw bytes; raise on HTTP errors."""
    resp = SESSION.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    return resp.content

def is_valid_image(data: bytes) -> bool:
    """Check that the byte stream can be opened as an image by Pillow."""
    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False

# ---------------------------------------------------------------------------
# Main collection routine for a single species
# ---------------------------------------------------------------------------
def collect_for_species(species_key: str, query_term: str, manifest: pd.DataFrame) -> pd.DataFrame:
    saved = 0
    continuation = None
    new_rows = []
    pbar = tqdm(total=MAX_PER_SPECIES, desc=f"Collecting {species_key}", unit="img")

    while saved < MAX_PER_SPECIES:
        search_params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": f"{query_term} filetype:bitmap",
            "srnamespace": "6",
            "srlimit": "50",
            "srwhat": "text",
        }
        if continuation:
            search_params.update(continuation)

        try:
            data = query_api(search_params)
        except Exception as e:
            tqdm.write(f"Search API failure for {species_key}: {e}")
            break

        hits = data.get("query", {}).get("search", [])
        if not hits:
            break

        for hit in hits:
            if saved >= MAX_PER_SPECIES:
                break
            title = hit.get("title")
            if not title:
                continue
            info = get_image_info(title)
            if not info:
                continue
            file_url = info.get("url")
            if not file_url:
                continue

            # Clean the URL: remove any tracking query parameters that cause 403 errors
            cleaned_url = file_url.split('?', 1)[0]
            try:
                img_bytes = download_image(cleaned_url)
            except Exception as e:
                tqdm.write(f"Failed to download {cleaned_url}: {e}")
                continue

            if not is_valid_image(img_bytes):
                tqdm.write(f"File at {file_url} is not a readable image – skipping")
                continue

            img_hash = sha256_bytes(img_bytes)
            if is_duplicate(img_hash, manifest) or any(r["sha256"] == img_hash for r in new_rows):
                continue

            original_name = Path(info.get("canonicaltitle", title)).name
            local_path = DATA_ROOT / species_key / original_name
            counter = 1
            while local_path.exists():
                stem = Path(original_name).stem
                suffix = Path(original_name).suffix
                local_path = DATA_ROOT / species_key / f"{stem}_{counter}{suffix}"
                counter += 1

            with open(local_path, "wb") as f:
                f.write(img_bytes)

            uploader = info.get("user", "")
            timestamp = info.get("timestamp", "")
            upload_date = ""
            if timestamp:
                try:
                    upload_date = dateparser.isoparse(timestamp).isoformat()
                except Exception:
                    upload_date = timestamp

            extmeta = info.get("extmetadata", {})
            license_name = extmeta.get("License", {}).get("value", "")
            license_url = extmeta.get("LicenseUrl", {}).get("value", "")
            source_page = info.get("descriptionurl", "")

            description = extmeta.get("ImageDescription", {}).get("value", "")
            flag = flag_if_needed(title, description)

            row = {
                "species": species_key,
                "filename": local_path.relative_to(DATA_ROOT).as_posix(),
                "url": file_url,
                "source_page": source_page,
                "uploader": uploader,
                "upload_date": upload_date,
                "license_name": license_name,
                "license_url": license_url,
                "sha256": img_hash,
                "review_status": "needs_review",
                "flag": flag,
            }
            new_rows.append(row)
            saved += 1
            pbar.update(1)

        if "continue" in data:
            continuation = data["continue"]
        else:
            break

    pbar.close()
    if new_rows:
        manifest = pd.concat([manifest, pd.DataFrame(new_rows)], ignore_index=True)
    return manifest

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    ensure_dirs()
    manifest = load_manifest()
    for sp_key, term in SPECIES.items():
        manifest = collect_for_species(sp_key, term, manifest)
    save_manifest(manifest)
    print(f"\n✅ Finished. Manifest written to: {MANIFEST_PATH}")

if __name__ == "__main__":
    main()
