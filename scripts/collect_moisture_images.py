#!/usr/bin/env python3
"""
collect_moisture_images.py
--------------------------
Bootstrap the wood-surface moisture-condition dataset by downloading
free-licence images from the Pexels API.

Target folder structure
-----------------------
  data/moisture_condition/
    apparently_dry/
    visible_dampness/
    water_staining/
    uncertain/

Usage
-----
  # 1. Get a free API key at https://www.pexels.com/api/
  # 2. Export it:
  export PEXELS_API_KEY="your-key-here"
  # 3. Run the script:
  python3 scripts/collect_moisture_images.py              # download all
  python3 scripts/collect_moisture_images.py --dry-run    # preview only
  python3 scripts/collect_moisture_images.py --class visible_dampness  # one class

After downloading, **manually review every image** and delete anything
that does not clearly belong to its class.

Licence: Pexels images are free for personal and commercial use.
         See https://www.pexels.com/license/
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# ── project paths ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "moisture_condition"

# ── search queries per class ───────────────────────────────────────
# Each entry: (class_folder, [list of Pexels search queries])
# We use multiple queries per class to increase variety.
CLASS_QUERIES = {
    "apparently_dry": [
        "dry wooden plank",
        "clean wood surface",
        "dry hardwood floor",
        "wooden cutting board",
        "dry wood texture",
        "oak wood furniture",
        "pine wood board",
    ],
    "visible_dampness": [
        "wet wooden floor",
        "damp wood surface",
        "water on wood",
        "rain on wooden deck",
        "wet lumber",
        "moist wood plank",
    ],
    "water_staining": [
        "water stain wood",
        "water ring on wood table",
        "water damaged wood floor",
        "old wood water marks",
        "weathered wood stain",
        "water damaged hardwood",
    ],
    "uncertain": [
        "varnished wood surface",
        "painted wood texture",
        "weathered wood grain",
        "old wood surface",
        "wood surface reflection",
        "distressed wood furniture",
    ],
}

# How many images to request per query (Pexels max per page = 80)
IMAGES_PER_QUERY = 30

# Minimum target per class
TARGET_PER_CLASS = 200


def get_api_key() -> str:
    """Read the Pexels API key from the environment."""
    key = os.environ.get("PEXELS_API_KEY", "").strip()
    if not key:
        print(
            "ERROR: Set the PEXELS_API_KEY environment variable.\n"
            "  Get a free key at https://www.pexels.com/api/\n"
            "  Then:  export PEXELS_API_KEY='your-key-here'"
        )
        sys.exit(1)
    return key


def pexels_search(query: str, api_key: str, per_page: int = 30, page: int = 1) -> list:
    """
    Search Pexels and return a list of dicts with 'id', 'url', 'photographer'.
    Returns the 'medium' size images (1280px on longest side).
    """
    url = (
        f"https://api.pexels.com/v1/search"
        f"?query={urllib.request.quote(query)}"
        f"&per_page={per_page}&page={page}"
    )
    req = urllib.request.Request(url, headers={"Authorization": api_key})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        print(f"  Pexels API error for '{query}': {exc.code} {exc.reason}")
        return []
    except Exception as exc:
        print(f"  Network error for '{query}': {exc}")
        return []

    results = []
    for photo in data.get("photos", []):
        img_url = photo.get("src", {}).get("medium")
        if img_url:
            results.append({
                "id": photo["id"],
                "url": img_url,
                "photographer": photo.get("photographer", "unknown"),
            })
    return results


def download_image(url: str, dest: Path) -> bool:
    """Download a single image. Returns True on success."""
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "WoodMoistureCollector/1.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        dest.write_bytes(data)
        return True
    except Exception as exc:
        print(f"    Failed: {exc}")
        return False


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _is_image(path: Path) -> bool:
    """Return True if path looks like a real image file (not a macOS ._* resource fork)."""
    return path.suffix.lower() in _IMAGE_SUFFIXES and not path.name.startswith("._")


def count_images(folder: Path) -> int:
    """Count image files in a folder, ignoring macOS resource forks."""
    if not folder.exists():
        return 0
    return sum(1 for f in folder.iterdir() if _is_image(f))


def file_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def existing_hashes(folder: Path) -> set:
    """Collect SHA-256 hashes of all existing images in a folder."""
    if not folder.exists():
        return set()
    hashes = set()
    for f in folder.iterdir():
        if _is_image(f):
            hashes.add(file_hash(f))
    return hashes


def collect_class(
    class_name: str,
    queries: list,
    api_key: str,
    dry_run: bool = False,
) -> int:
    """Download images for one class. Returns count of new images saved."""
    folder = DATA_DIR / class_name
    folder.mkdir(parents=True, exist_ok=True)

    existing = count_images(folder)
    print(f"\n{'='*60}")
    print(f"Class: {class_name}  |  existing: {existing}  |  target: {TARGET_PER_CLASS}")
    print(f"{'='*60}")

    if existing >= TARGET_PER_CLASS:
        print(f"  Already at target. Skipping.")
        return 0

    # Deduplicate by content hash
    known_hashes = existing_hashes(folder)
    saved = 0

    for query in queries:
        if existing + saved >= TARGET_PER_CLASS:
            break
        print(f"  Query: '{query}'")
        photos = pexels_search(query, api_key, per_page=IMAGES_PER_QUERY)
        print(f"    Found {len(photos)} results")

        for photo in photos:
            if existing + saved >= TARGET_PER_CLASS:
                break

            dest = folder / f"pexels_{photo['id']}.jpg"
            if dest.exists():
                continue  # already downloaded by ID

            if dry_run:
                print(f"    [DRY RUN] Would download: {photo['url']}")
                saved += 1
                continue

            if download_image(photo["url"], dest):
                h = file_hash(dest)
                if h in known_hashes:
                    dest.unlink()  # duplicate content
                    print(f"    Skipped duplicate (content hash)")
                else:
                    known_hashes.add(h)
                    saved += 1
                    print(f"    Saved: {dest.name}  (by {photo['photographer']})")

            # Be polite to the API
            time.sleep(0.3)

    print(f"  New images saved: {saved}")
    print(f"  Total in folder:  {existing + saved}")
    remaining = TARGET_PER_CLASS - (existing + saved)
    if remaining > 0:
        print(f"  Still need {remaining} more — add phone photos manually.")
    return saved


def audit():
    """Print a summary of the current dataset state."""
    print("\n" + "=" * 60)
    print("MOISTURE CONDITION DATASET AUDIT")
    print("=" * 60)
    total = 0
    for class_name in CLASS_QUERIES:
        folder = DATA_DIR / class_name
        count = count_images(folder)
        status = "OK" if count >= TARGET_PER_CLASS else f"NEED {TARGET_PER_CLASS - count} more"
        print(f"  {class_name:25s}  {count:4d} images  [{status}]")
        total += count
    print(f"  {'TOTAL':25s}  {total:4d} images")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Collect wood moisture condition images from Pexels"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview what would be downloaded without saving anything",
    )
    parser.add_argument(
        "--class", dest="class_name", default=None,
        choices=list(CLASS_QUERIES.keys()),
        help="Collect images for a single class only",
    )
    parser.add_argument(
        "--audit", action="store_true",
        help="Print dataset status and exit",
    )
    args = parser.parse_args()

    if args.audit:
        audit()
        return

    api_key = get_api_key()

    if args.class_name:
        collect_class(args.class_name, CLASS_QUERIES[args.class_name], api_key, args.dry_run)
    else:
        for cls, queries in CLASS_QUERIES.items():
            collect_class(cls, queries, api_key, args.dry_run)

    # Final audit
    audit()

    print(
        "NEXT STEPS:\n"
        "  1. Manually review EVERY downloaded image.\n"
        "     Delete anything that does not clearly belong to its class.\n"
        "  2. Add your own phone photos to fill gaps (especially 'visible_dampness').\n"
        "  3. Run this script again with --audit to check progress.\n"
        "  4. Once each class has ~200 verified images, proceed to training.\n"
    )


if __name__ == "__main__":
    main()
