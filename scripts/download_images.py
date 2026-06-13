#!/usr/bin/env python3
"""
Download (or locally copy) the JWST image dataset described by data/manifest.csv.

Default behavior downloads every image from its public Flickr CDN URL into
data/images/{photo_id}.jpg — no API key required.

With --local-source <dir>, files named {photo_id}.jpg found in <dir> are
copied instead of downloaded; only missing local files fall back to the URL.

Ends with a verify step:
  * every manifest row has a non-empty file on disk
  * test-set label counts on disk match the manifest

Usage:
    python scripts/download_images.py
    python scripts/download_images.py --local-source /path/to/images
    python scripts/download_images.py --limit 10        # smoke test

Requires: requests
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data" / "manifest.csv"
IMAGES_DIR = REPO_ROOT / "data" / "images"

MAX_WORKERS = 5
MAX_RETRIES = 3
BACKOFF_BASE = 2.0  # seconds: 2, 4, 8


def read_manifest() -> list[dict]:
    with MANIFEST.open(newline="") as fh:
        return list(csv.DictReader(fh))


def download_one(row: dict) -> tuple[str, str]:
    """Download a single image. Returns (photo_id, status)."""
    photo_id = row["photo_id"]
    dest = IMAGES_DIR / f"{photo_id}.jpg"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(row["url"], timeout=60, stream=True)
            resp.raise_for_status()
            tmp = dest.with_suffix(".jpg.part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65_536):
                    fh.write(chunk)
            if tmp.stat().st_size == 0:
                tmp.unlink()
                raise IOError("downloaded file is empty")
            tmp.rename(dest)
            return photo_id, "downloaded"
        except Exception as exc:
            if attempt == MAX_RETRIES:
                print(f"  FAILED {photo_id} after {MAX_RETRIES} attempts: {exc}")
                return photo_id, "failed"
            time.sleep(BACKOFF_BASE ** attempt)
    return photo_id, "failed"  # unreachable


def verify(rows: list[dict]) -> bool:
    ok = True

    missing = [
        r["photo_id"] for r in rows
        if not (IMAGES_DIR / f"{r['photo_id']}.jpg").exists()
    ]
    empty = [
        r["photo_id"] for r in rows
        if (IMAGES_DIR / f"{r['photo_id']}.jpg").exists()
        and (IMAGES_DIR / f"{r['photo_id']}.jpg").stat().st_size == 0
    ]
    if missing:
        ok = False
        print(f"VERIFY FAIL: {len(missing)} manifest rows missing on disk: "
              f"{missing[:10]}{'...' if len(missing) > 10 else ''}")
    if empty:
        ok = False
        print(f"VERIFY FAIL: {len(empty)} empty files: {empty}")

    manifest_test = Counter(
        r["canonical_label"] for r in rows if r["is_test"] == "true"
    )
    on_disk_test = Counter(
        r["canonical_label"] for r in rows
        if r["is_test"] == "true"
        and (IMAGES_DIR / f"{r['photo_id']}.jpg").exists()
        and (IMAGES_DIR / f"{r['photo_id']}.jpg").stat().st_size > 0
    )
    if manifest_test != on_disk_test:
        ok = False
        print("VERIFY FAIL: test-set label counts on disk do not match manifest:")
        for lbl in sorted(set(manifest_test) | set(on_disk_test)):
            m, d = manifest_test.get(lbl, 0), on_disk_test.get(lbl, 0)
            if m != d:
                print(f"  {lbl}: manifest={m} disk={d}")
    else:
        print(f"Verify: test-set label counts match "
              f"({sum(manifest_test.values())} test images, "
              f"{len(manifest_test)} labels)")

    if ok:
        print(f"Verify: all {len(rows)} manifest rows present and non-empty. OK")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-source", type=Path, default=None,
        help="Directory containing {photo_id}.jpg files; copy from here "
             "instead of downloading, falling back to URL when missing.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only process the first N manifest rows (smoke test).",
    )
    args = parser.parse_args()

    if args.local_source and not args.local_source.is_dir():
        sys.exit(f"--local-source is not a directory: {args.local_source}")

    rows = read_manifest()
    if args.limit:
        rows = rows[: args.limit]
    print(f"Manifest rows to process: {len(rows)}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    to_download: list[dict] = []

    for row in rows:
        photo_id = row["photo_id"]
        dest = IMAGES_DIR / f"{photo_id}.jpg"
        if dest.exists() and dest.stat().st_size > 0:
            counts["skipped"] += 1
            continue
        if args.local_source:
            src = args.local_source / f"{photo_id}.jpg"
            if src.exists() and src.stat().st_size > 0:
                shutil.copy2(src, dest)
                counts["copied"] += 1
                continue
        to_download.append(row)

    if to_download:
        print(f"Downloading {len(to_download)} images "
              f"({MAX_WORKERS} workers, {MAX_RETRIES} retries)...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = [pool.submit(download_one, r) for r in to_download]
            for fut in as_completed(futures):
                _, status = fut.result()
                counts[status] += 1

    print(
        f"\nSummary: downloaded={counts['downloaded']} "
        f"copied={counts['copied']} skipped={counts['skipped']} "
        f"failed={counts['failed']}"
    )

    if not verify(rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
