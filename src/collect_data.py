"""Download and verify the public Indonesian X sentiment dataset from Hugging Face.

Dataset: KidzRizal/twitter-sentiment-analysis (CC BY-NC-SA 4.0)
Usage:
    python src/collect_data.py
    python src/collect_data.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DATASET_ID = "KidzRizal/twitter-sentiment-analysis"
BASE_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/data"

SPLIT_FILES = {
    "train": "train-00000-of-00001-74e61cd693c0467d.parquet",
    "validation": "validation-00000-of-00001-6dd9e9bbb385aa7b.parquet",
    "test": "test-00000-of-00001-eaa8b59960e2f3e8.parquet",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, force: bool = False) -> bool:
    if destination.exists() and not force:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Data-Collection-X-NLP/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        while True:
            chunk = response.read(65536)
            if not chunk:
                break
            out.write(chunk)
    return True


def collect(output_dir: Path, force: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta = {}

    for split, filename in SPLIT_FILES.items():
        url = f"{BASE_URL}/{filename}"
        target = output_dir / f"{split}.parquet"
        downloaded = download_file(url, target, force=force)
        status = "downloaded" if downloaded else "cached"
        size_bytes = target.stat().st_size
        checksum = sha256_file(target)
        print(f"[{status}] {split}: {target.name} ({size_bytes:,} bytes)")
        files_meta[split] = {
            "source_filename": filename,
            "local_filename": target.name,
            "url": url,
            "size_bytes": size_bytes,
            "sha256": checksum,
        }

    manifest = {
        "dataset_id": DATASET_ID,
        "license": "cc-by-nc-sa-4.0",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_meta,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[saved] manifest: {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download public Indonesian X sentiment dataset splits to data/raw/."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Target directory for raw parquet files (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collect(output_dir=args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
